"""Evaluate and finetune maia3 on one player's moves.

With finetune_epochs: 0 this only records the base model's metrics (the baseline).
Config keys (on top of config.yaml): run_name, maia3_size, finetune_epochs, finetune_lr,
finetune_batch_size, finetune_weight_decay, maia3_dropout, freeze_blocks, elo_override, early_stopping_patience, seed.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.core.experiment import RunRecorder, classification_metrics, save_predictions, split_by_game
from src.maia3.common import forward, load_model, move_to_index

DATA = "data/maia3/training_data.npz"


class Split:
    """One split held on the device: tokens, ratings and target moves."""

    def __init__(self, data, idx, device, elo_override=None):
        self.idx = idx
        self.tokens = torch.from_numpy(data["tokens"][idx]).to(device)
        self.self_elo = torch.from_numpy(data["self_elo"][idx].astype(np.int64)).to(device)
        self.oppo_elo = torch.from_numpy(data["oppo_elo"][idx].astype(np.int64)).to(device)
        if elo_override is not None:
            self.self_elo.fill_(elo_override)
            self.oppo_elo.fill_(elo_override)
        self.moves = torch.from_numpy(data["moves"][idx].astype(np.int64)).to(device)

    def batches(self, size, perm=None):
        order = perm if perm is not None else torch.arange(len(self.moves), device=self.moves.device)
        for i in range(0, len(order), size):
            j = order[i:i + size]
            yield self.tokens[j], self.self_elo[j], self.oppo_elo[j], self.moves[j]


@torch.no_grad()
def logits_of(model, split, amp):
    model.eval()
    out = []
    for t, se, oe, _ in split.batches(512):
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=amp):
            out.append(forward(model, t, se, oe).float().cpu())
    return torch.cat(out).numpy(), split.moves.cpu().numpy()


def evaluate(model, splits, fens, amp, prefix=""):
    m = {}
    for name in ("val", "test"):
        logits, moves = logits_of(model, splits[name], amp)
        m.update(classification_metrics(logits, moves, fens[splits[name].idx], move_to_index, prefix=f"{prefix}{name}_"))
    return m


def save_test_predictions(model, split, fens, game_ids, amp, run_dir):
    """Per-position probabilities on the test split: <run>/test_predictions.csv."""
    logits, moves = logits_of(model, split, amp)
    save_predictions(os.path.join(run_dir, "test_predictions.csv"), logits, moves, fens[split.idx], move_to_index,
                     game_ids[split.idx])


def finetune(config, weights_path, output_path, device=None):
    run_name = config.get("run_name", "default")
    size = config.get("maia3_size", "maia3-23m")
    epochs = config.get("finetune_epochs", 0)
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"  # fp16 autocast: the GTX 1660 Ti runs fp16 at twice the fp32 rate
    print(f"Run {run_name} ({size}) on {device}, {epochs} epochs", flush=True)

    data = np.load(DATA)
    fens = data["fens"]
    train_idx, val_idx, test_idx = split_by_game(data["game_ids"], seed)
    elo_override = config.get("elo_override")
    splits = {"val": Split(data, val_idx, device, elo_override), "test": Split(data, test_idx, device, elo_override)}
    print(f"Split by game: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test positions", flush=True)

    model = load_model(weights_path, size, device)
    if config.get("maia3_dropout"):
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = config["maia3_dropout"]
            elif isinstance(mod, torch.nn.MultiheadAttention):
                mod.dropout = config["maia3_dropout"]

    recorder = RunRecorder("maia3", run_name, {**config, "base_weights": os.path.basename(weights_path)})
    metrics = {"run_name": run_name, "model": "maia3", "base_weights": os.path.basename(weights_path),
               "params": sum(p.numel() for p in model.parameters()), "device": str(device)}
    metrics.update(evaluate(model, splits, fens, amp, prefix="base_"))
    print(f"Base: val legal top-1 {metrics['base_val_legal_top1_acc']:.4f} | "
          f"test legal top-1 {metrics['base_test_legal_top1_acc']:.4f}", flush=True)

    if epochs == 0:
        metrics.update({k[len("base_"):]: v for k, v in metrics.items() if k.startswith("base_")})
        metrics.update({"best_epoch": 0, "epochs_run": 0, "train_seconds": 0.0})
        save_test_predictions(model, splits["test"], fens, data["game_ids"], amp, recorder.dir)
        recorder.finish(metrics)
        return metrics

    # Freeze the input projection and the first N transformer blocks (fewer free weights on little data)
    freeze = config.get("freeze_blocks", 0)
    if freeze:
        for p in model.token_projection.parameters():
            p.requires_grad = False
        for blk in model.transformer.layers[:freeze]:
            for p in blk.parameters():
                p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    metrics["trainable_params"] = sum(p.numel() for p in trainable)

    train = Split(data, train_idx, device)
    bs = config.get("finetune_batch_size", 256)
    lr = config.get("finetune_lr", 1e-5)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=config.get("finetune_weight_decay", 0.01))
    steps = epochs * ((len(train_idx) + bs - 1) // bs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.05,
                                                    anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=amp)

    # Early stopping and the per-epoch curve use legal-move accuracy, the metric the site plays by
    best_val, best_epoch, no_improve = metrics["base_val_legal_top1_acc"], 0, 0
    patience = config.get("early_stopping_patience", 3)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model.state_dict(), output_path)  # epoch 0 = base, kept if finetuning never beats it
    start = time.time()

    for epoch in range(epochs):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        lr_now = optimizer.param_groups[0]["lr"]
        for t, se, oe, mv in train.batches(bs, torch.randperm(len(train_idx), device=device)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = forward(model, t, se, oe)
                loss = F.cross_entropy(logits.float(), mv)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(mv)
            correct += (logits.argmax(1) == mv).sum().item()
            seen += len(mv)

        val_logits, val_moves = logits_of(model, splits["val"], amp)
        val = classification_metrics(val_logits, val_moves, fens[val_idx], move_to_index)
        row = {"epoch": epoch + 1, "lr": lr_now, "train_loss": loss_sum / seen, "train_acc": correct / seen,
               "val_loss": val["loss"], "val_acc": val["top1_acc"], "val_top5_acc": val["top5_acc"],
               "val_legal_loss": val["legal_loss"], "val_legal_acc": val["legal_top1_acc"],
               "val_legal_top5_acc": val["legal_top5_acc"]}
        recorder.log_epoch(row)
        print(f"Epoch {epoch+1:3d} | train {row['train_acc']:.3f} | val legal {row['val_legal_acc']:.3f} | "
              f"legal top-5 {row['val_legal_top5_acc']:.3f} | loss {row['train_loss']:.3f}/{row['val_loss']:.3f}", flush=True)
        if row["val_legal_acc"] > best_val + 0.001:
            best_val, best_epoch, no_improve = row["val_legal_acc"], epoch + 1, 0
            torch.save(model.state_dict(), output_path)
        else:
            no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping: no val improvement in {patience} epochs.", flush=True)
            break

    model.load_state_dict(torch.load(output_path, map_location=device, weights_only=True))
    metrics.update({"best_epoch": best_epoch, "epochs_run": epoch + 1, "train_seconds": round(time.time() - start, 1)})
    metrics.update(evaluate(model, splits, fens, amp))
    save_test_predictions(model, splits["test"], fens, data["game_ids"], amp, recorder.dir)
    recorder.finish(metrics)
    print(f"Best epoch {best_epoch} | test legal top-1 {metrics['test_legal_top1_acc']:.4f} "
          f"(base {metrics['base_test_legal_top1_acc']:.4f})", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--weights", default="external/maia3-weights/maia3-23m.pt")
    parser.add_argument("--output", default="models/maia3_finetuned.pt")
    parser.add_argument("--device")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    finetune(config, args.weights, args.output, args.device)
