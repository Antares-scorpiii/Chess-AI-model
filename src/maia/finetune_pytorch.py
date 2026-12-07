import os
# Silence TensorFlow logs before any imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from src.core.data.features import move_to_maia_index
from src.core.experiment import RunRecorder, classification_metrics, collect_logits, split_by_game
from src.core.model.maia_arch import MaiaNet
from src.core.model.maia_weights import load_maia_weights

POLICY = lambda out: out[0]  # MaiaNet returns (policy, value)


def evaluate(model, loaders, fens, device, prefix=""):
    """Val and test metrics (incl. legal-move top-1) for the current weights."""
    out = {}
    for name, (loader, idx) in loaders.items():
        logits, moves = collect_logits(model, loader, device, POLICY)
        out.update(classification_metrics(logits, moves, fens[idx], move_to_maia_index, prefix=f"{prefix}{name}_"))
    return out


def finetune(weights_path, data_path, output_path, config):
    run_name = config.get("run_name", "default")
    epochs = config.get("finetune_epochs", 20)
    lr = config.get("finetune_lr", 1e-5)
    batch_size = config.get("finetune_batch_size", 128)
    patience = config.get("early_stopping_patience", 3)
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Run {run_name} on {device}: epochs={epochs} lr={lr} batch={batch_size}")

    model = MaiaNet().to(device)
    load_maia_weights(model, weights_path)

    data = np.load(data_path)
    boards = torch.from_numpy(data['boards'])  # float16, cast per batch
    moves = torch.from_numpy(data['moves']).long()
    fens = data['fens']
    train_idx, val_idx, test_idx = split_by_game(data['game_ids'], seed)
    print(f"Split by game: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test positions")

    # Keep every split on the GPU (fp16 boards, ~1.7 GB) and slice batches there; a per-item DataLoader
    # leaves the GPU idle most of the time.
    X = {k: boards[i].to(device) for k, i in (("val", val_idx), ("test", test_idx))}
    Y = {k: moves[i].to(device) for k, i in (("val", val_idx), ("test", test_idx))}
    batches = lambda k, size=1024: [(X[k][i:i + size], Y[k][i:i + size]) for i in range(0, len(Y[k]), size)]
    loaders = {
        "val": (batches("val"), val_idx),
        "test": (batches("test"), test_idx),
    }

    recorder = RunRecorder("maia", run_name, {**config, "base_weights": weights_path})
    metrics = {"run_name": run_name, "model": "maia", "base_weights": os.path.basename(weights_path),
               "params": sum(p.numel() for p in model.parameters()), "device": str(device)}
    # Baseline: the untouched base Maia on the same games
    metrics.update(evaluate(model, loaders, fens, device, prefix="base_"))
    print(f"Base Maia: val top-1 {metrics['base_val_top1_acc']:.4f} | test top-1 {metrics['base_test_top1_acc']:.4f}")

    if epochs == 0:  # baseline only: the base checkpoint's metrics are the run's metrics
        metrics.update({k[len("base_"):]: v for k, v in metrics.items() if k.startswith("base_")})
        metrics.update({"best_epoch": 0, "epochs_run": 0, "train_seconds": 0.0})
        recorder.finish(metrics)
        return metrics
    X["train"], Y["train"] = boards[train_idx].to(device), moves[train_idx].to(device)

    # Same recipe as maia3: AdamW, one-cycle (short warm-up, cosine decay), gradient clipping at 1.0
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=config.get("finetune_weight_decay", 0.01))
    steps = epochs * ((len(train_idx) + batch_size - 1) // batch_size)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.05,
                                              anneal_strategy="cos")
    criterion = nn.CrossEntropyLoss()
    # Early stopping and the per-epoch curve use legal-move accuracy, the metric the site plays by
    best_val_acc, best_epoch, epochs_no_improve = metrics['base_val_legal_top1_acc'], 0, 0
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model.state_dict(), output_path)  # epoch 0 = base model, in case finetuning never beats it
    start = time.time()

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, seen = 0.0, 0, 0
        lr_now = optimizer.param_groups[0]["lr"]
        perm = torch.randperm(len(train_idx), device=device)
        for i in range(0, len(perm), batch_size):
            b, m = X["train"][perm[i:i + batch_size]].float(), Y["train"][perm[i:i + batch_size]]
            optimizer.zero_grad()
            policy, _ = model(b)
            loss = criterion(policy, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * len(m)
            train_correct += (policy.argmax(1) == m).sum().item()
            seen += len(m)

        logits, val_moves = collect_logits(model, loaders["val"][0], device, POLICY)
        val = classification_metrics(logits, val_moves, fens[val_idx], move_to_maia_index)
        row = {"epoch": epoch + 1, "lr": lr_now, "train_loss": train_loss / seen, "train_acc": train_correct / seen,
               "val_loss": val["loss"], "val_acc": val["top1_acc"], "val_top5_acc": val["top5_acc"],
               "val_legal_loss": val["legal_loss"], "val_legal_acc": val["legal_top1_acc"],
               "val_legal_top5_acc": val["legal_top5_acc"]}
        recorder.log_epoch(row)
        print(f"Epoch {epoch+1:3d} | train {row['train_acc']:.3f} | val legal {row['val_legal_acc']:.3f} | "
              f"legal top-5 {row['val_legal_top5_acc']:.3f} | loss {row['train_loss']:.3f}/{row['val_loss']:.3f}", flush=True)

        if row["val_legal_acc"] > best_val_acc + 0.001:
            best_val_acc, best_epoch, epochs_no_improve = row["val_legal_acc"], epoch + 1, 0
            torch.save(model.state_dict(), output_path)
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping: no val improvement in {patience} epochs.")
            break

    model.load_state_dict(torch.load(output_path, map_location=device, weights_only=True))
    metrics.update({"best_epoch": best_epoch, "epochs_run": epoch + 1, "train_seconds": round(time.time() - start, 1)})
    metrics.update(evaluate(model, loaders, fens, device))
    recorder.finish(metrics)
    print(f"Best epoch {best_epoch} | test top-1 {metrics['test_top1_acc']:.4f} "
          f"(base {metrics['base_test_top1_acc']:.4f}) | test legal top-1 {metrics['test_legal_top1_acc']:.4f}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    finetune(args.weights, args.data, args.output, config)
