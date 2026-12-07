import argparse
import os
import time

import torch
import torch.nn as nn
import yaml

from src.core.data.features import move_to_index
from src.core.experiment import RunRecorder, classification_metrics, collect_logits, split_by_game
from src.core.model.chess_net import ChessNet
from src.core.model.dataset import ChessDataset


def train(config: dict):
    if not os.path.exists(config["dataset_path"]):
        print(f"Dataset not found at {config['dataset_path']}. Please run 'make behav-dataset' first.")
        return

    run_name = config.get("run_name", "default")
    config.setdefault("checkpoint_path", f"models/runs/behavioral/{run_name}.pt")
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Run {run_name} on {device}")

    dataset = ChessDataset(config["dataset_path"])
    train_idx, val_idx, test_idx = split_by_game(dataset.game_ids, seed)
    # Evaluate only on real (unflipped) positions: that is what the model meets in play
    val_idx = val_idx[~dataset.flipped[val_idx]]
    test_idx = test_idx[~dataset.flipped[test_idx]]
    print(f"Split by game: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test positions")

    # The whole dataset fits in GPU memory; slicing batches there is ~20x faster than a per-item DataLoader
    bs = config["batch_size"]
    X = {k: dataset.boards[idx].to(device) for k, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx))}
    Y = {k: dataset.moves[idx].to(device) for k, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx))}
    batches = lambda k, size=1024: [(X[k][i:i + size], Y[k][i:i + size]) for i in range(0, len(Y[k]), size)]
    val_loader, test_loader = batches("val"), batches("test")

    model = ChessNet(
        channels=config["channels"],
        num_res_blocks=config["num_res_blocks"],
        use_value_head=config.get("use_value_head", False),
        dropout=config.get("dropout", 0.3),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    policy = (lambda out: out[0]) if config.get("use_value_head", False) else (lambda out: out)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", 1e-4))
    if config.get("lr_scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    recorder = RunRecorder("behavioral", run_name, config)
    best_val_acc, best_epoch, epochs_no_improve = 0.0, -1, 0
    patience = config.get("early_stopping_patience", 5)
    os.makedirs(os.path.dirname(config["checkpoint_path"]), exist_ok=True)
    start = time.time()

    for epoch in range(config["epochs"]):
        model.train()
        train_loss, train_correct, seen = 0.0, 0, 0
        lr_now = optimizer.param_groups[0]["lr"]
        perm = torch.randperm(len(train_idx), device=device)
        for i in range(0, len(perm), bs):
            boards, moves = X["train"][perm[i:i + bs]], Y["train"][perm[i:i + bs]]
            optimizer.zero_grad()
            logits = policy(model(boards))
            loss = criterion(logits, moves)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(moves)
            train_correct += (logits.argmax(1) == moves).sum().item()
            seen += len(moves)
        scheduler.step()

        val_logits, val_moves = collect_logits(model, val_loader, device, policy)
        val = classification_metrics(val_logits, val_moves)
        row = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "train_loss": train_loss / seen,
            "train_acc": train_correct / seen,
            "val_loss": val["loss"],
            "val_acc": val["top1_acc"],
            "val_top5_acc": val["top5_acc"],
        }
        recorder.log_epoch(row)
        print(f"Epoch {epoch+1:3d} | train {row['train_acc']:.3f} | val {row['val_acc']:.3f} | top-5 {row['val_top5_acc']:.3f}", flush=True)

        if row["val_acc"] > best_val_acc + 0.001:
            best_val_acc, best_epoch, epochs_no_improve = row["val_acc"], epoch + 1, 0
            torch.save(model.state_dict(), config["checkpoint_path"])
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping: no val improvement in {patience} epochs.")
            break

    # Final metrics come from the best checkpoint, on val and on the untouched test games
    model.load_state_dict(torch.load(config["checkpoint_path"], map_location=device))
    legal = lambda mv, board: move_to_index(mv)
    metrics = {"run_name": run_name, "model": "behavioral", "params": n_params,
               "best_epoch": best_epoch, "epochs_run": epoch + 1,
               "train_seconds": round(time.time() - start, 1), "device": str(device)}
    for name, loader, idx in (("val", val_loader, val_idx), ("test", test_loader, test_idx)):
        logits, moves = collect_logits(model, loader, device, policy)
        metrics.update(classification_metrics(logits, moves, dataset.fens[idx], legal, prefix=f"{name}_"))
    recorder.finish(metrics)
    print(f"Best epoch {best_epoch} | test top-1 {metrics['test_top1_acc']:.4f} | "
          f"test legal top-1 {metrics['test_legal_top1_acc']:.4f} | test top-5 {metrics['test_top5_acc']:.4f}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    train(config)
