#!/usr/bin/env python3
"""Game-level bootstrap confidence intervals for test top-1 (legal moves), per model and for paired differences.

Positions within a game are correlated, so whole test games are resampled with replacement (ISLP ch. 5.2).
All three datasets hold the same test positions in the same order (asserted), so differences are paired:
both models are scored on the same resampled games.

  uv run python -m scripts.bootstrap

Writes experiments/bootstrap.json and docs/assets/bootstrap.md (included by docs/training.md).
"""
import json
import os

import numpy as np
import torch
import yaml

from src.core.experiment import legal_argmax, split_by_game

N_BOOT = 2000
OUT_JSON = "experiments/bootstrap.json"
OUT_MD = "docs/assets/bootstrap.md"


def run_config(model, run):
    with open(f"experiments/runs/{model}/{run}/config.yaml") as f:
        return yaml.safe_load(f)


def behavioral_correct(run, device, seed):
    from src.core.data.features import move_to_index
    from src.core.model.chess_net import ChessNet
    from src.core.model.dataset import ChessDataset
    cfg = run_config("behavioral", run)
    ds = ChessDataset(cfg["dataset_path"])
    _, _, test_idx = split_by_game(ds.game_ids, seed)
    test_idx = test_idx[~ds.flipped[test_idx]]
    net = ChessNet(channels=cfg["channels"], num_res_blocks=cfg["num_res_blocks"],
                   use_value_head=cfg.get("use_value_head", False)).to(device).eval()
    net.load_state_dict(torch.load(f"models/runs/behavioral/{run}.pt", map_location=device))
    with torch.no_grad():
        logits = torch.cat([net(ds.boards[test_idx[i:i + 1024]].to(device)).cpu()
                            for i in range(0, len(test_idx), 1024)]).numpy()
    fens = ds.fens[test_idx]
    pred = legal_argmax(logits, fens, lambda mv, b: move_to_index(mv))
    return pred == ds.moves[test_idx].numpy(), ds.game_ids[test_idx], fens


def maia_correct(run, device, seed):
    from src.core.data.features import move_to_maia_index
    from src.core.model.maia_arch import MaiaNet
    from src.core.model.maia_weights import load_maia_weights
    cfg = run_config("maia", run)
    data = np.load("data/maia_chunks/training_data.npz")
    _, _, test_idx = split_by_game(data["game_ids"], seed)
    net = MaiaNet().to(device).eval()
    weights = f"models/runs/maia/{run}.pt"
    if os.path.exists(weights):
        net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    else:  # a baseline run: the untouched pretrained band
        elo = cfg["ELO"]
        load_maia_weights(net, f"external/maia-chess/move_prediction/model_files/{elo}/final_{elo}-40.pb.gz")
    boards = torch.from_numpy(data["boards"][test_idx])
    with torch.no_grad():
        logits = torch.cat([net(boards[i:i + 1024].to(device).float())[0].cpu()
                            for i in range(0, len(test_idx), 1024)]).numpy()
    fens = data["fens"][test_idx]
    pred = legal_argmax(logits, fens, move_to_maia_index)
    return pred == data["moves"][test_idx], data["game_ids"][test_idx], fens


def maia3_correct(run, device, seed):
    from src.maia3.common import forward, load_model, move_to_index
    cfg = run_config("maia3", run)
    data = np.load("data/maia3/training_data.npz")
    _, _, test_idx = split_by_game(data["game_ids"], seed)
    weights = f"models/runs/maia3/{run}.pt"
    net = load_model(weights if os.path.exists(weights) else f"external/maia3-weights/{cfg.get('maia3_size', 'maia3-23m')}.pt",
                     cfg.get("maia3_size", "maia3-23m"), device).eval()
    tok = torch.from_numpy(data["tokens"][test_idx])
    se = torch.from_numpy(data["self_elo"][test_idx].astype(np.int64))
    oe = torch.from_numpy(data["oppo_elo"][test_idx].astype(np.int64))
    if cfg.get("elo_override") is not None:
        se.fill_(cfg["elo_override"]); oe.fill_(cfg["elo_override"])
    with torch.no_grad():
        logits = torch.cat([forward(net, tok[i:i + 256].to(device), se[i:i + 256].to(device), oe[i:i + 256].to(device)).float().cpu()
                            for i in range(0, len(test_idx), 256)]).numpy()
    fens = data["fens"][test_idx]
    pred = legal_argmax(logits, fens, move_to_index)
    return pred == data["moves"][test_idx].astype(np.int64), data["game_ids"][test_idx], fens


SCORERS = {"behavioral": behavioral_correct, "maia": maia_correct, "maia3": maia3_correct}


def bootstrap(correct_by_model, games, rng):
    """Resample games; return {model: array of accuracies} computed on the same resamples."""
    uniq = np.unique(games)
    pos = {g: np.where(games == g)[0] for g in uniq}
    out = {m: np.empty(N_BOOT) for m in correct_by_model}
    for b in range(N_BOOT):
        idx = np.concatenate([pos[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        for m, c in correct_by_model.items():
            out[m][b] = c[idx].mean()
    return out


def main():
    from src.core.experiment import FAMILIES, load_runs, pick_best
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    seed = config.get("seed", 42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Which runs: the best finetune of each family and the best untouched pretrained model
    chosen = {}
    for model in FAMILIES:
        real = [m for m, _ in load_runs(config, model) if not m.get("note")]
        trained = [m for m in real if m.get("epochs_run")]
        baselines = [m for m in real if not m.get("epochs_run")]
        if trained:
            chosen[f"{model} (best)"] = (model, pick_best(trained)["run_name"])
        if baselines and model != "behavioral":
            chosen[f"{model} (pretrained)"] = (model, pick_best(baselines)["run_name"])

    correct, games, fens = {}, None, None
    for label, (model, run) in chosen.items():
        c, g, f = SCORERS[model](run, device, seed)
        if games is None:
            games, fens = g, f
        assert np.array_equal(g, games) and np.array_equal(f, fens), f"{label}: test positions differ"
        correct[label] = c
        print(f"{label:22s} {run:28s} test top-1 {c.mean():.4f}")

    rng = np.random.default_rng(seed)
    boots = bootstrap(correct, games, rng)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    result = {"n_boot": N_BOOT, "n_games": int(len(np.unique(games))), "n_positions": int(len(games)),
              "models": {k: {"run": chosen[k][1], "top1": float(correct[k].mean()), "ci95": ci(boots[k])}
                         for k in correct},
              "differences": {}}
    labels = list(correct)
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            d = boots[a] - boots[b]
            result["differences"][f"{a} − {b}"] = {"diff": float(correct[a].mean() - correct[b].mean()),
                                                     "ci95": ci(d), "excludes_zero": bool(ci(d)[0] > 0 or ci(d)[1] < 0)}
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    p = lambda v: f"{100 * v:.1f}%"
    lines = [f"Test top-1 with 95% intervals from {N_BOOT:,} game-level bootstrap resamples "
             f"({result['n_games']} games, {result['n_positions']:,} positions):", "",
             "| Model | Run | Test top-1 | 95% interval |", "|---|---|---|---|"]
    for k, v in result["models"].items():
        lines.append(f"| {k} | `{v['run']}` | {p(v['top1'])} | {p(v['ci95'][0])} – {p(v['ci95'][1])} |")
    lines += ["", "| Difference (paired) | Δ top-1 | 95% interval | Real? |", "|---|---|---|---|"]
    for k, v in result["differences"].items():
        lines.append(f"| {k} | {100 * v['diff']:+.1f} pt | {100 * v['ci95'][0]:+.1f} to {100 * v['ci95'][1]:+.1f} pt | "
                     f"{'yes' if v['excludes_zero'] else 'no, within noise'} |")
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT_JSON}, {OUT_MD}")


if __name__ == "__main__":
    main()
