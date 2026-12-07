#!/usr/bin/env python3
"""Put the best run of each model on the site.

For each model: pick the best recorded run on validation (the rule in scripts/sweep.py, untouched pretrained models
included, so finetuning is allowed to lose), save its weights to weights/, export to ONNX, int8-quantize into
static/, then write weights/manifest.json and static/models.json (what the start screen shows: accuracy from the run
record, download size from the served file; only the one-line descriptions below are typed by hand).

  make site        (after make sweep; then make serve to play)
"""
import json
import os

import numpy as np
import torch
import yaml

from src.core.experiment import FAMILIES, load_runs, pick_best
from src.deployment.quantize import quantize

ONNX_DIR = "models/onnx"  # full-precision exports, not tracked
MANIFEST = "weights/manifest.json"
SITE_MODELS = "static/models.json"
SITE = {
    "behavioral": {
        "name": "behavioral",
        "line": "Learned only from my games. Knows my openings, loses the thread after.",
        "arch": "ResNet · 4 blocks × 64 channels",
        "file": "behavioral_model/model_quantized.onnx",
        "encoding": "from_to_64x64",
    },
    "maia": {
        "name": "maia",
        "line": "A model of {ELO}-rated players, nudged toward me.",
        "arch": "SE-ResNet (Lc0) · 6 blocks × 64 channels",
        "file": "maia_model/maia_model_quantized.onnx",
        "encoding": "maia_lc0_112",
    },
    "maia3": {
        "name": "maia3",
        "line": "The closest to how I play. Also knows who it's facing.",
        "arch": "Transformer · 8 blocks · 23M parameters",
        "file": "maia3_model/maia3_quantized.onnx",
        "encoding": "maia3_4352",
    },
}


def run_weights(family, run):
    path = f"models/runs/{family}/{run}.pt"
    return torch.load(path, map_location="cpu", weights_only=True) if os.path.exists(path) else None


def behavioral(run, cfg, onnx):
    from src.core.model.chess_net import ChessNet
    sd = run_weights("behavioral", run)
    assert sd is not None, f"models/runs/behavioral/{run}.pt missing: rerun make sweep"
    net = ChessNet(channels=cfg["channels"], num_res_blocks=cfg["num_res_blocks"],
                   use_value_head=cfg.get("use_value_head", False)).eval()
    net.load_state_dict(sd)
    torch.save(sd, "weights/behavioral.pt")
    torch.onnx.export(net, torch.zeros(1, 19, 8, 8), onnx, input_names=["board"], output_names=["policy_logits"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    return "weights/behavioral.pt"


def maia(run, cfg, onnx):
    from src.core.model.maia_arch import MaiaNet
    from src.core.model.maia_weights import load_maia_weights
    from src.deployment.maia_to_onnx import convert_to_onnx
    net, sd = MaiaNet(), run_weights("maia", run)
    if sd is not None:
        net.load_state_dict(sd)
    else:  # a baseline run won: the untouched pretrained band
        load_maia_weights(net, f"external/maia-chess/move_prediction/model_files/{cfg['ELO']}/final_{cfg['ELO']}-40.pb.gz")
    # The Lc0 policy map is a fixed table rebuilt from maia-chess at load time: 3.5 MB saved instead of 42
    torch.save({k: v for k, v in net.state_dict().items() if k != "policy_map"}, "weights/maia.pt")
    convert_to_onnx("weights/maia.pt", onnx)
    return "weights/maia.pt"


def maia3(run, cfg, onnx):
    from src.deployment.maia3_to_onnx import main as export
    size, sd = cfg.get("maia3_size", "maia3-23m"), run_weights("maia3", run)
    if sd is None:  # a baseline run won: CSSLab's release, unchanged, so it isn't copied into the repo
        weights = f"external/maia3-weights/{size}.pt"
        if os.path.exists("weights/maia3.pt"):
            os.remove("weights/maia3.pt")
    else:  # stored in fp16 to halve the file; the served model is int8 anyway
        weights = "weights/maia3.pt"
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, weights)
    export(weights, onnx, size)
    return weights


SHIP = {"behavioral": behavioral, "maia": maia, "maia3": maia3}


def site_entry(family, m, cfg, served):
    """One start-screen entry for static/models.json."""
    meta = {**SITE[family], "line": SITE[family]["line"].format(**cfg)}
    if family == "maia" and not m.get("epochs_run"):
        meta["line"] = meta["line"].replace(", nudged toward me", "")  # a pretrained band won: no finetuning
    if family == "maia3":
        # maia3 takes both players' ratings. The bot plays as me, so "self" is my median rating in these games (or the
        # run's fixed rating, for the ablation); the visitor's rating is unknown, so it gets the same value.
        meta["elo"] = cfg.get("elo_override") or int(np.median(np.load("data/maia3/training_data.npz")["self_elo"]))
    return {"id": family, **meta, "run": m["run_name"], "top1": round(m["test_legal_top1_acc"], 4),
            "top5": round(m["test_legal_top5_acc"], 4), "params": m.get("params"), "bytes": os.path.getsize(served)}


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    os.makedirs(ONNX_DIR, exist_ok=True)
    os.makedirs("weights", exist_ok=True)
    manifest, site = {}, []
    for family in FAMILIES:
        runs = [(m, c) for m, c in load_runs(config, family) if not m.get("note")]
        if not runs:
            print(f"skip {family}: no recorded runs for these games (make sweep ONLY={family})")
            continue
        best = pick_best([m for m, _ in runs])
        cfg = next(c for m, c in runs if m is best)
        print(f"{family}: shipping {best['run_name']} (val top-1 {best['val_legal_top1_acc']:.4f}, "
              f"test top-1 {best['test_legal_top1_acc']:.4f})")
        onnx, served = f"{ONNX_DIR}/{family}.onnx", os.path.join("static", SITE[family]["file"])
        weights = SHIP[family](best["run_name"], cfg, onnx)
        quantize(onnx, served)
        manifest[family] = {"run": best["run_name"], "weights": weights}
        site.append(site_entry(family, best, cfg, served))
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)
    with open(SITE_MODELS, "w") as f:
        json.dump(site, f, indent=2)
    print(f"wrote {MANIFEST}, {SITE_MODELS}")


if __name__ == "__main__":
    main()
