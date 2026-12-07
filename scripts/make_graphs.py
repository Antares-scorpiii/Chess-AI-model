#!/usr/bin/env python3
"""Hand-drawn (xkcd-style) graphs for the docs, generated from experiments/runs/ into docs/assets/.

  make graphs                                       (into docs/assets/)
  uv run python -m scripts.make_graphs --out DIR    (somewhere else, to compare)

Graphs are skipped (with a message) when the runs they need don't exist yet. Every graph puts its legend in the same
place (centred below the plot) at the same size. Font: Comic Neue (SIL OFL 1.1) from external/fonts/; text is stored
as paths, so the SVGs need no font.
"""
import csv
import glob
import os

import numpy as np
import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator  # noqa: E402

OUT = "docs/assets"
RUNS = "experiments/runs"
INK, MUTED, FAINT = "#2b2b2b", "#8a8a8a", "#cfcfcf"
# One hue per model, everywhere (Dark2 violet and teal, plus a blue). Magenta, opposite them on the colour wheel,
# marks top-5; only the headline shows top-5, everything else is top-1.
COLORS = {"behavioral": "#7570b3", "maia": "#2271b3", "maia3": "#1b9e77"}
TOP5 = "#e7298a"
TITLE, LABEL, TICK, LEGEND = 13, 11, 10, 10
MAIA3_IS = "maia3: one transformer for all ratings, given both players' ratings"


def setup_font():
    fonts = glob.glob("external/fonts/ComicNeue-*.ttf")
    for path in fonts:
        font_manager.fontManager.addfont(path)
    if not fonts:
        print("Comic Neue not found (run `make fonts`); using the default font")
    return bool(fonts)


def runs(model):
    """Recorded runs for the games in config.yaml (reference runs included), by name."""
    from src.core.experiment import load_runs
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    return {m["run_name"]: m for m, _ in load_runs(config, model)}


def history(model, name):
    path = f"{RUNS}/{model}/{name}/history.csv"
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def real(model):
    return {k: v for k, v in runs(model).items() if not v.get("note")}


def shipped(model):
    """The run `make site` ships: best on validation, untouched pretrained models included."""
    from src.core.experiment import pick_best
    m = pick_best(list(real(model).values()))
    return (m["run_name"], m) if m else (None, None)


def best_trained(model):
    from src.core.experiment import pick_best
    m = pick_best([v for v in real(model).values() if v.get("epochs_run")])
    return (m["run_name"], m) if m else (None, None)


def new_axes(figsize=(7, 4.2)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.tick_params(labelsize=TICK)
    return fig, ax


def pct(axis, decimals=0):
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.{decimals}f}%"))


def legend(ax, handles=None, ncol=2):
    """The one legend style: centred below the plot, no frame, same size everywhere."""
    below = -0.6 / (0.77 * ax.figure.get_figheight())  # a fixed distance under the x label, whatever the height
    kw = dict(loc="upper center", bbox_to_anchor=(0.5, below), ncol=ncol, frameon=False, fontsize=LEGEND)
    ax.legend(handles=handles, **kw) if handles else ax.legend(**kw)


def label(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=TITLE, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=LABEL)


def line_label(ax, x, y, text, colour, above=True, at_end=True):
    """Name a line in its own colour, just above or below it, inside the plot: right-aligned to the line's last point
    (at_end) or left-aligned to its first, so the text never leaves the frame or needs a margin."""
    ax.annotate(text, (x, y), xytext=(-6 if at_end else 4, 7 if above else -7), textcoords="offset points",
                ha="right" if at_end else "left", va="bottom" if above else "top", fontsize=TICK, color=colour,
                weight="bold")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}/{name}")


def headline():
    """Per model: top-1 (model colour) and top-5 (hatched magenta), pale before my games, full after."""
    rows = []
    for model in ("behavioral", "maia", "maia3"):
        name, m = shipped(model)
        if not m:
            continue
        trained = bool(m.get("epochs_run"))
        after = {k: m[f"test_legal_{k}_acc"] for k in ("top1", "top5")} if trained else None
        if model == "behavioral":
            before = None
        else:
            before = {k: m[f"{'base_' if trained else ''}test_legal_{k}_acc"] for k in ("top1", "top5")}
        rows.append((model, before, after))
    if not rows:
        return print("skip headline: no runs")
    fig, ax = new_axes((8, 4.6))
    w = 0.19
    for i, (model, before, after) in enumerate(rows):
        bars = []  # (values, alpha, bold): pale before, full after
        if before:
            bars.append((before, 0.35, False))
        if after:
            bars.append((after, 1.0, True))
        # top-1 bars, then top-5 bars, centred on the group
        slots = [(k, v, a, bold) for k in ("top1", "top5") for v, a, bold in bars]
        offsets = [(j - (len(slots) - 1) / 2) * w for j in range(len(slots))]
        for x0, (k, vals, alpha, bold) in zip(offsets, slots):
            x, v = i + x0, vals[k]
            if k == "top1":
                ax.bar(x, v, w * 0.92, color=COLORS[model], alpha=alpha)
            else:
                ax.bar(x, v, w * 0.92, facecolor="white", edgecolor=TOP5, hatch="///", lw=1.5, alpha=alpha)
            ax.text(x, v + 0.012, f"{100 * v:.1f}", ha="center", fontsize=TICK - 1,
                    weight="bold" if bold else "normal")
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=LABEL)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    pct(ax.yaxis)
    label(ax, "How often each model predicts my move (342 unseen games)", ylabel="test accuracy")
    legend(ax, [Patch(facecolor=MUTED, label="top-1: its first choice is my move"),
                Patch(facecolor="white", edgecolor=TOP5, hatch="///", label="top-5: my move is in its five best"),
                Patch(facecolor=MUTED, alpha=0.35, label="pale: pretrained, before my games"),
                Patch(facecolor=MUTED, label="full: after training on my games")])
    save(fig, "graph-headline.svg")


def maia_bands():
    base = {}
    for m in real("maia").values():
        if not m.get("epochs_run"):
            base[int(m["base_weights"].split("_")[1].split("-")[0])] = m
    if not base:
        return print("skip maia_bands: no maia baselines")
    bands = sorted(base)
    m3 = real("maia3").get("maia3-base")
    fig, ax = new_axes((7.6, 4.6))
    test = [base[b]["test_legal_top1_acc"] for b in bands]
    val = [base[b]["val_legal_top1_acc"] for b in bands]
    ax.plot(bands, test, "o-", color=COLORS["maia"], lw=2.4)
    line_label(ax, bands[0], test[0], "maia, test", COLORS["maia"], above=True, at_end=False)
    ax.plot(bands, val, "o:", color=COLORS["maia"], alpha=0.5, lw=1.6)
    line_label(ax, bands[0], val[0], "maia, validation", COLORS["maia"], above=False, at_end=False)
    if m3:
        ax.plot([bands[0], bands[-1]], [m3["test_legal_top1_acc"]] * 2, color=COLORS["maia3"], lw=2.6, ls="--")
        line_label(ax, bands[-1], m3["test_legal_top1_acc"], "maia3, test", COLORS["maia3"], above=True)
    rating = int(np.median(np.load("data/maia3/training_data.npz")["self_elo"]))  # my median rating in these games
    ax.axvline(rating, color=MUTED, lw=1, ls=":")
    lo = min(val) - 0.015
    ax.text(rating + 20, lo + 0.004, f"my rating\n(~{rating})", color=MUTED, fontsize=TICK, va="bottom")
    ax.set_ylim(lo, max(test + ([m3["test_legal_top1_acc"]] if m3 else [])) + 0.012)
    ax.set_xticks(bands)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    pct(ax.yaxis)
    label(ax, "Before any finetuning: each pretrained model on my games",
          "maia checkpoint (rating band it was trained on)", "my moves predicted (top-1)")
    legend(ax, [Line2D([], [], color=INK, lw=2.4, marker="o", label="maia: one network per rating band"),
                Line2D([], [], color=INK, lw=2.6, ls="--", label=MAIA3_IS),
                Line2D([], [], color=INK, alpha=0.5, lw=1.6, ls=":", marker="o",
                       label="validation picks the band to finetune; test is reported")], ncol=1)
    save(fig, "graph-maia-bands.svg")


def curves(model):
    """Every trained run's validation top-1 in grey; the best run in colour (validation and training top-1), each
    labelled with its last value where the line ends."""
    rs = {k: v for k, v in real(model).items() if v.get("epochs_run")}
    if not rs:
        return print(f"skip curves-{model}: no trained runs")
    best_name, best_m = best_trained(model)
    finetune = model != "behavioral"
    # behavioral logged accuracy over all moves per epoch; finetunes logged validation over legal moves
    top1 = "val_legal_acc" if finetune else "val_acc"
    fig, ax = new_axes((7.6, 4.6))
    last = 1
    for name in rs:
        h = history(model, name)
        if name == best_name or not h or top1 not in h[0]:
            continue
        ep, val = [r["epoch"] for r in h], [r[top1] for r in h]
        if finetune:  # epoch 0 = the untouched pretrained model
            ep, val = [0] + ep, [rs[name]["base_val_legal_top1_acc"]] + val
        ax.plot(ep, val, color=FAINT, lw=1.4, zorder=1)
        last = max(last, ep[-1])
    h = history(model, best_name)
    ep = [r["epoch"] for r in h]
    for key, ls, name in ((top1, "-", "validation"), ("train_acc", "--", "training")):
        x, y = ep, [r[key] for r in h]
        if finetune and key == top1:
            x, y = [0] + x, [best_m["base_val_legal_top1_acc"]] + y
        ax.plot(x, y, color=COLORS[model], lw=2.6 if ls == "-" else 1.8, ls=ls, marker="o" if ls == "-" else None,
                ms=4, zorder=3)
        # validation: the best epoch, which is the one kept; training: where it ended
        value = max(y) if name == "validation" else y[-1]
        text = f"validation, best {100 * value:.1f}%" if name == "validation" else f"{name} {100 * value:.1f}%"
        line_label(ax, x[-1], y[-1], text, COLORS[model], above=True)
        last = max(last, x[-1])
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.06 * (hi - lo))  # headroom for the label above the top line
    ax.set_xlim(0 if finetune else 1, last)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    pct(ax.yaxis)
    label(ax, f"{model}: does training help, and when does it stop helping?",
          "epoch (0 = untouched pretrained model)" if finetune else "epoch",
          "top-1 (validation: legal moves)" if finetune else "top-1 over all moves")
    legend(ax, [Line2D([], [], color=INK, lw=2.6, marker="o", ms=4, label=f"best run ({best_name}): validation"),
                Line2D([], [], color=INK, lw=1.8, ls="--", label="its training accuracy (averaged over each epoch)")]
           + ([Line2D([], [], color=FAINT, lw=1.4, label="every other run: validation")] if len(rs) > 1 else []),
           ncol=1)
    save(fig, f"graph-curves-{model}.svg")


def all_runs(model):
    """Every run of one model: validation (what chose) and test (what is reported), the shipped one in colour."""
    rs = real(model)
    if not rs:
        return print(f"skip runs-{model}: no runs")
    ship_name, _ = shipped(model)
    order = sorted(rs, key=lambda n: rs[n]["val_legal_top1_acc"])  # best on validation at the top
    fig, ax = new_axes((7, 0.36 * len(order) + 1.6))
    for y, name in enumerate(order):
        m, colour = rs[name], COLORS[model] if name == ship_name else MUTED
        v, t = m["val_legal_top1_acc"], m["test_legal_top1_acc"]
        ax.plot([v, t], [y, y], color=FAINT, lw=1, zorder=1)
        ax.scatter(v, y, s=55, facecolors="white", edgecolors=colour, linewidths=1.8, zorder=2)
        ax.scatter(t, y, s=55, color=colour, zorder=3)
    ax.set_yticks(range(len(order)), [n + ("  (shipped)" if n == ship_name else "") for n in order], fontsize=TICK)
    for tick, name in zip(ax.get_yticklabels(), order):
        if name == ship_name:
            tick.set_color(COLORS[model])
            tick.set_fontweight("bold")
    ax.xaxis.set_major_locator(MultipleLocator(0.01))
    pct(ax.xaxis)
    ax.set_ylim(-0.7, len(order) - 0.3)
    label(ax, f"{model}: every run tested" + (f"\n({MAIA3_IS})" if model == "maia3" else ""),
          "top-1 over legal moves")
    legend(ax, [Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=MUTED, mew=1.8,
                       label="validation (used to choose)"),
                Line2D([], [], ls="", marker="o", ms=7, color=MUTED, label="test (reported only)")])
    save(fig, f"graph-runs-{model}.svg")


def size_vs_accuracy():
    """What a visitor downloads against how often it predicts me: the shipped models, from static/models.json."""
    import json
    if not os.path.exists("static/models.json"):
        return print("skip size: no static/models.json (make site)")
    with open("static/models.json") as f:
        models = json.load(f)
    fig, ax = new_axes()
    for m in models:
        mb = m["bytes"] / 1e6
        ax.scatter(mb, m["top1"], s=140, color=COLORS[m["id"]], zorder=3)
        ax.annotate(f"{m['id']}\n{mb:.1f} MB, {100 * m['top1']:.1f}%", (mb, m["top1"]), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=LABEL)
    ax.set_xlim(0, max(m["bytes"] for m in models) / 1e6 * 1.25)
    ax.set_ylim(min(m["top1"] for m in models) - 0.05, max(m["top1"] for m in models) + 0.07)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    pct(ax.yaxis)
    label(ax, "Download size vs accuracy (int8 models on the site)", "download size (MB)", "test top-1")
    save(fig, "graph-size.svg")


def main():
    global OUT
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT)
    OUT = parser.parse_args().out
    os.makedirs(OUT, exist_ok=True)
    comic = setup_font()
    # A milder wobble than the default: thin lines stay readable
    with plt.xkcd(scale=0.6, length=150, randomness=1.2):
        plt.rcParams["svg.fonttype"] = "path"
        plt.rcParams["path.effects"] = []  # xkcd outlines each line in white, which cuts through the lines beneath
        if comic:
            plt.rcParams["font.family"] = "Comic Neue"
        headline()
        maia_bands()
        size_vs_accuracy()
        for model in ("behavioral", "maia", "maia3"):
            curves(model)
            all_runs(model)


if __name__ == "__main__":
    main()
