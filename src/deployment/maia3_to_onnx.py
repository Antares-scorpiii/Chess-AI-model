"""Export maia3 (base or finetuned weights) to ONNX for the browser.

Inputs:  tokens (1, 64, 96) float32: 12 piece planes x last 8 positions per square (see src/maia3/common.py)
         self_elo, oppo_elo (1,) int64
Output:  move_logits (1, 4352), side-to-move perspective (mirror black moves before lookup)

  uv run python -m src.deployment.maia3_to_onnx --weights weights/maia3.pt --output static/maia3_model/maia3.onnx
"""
import argparse
import os

import torch

from src.maia3.common import forward, load_model


class ExportableRMSNorm(torch.nn.Module):
    """x * rsqrt(mean(x^2) + eps) * weight. Same maths as torch.nn.RMSNorm, but built from ops that ONNX opset 17
    has (aten::rms_norm only exports at opset 23, which ONNX Runtime Web may not support)."""

    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def swap_rms_norm(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, ExportableRMSNorm(child))
        else:
            swap_rms_norm(child)


class MoveHead(torch.nn.Module):
    """Only the move logits; the value and ponder heads aren't used on the site."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, self_elo, oppo_elo):
        return forward(self.model, tokens, self_elo, oppo_elo)


def main(weights, output, size):
    model = load_model(weights, size).eval()
    swap_rms_norm(model)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    dummy = (torch.zeros(1, 64, 96), torch.tensor([1500]), torch.tensor([1500]))
    with torch.no_grad():
        torch.onnx.export(MoveHead(model), dummy, output, input_names=["tokens", "self_elo", "oppo_elo"],
                          output_names=["move_logits"], opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"exported {output} ({os.path.getsize(output) / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="external/maia3-weights/maia3-23m.pt")
    parser.add_argument("--output", default="static/maia3_model/maia3.onnx")
    parser.add_argument("--size", default="maia3-23m")
    args = parser.parse_args()
    main(args.weights, args.output, args.size)
