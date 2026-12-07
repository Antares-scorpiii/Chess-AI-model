"""Export maia (MaiaNet state dict, as saved in weights/maia.pt) to ONNX, plus the move-index table the site uses.

Inputs:  board (batch, 112, 8, 8) float32, Lc0 classical planes (src/core/data/features.py)
Outputs: policy_logits (batch, 1858), value (batch, 3)

  uv run python -m src.deployment.maia_to_onnx --weights weights/maia.pt --output models/onnx/maia.onnx
"""
import argparse
import json
import os
import sys

import torch

sys.path.append(os.path.join(os.getcwd(), "external/maia-chess/move_prediction"))
from maia_chess_backend.maia.policy_index import policy_index  # noqa: E402

from src.core.model.maia_arch import MaiaNet  # noqa: E402

POLICY_JSON = "static/maia_model/maia_policy_index.json"


def convert_to_onnx(weights_path, output_path):
    model = MaiaNet().eval()
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    # weights/maia.pt omits the fixed Lc0 policy map (rebuilt from maia-chess in MaiaNet.__init__)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert set(missing) <= {"policy_map"} and not unexpected, f"checkpoint mismatch: {missing} {unexpected}"
    torch.onnx.export(model, torch.zeros(1, 112, 8, 8), output_path, input_names=["board"],
                      output_names=["policy_logits", "value"], dynamic_axes={"board": {0: "batch"}},
                      opset_version=17, dynamo=False)
    with open(POLICY_JSON, "w") as f:  # UCI move -> policy index, for decoding in the browser
        json.dump({uci: i for i, uci in enumerate(policy_index)}, f)
    print(f"exported {output_path} ({os.path.getsize(output_path) / 1e6:.1f} MB) and {POLICY_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="weights/maia.pt")
    parser.add_argument("--output", default="models/onnx/maia.onnx")
    args = parser.parse_args()
    convert_to_onnx(args.weights, args.output)
