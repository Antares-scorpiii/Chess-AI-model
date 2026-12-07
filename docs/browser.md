# In the browser

The site is static: no server, no GPU. Each model runs on the visitor's own CPU through
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebAssembly). Every byte of a model is a byte to
download and every multiply happens on someone's laptop or phone, so size shaped what got deployed as much as
accuracy did.

```mermaid
flowchart LR
    A["PyTorch weights"] --> B["ONNX export<br/>opset 17"] --> C["int8 quantization<br/>MatMul/Gemm only"] --> D["static/ on Vercel<br/>(make site)"]
    D --> E["visitor picks a model"] --> F["download only that one"] --> G["inference in WASM<br/>(maia3 in a Web Worker)"]
```

## Shrinking the models

**Export.** `torch.onnx.export` with the legacy exporter (`dynamo=False`). The newer exporter produces symbolic
shapes that break the quantizer's shape inference.

**int8, but only for matrix multiplies.** Quantizing convolutions creates `ConvInteger` nodes, which ONNX Runtime's
WebAssembly backend can't run (`Could not find an implementation for ConvInteger(10)`). So only `MatMul` and `Gemm`
are quantized and convolutions stay float32. That costs little, because in all three models most bytes sit in matrix
multiplies:

- **behavioral**: the two fully connected layers hold 93% of the weights.
- **maia**: most of the file is a fixed 5,120 × 1,858 matrix that maps convolution output to moves.
- **maia3**: a transformer is nearly all matrix multiplies.

| Model | FP32 | int8 (served) | Per move | Test top-1 |
|---|---|---|---|---|
| behavioral | 18.0 MB | 5.4 MB | 3.5 ms | 37.0% |
| maia | 41.6 MB | 12.2 MB | 8.8 ms | 55.5% |
| maia3 23M | 90.0 MB | 24.8 MB | 82 ms | 58.5% |

Per move: median of 30 runs in headless Chromium, ONNX Runtime Web 1.20 on one WebAssembly thread, on the laptop
that trained the models (Ryzen 5 4600H), with a training run going in the background. A phone is slower.
int8 changes almost nothing: the quantized model picks the same move as FP32 in 99% (behavioral) and 98% (maia) of
test positions, and 98% for maia3 (2,000 test positions), with no loss of accuracy.

![download size vs accuracy](assets/graph-size.svg)

The models on the site before this work: behavioral 17.2 → 5.2 MB, maia 39.6 → 11.7 MB.

**Why maia3 23M.** The 79M release is more accurate, but at about 80 MB after int8 it would eat most of Vercel's
100 MB upload limit and be slow per move on a phone; finetuning it on 6 GB of VRAM would also mean tiny batches.
The 5M release is about 5 MB but less accurate. 23M sits between: 24.8 MB and about 80 ms per move.

## Download only what's played

The start screen shows each model with its measured accuracy and download size. Only the chosen model is fetched,
with real progress shown. Changing models means a new game from the start screen. A visit costs one model's bytes,
not three, and the game screen stays exactly as it was. Before, all models were switchable mid-game.

Vercel Hobby allows **100 MB** per CLI upload ([limits](https://vercel.com/docs/limits)). Only the int8 files go
into `static/`; `make site` writes the FP32 exports to `models/onnx/`, outside what gets deployed. Bandwidth comes
from a monthly allotment, another reason to fetch models on demand. Deployed total: 43 MB.

## Playing

- **Board and rules**: [Chessground](https://github.com/lichess-org/chessground) (Lichess's board) and
  [chess.js](https://github.com/jhlywa/chess.js). The game screen keeps Lichess's look and behaviour.
- **Each move**: encode the position the way the chosen model was trained (see [Encodings](encoding.md)), run it,
  remove illegal moves, play the highest-scoring legal move.
- **Think time**: a random 0.1–3 s delay, shorter when the bot is low on time, so it doesn't reply instantly.
- **Clock**: the behavioral model sees its remaining time, as in training.

## Licenses

The project is GPL-3.0. maia3 builds on CSSLab's AGPL-3.0 code, which requires offering the source to network users;
the site links to this repository.
