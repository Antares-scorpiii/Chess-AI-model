# References

The papers, books and tools this project builds on, with a note on where each one shows up. Papers are on arXiv
unless noted; every link was checked when this page was written.

## Network architectures

The behavioral model and maia are both residual networks, the design from
[He et al., *Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385) (CVPR 2016): stacks of
convolutions with a shortcut around each pair, which is what lets deep networks train at all. Every block in both
models also uses batch normalisation ([Ioffe & Szegedy, ICML 2015](https://arxiv.org/abs/1502.03167)), and the batch
normalisation statistics are where one of maia's silent loading bugs lived.

maia adds a squeeze-and-excitation step to each block
([Hu et al., *Squeeze-and-Excitation Networks*, CVPR 2018](https://arxiv.org/abs/1709.01507)): the whole board is
summarised into one number per channel, and those numbers re-weight the channels, so a global fact such as "the
queens are off" can change how every local pattern counts.

maia3 is an encoder-only transformer
([Vaswani et al., *Attention Is All You Need*, NeurIPS 2017](https://arxiv.org/abs/1706.03762)). It treats the 64
squares as a sequence of tokens, the same move that vision transformers make with image patches
([Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021](https://arxiv.org/abs/2010.11929)).

## Chess engines and models of human play

- Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*
  (AlphaZero), 2017. [arXiv:1712.01815](https://arxiv.org/abs/1712.01815). The residual policy and value network
  that Leela Chess Zero reimplemented, and that maia inherits.
- Leela Chess Zero. [Code](https://github.com/LeelaChessZero/lc0) and
  [network format](https://lczero.org/dev/backend/nn/). The source of maia's 112-plane input format and its list of
  1,858 moves; the format page is what the input encoder here was checked against.
- McIlroy-Young, Sen, Kleinberg and Anderson, *Aligning Superhuman AI with Human Behavior: Chess as a Model System*,
  KDD 2020. [arXiv:2006.01855](https://arxiv.org/abs/2006.01855),
  [code and weights](https://github.com/CSSLab/maia-chess), [maiachess.com](https://maiachess.com/). maia itself:
  Lc0-style networks trained to predict what humans play, one per rating band. All nine bands are scored on my
  games here, and one is finetuned.
- Tang et al., *Maia-2: A Unified Model for Human-AI Alignment in Chess*, NeurIPS 2024.
  [arXiv:2409.20553](https://arxiv.org/abs/2409.20553), [code](https://github.com/CSSLab/maia2). The step between
  maia and maia3: one model conditioned on skill instead of one model per band. Not used here.
- Monroe et al., *Chessformer: A Unified Architecture for Chess Modeling*, ICLR 2026.
  [arXiv:2605.19091](https://arxiv.org/abs/2605.19091), [code](https://github.com/CSSLab/maia3),
  [23M weights](https://huggingface.co/UofTCSSLab/Maia3-23M). maia3: squares as tokens, an attention bias for board
  geometry, and both players' ratings as input. Its released inference code is what this project's maia3 inputs
  are verified against.
- Ruoss et al., *Amortized Planning with Large-Scale Transformers: A Case Study on Chess* (first released as
  *Grandmaster-Level Chess Without Search*), 2024. [arXiv:2402.04494](https://arxiv.org/abs/2402.04494).
  Transformers playing strong chess from the board alone, with no search: evidence that the architecture suits the
  board, separate from imitating humans.
- Leela Chess Zero, *Transformer Progress*, 2024. [lczero.org](https://lczero.org/blog/2024/02/transformer-progress/).
  How Lc0 itself moved from residual networks to transformers.

## Training

The behavioral model is trained with Adam ([Kingma & Ba, 2014](https://arxiv.org/abs/1412.6980)). Finetuning maia
and maia3 uses AdamW, which separates weight decay from the gradient update
([Loshchilov & Hutter, ICLR 2019](https://arxiv.org/abs/1711.05101)), with a one-cycle schedule: a short warm-up,
then a cosine decay ([Smith & Topin, *Super-Convergence*, 2017](https://arxiv.org/abs/1708.07120)). That schedule
turned out to matter, because finetuning gained most while the learning rate was low and started memorising once
it was high.

Low-rank adapters ([Hu et al., *LoRA*, ICLR 2022](https://arxiv.org/abs/2106.09685)) train a small number of extra
weights instead of the whole model, which tends to overfit less on little data. They were planned for maia3 and cut
for time.

## Books

Chip Huyen, *AI Engineering* (O'Reilly, 2025; [author's page](https://huyenchip.com/books/),
[resources](https://github.com/chiphuyen/aie-book)). Chapter 7, on finetuning, shaped the finetuning plan: when it
pays off, the usual learning-rate range for transformers, how few epochs a small dataset needs, and reading training
against validation loss to spot memorisation.

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* (2nd ed., O'Reilly, 2019;
[notebooks](https://github.com/ageron/handson-ml2), [3rd ed.](https://github.com/ageron/handson-ml3)). Chapter 11,
on training deep networks, covers reusing pretrained layers, freezing them, learning-rate schedules, regularisation
and early stopping.

James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python*
(Springer, 2023; [free PDF](https://www.statlearning.com/)). Section 2.2 on the bias-variance trade-off, and
chapter 5 on the validation-set approach and the bootstrap, which the confidence intervals in
[Training & evaluation](training.md#metrics) follow.

## Tools and data

The games come from the [Lichess](https://lichess.org/) API ([database](https://database.lichess.org/)).
[python-chess](https://python-chess.readthedocs.io/) parses them, generates legal moves and draws the board figures
in these pages. The site uses [Chessground](https://github.com/lichess-org/chessground), Lichess's own board, with
[chess.js](https://github.com/jhlywa/chess.js) for the rules, and runs the models with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/). [Vercel's limits](https://vercel.com/docs/limits)
set how large the deployed models could be.

## Figures

Architecture diagrams are drawn with Mermaid. Board diagrams come from python-chess via
`scripts/make_doc_figures.py`, and the graphs from `scripts/make_graphs.py`, in matplotlib's hand-drawn style with
the [Comic Neue](https://fonts.google.com/specimen/Comic+Neue) font (SIL Open Font License). All are original to this
project and generated from the run records.
