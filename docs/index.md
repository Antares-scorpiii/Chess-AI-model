# A chess bot that plays like me

Chess engines are built to find the best move. I wanted one that finds *my* move: the one I would actually play
in a position, including the mistakes. This project trains three neural networks on 3,420 of my Lichess games,
measures how often each one predicts what I played, and puts all three on a website where anyone can play against
them. Everything runs in the visitor's browser; there is no server.

**[Play against it](https://chess-ai-bot-beta.vercel.app/)** · [Source code](https://github.com/Antares-scorpiii/Chess-AI-model)

| At a glance | |
|---|---|
| Data | 3,420 rapid and blitz games, 118,278 positions where I was to move (median rating about 1290) |
| Models | a ResNet trained from scratch, maia (finetuned), maia3, a 23M-parameter transformer (finetuned) |
| Best result | maia3: 58.5% of my moves predicted on games it never saw, up from 55.6% before finetuning |
| Shipped | three int8 models of 5 to 25 MB, run with ONNX Runtime Web; only the one you pick is downloaded |
| Compute | one laptop GPU (GTX 1660 Ti, 6 GB) |
| Stack | Python, PyTorch, python-chess, ONNX, JavaScript (Chessground, chess.js), uv, make, MkDocs |

## The problem

A model sees a position from one of my games and has to say which move I played. It is scored on games it never
saw during training.

<figure markdown>
![maia3's guesses on a test position](assets/example-prediction.svg){ width="320" }
<figcaption markdown>

--8<-- "assets/example-prediction.md"

</figcaption>
</figure>

This is harder than it sounds, and the ceiling is low. I don't play the same move every time I reach a similar
position, so even a perfect model of me would be right well under 100% of the time. Research models built to
predict human moves score in the 50s. The headline metric is **top-1**: how often the model's first choice is
the move I played. **Top-5**, whether my move is among its five best, shows how close the misses are.

## Three approaches

I compared three ways of getting a model of one player, from "learn everything from my games" to "start from a
model of millions of players and adjust it".

The **behavioral** model is a residual network ([He et al.](https://arxiv.org/abs/1512.03385)) trained only on my
games. It sees the board and how much of my clock is left, and scores every from-square/to-square pair. It answers
a simple question: how far does one person's game history get you on its own?

**maia** ([McIlroy-Young et al., KDD 2020](https://arxiv.org/abs/2006.01855)) is a research model trained on
millions of Lichess games to play like humans at one rating. There are nine versions, from 1100 to 1900. I scored
all nine on my games, picked the best one on validation (1200), and finetuned it on my games.

**maia3** ([Monroe et al., ICLR 2026](https://arxiv.org/abs/2605.19091)) is the newest model from the same lab: a
transformer that treats each square as a token and takes both players' ratings as input, so one model covers every
rating. I used the 23M-parameter release, wrote the data pipeline and finetuning loop for it (the authors released
inference code only), and checked that my inputs match theirs exactly.

How each one sees the board and what each one can't do: [Models](models.md).

## Results

![Each model before and after training on my games](assets/graph-headline.svg)

| Model | Top-1 before my games | Top-1 after | Top-5 after | Download |
|---|---|---|---|---|
| behavioral | n/a (starts from nothing) | 37.0% | 69.7% | 5.4 MB |
| maia, 1200 band | 52.0% | 55.5% | 90.2% | 12.2 MB |
| maia3, 23M | 55.6% | 58.5% | 91.8% | 24.8 MB |

Scores are on 342 test games (12,222 positions) that no model trained on or was chosen with.

The clearest result is how much pretraining matters. Before seeing a single game of mine, maia3 already predicts my
moves far better than a network trained on 2,700 of them. Finetuning then adds about three points to each
pretrained model (3.5 for maia, 2.9 for maia3), and resampling the test games confirms both gains are real.
Finetuned maia only catches up with maia3 before maia3 has seen any of my games. It only helped when kept short: the best finetunes ran three epochs, and longer ones started memorising my
training games instead.

## Making the numbers honest

With 3,420 games it is easy to fool yourself, and I did at first. The model I had deployed before this project
scored 50.7% on my test games. It had been tested on a random split of positions, so most "test" positions came
from games it had trained on. Retrained properly, the same network scores 37.0%.

So the evaluation was rebuilt before any tuning:

- Games are split 80/10/10 into train, validation and test, so no game appears in two splits.
- Validation chooses everything: hyperparameters, when to stop training, and which run ships. Test is only
  reported. Untouched pretrained models compete with the finetuned ones, so finetuning ships only if it wins.
- Every score counts legal moves only, because the site can only play legal moves.
- Confidence intervals come from resampling whole test games, since positions within a game are correlated.
- Every run writes its settings, per-epoch curves and final metrics to a folder that is committed with the code, so
  every number on these pages can be traced back to a run.

Details, every run, and the overfitting checks: [Training & evaluation](training.md). All runs in one table:
[Results](results.md).

## What went wrong

Two bugs made maia play reasonable-looking chess at a fraction of its real accuracy, and neither raised an error.
The weight loader squared a batch-norm variance that Lc0 stores in a field misleadingly called `bn_stddivs`. The
input encoder filled in only the current position, while maia expects the last eight. Fixing the second one took the
untouched model from 25% to 53% on a sample of my games. Only scoring against my real moves exposed them.

Training was slow for a silly reason: the data loader fed the GPU one example at a time, so an epoch took 210
seconds. Keeping the whole dataset in GPU memory and slicing batches there brought it to about 10. Separately, the
laptop GPU turned out to be capped at 20 W of its 80 W.

Not every experiment worked. A longer schedule for the best behavioral run came out worse, because early stopping
ended it while the learning rate was still high. Bigger behavioral networks overfit sooner. A high learning rate
wrecked maia in the first epoch, and because untouched models compete, that run simply kept the original weights.

## Shipping it

The site is a static page. Each model is exported to ONNX and quantized to int8 so it downloads quickly, then runs
on the visitor's CPU through ONNX Runtime Web. Only matrix multiplies are quantized, because the browser runtime has
no int8 convolution kernel. The start screen shows each model's measured accuracy and size, and only the chosen one
is downloaded. maia3 runs in a Web Worker, so the board stays responsive while it thinks (about 80 ms a move on my
laptop). A parity check confirms that the browser builds exactly the same inputs as training, position by position.

Size choices and deployment limits: [In the browser](browser.md).

## Reproducible, and not just for my games

The whole pipeline is four commands: build the datasets, run every experiment, ship the best model of each kind
to the site, serve it. Anyone can point it at their own games, from Lichess or any PGN file, and get the same
analysis and a bot that plays like them. Instructions are in
[SETUP.md](https://github.com/Antares-scorpiii/Chess-AI-model/blob/master/SETUP.md) on GitHub.

## Limits and next steps

None of the models looks ahead; they predict a move from the position alone. They don't model how long I think, so
the bot's thinking time on the site is a random delay; maia3 has an unused output trained for that, which is the
next thing to test. For maia3, freezing the lower layers and low-rank adapters were planned and cut for time. And
3,420 games is not much: newer games, played after this snapshot, would make a cleaner test.

How each model encodes the board: [Encodings](encoding.md). Papers and books behind the project:
[References](references.md).
