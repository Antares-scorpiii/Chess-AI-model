# Models

All three answer the same question, "which move would I play here?", and output a score for every move in a fixed
list. None of them knows the rules: illegal moves are removed before picking, both when scoring and when playing.

| | behavioral | maia | maia3 |
|---|---|---|---|
| Architecture | ResNet | ResNet + squeeze-and-excitation | Transformer |
| Trainable parameters | 4.5M | 0.87M | 23M |
| Pretrained on | nothing | Lichess games, one model per rating band | Lichess games 2023–25, all ratings in one model |
| Sees | current position + my clock | last 8 positions | last 8 positions + both ratings |
| Move list | 4,096 | 1,858 | 4,352 |
| Test top-1, before my games | n/a | 52.0% (band 1200) | 55.6% |
| Test top-1, after | 37.0% | 55.5% | 58.5% |

=== "behavioral"

    **A network that has only ever seen my games.** It tests how far one player's history goes on its own.

    ```mermaid
    flowchart LR
        A["19 × 8 × 8 planes"] --> B["Conv 3×3"] --> C["Residual blocks × 4"] --> D["FC 512"] --> E["4,096 (from, to) scores"]
    ```

    The board becomes 19 stacked 8×8 grids: one per piece type and colour, plus castling rights, side to move,
    the 50-move counter and how much of my clock is left. Residual blocks
    ([He et al., 2015](https://arxiv.org/abs/1512.03385)) are convolution layers with a shortcut around them, which
    lets deeper networks train. The output scores every (from-square, to-square) pair.

    Training data is doubled by mirroring every position left to right:

    | Real position | Mirrored copy (training only) |
    |---|---|
    | ![Original](assets/aug-original.svg){ width="220" } | ![Mirrored](assets/aug-mirrored.svg){ width="220" } |

    **What we found.** Higher learning rates helped and bigger networks didn't: more width or depth reached
    its best validation score sooner and then overfit. Best run: lr 1e-3, 37.0% on test. Details in
    [Training & evaluation](training.md#behavioral).

    **Limitations.** No look-ahead, so it can't see that a move loses a piece two moves later. No move history, so it
    can't tell a repetition from a fresh position. Its knowledge thins out after the opening, where my games stop
    repeating each other. The mirrored copies teach some patterns that don't exist in real chess (the king and queen
    swap sides). It always promotes to a queen.

=== "maia"

    **A model of human play, nudged toward me.** [Maia](https://arxiv.org/abs/2006.01855) (McIlroy-Young et al., 2020)
    uses the network design of [Leela Chess Zero](https://github.com/LeelaChessZero/lc0), the open-source
    [AlphaZero](https://arxiv.org/abs/1712.01815), but was trained to predict what humans play rather than to win.
    There are nine versions, one per rating band from 1100 to 1900.

    ```mermaid
    flowchart LR
        A["112 × 8 × 8 planes<br/>last 8 positions"] --> B["Conv 3×3"] --> C["SE-residual blocks × 6"]
        C --> D["policy head → fixed map"] --> E["1,858 move scores"]
        C --> F["win / draw / loss"]
    ```

    Each block adds a [squeeze-and-excitation](https://arxiv.org/abs/1709.01507) step: it summarises the whole board
    into one number per channel and uses that to re-weight the channels, so a global fact ("queens are off") can change
    how every local pattern counts. The board is always shown from the side to move:

    | Black to move | What maia sees |
    |---|---|
    | ![Actual](assets/persp-actual.svg){ width="220" } | ![Flipped](assets/persp-model.svg){ width="220" } |

    **Choosing a rating band.** All nine were scored on my games before any training:

    ![maia accuracy by rating band](assets/graph-maia-bands.svg)

    The flat dashed green line is maia3, for comparison: a transformer that takes both players' ratings as input, so one
    model covers every rating instead of one network per band.

    | Band | 1100 | 1200 | 1300 | 1400 | 1500 | 1600 | 1700 | 1800 | 1900 |
    |---|---|---|---|---|---|---|---|---|---|
    | Validation | 50.4% | **50.9%** | 50.5% | 50.4% | 50.1% | 48.9% | 48.4% | 47.8% | 46.2% |
    | Test | 52.6% | 52.0% | 52.4% | 51.9% | 51.6% | 51.2% | 50.2% | 49.9% | 48.5% |

    Accuracy falls as the band moves away from my rating (median ~1290 in these games). 1200 is best on validation, so finetuning starts
    there. 1100 is best on test, but test isn't used for choices, and 1100–1400 are within about one point anyway.

    **Two silent bugs.** Both produced legal, plausible moves with no errors:

    1. The loader squared Lc0's batch-norm variance, a field misleadingly named `bn_stddivs`. The base model matched
       0% of my moves on a 5-game check.
    2. Only the current position was encoded: the seven earlier positions maia expects were blank, and the repetition
       flag was set everywhere. On a 30-game sample, fixing it took base maia 1300 from 25.2% to 53.4%.

    The model that was on the site was finetuned through both bugs (the first one only partly, since training
    re-estimates batch-norm statistics). It is replaced by the new model.

    **Finetuned on my games:** 52.0% → 55.5% on test, from 3 epochs at lr 3e-5. Longer runs memorised my training
    games instead. Details in [Training & evaluation](training.md#maia).

    **Limitations.** One fixed rating per network. No clock, though time pressure is when my play changes most.
    Nothing older than 8 positions.

=== "maia3"

    **A transformer that knows who is playing.** maia3 ([Monroe et al., ICLR 2026](https://arxiv.org/abs/2605.19091))
    replaces maia's convolutions with a [transformer](https://arxiv.org/abs/1706.03762) and its nine networks with one
    that takes both players' ratings as input. This project uses the 23M-parameter release.

    ```mermaid
    flowchart LR
        T["64 square tokens<br/>last 8 positions"] --> J["+ my rating, opponent's rating"]
        J --> B["8 transformer blocks<br/>attention + board-geometry bias"]
        B --> S["score every (from, to) pair"] --> O["4,352 move scores"]
    ```

    Each square is a token, like the image patches in [ViT](https://arxiv.org/abs/2010.11929). Attention lets every
    square look at every other square in one step, where a 3×3 convolution needs many layers to connect a1 to h8.
    A learned bias tells attention which squares are related by chess geometry (lines, diagonals, knight jumps).
    Lc0 moved to transformers for playing strength too
    ([Lc0 blog](https://lczero.org/blog/2024/02/transformer-progress/)).

    **Inputs verified against the original.** CSSLab released inference code only; the data pipeline and finetuning
    are ours. `scripts/verify_maia3.py` replays test games through CSSLab's own engine and through our pipeline. Across
    172 positions the top move matches every time, and probabilities differ by at most 2.4 × 10⁻⁷.

    **Before my games.** 55.6% on test, against 52.0% for maia at its chosen band, and higher top-5 (90.4% vs 86.9%).
    With both ratings forced to 1500 it scores 55.2%, so knowing the real ratings helps a little.

    **Limitations.** Biggest download and slowest per move, so it runs in a Web Worker in the browser. No clock. It
    doesn't know the rules: unmasked, its top score is an illegal move in 49% of positions, which is harmless because
    illegal moves are always removed first. CSSLab's code is AGPL-3.0.
