Test top-1 with 95% intervals from 2,000 game-level bootstrap resamples (342 games, 12,222 positions):

| Model | Run | Test top-1 | 95% interval |
|---|---|---|---|
| behavioral (best) | `b03-lr1e-3` | 37.0% | 35.9% – 38.2% |
| maia (best) | `maia-ft-lr3e-5-3ep` | 55.5% | 54.4% – 56.6% |
| maia (pretrained) | `maia-base-1200` | 52.0% | 50.9% – 53.1% |
| maia3 (best) | `maia3-ft-lr3e-5-3ep` | 58.5% | 57.3% – 59.5% |
| maia3 (pretrained) | `maia3-base` | 55.6% | 54.5% – 56.7% |

| Difference (paired) | Δ top-1 | 95% interval | Real? |
|---|---|---|---|
| behavioral (best) − maia (best) | -18.5 pt | -19.5 to -17.5 pt | yes |
| behavioral (best) − maia (pretrained) | -15.0 pt | -16.2 to -13.9 pt | yes |
| behavioral (best) − maia3 (best) | -21.4 pt | -22.6 to -20.3 pt | yes |
| behavioral (best) − maia3 (pretrained) | -18.6 pt | -19.7 to -17.4 pt | yes |
| maia (best) − maia (pretrained) | +3.5 pt | +2.8 to +4.2 pt | yes |
| maia (best) − maia3 (best) | -2.9 pt | -3.8 to -2.2 pt | yes |
| maia (best) − maia3 (pretrained) | -0.1 pt | -0.8 to +0.7 pt | no, within noise |
| maia (pretrained) − maia3 (best) | -6.4 pt | -7.2 to -5.6 pt | yes |
| maia (pretrained) − maia3 (pretrained) | -3.6 pt | -4.2 to -3.0 pt | yes |
| maia3 (best) − maia3 (pretrained) | +2.9 pt | +2.2 to +3.6 pt | yes |
