# Apply the pipeline to a second shop

Run `make raw data split baseline train` separately on each shop, using the original seed on the original branch and the issued seed on this franchise branch. The same chronological split, data checks and training command are used for both. The sealed test is untouched.

| Shop | Candidate | Brier | Log loss | ROC AUC |
|---|---|---:|---:|---:|
| Original, seed 6 | baseline | 0.2204 | 0.6327 | 0.5000 |
| Original, seed 6 | boost | 0.2307 | 0.7084 | 0.6446 |
| Original, seed 6 | logreg | 0.1995 | 0.5907 | 0.6974 |
| Franchise, seed 314 | baseline | 0.2338 | 0.6606 | 0.5000 |
| Franchise, seed 314 | boost | 0.2545 | 0.8079 | 0.6411 |
| Franchise, seed 314 | logreg | 0.2285 | 0.6614 | 0.6595 |

The best validation choice was logreg for the original shop and logreg for the franchise. The franchise's best validation Brier loss changed by +0.0289. Validate on each shop locally before use, because the two shops need not have the same customer mix or buying frequency.
