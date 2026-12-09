# Repeat-purchase model card

Ranks existing synthetic wholesale customers by the probability of placing a fulfilled order in the next month. Use it to prioritise a manual call list. It cannot estimate the effect of calls, predict for new customers without history, or support targeting real customers.

The source is the seeded 2025 order export. Training uses earlier snapshots, validation is the penultimate month, and the final labelled month is sealed until the choice is frozen. Prior orders are limited to data available before the forecast.

| Split | Candidate | Brier | Log loss | ROC AUC |
|---|---|---:|---:|---:|
| Validation | logreg | 0.1995 | 0.5907 | 0.6974 |
| Validation | baseline | 0.2204 | 0.6327 | 0.5000 |
| Sealed 2025-12 | frozen model | 0.2196 | 0.6487 | 0.6779 |
| Sealed 2025-12 | baseline | 0.2362 | 0.6656 | 0.5000 |

Sealed sample size 251. The single synthetic year limits what this tells us about drift and seasonality. Monitor new customer mix and changes in order coverage.

Run `make raw data split baseline train score` and then `make serve`. POST /score takes a JSON object with a `customers` list. It returns customer probabilities from reports/scores.csv. The service tests and GitHub Actions deploy check compare the returned probabilities against that file.
