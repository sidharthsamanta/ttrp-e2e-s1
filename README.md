# Which customers will order again next month?

A wholesale shop wants to know which past customers will order again next month, so the sales team can call the right people.

<!-- ttrp-story 395df5fa0b80 -->

## My story

### Build the repeat-purchase dataset from the shop tables

The shop's sales team calls past customers every month, but they choose whom to call from memory. I took the shop's order tables and built one clean row per customer and month, with what each customer bought in the three months before. Every later step works from this one table.

### Split by time and set a baseline

I split the months in time order: older months to learn from, one month to choose with, and the last month sealed for one final test. I set a baseline that gives every customer the same chance. Any model now has to beat it.

### Beat the baseline with logistic regression

I trained a logistic regression, which shows how each feature pushes the chance up or down. I compared it with the baseline on the validation month and wrote down which one to keep and why.

### Score next month's customers with a batch job

I saved the chosen model and wrote a batch job that scores every customer for the coming month. It runs with one command and gives the same file every time. This was my first deployment step: the model now does real work outside a notebook.

### Add features and try gradient boosting

I added new features from the order history and tried gradient boosting. I built the features in one pipeline that is used both for training and for scoring, so the two can never drift apart. I kept the new model only because it did better on the validation month.

### Serve the scores over HTTP

I put the model behind a small web service. It has a health check, answers score requests in JSON, and rejects bad requests with a clear message. Its answers match the batch file exactly.

### Test once and write the model card

At the end, I froze the chosen model and scored it once on the sealed last month. I wrote a model card: what it is for, what data it uses, how well it did, where it can go wrong, and how to run the service.

## What I built

| Backlog | Branch | Commit |
| --- | --- | --- |
| Build the repeat-purchase dataset from the shop tables | `main` | [2cab6e8](https://github.com/sidharthsamanta/ttrp-e2e-s1/commit/2cab6e8d6ec03dfd54618dbcfa3f65453d76cd44) |
| Split by time and set a baseline | `e2e-time-split` | [16205c9](https://github.com/sidharthsamanta/ttrp-e2e-s1/commit/16205c924a2b8aaead29f3b9003cbc60a94f8e27) |
| Beat the baseline with logistic regression | `e2e-model` | [728e1af](https://github.com/sidharthsamanta/ttrp-e2e-s1/commit/728e1af498271c93118e1d974c4e83f5ca70f4b9) |
| Score next month's customers with a batch job | `e2e-batch-reviewed` | [9212bae](https://github.com/sidharthsamanta/ttrp-e2e-s1/commit/9212bae93b9657eb0079878140ed28a290c2193a) |
| Add features and try gradient boosting | `e2e-boosting` | [75c2cd0](https://github.com/sidharthsamanta/ttrp-e2e-s1/commit/75c2cd0c5e4f1afcc3c3735897020f3e4f1a36db) |
| Serve the scores over HTTP | `e2e-service-reviewed` | [55ded5e](https://github.com/sidharthsamanta/ttrp-e2e-s1/commit/55ded5e71a4b4825df6d2d327d3fc8ba9c4adfe5) |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python .ttrp/make_data.py
make data split baseline train score test
make serve                       # then open http://127.0.0.1:8000/health
```

---
Made during a TTRP Tech Residency. My data came from my own seed (6), so my numbers are my own.

