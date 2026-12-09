"""Train and compare models without opening the sealed test labels."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.build_dataset import COLUMNS
from src.constant import ConstantProbability
from src.boost_features import extra


FEATURES = COLUMNS[2:-1]
NUMERIC = FEATURES[:-1]
TARGET = COLUMNS[-1]


def metrics(y, p):
    return dict(brier=brier_score_loss(y, p), log_loss=log_loss(y, p, labels=[0, 1]), roc_auc=roc_auc_score(y, p))


def fit(train, validation, kind, settings):
    numeric = StandardScaler() if kind == "logreg" else "passthrough"
    transform = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("month", OneHotEncoder(handle_unknown="ignore"), ["month_of_year"]),
    ])
    model = (LogisticRegression(random_state=7, max_iter=1000) if kind == "logreg"
             else DecisionTreeClassifier(**settings))
    pipeline = make_pipeline(transform, model)
    pipeline.fit(train[FEATURES], train[TARGET])
    probability = pipeline.predict_proba(validation[FEATURES])[:, 1]
    return pipeline, metrics(validation[TARGET], probability), probability


def calibration(y, p, n=5):
    frame = pd.DataFrame({"actual": y.to_numpy(), "prediction": p})
    frame["band"] = pd.cut(p, [i/n for i in range(n+1)], include_lowest=True)
    return frame.groupby("band", observed=False).agg(
        rows=("actual", "size"), mean_prediction=("prediction", "mean"), actual_share=("actual", "mean"))


def main():
    sys.path.insert(0, ".ttrp")
    from make_data import data_sha

    train = pd.read_parquet("data/splits/train.parquet")
    validation = pd.read_parquet("data/splits/validation.parquet")
    settings = json.loads(Path("config/tree.json").read_text())
    reports = Path("reports")
    models = Path("models")
    models.mkdir(exist_ok=True)
    chosen = sys.argv[1] if len(sys.argv) > 1 else "logreg"
    p = float(train[TARGET].mean())
    result = {"baseline": metrics(validation[TARGET], [p] * len(validation))}
    model, result[chosen], probs = fit(train, validation, chosen, settings)
    if "--boost" in sys.argv:
        boost_transform = ColumnTransformer([
            ("numeric", "passthrough", [*NUMERIC, "order_trend", "recency_per_order"]),
            ("month", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["month_of_year"]),
        ])
        boost = make_pipeline(FunctionTransformer(extra), boost_transform, HistGradientBoostingClassifier(random_state=7))
        boost.fit(train[FEATURES], train[TARGET])
        result["boost"] = metrics(validation[TARGET], boost.predict_proba(validation[FEATURES])[:, 1])
        perm = permutation_importance(boost, validation[FEATURES], validation[TARGET],
                                      scoring="neg_brier_score", random_state=7, n_repeats=4)
        ranked = sorted(zip(FEATURES, perm.importances_mean), key=lambda item: -item[1])[:5]
        explanations = {
            "orders_1m": "recent purchase frequency", "orders_3m": "quarterly frequency",
            "orders_6m": "half-year frequency", "units_3m": "quantity bought in a quarter",
            "value_3m": "quarterly spending", "avg_order_value_3m": "typical basket value",
            "active_months_6m": "consistency of purchasing", "days_since_last_order": "recency",
            "distinct_products_3m": "variety of recent purchases", "month_of_year": "seasonality",
        }
        (reports / "importance.md").write_text("# Validation permutation importance\n\n" +
            "\n".join(f"- {name}: {value:.6f}, measuring {explanations[name]}." for name,value in ranked) + "\n")
        if result["boost"]["brier"] < result[chosen]["brier"]:
            model = boost
            chosen = "boost"
    named = models / f"{chosen}.joblib"
    joblib.dump(model, named)
    path = models / "model.joblib"
    model_choice = chosen if result[chosen]["brier"] <= result["baseline"]["brier"] else "baseline"
    if model_choice == "baseline":
        model = ConstantProbability(p)
    joblib.dump(model, path)
    if chosen == "tree":
        calibration(validation[TARGET], probs).to_csv(reports / "calibration.csv")
    metric_path = reports / "metrics.json"
    existing = json.loads(metric_path.read_text()) if metric_path.exists() else {}
    metric_path.write_text(json.dumps(existing | result, sort_keys=True, indent=2) + "\n")
    (reports / "model_choice.md").write_text(
        f"# Validation decision\n\nThe baseline Brier was {result['baseline']['brier']:.6f}. "
        f"The {chosen} Brier was {result[chosen]['brier']:.6f}. "
        f"We chose {model_choice} using validation alone, minimising Brier loss.\n"
        + ("\nCandidate results: " + ", ".join(f"{k} Brier {v['brier']:.6f}" for k,v in result.items()) + ".\n" if "boost" in result else ""))
    (reports / "run.json").write_text(json.dumps({
        "data_sha": data_sha("data/raw"), "settings": settings | {"candidate": chosen},
        "metrics": result, "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "selected": model_choice,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
