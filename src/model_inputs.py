"""Shared raw inputs and preprocessing for training and batch inference."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.boost_features import extra
from src.build_dataset import COLUMNS

FEATURES = COLUMNS[2:-1]


def boost_preprocessing():
    return (
        FunctionTransformer(extra),
        ColumnTransformer([
            ("numeric", "passthrough", [*FEATURES[:-1], "order_trend", "recency_per_order"]),
            ("month", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["month_of_year"]),
        ]),
    )


def predict(fitted_pipeline, rows):
    """Use the saved fitted pipeline on the same raw feature columns used in fit."""
    return fitted_pipeline.predict_proba(rows[FEATURES])[:, 1]
