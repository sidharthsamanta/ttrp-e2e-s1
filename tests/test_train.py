import pandas as pd
import pytest

from src.train import FEATURES, fit


def test_repeatable_training_and_unseen_validation_month():
    data = pd.DataFrame({key: list(range(10)) for key in FEATURES[:-1]})
    data["month_of_year"] = "01"
    data["buys_next_month"] = [0, 1] * 5
    valid = data.assign(month_of_year="02")
    first, metrics1, p1 = fit(data, valid, "logreg", {})
    second, metrics2, p2 = fit(data, valid, "logreg", {})
    assert list(p1) == pytest.approx(p2)
    assert metrics1 == metrics2
    assert first[0].named_transformers_["month"].categories_[0].tolist() == ["01"]
