import pandas as pd

from src.build_dataset import COLUMNS, build


def test_features_ignore_forecast_month_and_count_orders_not_lines():
    orders = pd.DataFrame({
        "Order_ID": ["a", "b", "c", "d"], "Customer_ID": ["buyer"] * 4,
        "Order_Date": pd.to_datetime(["2025-03-01", "2025-03-05", "2025-03-07", "2025-04-02"]),
        "Status": ["FULFILLED", "FULFILLED", "CANCELLED", "FULFILLED"],
    })
    items = pd.DataFrame({
        "Order_ID": ["a", "a", "b", "c", "d"], "Product_ID": ["p", "q", "p", "q", "q"],
        "Quantity": [1, 2, 3, 100, 100], "Unit_Price_INR": [10, 20, 30, 100, 100],
    })
    months = pd.PeriodIndex(["2025-04"], freq="M")
    result = build(orders, items, months)
    assert list(result.columns) == COLUMNS
    assert len(result) == 1
    assert result.loc[0, "orders_3m"] == 2
    assert result.loc[0, "units_3m"] == 6
    assert result.loc[0, "value_3m"] == 140
    assert result.loc[0, "buys_next_month"] == 1
    without_target = build(orders.iloc[:-1], items, months)
    pd.testing.assert_frame_equal(result.iloc[:, :-1], without_target.iloc[:, :-1])
    assert without_target.loc[0, "buys_next_month"] == 0
