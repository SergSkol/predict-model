from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


COLUMN_ALIASES = {
    "player": ("player_id", "player", "user_id", "customer_id", "account_id"),
    "date": ("deposit_date", "date", "created_at", "timestamp", "payment_date"),
    "amount": ("amount", "deposit_amount", "sum", "deposit_sum", "value"),
}

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_3",
    "rolling_6",
    "rolling_12",
    "active_months",
    "months_since_deposit",
    "month",
]


@dataclass
class TrainingResult:
    model_name: str
    metrics: dict[str, float]
    data_months: list[pd.Timestamp]


def resolve_columns(columns: Iterable[str]) -> dict[str, str]:
    normalized = {str(column).strip().lower(): column for column in columns}
    resolved: dict[str, str] = {}
    for role, aliases in COLUMN_ALIASES.items():
        match = next((normalized[alias] for alias in aliases if alias in normalized), None)
        if match is None:
            raise ValueError(
                f"Missing {role} column. Accepted names: {', '.join(aliases)}"
            )
        resolved[role] = match
    return resolved


def load_deposits(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    resolved = resolve_columns(frame.columns)
    result = frame[[resolved["player"], resolved["date"], resolved["amount"]]].copy()
    result.columns = ["player_id", "deposit_date", "amount"]
    result["deposit_date"] = pd.to_datetime(result["deposit_date"], errors="coerce")
    result["amount"] = pd.to_numeric(result["amount"], errors="coerce")
    result = result.dropna(subset=["player_id", "deposit_date", "amount"])
    result = result[result["amount"] >= 0]
    if result.empty:
        raise ValueError("CSV does not contain usable deposit rows")
    result["month"] = result["deposit_date"].dt.to_period("M").dt.to_timestamp()
    return result


def build_monthly_panel(deposits: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        deposits.groupby(["player_id", "month"], as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "target"})
    )
    first_month = monthly["month"].min()
    last_month = monthly["month"].max()
    months = pd.date_range(first_month, last_month, freq="MS")

    panel_rows: list[pd.DataFrame] = []
    for player_id, player_months in monthly.groupby("player_id", sort=False):
        player = pd.DataFrame({"month": months})
        player["player_id"] = player_id
        player = player.merge(player_months, on=["player_id", "month"], how="left")
        player["target"] = player["target"].fillna(0.0)
        panel_rows.append(player)
    return pd.concat(panel_rows, ignore_index=True)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["player_id", "month"]).copy()
    panel["_month"] = panel["month"]
    grouped = panel.groupby("player_id", sort=False)["target"]
    for lag in (1, 2, 3, 6, 12):
        panel[f"lag_{lag}"] = grouped.shift(lag)

    shifted = grouped.shift(1)
    panel["rolling_3"] = shifted.groupby(panel["player_id"]).transform(
        lambda values: values.rolling(3, min_periods=1).mean()
    )
    panel["rolling_6"] = shifted.groupby(panel["player_id"]).transform(
        lambda values: values.rolling(6, min_periods=1).mean()
    )
    panel["rolling_12"] = shifted.groupby(panel["player_id"]).transform(
        lambda values: values.rolling(12, min_periods=1).mean()
    )
    panel["active_months"] = panel.groupby("player_id")["target"].cumcount()
    panel["month"] = panel["month"].dt.month

    positive = panel["target"].gt(0).astype(int)
    panel["months_since_deposit"] = (
        positive.groupby(panel["player_id"]).transform(
            lambda values: values.groupby(
                values.eq(1).cumsum()
            ).cumcount()
        )
    )
    panel["months_since_deposit"] = panel["months_since_deposit"].fillna(999)

    feature_values = panel[
        FEATURE_COLUMNS + ["target", "player_id", "_month"]
    ].copy()
    feature_values[FEATURE_COLUMNS] = feature_values[FEATURE_COLUMNS].fillna(0.0)
    return feature_values


def _models() -> dict[str, object]:
    ridge = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    return {
        "ridge_log": TransformedTargetRegressor(
            regressor=ridge,
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "hist_gradient": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = float(np.abs(y_true).sum())
    return float(np.abs(y_true - y_pred).sum() / denominator) if denominator else 0.0


def train(deposits: pd.DataFrame) -> tuple[object, TrainingResult]:
    panel = build_monthly_panel(deposits)
    data = build_features(panel)
    months = sorted(panel["month"].unique())

    if len(months) < 4:
        raise ValueError("At least 4 calendar months of history are required")

    validation_month_count = min(3, max(1, len(months) // 5))
    cutoff_position = len(months) - validation_month_count
    validation_month_numbers = set(months[cutoff_position:])
    data["_month"] = data["_month"]
    train_mask = ~data["_month"].isin(validation_month_numbers)
    valid_mask = data["_month"].isin(validation_month_numbers)

    X = data[FEATURE_COLUMNS]
    y = data["target"].to_numpy()
    X_train, y_train = X.loc[train_mask], y[train_mask.to_numpy()]
    X_valid, y_valid = X.loc[valid_mask], y[valid_mask.to_numpy()]

    baseline_pred = np.repeat(
        X_valid["rolling_3"].to_numpy() if "rolling_3" in X_valid else y_train.mean(),
        1,
    )

    candidates = {"median_baseline": baseline_pred}
    fitted: dict[str, object] = {}
    for name, model in _models().items():
        candidate = model.fit(X_train, y_train)
        candidates[name] = np.maximum(candidate.predict(X_valid), 0.0)
        fitted[name] = candidate

    candidates["median_baseline"] = np.maximum(
        np.where(
            np.isnan(baseline_pred),
            np.mean(y_train),
            baseline_pred,
        ),
        0.0,
    )

    scores: dict[str, dict[str, float]] = {}
    for name, prediction in candidates.items():
        scores[name] = {
            "MAE": mean_absolute_error(y_valid, prediction),
            "RMSE": mean_squared_error(y_valid, prediction) ** 0.5,
            "WAPE": wape(y_valid, prediction),
        }

    model_name = min(scores, key=lambda name: scores[name]["MAE"])
    model = fitted[model_name] if model_name in fitted else None
    if model is None:
        model = {
            "type": "rolling_3_baseline",
        }

    result = TrainingResult(
        model_name=model_name,
        metrics=scores[model_name],
        data_months=months,
    )
    return model, result


def save_model(
    model: object,
    result: TrainingResult,
    output_path: str | Path,
) -> None:
    joblib.dump(
        {
            "model": model,
            "model_name": result.model_name,
            "feature_columns": FEATURE_COLUMNS,
            "metrics": result.metrics,
        },
        output_path,
    )
