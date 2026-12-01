from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PLAYER_ALIASES = ("player_id", "player", "user_id", "customer_id", "account_id")
DATE_ALIASES = ("event_date", "date", "created_at", "timestamp", "activity_date")
TYPE_ALIASES = ("event_type", "type", "action", "category", "activity_type", "payment_type")
DEPOSIT_ALIASES = ("deposit_amount", "amount", "deposit_sum", "sum", "payment_amount")


@dataclass
class LtvTrainingResult:
    model_name: str
    metrics: dict[str, float]
    player_count: int
    feature_columns: list[str]


def _resolve(frame: pd.DataFrame, aliases: Iterable[str], required: bool) -> str | None:
    normalized = {str(column).strip().lower(): column for column in frame.columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    if required:
        raise ValueError(f"Missing column. Accepted names: {', '.join(aliases)}")
    return None


def _clean_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace(" ", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").fillna(0)


def load_events(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    player_column = _resolve(frame, PLAYER_ALIASES, True)
    date_column = _resolve(frame, DATE_ALIASES, True)

    result = pd.DataFrame(
        {
            "player_id": frame[player_column],
            "event_date": pd.to_datetime(frame[date_column], errors="coerce", dayfirst=True),
        }
    )

    type_column = _resolve(frame, TYPE_ALIASES, False)
    if type_column is not None:
        result["event_type"] = frame[type_column].astype(str).str.strip().str.lower()

    deposit_column = _resolve(frame, DEPOSIT_ALIASES, False)
    if deposit_column is None:
        deposit_column = next(
            (
                column
                for column in frame.columns
                if "dep sum" in str(column).strip().lower()
                or "deposit sum" in str(column).strip().lower()
            ),
            None,
        )
    if deposit_column is not None:
        result["deposit_amount"] = _clean_numeric(frame[deposit_column])

    ftd_count_column = next(
        (column for column in frame.columns if "ftd cnt" in str(column).strip().lower()),
        None,
    )
    ftd_sum_column = next(
        (column for column in frame.columns if "ftd sum" in str(column).strip().lower()),
        None,
    )
    ftd_marker = pd.Series(False, index=frame.index)
    if ftd_count_column is not None:
        ftd_marker = ftd_marker | _clean_numeric(frame[ftd_count_column]).gt(0)
    if ftd_sum_column is not None:
        ftd_marker = ftd_marker | _clean_numeric(frame[ftd_sum_column]).gt(0)
    result["is_ftd"] = ftd_marker

    for column in frame.columns:
        normalized = str(column).strip().lower()
        if column in (player_column, date_column) or column == type_column:
            continue
        if normalized in DEPOSIT_ALIASES or column == deposit_column:
            continue
        values = _clean_numeric(frame[column])
        if values.notna().sum() > 0:
            result[f"metric_{normalized}"] = values.fillna(0)

    result = result.dropna(subset=["player_id", "event_date"])
    if result.empty:
        raise ValueError("CSV does not contain usable event rows")
    return result


def determine_ftd(events: pd.DataFrame) -> pd.Series:
    deposit_mask = events["deposit_amount"].gt(0) if "deposit_amount" in events else pd.Series(False, index=events.index)
    if "is_ftd" in events:
        deposit_mask = deposit_mask | events["is_ftd"].fillna(False)
    if "event_type" in events:
        deposit_mask = deposit_mask | events["event_type"].str.contains(
            "deposit|payment|recharge|topup|top-up",
            regex=True,
            na=False,
        )
    deposit_dates = (
        events.loc[deposit_mask]
        .groupby("player_id", sort=False)["event_date"]
        .min()
    )

    return deposit_dates


def build_cohort_features(
    events: pd.DataFrame,
    horizon_days: int = 90,
) -> tuple[pd.DataFrame, pd.Series]:
    ftd = determine_ftd(events)
    source_events = events.drop(columns=["ftd_date"], errors="ignore")
    result = source_events.merge(
        ftd.rename("ftd_date"),
        left_on="player_id",
        right_index=True,
        how="inner",
    )
    result["days_after_ftd"] = (result["event_date"] - result["ftd_date"]).dt.days
    result = result[
        result["days_after_ftd"].between(0, horizon_days, inclusive="left")
    ].copy()

    observation_end = pd.Timestamp.today().normalize()
    is_deposit = pd.Series(False, index=result.index)
    if "deposit_amount" in result:
        is_deposit = is_deposit | result["deposit_amount"].gt(0)
    if "event_type" in result:
        is_deposit = is_deposit | result["event_type"].str.contains(
            "deposit|payment|recharge|topup|top-up",
            regex=True,
            na=False,
        )
    result["deposit_amount"] = result.get("deposit_amount", 0.0).where(is_deposit, 0.0)
    result["deposit_count"] = is_deposit.astype(int)

    feature_frames: list[pd.DataFrame] = []
    observation_status: list[tuple[object, bool]] = []
    metric_columns = [column for column in result if column.startswith("metric_")]

    for player_id, player_ftd in ftd.items():
        player_events = result[result["player_id"] == player_id]
        if player_events.empty:
            continue

        features: dict[str, float] = {"player_id": player_id, "ftd_date": player_ftd}
        for window in (7, 14, 21, 28):
            window_events = player_events[player_events["days_after_ftd"] < window]
            features[f"deposits_{window}d"] = float(window_events["deposit_amount"].sum())
            features[f"deposit_count_{window}d"] = float(window_events["deposit_count"].sum())
            features[f"events_{window}d"] = float(len(window_events))

            if "event_type" in player_events:
                types = window_events["event_type"].fillna("")
                features[f"game_events_{window}d"] = float(
                    types.str.contains("game|bet|spin|round|play", regex=True, na=False).sum()
                )
                features[f"payment_events_{window}d"] = float(
                    types.str.contains("deposit|payment|recharge|topup|top-up", regex=True, na=False).sum()
                )

            for metric in metric_columns:
                features[f"{metric}_{window}d"] = float(window_events[metric].sum())

        target_events = player_events[player_events["days_after_ftd"] < horizon_days]
        features["target_1_90"] = float(target_events["deposit_amount"].sum())

        mature = (observation_end - player_ftd).days >= horizon_days
        feature_frames.append(pd.DataFrame([features]))
        observation_status.append((player_id, mature))

    if not feature_frames:
        raise ValueError("No player cohorts could be created")

    cohort = pd.concat(feature_frames, ignore_index=True)
    maturity = pd.DataFrame(observation_status, columns=["player_id", "mature"])
    return cohort, maturity.set_index("player_id")["mature"]


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = float(np.abs(y_true).sum())
    return float(np.abs(y_true - y_pred).sum() / denominator) if denominator else 0.0


def _models() -> dict[str, object]:
    return {
        "ridge_log": TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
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


def train_ltv(events: pd.DataFrame) -> tuple[object, LtvTrainingResult, pd.DataFrame]:
    cohort, maturity = build_cohort_features(events)
    mature_cohort = cohort.merge(
        maturity.rename("mature").reset_index(),
        on="player_id",
        how="inner",
    )
    mature_cohort = mature_cohort[mature_cohort["mature"]].copy()
    if len(mature_cohort) < 20:
        raise ValueError(
            f"Only {len(mature_cohort)} mature 90-day player cohorts; at least 20 are required"
        )

    mature_cohort = mature_cohort.sort_values("ftd_date")
    feature_columns = [
        column
        for column in mature_cohort.columns
        if column not in ("player_id", "ftd_date", "mature", "target_1_90")
    ]
    cutoff = int(len(mature_cohort) * 0.8)
    train_frame = mature_cohort.iloc[:cutoff]
    validation_frame = mature_cohort.iloc[cutoff:]

    X_train = train_frame[feature_columns]
    y_train = train_frame["target_1_90"].to_numpy()
    X_valid = validation_frame[feature_columns]
    y_valid = validation_frame["target_1_90"].to_numpy()

    if len(validation_frame) == 0:
        raise ValueError("Not enough players to create a chronological validation split")

    candidates: dict[str, np.ndarray] = {}
    fitted: dict[str, object] = {}
    for name, model in _models().items():
        fitted_model = model.fit(X_train, y_train)
        candidates[name] = np.maximum(fitted_model.predict(X_valid), 0.0)
        fitted[name] = fitted_model

    baseline = np.maximum(X_valid["deposits_28d"].to_numpy(), 0.0) * (90.0 / 28.0)
    candidates["extrapolated_28d"] = baseline

    scores: dict[str, dict[str, float]] = {}
    for name, prediction in candidates.items():
        scores[name] = {
            "MAE": mean_absolute_error(y_valid, prediction),
            "RMSE": mean_squared_error(y_valid, prediction) ** 0.5,
            "WAPE": wape(y_valid, prediction),
        }

    model_name = min(scores, key=lambda name: scores[name]["MAE"])
    model = fitted.get(model_name)
    if model is None:
        model = "extrapolated_28d"

    return model, LtvTrainingResult(
        model_name=model_name,
        metrics=scores[model_name],
        player_count=len(mature_cohort),
        feature_columns=feature_columns,
    ), mature_cohort


def save_ltv_model(
    model: object,
    result: LtvTrainingResult,
    output_path: str | Path,
) -> None:
    joblib.dump(
        {
            "model": model,
            "model_name": result.model_name,
            "feature_columns": result.feature_columns,
            "metrics": result.metrics,
        },
        output_path,
    )
