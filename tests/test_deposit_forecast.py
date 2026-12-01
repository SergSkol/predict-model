import numpy as np
import pandas as pd

from src.deposit_forecast import build_features, build_monthly_panel, load_deposits


def test_monthly_panel_includes_inactive_months(tmp_path):
    csv_path = tmp_path / "deposits.csv"
    pd.DataFrame(
        {
            "player_id": ["a", "a", "b"],
            "deposit_date": ["2026-01-05", "2026-03-10", "2026-02-10"],
            "amount": [100, 300, 50],
        }
    ).to_csv(csv_path, index=False)

    deposits = load_deposits(csv_path)
    panel = build_monthly_panel(deposits)
    assert panel.loc[
        (panel["player_id"] == "a") & (panel["month"] == pd.Timestamp("2026-02-01")),
        "target",
    ].iloc[0] == 0
    assert panel["target"].sum() == 450


def test_features_have_lags_and_no_missing_values():
    panel = pd.DataFrame(
        {
            "player_id": ["a"] * 4,
            "month": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]),
            "target": [100.0, 200.0, 0.0, 300.0],
        }
    )
    features = build_features(panel)
    assert features.loc[3, "lag_1"] == 0.0
    assert features.loc[3, "rolling_3"] == 100.0
    assert not features.filter(like="lag").isna().any().any()


def test_ftd_cohort_features_use_relative_windows():
    from src.ftd_ltv import build_cohort_features, determine_ftd, load_events

    events = pd.DataFrame(
        {
            "player_id": ["a", "a", "a", "a"],
            "event_date": [
                "2025-01-01",
                "2025-01-08",
                "2025-01-22",
                "2025-04-01",
            ],
            "event_type": ["deposit", "game", "deposit", "game"],
            "amount": [100, 0, 50, 0],
            "bets": [0, 20, 0, 100],
        }
    )

    ftd = determine_ftd(events.assign(
        event_date=pd.to_datetime(events["event_date"]),
    ))
    assert ftd["a"] == pd.Timestamp("2025-01-01")

    normalized = pd.DataFrame(
        {
            "player_id": events["player_id"],
            "event_date": pd.to_datetime(events["event_date"]),
            "ftd_date": pd.Timestamp("2025-01-01"),
            "event_type": events["event_type"],
            "deposit_amount": events["amount"],
            "metric_bets": events["bets"],
        }
    )
    cohort, maturity = build_cohort_features(normalized)
    assert "ftd_date_x" not in cohort.columns
    assert "ftd_date_y" not in cohort.columns
    assert "ftd_date" in cohort.columns
    row = cohort.iloc[0]
    assert row["deposits_7d"] == 100
    assert row["deposits_14d"] == 100
    assert row["deposits_21d"] == 100
    assert row["deposits_28d"] == 150
    assert row["target_1_90"] == 150
