import pandas as pd

from src.ftd_ltv import build_cohort_features, determine_ftd


def test_ftd_cohort_features_use_relative_windows():
    events = pd.DataFrame(
        {
            "player_id": ["a", "a", "a", "a"],
            "event_date": pd.to_datetime(
                ["2025-01-01", "2025-01-08", "2025-01-22", "2025-04-01"]
            ),
            "event_type": ["deposit", "game", "deposit", "game"],
            "deposit_amount": [100.0, 0.0, 50.0, 0.0],
            "metric_bets": [0.0, 20.0, 0.0, 100.0],
        }
    )

    ftd = determine_ftd(events)
    assert ftd["a"] == pd.Timestamp("2025-01-01")

    cohort, maturity = build_cohort_features(events)
    row = cohort.iloc[0]
    assert "ftd_date" in cohort.columns
    assert "ftd_date_x" not in cohort.columns
    assert "ftd_date_y" not in cohort.columns
    assert row["deposits_7d"] == 100
    assert row["deposits_14d"] == 100
    assert row["deposits_21d"] == 100
    assert row["deposits_28d"] == 150
    assert row["target_1_90"] == 150
    assert bool(maturity["a"]) is True
