from argparse import ArgumentParser

import joblib
import numpy as np
import pandas as pd

from src.deposit_forecast import build_features, build_monthly_panel, load_deposits


def main() -> None:
    parser = ArgumentParser(description="Forecast next-month deposits")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--output", default="forecast.csv")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    deposits = load_deposits(args.input)
    panel = build_monthly_panel(deposits)
    next_month = pd.Timestamp(panel["month"].max()) + pd.offsets.MonthBegin(1)

    players = panel[["player_id"]].drop_duplicates()
    future_rows = players.copy()
    future_rows["month"] = next_month
    future_rows["target"] = 0.0

    combined = pd.concat([panel, future_rows], ignore_index=True)
    features = build_features(combined)
    future_features = features.loc[
        features["_month"].eq(next_month),
        bundle["feature_columns"],
    ]
    future_players = features.loc[
        features["_month"].eq(next_month),
        "player_id",
    ].to_numpy()

    model = bundle["model"]
    if bundle["model_name"] == "median_baseline":
        predictions = np.maximum(future_features["rolling_3"].to_numpy(), 0.0)
    elif isinstance(model, dict):
        predictions = np.maximum(future_features["rolling_3"].to_numpy(), 0.0)
    else:
        predictions = np.maximum(model.predict(future_features), 0.0)

    forecast = pd.DataFrame(
        {
            "player_id": future_players,
            "forecast_month": next_month.strftime("%Y-%m"),
            "predicted_deposit": predictions,
        }
    )
    forecast.to_csv(args.output, index=False)
    print(f"Forecast saved to {args.output}: {len(forecast)} players")


if __name__ == "__main__":
    main()
