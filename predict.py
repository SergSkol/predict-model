from argparse import ArgumentParser

import joblib
import numpy as np

from src.ftd_ltv import build_cohort_features, load_events


def main() -> None:
    parser = ArgumentParser(description="Predict 1-90 day FTD deposits")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="artifacts/ltv_model.joblib")
    parser.add_argument("--output", default="ltv_forecast.csv")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    events = load_events(args.input)
    cohort, maturity = build_cohort_features(events)

    missing = [
        column
        for column in bundle["feature_columns"]
        if column not in cohort
    ]
    if missing:
        raise ValueError(f"Prediction data is missing training features: {missing}")

    features = cohort[bundle["feature_columns"]].fillna(0.0)
    model = bundle["model"]
    if bundle["model_name"] == "extrapolated_28d":
        predictions = np.maximum(
            features["deposits_28d"].to_numpy() * (90.0 / 28.0),
            0.0,
        )
    else:
        predictions = np.maximum(model.predict(features), 0.0)

    forecast = cohort[["player_id", "ftd_date"]].copy()
    forecast["ftd_date"] = forecast["ftd_date"].dt.strftime("%Y-%m-%d")
    forecast["period"] = "days_1_90"
    forecast["predicted_deposit"] = predictions
    forecast["cohort_mature"] = forecast["player_id"].map(maturity).fillna(False)
    forecast.to_csv(args.output, index=False)
    print(f"Forecast saved to {args.output}: {len(forecast)} players")


if __name__ == "__main__":
    main()
