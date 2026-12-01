from argparse import ArgumentParser
from pathlib import Path

from src.ftd_ltv import load_events, save_ltv_model, train_ltv


def main() -> None:
    parser = ArgumentParser(description="Train the 90-day FTD deposit LTV model")
    parser.add_argument("--input", required=True, help="Path to the player event CSV")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    events = load_events(args.input)
    model, result, _ = train_ltv(events)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "ltv_model.joblib"
    save_ltv_model(model, result, model_path)

    print(f"Mature player cohorts: {result.player_count}")
    print(f"Model: {result.model_name}")
    for name, value in result.metrics.items():
        print(f"{name}: {value:.2%}" if name == "WAPE" else f"{name}: {value:.4f}")
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()
