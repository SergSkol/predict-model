from argparse import ArgumentParser
from pathlib import Path

from src.deposit_forecast import load_deposits, save_model, train


def main() -> None:
    parser = ArgumentParser(description="Train the player deposit forecast")
    parser.add_argument("--input", required=True, help="Path to the deposit history CSV")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    deposits = load_deposits(args.input)
    model, result = train(deposits)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    save_model(model, result, model_path)

    print(f"Model: {result.model_name}")
    validation_month_count = min(3, max(1, len(result.data_months) // 5))
    print(f"Validation months: {validation_month_count}")
    for metric_name, value in result.metrics.items():
        print(f"{metric_name}: {value:.2%}" if metric_name == "WAPE" else f"{metric_name}: {value:.4f}")
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()
