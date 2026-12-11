import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from bonus.metrics import mae, mse, r2, rmse
from ft_linear_regression.data import load_data
from ft_linear_regression.model import estimate_price
from ft_linear_regression.storage import load_thetas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the precision of the trained model on a dataset "
                    "(by default, the training data)."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "data.csv",
                        help="CSV file with the data to evaluate (km,price)")
    parser.add_argument("--thetas", type=Path, default=ROOT / "thetas.json",
                        help="JSON file with the trained parameters")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        km, price = load_data(args.data)
        theta0, theta1 = load_thetas(args.thetas)

        y_pred = [estimate_price(k, theta0, theta1) for k in km]

        mae_value = mae(price, y_pred)
        mse_value = mse(price, y_pred)
        rmse_value = rmse(price, y_pred)
        r2_value = r2(price, y_pred)
    except (ValueError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    if not args.thetas.exists():
        print("Note: no trained model found (thetas are 0), run train.py first.",
              file=sys.stderr)

    print(f"MAE: {mae_value:.6f}")
    print(f"MSE: {mse_value:.6f}")
    print(f"RMSE: {rmse_value:.6f}")
    print(f"R2: {r2_value:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())