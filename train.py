import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from src.ft_linear_regression.data import denormalize_thetas, load_data, normalize
from src.ft_linear_regression.model import gradient_descent
from src.ft_linear_regression.storage import save_thetas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a linear regression model to estimate car prices from mileage."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "data.csv",
                        help="CSV file with the training data (km,price)")
    parser.add_argument("--thetas", type=Path, default=ROOT / "thetas.json",
                        help="where to save the trained parameters")
    parser.add_argument("--learning-rate", type=float, default=0.1,
                        help="learning rate for gradient descent")
    parser.add_argument("--num-iterations", type=int, default=1000,
                        help="number of gradient descent iterations")
    parser.add_argument("--log-every", type=int, default=0,
                        help="print the cost every N iterations (0 = silent)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        km, price = load_data(args.data)

        normalized_km, mean_km, std_km = normalize(km)

        theta0_n, theta1_n = gradient_descent(
            normalized_km, price, args.learning_rate, args.num_iterations, args.log_every
        )

        theta0, theta1 = denormalize_thetas(theta0_n, theta1_n, mean_km, std_km)

        save_thetas(theta0, theta1, args.thetas)
    except (ValueError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    print(f"theta0 = {theta0:.6f}")
    print(f"theta1 = {theta1:.6f}")
    print(f"Model parameters saved to {args.thetas}")
    return 0


if __name__ == "__main__":
    sys.exit(main())