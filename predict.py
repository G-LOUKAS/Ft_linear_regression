import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from src.ft_linear_regression.model import estimate_price
from src.ft_linear_regression.storage import load_thetas


def ask_mileage() -> float:
    while True:
        screen = input("Enter the mileage (in km): ")
        try:
            mileage = float(screen)
        except ValueError:
            print("Invalid input: please enter a number.")
            continue
        if not math.isfinite(mileage):
            print("Invalid input: the mileage must be a finite number.")
            continue
        if mileage < 0:
            print("Invalid input: the mileage must be a non-negative number.")
            continue
        return mileage


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate a car price from its mileage.")
    parser.add_argument("--thetas", type=Path, default=ROOT / "thetas.json", help="path to the trained model parameters")
    args = parser.parse_args()

    try:
        theta0, theta1 = load_thetas(args.thetas)
    except (ValueError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    if not args.thetas.exists():
        print("Note: no trained model found, run train.py first.", file=sys.stderr)

    try:
        mileage = ask_mileage()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return 1

    price = estimate_price(mileage, theta0, theta1)
    print(f"Estimated price for {mileage:.0f} km: {price:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())