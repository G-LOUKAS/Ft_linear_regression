import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ft_linear_regression.data import load_data
from ft_linear_regression.model import estimate_price
from ft_linear_regression.storage import load_thetas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the data and the trained model (by default, the training data)."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "data.csv",
                        help="CSV file with the data to plot (km,price)")
    parser.add_argument("--thetas", type=Path, default=ROOT / "thetas.json",
                        help="JSON file with the trained parameters")
    parser.add_argument("--save", type=Path,
                        help="save the plot to this image file")
    parser.add_argument("--show", action="store_true",
                        help="show the plot in a window (default if --save is not used)")
    parser.add_argument("--grid", action="store_true",
                        help="show grid lines on the plot")
    return parser.parse_args()

def main() -> int:
    args = parse_args()

    try:
        if os.environ.get("XDG_SESSION_TYPE") == "wayland":
            os.environ.setdefault("QT_QPA_PLATFORM", "wayland")
        import matplotlib
        if args.save and not args.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Error: matplotlib is required (pip install matplotlib)", file=sys.stderr)
        return 1

    try:
        km, price = load_data(args.data)
        theta0, theta1 = load_thetas(args.thetas)
    except (ValueError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    if not args.thetas.exists():
        print("Note: no trained model found (thetas are 0), run train.py first.",
              file=sys.stderr)

    min_km, max_km = min(km), max(km)
    plt.scatter(km, price, label="Data", color="blue")
    plt.plot([min_km, max_km],
             [estimate_price(min_km, theta0, theta1), estimate_price(max_km, theta0, theta1)],
             label="Model", color="red")
    plt.xlabel("Mileage (km)", color="darkblue")
    plt.ylabel("Price", color="darkblue")
    plt.title("Car price based on mileage", fontweight="bold", color="darkblue")
    if args.grid:
        plt.grid(True)
    plt.legend()

    if args.save:
        try:
            plt.savefig(args.save)
        except OSError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        print(f"Plot saved to {args.save}")
    if args.show or not args.save:
        try:
            plt.show()
        except KeyboardInterrupt:
            plt.close("all")
            print("Plot interrupted.", file=sys.stderr)
            return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())