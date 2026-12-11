import json
from pathlib import Path


def save_thetas(theta0: float, theta1: float, path: Path) -> None:
    with open(path, "w") as f:
        json.dump({"theta0": theta0, "theta1": theta1}, f, indent=2)

def load_thetas(path: Path) -> tuple[float, float]:
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return 0.0, 0.0
    except json.JSONDecodeError:
        raise ValueError(f"{path}: invalid JSON") from None

    try:
        return float(data["theta0"]), float(data["theta1"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path}: expected numeric 'theta0' and 'theta1'") from None