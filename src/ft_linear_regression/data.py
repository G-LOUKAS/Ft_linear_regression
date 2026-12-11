import csv
import math
from pathlib import Path


def load_data(path: Path) -> tuple[list[float], list[float]]:
    km: list[float] = []
    price: list[float] = []

    with open(path, newline="") as f:
        reader = csv.reader(f)

        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path}: file is empty")

        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != 2:
                raise ValueError(f"{path}, line {line_number}: expected 2 columns, got {len(row)}")
            try:
                x = float(row[0])
                y = float(row[1])
            except ValueError:
                raise ValueError(f"{path}, line {line_number}: not a number: {row}") from None
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"{path}, line {line_number}: value is not finite: {row}")
            km.append(x)
            price.append(y)

    if not km:
        raise ValueError(f"{path}: no data rows")
    return km, price


def normalize(values: list[float]) -> tuple[list[float], float, float]:
    if not values:
        raise ValueError("cannot normalize an empty list")

    m = len(values)
    mean = sum(values) / m
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / m)

    if std <= 1e-12 * max(1.0, abs(mean)):
        raise ValueError("values have no variation: nothing to learn from")

    return [(x - mean) / std for x in values], mean, std


def denormalize_thetas(
    theta0: float, theta1: float, mean: float, std: float
) -> tuple[float, float]:
    if std <= 0:
        raise ValueError("std must be positive")
    return theta0 - (mean / std) * theta1, theta1 / std