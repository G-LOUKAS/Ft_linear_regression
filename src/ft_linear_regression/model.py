import math


def estimate_price(km: float, theta0: float, theta1: float) -> float:
    return theta0 + theta1 * km

def h_check_data(km: list[float], price: list[float]) -> int:
    m = len(km)
    if m == 0:
        raise ValueError("No data points provided")
    if m != len(price):
        raise ValueError("Km and price must have the same length")
    return m


def compute_cost(km: list[float], price: list[float], theta0: float, theta1: float) -> float:
    m = h_check_data(km, price)
    sum = 0.0
    for x, y in zip(km, price):
        error = estimate_price(x, theta0, theta1) - y
        sum += error ** 2
    cost = sum / (2 * m)
    return cost


def gradient_descent(km: list[float], price: list[float], learning_rate: float, iterations: int, log_every: int = 0) -> tuple[float, float]:
    m = h_check_data(km, price)
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    if iterations < 0:
        raise ValueError("Iterations must not be negative")

    theta0 = 0.0
    theta1 = 0.0

    if log_every > 0:
        print(f"Iteration 0/{iterations}, cost: {compute_cost(km, price, theta0, theta1):.4f}")

    for iteration in range(1, iterations + 1):
        sum_errors = 0.0
        sum_errors_km = 0.0
        for x, y in zip(km, price):
            error = estimate_price(x, theta0, theta1) - y
            sum_errors += error
            sum_errors_km += error * x

        theta0 -= learning_rate * sum_errors / m
        theta1 -= learning_rate * sum_errors_km / m

        if not (math.isfinite(theta0) and math.isfinite(theta1)):
            raise ValueError(
                f"Training diverged at iteration {iteration}: lower the learning rate"
            )

        if log_every > 0 and iteration % log_every == 0:
            cost = compute_cost(km, price, theta0, theta1)
            if not math.isfinite(cost):
                raise ValueError(
                    f"Training diverged at iteration {iteration}: lower the learning rate"
                )
            print(f"Iteration {iteration}/{iterations}, cost: {cost:.4f}")

    return theta0, theta1