import math

def y_error(y_true: list[float], y_pred: list[float]) -> list[float]:
    if len(y_true) != len(y_pred):
        raise ValueError("The lenght of real values and predicted values must be the same")
    if not y_true:
        raise ValueError("The list of real values is empty")
    error_list = [y_t - y_p for y_t, y_p in zip(y_true, y_pred)]
    return error_list


def mae(y_true: list[float], y_pred: list[float]) -> float:
    errors = y_error(y_true, y_pred)
    measure_average_of_absolute_error = sum(abs(e) for e in errors) / len(errors)
    return measure_average_of_absolute_error


def mse(y_true: list[float], y_pred: list[float]) -> float:
    errors = y_error(y_true, y_pred)
    measure_average_of_squared_error = sum(e ** 2 for e in errors) / len(errors)
    return measure_average_of_squared_error


def rmse(y_true: list[float], y_pred: list[float]) -> float:
    v_mse = mse(y_true, y_pred)
    square_root_of_mse = math.sqrt(v_mse)
    return square_root_of_mse


def r2(y_true: list[float], y_pred: list[float]) -> float:
    errors = y_error(y_true, y_pred)
    if all(y == y_true[0] for y in y_true):
        raise ValueError("R2 is undefined when all real values are equal")
    avrage = sum(y_true) / len(y_true)
    ss_res = sum(e ** 2 for e in errors)
    ss_tot = sum((t - avrage) ** 2 for t in y_true)   

    r_squared = 1 - ss_res / ss_tot
    if not math.isfinite(r_squared):
        raise ValueError("R2 is not finite: check the input values")
    return r_squared