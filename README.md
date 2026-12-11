# ft_linear_regression

A small implementation of linear regression for predicting a car's price from
its mileage. This project is intended as an introduction to machine learning:
the model, data preparation, training loop, and prediction workflow are built
from the ground up.

## Project Goal

Train a model using the two columns in `data/data.csv`:

- `km`: car mileage in kilometres
- `price`: car price

The model should learn a relationship of the form:

```text
price = theta0 + theta1 * km
```

The trained parameters can then be used to estimate the price of a new car.

## Project Structure

```text
src/ft_linear_regression/
├── model.py       # estimate_price, compute_cost, gradient_descent
├── data.py        # load_data, normalize, denormalize
└── storage.py     # save_thetas, load_thetas

train.py           # command-line training entry point
predict.py         # command-line prediction entry point
tests/             # model and data tests
data/data.csv      # training data
bonus/             # optional, independent extensions
├── plot.py        # data and regression line plot
├── evaluate.py    # MSE, RMSE, MAE, and R² output
├── metrics.py     # bonus metric functions
└── tests/
	└── test_metrics.py
Makefile           # project command shortcuts
pytest.ini         # pytest configuration
requirements.txt   # Python dependencies
.gitignore         # ignored files
```

The command-line scripts should stay thin. The reusable logic belongs in the
package under `src/ft_linear_regression`.

## Suggested Workflow

1. Load and inspect the CSV data.
2. Normalize the mileage and price values.
3. Implement the prediction formula and cost function.
4. Implement gradient descent and track the cost over time.
5. Save the learned parameters and normalization values.
6. Load them in `predict.py` and estimate a price for new mileage.
7. Add tests for the mandatory modules.
8. Optionally implement the independent bonus modules.

## Setup

Create a virtual environment and install the dependencies listed in
`requirements.txt` once they have been added:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Intended Commands

The `Makefile` provides shortcuts for the main workflow:

```bash
make train
make predict
```

You can override the data and model paths. `make predict` prompts for mileage:

```bash
make train DATA=data/data.csv MODEL=thetas.json
make predict MODEL=thetas.json
```

## Reference

The project subject and requirements are available in
`sub/Ft_linear_regression.pdf`.
