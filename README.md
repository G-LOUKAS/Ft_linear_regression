# ft_linear_regression

Predict the price of a used car from its mileage with a linear regression,
trained by gradient descent and written from scratch (no machine learning
library).

```text
price = theta0 + theta1 * km
```

The project has two programs:

- `train.py` learns `theta0` and `theta1` from `data/data.csv` and saves them.
- `predict.py` reads them and estimates the price for a mileage you type.

The mandatory part uses only the Python standard library. The bonus part
(precision metrics and a plot) lives in `bonus/` and is independent of it.

## Quick start

```bash
python3 train.py        # learn the parameters, creates thetas.json
python3 predict.py      # ask a mileage, print the estimated price
```

Example with the provided dataset:

```text
$ python3 train.py
theta0 = 8499.599650
theta1 = -0.021449
Model parameters saved to thetas.json

$ python3 predict.py
Enter the mileage (in km): 100000
Estimated price for 100000 km: 6354.70
```

## Setup

All commands are run from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # only needed for the bonus plot (matplotlib)
```

## Usage

### `train.py`

Reads the CSV, learns the parameters and saves them in `thetas.json`.

| Option | Default | Meaning |
|---|---|---|
| `--data FILE` | `data/data.csv` | CSV file with the columns `km,price` |
| `--thetas FILE` | `thetas.json` | where to save the parameters |
| `--learning-rate X` | `0.1` | gradient descent step size |
| `--num-iterations N` | `1000` | number of iterations |
| `--log-every N` | `0` (silent) | print the cost every N iterations |

To watch the cost go down:

```bash
python3 train.py --log-every 100
```

### `predict.py`

Asks for a mileage (it asks again if the input is not a finite,
non-negative number) and prints the estimated price.

| Option | Default | Meaning |
|---|---|---|
| `--thetas FILE` | `thetas.json` | file with the trained parameters |

If `thetas.json` does not exist, both thetas are 0 and the estimated price is
`0.00`, as the subject requires. A note is printed to remind you to train first.

## How it works

1. **Load** `km` and `price` from the CSV (`data.py`). Invalid rows, empty
   files, `nan` and `inf` are rejected with a clear message.
2. **Normalize the mileage only**, with `(km - mean) / std`. Raw mileages are
   around 100 000 while the slope is around -0.02, so gradient descent would
   diverge. After normalizing, one learning rate works for both thetas. The
   prices are left as they are.
3. **Gradient descent** (`model.py`) starts at `theta0 = theta1 = 0` and, at each
   iteration, computes both steps from the *old* thetas, then updates both
   (simultaneous update):

   ```text
   tmp0   = learning_rate * (1/m) * sum(estimate - price)
   tmp1   = learning_rate * (1/m) * sum((estimate - price) * km)
   theta0 = theta0 - tmp0
   theta1 = theta1 - tmp1
   ```

   The cost, `(1 / 2m) * sum((estimate - price)^2)`, is printed with
   `--log-every` to check that it decreases.
4. **Convert the thetas back** to the real mileage scale (`denormalize_thetas`):

   ```text
   theta1 = theta1_normalized / std
   theta0 = theta0_normalized - theta1_normalized * mean / std
   ```

   This is the same line written for another ruler, so `predict.py` can use the
   plain formula `theta0 + theta1 * km` on a real mileage.
5. **Save** the two converted thetas in `thetas.json` (`storage.py`).

If the learning rate is too large, the training stops with
`Training diverged ... lower the learning rate`.

## Bonus

The bonus programs are separate from the mandatory part and read the same
`data.csv` and `thetas.json`. Run `train.py` first.

### Precision of the model

```bash
python3 bonus/evaluate.py
```

```text
MAE: 557.838384
MSE: 445645.245071
RMSE: 667.566660
R2: 0.732975
```

On average the estimate is off by about 560 to 670 and the model explains about
73% of the price variation. These numbers measure the fit on the training data.

Options: `--data FILE`, `--thetas FILE`.

### Plot of the data and the regression line

```bash
python3 bonus/plot.py                          # open a window
python3 bonus/plot.py --save plot.png --grid   # save an image, no window needed
```

Options: `--data FILE`, `--thetas FILE`, `--save FILE`, `--show`, `--grid`.
Without `--save` a window is opened, which needs a working graphical
environment. `--save` always works.

## Checking the algorithm on an exact line

`data/dataperfect.csv` contains points that lie exactly on `price = 9000 - 0.03 * km`.
The model must find these values, and every error must be 0:

```bash
python3 train.py --data data/dataperfect.csv --thetas /tmp/thetas_perfect.json
python3 bonus/evaluate.py --data data/dataperfect.csv --thetas /tmp/thetas_perfect.json
```

Expected: `theta0 = 9000.000000`, `theta1 = -0.030000`, all errors `0.000000`
and `R2: 1.000000`.

## Design choices and limits

- Only the mileage is normalized. The thetas are converted back before saving,
  so the saved file is directly usable on a real mileage.
- Constant mileage (no variation) cannot be normalized and is rejected.
- Errors (missing file, invalid thetas file, diverging training) are printed on
  `stderr` and the program exits with code `1`, with no traceback.
- The line is only reliable inside the range of the data. For a very high
  mileage the estimated price can become negative.
- The metrics are computed on the training data, so they describe how well the
  line fits these cars, not how well it predicts new ones.

## Project structure

```text
.
├── train.py                    # training program (mandatory)
├── predict.py                  # prediction program (mandatory)
├── src/ft_linear_regression/
│   ├── data.py                 # load_data, normalize, denormalize_thetas
│   ├── model.py                # estimate_price, compute_cost, gradient_descent
│   └── storage.py              # save_thetas, load_thetas
├── data/
│   ├── data.csv                # the training data
│   └── dataperfect.csv         # points on an exact line, to check the algorithm
├── bonus/
│   ├── evaluate.py             # prints MAE, MSE, RMSE and R2
│   ├── metrics.py              # the metric functions
│   └── plot.py                 # data and regression line plot
├── sub/Ft_linear_regression.pdf  # the project subject
├── requirements.txt
└── .gitignore
```

`thetas.json` is generated by `train.py` and is not committed.