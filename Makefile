PYTHON ?= python3
DATA ?= data/data.csv
MODEL ?= thetas.json

.PHONY: train predict

train:
	$(PYTHON) train.py --data "$(DATA)" --thetas "$(MODEL)"

predict:
	$(PYTHON) predict.py --thetas "$(MODEL)"