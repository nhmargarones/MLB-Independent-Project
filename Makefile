# Reproduce everything:  make all   (about 10-20 minutes, mostly the Bayesian sampler)
PY ?= python

.PHONY: all data db features eda models bayes compare test clean

all: db features eda models bayes compare

data:            ## download Retrosheet game logs into data/raw
	$(PY) -m src.ingest

db: data         ## clean + load SQLite, run sql/queries
	$(PY) -m src.db

features: db     ## leakage-safe features
	$(PY) -m src.features

eda: features    ## figures 01-07
	$(PY) -m src.eda

models: features ## baselines, OLS, ridge, gradient boosting
	$(PY) -m src.models.regression

bayes: features  ## hierarchical Bayesian model (+ censored sensitivity run)
	$(PY) -m src.models.bayesian
	$(PY) -m src.models.bayesian --censored

compare:
	$(PY) -m src.compare

test:
	$(PY) -m pytest

clean:
	rm -f data/processed/*.db data/processed/*.pkl data/processed/*.nc data/processed/*.csv
