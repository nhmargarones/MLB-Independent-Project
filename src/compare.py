"""Phase 6: combine every model's test metrics into one table and chart.

Run after src.models.regression and src.models.bayesian:  python -m src.compare
"""
import pandas as pd

from src import config
from src.models.regression import plot_model_comparison
from src.plotting import setup


def main():
    setup()
    parts = [pd.read_csv(config.RESULTS_DIR / "model_metrics.csv")]
    for f in ["bayes_metrics.csv", "bayes_metrics_censored.csv"]:
        path = config.RESULTS_DIR / f
        if path.exists():
            parts.append(pd.read_csv(path))
    allm = pd.concat(parts, ignore_index=True)
    allm.to_csv(config.RESULTS_DIR / "all_model_metrics.csv", index=False)
    plot_model_comparison(allm)
    wide = allm.pivot(index="model", columns="test_set", values="MAE").round(0)
    print(wide.sort_values(wide.columns[0]).to_string())


if __name__ == "__main__":
    main()
