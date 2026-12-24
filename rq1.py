"""RQ1: relate patch size and branch age to backport adaptation complexity."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel

BASE = Path(__file__).resolve().parent


def load_data() -> pd.DataFrame:
    """Read analysis.csv, check it, and add the log2 patch size."""
    d = pd.read_csv(BASE / "analysis.csv")
    needed = ["Project", "jdk", "Original Commit", "complexity_code", "size_loc", "age_original_years"]
    if d[needed].isna().any().any():
        raise ValueError("analysis.csv has missing values")
    if (d["size_loc"] <= 0).any():
        raise ValueError("patch size must be positive for the log2")
    d["log2_size"] = np.log2(d["size_loc"])
    return d


def fit_model(d: pd.DataFrame, predictors: list) -> pd.DataFrame:
    """Fit a proportional-odds model of complexity; return one row per predictor.

    Odds ratios above 1 mean higher odds of a more complex adaptation."""
    x = d[predictors].astype(float)
    # Some patches were backported to several branches: cluster by original commit.
    clusters = pd.factorize(d["Original Commit"])[0]
    result = OrderedModel(d["complexity_code"], x, distr="logit").fit(
        method="bfgs", maxiter=2000, disp=0, cov_type="cluster", cov_kwds={"groups": clusters})
    if not result.mle_retvals["converged"]:
        raise RuntimeError("the model did not converge")

    ci = result.conf_int(alpha=0.05)
    table = pd.DataFrame({"odds_ratio": np.exp(result.params), "ci_low": np.exp(ci[0]),
                          "ci_high": np.exp(ci[1]), "p_value": result.pvalues})
    table = table.loc[predictors]  # without the two thresholds between the levels
    table.insert(0, "n", len(d))
    return table


def main() -> None:
    d = load_data()
    print(f"{len(d)} instances, {d['Original Commit'].nunique()} original commits")
    print(d[["size_loc", "log2_size", "age_original_years"]].describe().round(2).to_string())

    print("\nMain model (odds ratios)")
    print(fit_model(d, ["log2_size", "age_original_years", "jdk"]).round(3).to_string())


if __name__ == "__main__":
    main()
