"""RQ1: relate patch size and branch age to backport adaptation complexity."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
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


def odds_ratios(model, d: pd.DataFrame, predictors: list) -> pd.DataFrame:
    """Fit the model; return one row per predictor with its odds ratio and 95% CI."""
    # Some patches were backported to several branches: cluster by original commit.
    clusters = pd.factorize(d["Original Commit"])[0]
    result = model.fit(method="bfgs", maxiter=2000, disp=0,
                       cov_type="cluster", cov_kwds={"groups": clusters})
    if not result.mle_retvals["converged"]:
        raise RuntimeError("the model did not converge")

    ci = result.conf_int(alpha=0.05)
    table = pd.DataFrame({"odds_ratio": np.exp(result.params), "ci_low": np.exp(ci[0]),
                          "ci_high": np.exp(ci[1]), "p_value": result.pvalues})
    table = table.loc[predictors]  # without the thresholds or intercept
    table.insert(0, "n", len(d))
    return table


def fit_model(d: pd.DataFrame, predictors: list) -> pd.DataFrame:
    """Proportional-odds model of complexity (none < mechanical < semantic).

    Odds ratios above 1 mean higher odds of a more complex adaptation."""
    x = d[predictors].astype(float)
    return odds_ratios(OrderedModel(d["complexity_code"], x, distr="logit"), d, predictors)


def fit_binary(d: pd.DataFrame, predictors: list, level: int) -> pd.DataFrame:
    """Logistic regression of complexity at or above a level (1 mechanical, 2 semantic) vs. below it."""
    x = sm.add_constant(d[predictors].astype(float))
    y = (d["complexity_code"] >= level).astype(int)
    return odds_ratios(sm.Logit(y, x), d, predictors)


def main() -> None:
    d = load_data()
    print(f"{len(d)} instances, {d['Original Commit'].nunique()} original commits")
    print(d[["size_loc", "log2_size", "age_original_years"]].describe().round(2).to_string())

    predictors = ["log2_size", "age_original_years", "jdk"]
    print("\nMain model (odds ratios)")
    print(fit_model(d, predictors).round(3).to_string())

    # Proportional-odds check: each predictor should have similar odds ratios in both models.
    print("\nNone vs. adapted")
    print(fit_binary(d, predictors, level=1).round(3).to_string())
    print("\nSemantic vs. not")
    print(fit_binary(d, predictors, level=2).round(3).to_string())


if __name__ == "__main__":
    main()
