"""RQ1: relate patch size and branch age to backport adaptation complexity."""
from pathlib import Path

import numpy as np
import pandas as pd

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


def main() -> None:
    d = load_data()
    print(f"{len(d)} instances, {d['Original Commit'].nunique()} original commits")
    print(d[["size_loc", "log2_size", "age_original_years"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
