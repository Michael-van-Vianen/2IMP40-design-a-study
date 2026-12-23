"""Build the analysis dataset: one row per included backport, with every variable of the study."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import find_exclusions as fe  # noqa: E402  (reuses git lookup, clones and paths)

BASE = fe.BASE

# JDK: documented fork from the main line (Rampdown Phase One) on the OpenJDK project pages.
# JDK 8 has no documented fork date; its General Availability date is used as an approximation.
JDK_SPLITS = {
    "jdk8u-dev": ("2014-03-18", "GA date (approximation), https://openjdk.org/projects/jdk8/"),
    "jdk11u-dev": ("2018-06-28", "Rampdown Phase One, https://openjdk.org/projects/jdk/11/"),
    "jdk17u-dev": ("2021-06-10", "Rampdown Phase One, https://openjdk.org/projects/jdk/17/"),
    "jdk21u-dev": ("2023-06-08", "Rampdown Phase One, https://openjdk.org/projects/jdk/21/"),
}

LEVELS = {"TYPE-I": "none", "TYPE-II": "mechanical", "TYPE-III": "mechanical",
          "TYPE-IV": "mechanical", "TYPE-V": "semantic"}
LEVEL_CODE = {"none": 0, "mechanical": 1, "semantic": 2}


def merge_base_date(repo_dir: Path, original_branch: str, backport_sha: str):
    """Committer date (UTC) of the merge base of the original branch and the backport commit."""
    if not fe.has_commit(repo_dir, backport_sha):
        return None
    r = fe.git(repo_dir, "merge-base", f"refs/heads/{original_branch}", backport_sha)
    if r.returncode != 0:
        return None
    base = r.stdout.strip()
    date = fe.git(repo_dir, "log", "-1", "--format=%cI", base).stdout.strip()
    return pd.Timestamp(date).tz_convert("UTC")


def commit_date(repo_dir: Path, sha: str):
    """Committer date (UTC) of a commit."""
    if not fe.has_commit(repo_dir, sha):
        return None
    date = fe.git(repo_dir, "log", "-1", "--format=%cI", sha).stdout.strip()
    return pd.Timestamp(date).tz_convert("UTC")


def main() -> None:
    if not (BASE / "exclusions.csv").exists():
        print("exclusions.csv not found: running find_exclusions.py first ...")
        fe.main(fe.CSV_PATH, fe.WORK_DIR)

    d = pd.read_csv(BASE / "exclusions.csv")
    d = d[d["exclusion"].isna()].copy()  # included instances only
    d["backport_date"] = pd.to_datetime(d["Backport Date"], utc=True)

    clones = {repo: fe.ensure_clone(fe.WORK_DIR, repo)
              for repo in sorted(set(fe.ORIGINAL_REPO.values()))}

    split_dates, sources = [], []
    for _, row in d.iterrows():
        project = row["Project"]
        if project in JDK_SPLITS:
            date, source = JDK_SPLITS[project]
            split_dates.append(pd.Timestamp(date, tz="UTC"))
            sources.append(source)
        else:
            repo_dir = clones[fe.ORIGINAL_REPO[project]]
            split_dates.append(merge_base_date(repo_dir, row["Original Version"], row["Backport Commit"]))
            sources.append(f"git merge-base {row['Original Version']} <backport commit>")
    d["split_date"] = split_dates
    d["split_source"] = sources

    missing = d["split_date"].isna()
    if missing.any():
        print(f"WARNING: no split date for {int(missing.sum())} instances (see analysis.csv, split_date empty)")

    # Old age measure
    d["age_years"] = (d["backport_date"] - pd.to_datetime(d["split_date"], utc=True)).dt.days / 365.25
    # Main age measure
    d["original_date"] = pd.to_datetime(
        [commit_date(clones[fe.ORIGINAL_REPO[p]], sha)
         for p, sha in zip(d["Project"], d["Original Commit"])], utc=True)
    d["age_original_years"] = (
        d["original_date"] - pd.to_datetime(d["split_date"], utc=True)).dt.days / 365.25
    d["complexity"] = d["Type"].map(LEVELS)
    d["complexity_code"] = d["complexity"].map(LEVEL_CODE)
    d["jdk"] = d["Project"].str.startswith("jdk").astype(int)

    cols = ["Project", "jdk", "Original Version", "Original Commit", "Backport Version",
            "Backport Commit", "Type", "complexity", "complexity_code",
            "size_loc", "size_files", "size_loc_prod", "size_files_prod", "test_only",
            "backport_date", "split_date", "split_source", "age_years",
            "original_date", "age_original_years"]
    d[cols].to_csv(BASE / "analysis.csv", index=False)

    # One row per target branch: the split date and how consistent it is across its backports.
    splits = (d.groupby(["Project", "Original Version", "Backport Version", "split_source"])
                .agg(split_date_min=("split_date", "min"), split_date_max=("split_date", "max"),
                     instances=("split_date", "size"),
                     age_min=("age_years", "min"), age_max=("age_years", "max"))
                .reset_index())
    splits.to_csv(BASE / "branch_splits.csv", index=False)

    print(f"analysis.csv: {len(d)} instances, {d['Original Commit'].nunique()} original commits")
    print(f"branch_splits.csv: {len(splits)} target branches")
    print("\nBranch age at the backport commit, in years per project:")
    print(d.groupby("Project")["age_years"].describe()[["min", "50%", "max"]].round(2).to_string())
    print("\nBranch age at the original commit, in years per project:")
    print(d.groupby("Project")["age_original_years"].describe()[["min", "50%", "max"]].round(2).to_string())
    print("\nComplexity per group:")
    print(pd.crosstab(d["jdk"].map({1: "JDK", 0: "non-JDK"}), d["complexity"]).to_string())


if __name__ == "__main__":
    main()