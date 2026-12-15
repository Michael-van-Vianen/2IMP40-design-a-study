"""Apply the dataset filters of the methodology and report what has to be removed."""

import glob
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

# get the base path
BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "data" / "all_projects_combined.csv"
# Git clones (about 350 MB) go into your home folder, outside OneDrive or Dropbox,
WORK_DIR = Path.home() / "javabackports-gitwork"


def find_git() -> str:
    """Find git: on the PATH, in a standard Git for Windows install,
    or the copy bundled with GitHub Desktop."""
    found = shutil.which("git")
    if found:
        return found
    candidates = [r"C:\Program Files\Git\cmd\git.exe",
                  r"C:\Program Files (x86)\Git\cmd\git.exe"]
    local = os.environ.get("LOCALAPPDATA", "")
    candidates += sorted(glob.glob(os.path.join(
        local, "GitHubDesktop", "app-*", "resources", "app", "git", "cmd", "git.exe")), reverse=True)
    for c in candidates:
        if os.path.exists(c):
            return c
    sys.exit("git was not found.")


GIT = find_git()

# Repository that holds the origional commit of each project.
ORIGINAL_REPO = {
    "druid": "apache/druid",
    "elasticsearch": "elastic/elasticsearch",
    "hadoop": "apache/hadoop",
    "kafka": "apache/kafka",
    "jdk8u-dev": "openjdk/jdk",
    "jdk11u-dev": "openjdk/jdk",
    "jdk17u-dev": "openjdk/jdk",
    "jdk21u-dev": "openjdk/jdk",
}

# Forward-ports: the target branch is newer than the original branch. (Two Elasticsearch rows)
FORWARD_PORTS = {("elasticsearch", "8.x", "main"), ("elasticsearch", "8.18", "8.x")}


def is_test_file(path: str) -> bool:
    """A file is a test file if any directory on its path contains 'test'
    or its name ends in Test.java or Tests.java."""
    parts = path.split("/")
    if any("test" in d.lower() for d in parts[:-1]):
        return True
    return parts[-1].endswith(("Test.java", "Tests.java"))


def git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([GIT, "-C", str(repo_dir), *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=600)


def ensure_clone(work: Path, repo: str) -> Path:
    """History-only clone (no trees or file contents until they are needed)."""
    d = work / repo.replace("/", "__")
    if not d.exists():
        print(f"Cloning {repo} (history only) ...", flush=True)
        subprocess.run([GIT, "clone", "--quiet", "--bare", "--filter=tree:0",
                        f"https://github.com/{repo}.git", str(d)], check=True, timeout=1800)
    return d


def has_commit(repo_dir: Path, sha: str) -> bool:
    if git(repo_dir, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0:
        return True
    # Not on a branch we cloned: try fetching the commit directly.
    git(repo_dir, "fetch", "--quiet", "--filter=tree:0", "origin", sha)
    return git(repo_dir, "cat-file", "-e", f"{sha}^{{commit}}").returncode == 0


def renamed_path(path: str) -> str:
    """numstat shows renames as 'dir/{old => new}/F.java' or 'old => new'; keep the new path."""
    path = re.sub(r"\{[^{}]* => ([^{}]*)\}", r"\1", path)
    if " => " in path:
        path = path.split(" => ")[1]
    return path.replace("//", "/")


def patch_size(repo_dir: Path, sha: str):
    """Lines added + deleted and files changed in .java files, compared with the
    commit's first parent."""
    r = git(repo_dir, "diff", "--numstat", f"{sha}^1", sha)
    if r.returncode != 0:
        return None
    loc_all = files_all = loc_prod = files_prod = 0
    for line in r.stdout.splitlines():
        added, deleted, path = line.split("\t", 2)
        path = renamed_path(path)
        if added == "-" or not path.endswith(".java"):
            continue  # binary or non-Java file
        n = int(added) + int(deleted)
        loc_all += n
        files_all += 1
        if not is_test_file(path):
            loc_prod += n
            files_prod += 1
    return loc_all, files_all, loc_prod, files_prod


def main(csv_path: Path, work_dir: Path) -> None:
    if not csv_path.exists():
        sys.exit(f"Dataset not found: {csv_path}\n"
                 "Copy all_projects_combined.csv from the javabackports repository "
                 "(dataset/ folder, commit fa29aa2) into a data/ folder next to this script.")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(csv_path)

    clones = {repo: ensure_clone(work, repo) for repo in sorted(set(ORIGINAL_REPO.values()))}

    def check(row):
        key = (row["Project"], row["Original Version"], row["Backport Version"])
        none = (None, None, None, None)
        if key in FORWARD_PORTS:
            return ("1 forward-port",) + none
        repo_dir = clones[ORIGINAL_REPO[row["Project"]]]
        sha = row["Original Commit"]
        if not has_commit(repo_dir, sha):
            return ("2 original commit not retrievable",) + none
        size = patch_size(repo_dir, sha)
        if size is None:
            return ("2 original commit not retrievable",) + none
        if size[0] == 0:
            return ("3 no Java changes",) + size
        return ("",) + size

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(check, (r for _, r in d.iterrows())))

    d["exclusion"] = [r[0] for r in results]
    d["size_loc"] = [r[1] for r in results]          # all .java files (main measure)
    d["size_files"] = [r[2] for r in results]
    d["size_loc_prod"] = [r[3] for r in results]     # non-test .java files (robustness)
    d["size_files_prod"] = [r[4] for r in results]
    d["test_only"] = d["size_files_prod"].eq(0) & d["size_files"].gt(0)
    d.to_csv(BASE / "exclusions.csv", index=False)

    log = [("start", len(d))]
    remaining = len(d)
    for step in ["1 forward-port", "2 original commit not retrievable", "3 no Java changes"]:
        removed = int((d["exclusion"] == step).sum())
        remaining -= removed
        log.append((f"after removing: {step} ({removed})", remaining))
    pd.DataFrame(log, columns=["step", "instances_left"]).to_csv(BASE / "filter_log.csv", index=False)

    for step, n in log:
        print(f"{step:55s} {n}")
    kept = d[d["exclusion"] == ""]
    print(f"\nKept instances: {len(kept)} from {kept['Original Commit'].nunique()} original commits")
    print(f"Test-only backports among kept: {int(kept['test_only'].sum())}")
    print(d[d["exclusion"] != ""].groupby(["exclusion", "Project"]).size().to_string())


if __name__ == "__main__":
    main(CSV_PATH, WORK_DIR)