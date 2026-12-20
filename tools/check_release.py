"""Compare committed PlaMatrix trees without fetching, staging or changing either checkout."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True,
                          stdout=subprocess.PIPE, encoding="utf-8").stdout.strip()


def snapshot(repo, revision, subtree=None):
    if git(repo, "rev-parse", "--show-prefix"):
        raise ValueError(f"Expected repository root at {repo}")
    commit = git(repo, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
    spec = commit + (":" + subtree if subtree else "^{tree}")
    if git(repo, "cat-file", "-t", spec) != "tree":
        raise ValueError(f"{spec} must be a directory tree")
    tree = git(repo, "rev-parse", "--verify", spec)
    changes = git(repo, "status", "--porcelain", "--untracked-files=normal", "--", subtree or ".")
    return {"commit": commit, "tree": tree, "dirty": bool(changes)}


def compare(standalone, collection, revision="HEAD", collection_revision="HEAD"):
    source = snapshot(standalone, revision)
    bundled = snapshot(collection, collection_revision, "plamatrix")
    return {"plamatrix": source, "plalibs": bundled, "trees_match": source["tree"] == bundled["tree"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plalibs", type=Path)
    parser.add_argument("--standalone", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--collection-revision", default="HEAD")
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--tested", action="append", default=[], help="Record a downstream configuration or report")
    args = parser.parse_args()
    try:
        report = compare(args.standalone, args.plalibs, args.revision, args.collection_revision)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Cannot verify release: {error}", file=sys.stderr)
        return 2
    dirty = any(report[key]["dirty"] for key in ("plamatrix", "plalibs"))
    report["downstream"] = args.tested
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if dirty:
        print("Uncommitted changes are excluded from the tree comparison.", file=sys.stderr)
    return int(not report["trees_match"] or (args.require_clean and dirty))


if __name__ == "__main__":
    sys.exit(main())
