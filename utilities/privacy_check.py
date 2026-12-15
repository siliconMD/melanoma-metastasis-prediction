#!/usr/bin/env python3
"""Fail closed when a proposed source release contains private artifacts."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

DISALLOWED_SUFFIXES = (
    ".csv", ".csv.gz", ".xlsx", ".xls", ".parquet", ".feather",
    ".npz", ".npy", ".pkl", ".pkl.gz", ".rds", ".ckpt", ".pt", ".pth",
    ".docx", ".log",
)
DISALLOWED_NAMES = {
    "manifest.json", "predictions.csv.gz", "folds.csv.gz", "cohort.csv.gz",
    "all_derived.csv.gz", "weights.json", "PRIVATE_RUN.json",
}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".tsv", ".json", ".R", ".gitignore"}
PATTERNS = {
    "absolute user path": re.compile(r"/(?:Users|home)/[^/\s]+/"),
    "GitHub token": re.compile(r"gh[opsu]_[A-Za-z0-9]{20,}"),
    "AWS key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "private key": re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
}


def forbidden_suffix(path: Path) -> bool:
    lower = path.name.lower()
    return any(lower.endswith(suffix.lower()) for suffix in DISALLOWED_SUFFIXES)


def scan(root: Path) -> list[str]:
    problems: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(root)
        if path.name in DISALLOWED_NAMES or forbidden_suffix(path):
            problems.append(f"private artifact type: {relative}")
        if path.stat().st_size > 10 * 1024 * 1024:
            problems.append(f"unexpected file larger than 10 MiB: {relative}")
        if path.suffix in TEXT_SUFFIXES or path.name == ".gitignore":
            try:
                text = path.read_text(errors="strict")
            except UnicodeDecodeError:
                problems.append(f"non-text content in source file: {relative}")
                continue
            for label, pattern in PATTERNS.items():
                if pattern.search(text):
                    problems.append(f"{label}: {relative}")
    for required in ("LICENSE", "README.md", ".gitignore", "THIRD_PARTY_NOTICES.md"):
        if not (root / required).is_file():
            problems.append(f"missing release file: {required}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    problems = scan(root)
    if problems:
        raise SystemExit("Release privacy check failed:\n- " + "\n- ".join(problems))
    print(f"Release privacy check passed: {root}")


if __name__ == "__main__":
    main()

