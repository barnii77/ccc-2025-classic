#!/usr/bin/env python3
import argparse
import glob
import os
import subprocess
import sys
import re


def detect_latest_level(levels_root: str) -> int | None:
    """
    Find the highest n such that:
      - levels/lvl{n} exists
      - levels/lvl{n} is non-empty
      - levels/lvl{n}/solution.py exists
      - levels/lvl{n}/inputs has at least one .in file
    Returns the level number n, or None if none match.
    """
    if not os.path.isdir(levels_root):
        return None

    lvl_pattern = re.compile(r"^lvl(\d+)$")
    candidates = []

    for name in os.listdir(levels_root):
        m = lvl_pattern.match(name)
        if not m:
            continue

        n = int(m.group(1))
        lvl_dir = os.path.join(levels_root, name)

        # Non-empty directory?
        if not os.path.isdir(lvl_dir):
            continue
        if not os.listdir(lvl_dir):
            continue

        solution_path = os.path.join(lvl_dir, "solution.py")
        inputs_dir = os.path.join(lvl_dir, "inputs")

        if not os.path.isfile(solution_path):
            continue
        if not os.path.isdir(inputs_dir):
            continue

        input_files = glob.glob(os.path.join(inputs_dir, "*.in"))
        if not input_files:
            continue

        candidates.append(n)

    if not candidates:
        return None

    return max(candidates)


def run_level(n: int, project_root: str) -> None:
    base_dir = os.path.join(project_root, "levels", f"lvl{n}")
    solution_path = os.path.join(base_dir, "solution.py")
    inputs_dir = os.path.join(base_dir, "inputs")
    outputs_dir = os.path.join(base_dir, "outputs")

    if not os.path.isfile(solution_path):
        print(f"Error: solution file not found: {solution_path}", file=sys.stderr)
        sys.exit(1)

    if not os.path.isdir(inputs_dir):
        print(f"Error: inputs directory not found: {inputs_dir}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(outputs_dir, exist_ok=True)

    input_files = sorted(glob.glob(os.path.join(inputs_dir, "*.in")))
    if not input_files:
        print(f"No .in files found in {inputs_dir}", file=sys.stderr)
        return

    for in_path in input_files:
        basename = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(outputs_dir, f"{basename}.out")

        try:
            with open(in_path, "r", encoding="utf-8") as f:
                input_data = f.read()
        except OSError as e:
            print(f"Failed to read input file {in_path}: {e}", file=sys.stderr)
            continue

        proc = subprocess.Popen(
            [sys.executable, solution_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        stdout_data, stderr_data = proc.communicate(input_data)

        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(stdout_data)
        except OSError as e:
            print(f"Failed to write output file {out_path}: {e}", file=sys.stderr)

        if stderr_data:
            sys.stderr.write(f"[lvl{n} | {os.path.basename(in_path)}] stderr:\n{stderr_data}\n")

        if proc.returncode != 0:
            print(
                f"Warning: solution.py exited with code {proc.returncode} for {in_path}",
                file=sys.stderr,
            )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run levels/lvl{n}/solution.py for each input in levels/lvl{n}/inputs/*.in, "
            "writing outputs to levels/lvl{n}/outputs/*.out. "
            "If no level is given, auto-detect the latest level."
        )
    )
    parser.add_argument(
        "level",
        nargs="?",
        type=int,
        help="Level number n. If omitted, auto-detect latest level.",
    )
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    levels_root = os.path.join(project_root, "levels")

    n = args.level
    if n is None:
        n = detect_latest_level(levels_root)
        if n is None:
            print(
                "Error: Could not auto-detect a valid level. "
                "Make sure there is at least one levels/lvl{n} directory with "
                "solution.py and inputs/*.in files.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Auto-detected latest level: lvl{n}", file=sys.stderr)

    run_level(n, project_root)


if __name__ == "__main__":
    main()
