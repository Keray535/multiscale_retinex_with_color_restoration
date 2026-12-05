"""Fail if a notebook is invalid or was committed with outputs / execution counts.

Usage: python scripts/check_notebooks.py [notebooks_dir]
Clear outputs with: jupyter nbconvert --clear-output --inplace <notebook>
(or Kernel > Restart & Clear Output in Jupyter) before committing.
"""
import sys
from pathlib import Path

import nbformat


def check(path):
    """Return a list of problems found in one notebook."""
    try:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
    except Exception as exc:  # invalid JSON or not valid nbformat
        return [f"invalid notebook: {exc}"]

    problems = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        if cell.outputs:
            problems.append(f"cell {i}: has {len(cell.outputs)} output(s)")
        if cell.execution_count is not None:
            problems.append(f"cell {i}: execution_count={cell.execution_count}")
    return problems


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks")
    notebooks = sorted(p for p in root.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
    failed = False
    for path in notebooks:
        problems = check(path)
        if problems:
            failed = True
            print(f"FAIL {path}")
            for problem in problems:
                print(f"  - {problem}")
        else:
            print(f"ok   {path}")
    if failed:
        print("\nClear outputs: jupyter nbconvert --clear-output --inplace <notebook>")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
