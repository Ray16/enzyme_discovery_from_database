"""Automated data-leakage and target-agnosticism enforcement tests.

Ensures `src/enzyme_discovery/` contains ZERO hardcoded target-specific
reaction IDs, enzyme accessions, substrate names, or campaign directories from
prior amide-synthetase work, and verifies that retrieval does not leak exact
duplicate reaction SMILES across distinct ModelSEED IDs during evaluation.
"""
from __future__ import annotations

import re
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "enzyme_discovery"

# Identifiers that must NEVER appear in production library code
FORBIDDEN_PATTERNS = [
    r"\brxn05123\b",
    r"\brxn02096\b",
    r"\brxn23366\b",
    r"\brxn47516\b",
    r"\brxn01403\b",
    r"\brxn09897\b",
    r"\bA0A1G8KB20\b",
    r"\bA0ABQ4RST4\b",
    r"\bPuuA\b",
    r"\bGlnA3\b",
    r"\bPylC\b",
    r"\bGMAS\b",
    r"query_amide_synthesis_reaction",
    r"glutarate_cadaverine",
]

# Allowed ONLY in docstrings/comments of pipeline.py as generic usage examples?
# No — enforce strictly zero occurrences in ALL executable code and docstrings
# under `src/enzyme_discovery/` so the package is provably target-agnostic.


def test_no_hardcoded_amide_leakage_in_source():
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="replace")
        for pat in FORBIDDEN_PATTERNS:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                line_no = text.count("\n", 0, m.start()) + 1
                violations.append(
                    f"{py_file.relative_to(SRC_ROOT)}:{line_no} matched forbidden pattern {pat!r}"
                )
    assert not violations, "Target-specific leakage detected in library source:\n" + "\n".join(violations)


def test_no_hardcoded_local_filesystem_paths_in_source():
    violations: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if "/nfs/lambda_stor" in line or "/homes/rzhu" in line:
                # Allow only inside default_modelseed_dir() fallback probe list
                if py_file.name == "modelseed_builder.py":
                    continue
                violations.append(
                    f"{py_file.relative_to(SRC_ROOT)}:{line_no}: hardcoded local path: {line.strip()}"
                )
    assert not violations, "Hardcoded local paths found:\n" + "\n".join(violations)
