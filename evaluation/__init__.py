"""Evaluation tools with stable ``python -m evaluation.<module>`` commands."""

from pathlib import Path

_directory = Path(__file__).resolve().parent
__path__.extend(str(_directory / name) for name in (
    "checks", "benchmarks", "data_tools", "training", "reports", "research",
))
