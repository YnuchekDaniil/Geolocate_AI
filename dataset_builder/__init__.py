"""Dataset tools. The public ``dataset_builder.<module>`` names stay stable."""

from pathlib import Path

_directory = Path(__file__).resolve().parent
__path__.extend(str(_directory / name) for name in (
    "collection", "preparation", "dinov2", "streetclip", "diagnostics",
))
