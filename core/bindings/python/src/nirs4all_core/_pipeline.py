"""Read a recipe as text for Core."""

from pathlib import Path


def recipe_text(source: str | Path) -> str:
    """The text that the user gives directly or in a file."""
    path = source if isinstance(source, Path) else _path_like_source(source)
    return path.read_bytes().decode("utf-8") if path else source


def _path_like_source(source: str) -> Path | None:
    if "\n" in source or "\r" in source:
        return None

    path = Path(source)
    if path.suffix.lower() in {".json", ".yaml", ".yml"}:
        return path
    if path.exists():
        return path
    return None
