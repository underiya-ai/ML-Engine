from pathlib import Path

from app.services.tabular_io import read_table


def generate_profile_report(file_path: str, output_path: Path, title: str | None = None,
                            encoding: str | None = None) -> Path:
    """Build the YData profiling HTML report and save it to output_path."""

    from ydata_profiling import ProfileReport  # heavy import, only when needed

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = read_table(file_path, encoding=encoding)
    profile = ProfileReport(df, title=f"Dataset Profile - {title or file_path.name}", explorative=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.html")
    profile.to_file(tmp)
    tmp.replace(output_path)
    return output_path
