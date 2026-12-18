from pathlib import Path

import pandas as pd


def generate_profile_report(file_path: str, output_path: Path, title: str | None = None) -> Path:
    """YData profiling HTML report banao aur output_path pe save karo."""

    from ydata_profiling import ProfileReport  # heavy import, sirf zarurat pe

    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)
    profile = ProfileReport(df, title=f"Dataset Profile - {title or file_path.name}", explorative=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.html")
    profile.to_file(tmp)
    tmp.replace(output_path)
    return output_path
