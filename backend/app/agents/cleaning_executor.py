from app.workflows.state import MLState

from app.services.cleaning import clean_dataset


def cleaning_executor(state: MLState) -> dict:

    result = clean_dataset(
        file_path=state["file_path"],
        cleaning_plan=state["cleaning_plan"],
        column_identifier=state["column_identifier_state"],
        output_dir=state["output_dir"],
        encoding=state.get("file_encoding")
    )

    return {
        "cleaning_state": result,
        "cleaned_file_path": result["cleaned_file_path"]
    }