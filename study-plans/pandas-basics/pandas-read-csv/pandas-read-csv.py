import pandas as pd

def create_dataframe(data: dict) -> dict:
    """
    Returns a dictionary with data, shape [rows, columns], and ordered column names.
    """
    df = pd.DataFrame(data)
    return {
        "data": df.to_dict(orient="list"),    # lignes sous forme de list[list], types Python natifs
        "shape": list(df.shape),       # tuple (rows, cols) -> [rows, cols]
        "columns": list(df.columns),   # Index -> list, ordre conservé
    }