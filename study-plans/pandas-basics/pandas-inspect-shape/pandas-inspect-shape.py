import pandas as pd

def inspect_dataframe(data: dict) -> dict:
    """
    Returns rows, cols, columns, dtypes, and total_values in a dictionary.
    """
    df =  pd.DataFrame(data)
    row , col = df.shape
    type = df.dtypes.astype(str).to_dict()
    return {
        "rows" : row,
        "cols" : col,
        "columns": list(df.columns),
        "dtypes" : type,
        "total_values" : int(df.size),
    }
