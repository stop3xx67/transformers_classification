import pandas as pd


def load_dataset(load_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(
            load_path,
            encoding='latin-1',
            header=None,
            names=['sentiment', 'text']
            )
        
        return df

    except FileNotFoundError:
        raise FileNotFoundError("File not found. Please check the load_path")
