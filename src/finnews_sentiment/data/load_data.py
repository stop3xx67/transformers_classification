import pandas as pd


def load_dataset(
        load_path: str,
        encoding: str = 'utf-8',
        header: str | int | None = 'infer',
        names=None
        ) -> pd.DataFrame:
    try:
        df = pd.read_csv(
            load_path,
            encoding=encoding,
            header=header,
            names=names
            )
        return df

    except FileNotFoundError:
        raise FileNotFoundError("File not found. Please check the path")
