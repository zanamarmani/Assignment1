import pandas as pd

def load_bank(path: str = "data/bank.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

if __name__ == "__main__":
    df = load_bank()
    print(df.head())
    print(df.info())
