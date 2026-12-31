
import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(file_path):
    """Load the house price dataset."""

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    return df


def explore_dataset(df):
    """Display basic dataset information."""

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nDataset information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe())


def clean_dataset(df):
    """Remove duplicate rows and missing target values."""

    df = df.drop_duplicates().copy()

    df = df.dropna(subset=["House Price"])

    return df


def split_dataset(df):
    """Separate independent and dependent variables."""

    X = df.drop(columns=["House Price"])
    y = df["House Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    return X, y, X_train, X_test, y_train, y_test
