
# ResearchScope AI
# File: src/data_inspection.py
# Purpose: Inspect the original research paper dataset.

from pathlib import Path
import pandas as pd

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Original dataset folder
RAW_FOLDER = PROJECT_ROOT / "dataset" / "raw"


# 1. Find the original dataset
def load_dataset():

    csv_files = list(RAW_FOLDER.glob("*.csv"))
    parquet_files = list(RAW_FOLDER.glob("*.parquet"))

    files = csv_files + parquet_files

    if not files:
        raise FileNotFoundError(
            "No CSV or Parquet dataset found in dataset/raw/"
        )

    if len(files) > 1:
        raise ValueError(
            "Multiple datasets found. Select the correct dataset."
        )

    file_path = files[0]

    # Load CSV or Parquet
    if file_path.suffix == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_parquet(file_path)

    print("\nDataset loaded successfully!")
    print("File:", file_path.name)

    return df


# 2. Show dataset information
def inspect_dataset(df):

    print("\n========== DATASET OVERVIEW ==========")

    print("Shape:", df.shape)
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== FIRST 5 ROWS ==========")
    print(df.head())


# 3. Check missing values
def check_missing_values(df):

    print("\n========== MISSING VALUES ==========")

    missing = df.isnull().sum()

    print(missing)
    print("\nTotal missing values:", missing.sum())


# 4. Check duplicate records
def check_duplicates(df):

    print("\n========== DUPLICATES ==========")

    duplicates = df.duplicated().sum()

    print("Duplicate rows:", duplicates)


# 5. Check research categories
def check_categories(df):

    print("\n========== CATEGORY DISTRIBUTION ==========")

    target_column = None

    # Find the actual target column
    for column in ["label", "primary_category"]:
        if column in df.columns:
            target_column = column
            break

    if target_column is None:
        print("No target column found.")
        return

    print("Target column:", target_column)
    print(df[target_column].value_counts())

    print("\nNumber of categories:", df[target_column].nunique())


# 6. Check text length
def check_text_length(df):

    print("\n========== TEXT LENGTH ==========")

    if "title" in df.columns:
        print("\nTitle length:")
        print(df["title"].fillna("").str.len().describe())

    if "abstract" in df.columns:
        print("\nAbstract length:")
        print(df["abstract"].fillna("").str.len().describe())


# 7. Run all inspection steps
def main():

    df = load_dataset()

    inspect_dataset(df)
    check_missing_values(df)
    check_duplicates(df)
    check_categories(df)
    check_text_length(df)

    print("\nDataset inspection completed!")


if __name__ == "__main__":
    main()
