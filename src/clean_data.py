import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "G023_MP015" / "data"
OUTPUT_DIR = BASE_DIR / "data" / "cleaned"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_dataset(file_name):
    print(f"\nCleaning {file_name}...")

    df = pd.read_csv(DATA_DIR / file_name)
    original_rows = len(df)

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # Replace invalid discount sentinel
    df["discount_pct"] = df["discount_pct"].replace(9999, float("nan"))

    # Standardize shop type
    df["shop_type"] = (
        df["shop_type"]
        .str.strip()
        .str.lower()
        .replace({
            "ind.": "independent",
            "hos.": "hospital_store",
            "hospital store": "hospital_store",
            "cha.": "chain"
        })
    )

    # Handle known stuck sensor period in training data
    if file_name == "train.csv":
        mask = (
            (df["date"] >= "2026-03-04")
            & (df["date"] <= "2026-03-17")
            & (df["flu_cases_reported"] == 117)
        )
        df.loc[mask, "flu_cases_reported"] = float("nan")

    output_file = OUTPUT_DIR / file_name
    df.to_csv(output_file, index=False)

    print("Original rows:", original_rows)
    print("Cleaned rows:", len(df))
    print("Duplicates removed:", original_rows - len(df))
    print("Saved:", output_file)


clean_dataset("train.csv")
clean_dataset("later.csv")
clean_dataset("holdout_features.csv")

print("\nAll datasets cleaned successfully!")

