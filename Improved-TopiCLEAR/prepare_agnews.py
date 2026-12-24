from pathlib import Path
import pandas as pd

# Directories setup
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = INPUT_DIR / "agnews"
OUTPUT_FILE = OUTPUT_DIR / "agnews.csv"

def process_and_combine():
    # Ensure the output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files_to_combine = ["train_agnews.csv", "test_agnews.csv"]
    all_data = []

    for file_name in files_to_combine:
        file_path = INPUT_DIR / file_name

        if not file_path.exists():
            print(f"Warning: {file_name} not found in {INPUT_DIR}. Skipping...")
            continue

        # Read CSV file (assuming no header)
        df = pd.read_csv(file_path, header=None, encoding="utf-8")

        # Create DataFrame with 'text' and 'label' columns
        # Column 0 is label, Column 1 is title
        cleaned_df = pd.DataFrame({
            "text": df.iloc[:, 1].fillna("").astype(str).str.strip(),
            "label": pd.to_numeric(df.iloc[:, 0], errors="coerce")
        })

        # Remove invalid rows (missing labels or empty text)
        cleaned_df = cleaned_df.dropna(subset=["label"])
        cleaned_df = cleaned_df[cleaned_df["text"] != ""]
        cleaned_df["label"] = cleaned_df["label"].astype(int)

        all_data.append(cleaned_df)
        print(f"Processed {file_name}: {len(cleaned_df):,} rows.")

    # Combine all data
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        combined_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
        print(f"\nSuccessfully created combined file at: {OUTPUT_FILE}")
        print(f"Total rows in combined file: {len(combined_df):,}")
    else:
        print("No files were processed. Please check if train_agnews.csv and test_agnews.csv exist.")

if __name__ == "__main__":
    process_and_combine()
