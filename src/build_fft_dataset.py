import pandas as pd
from pathlib import Path


def build_fft_dataset(input_tsv: Path, output_csv: Path):
    """
    Load the Kaggle FFT dataset and save a cleaned CSV.

    Input columns (from your file):
      - Sample
      - Disease          <-- label
      - Re_1 ... Re_128
      - Im_1 ... Im_128
    """

    df = pd.read_csv(input_tsv, sep="\t")

    print("Columns:", list(df.columns)[:10], "...")
    print("Shape:", df.shape)

    # Label column is 'Disease' in your file
    if "Disease" not in df.columns:
        raise ValueError("Expected a 'Disease' column as label but didn't find it.")
    label_col = "Disease"

    # 'Sample' is just an index, not a feature
    if "Sample" in df.columns:
        df = df.drop(columns=["Sample"])

    print(f"Detected label column: {label_col}")
    print("\nLabel distribution:")
    print(df[label_col].value_counts())

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved FFT dataset to {output_csv}")

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    input_tsv = project_root / "SmartPhoneData" / "all_FFT_3_hr_conv_60_s_128_harmonics.tsv"
    output_csv = project_root / "data" / "fft_dataset.csv"

    build_fft_dataset(input_tsv, output_csv)
