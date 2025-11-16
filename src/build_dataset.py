import pandas as pd
from pathlib import Path

def build_casbp_dataset(
    casbp_root: Path,
    output_csv: Path,
    bp_threshold_sbp: int = 130,
    bp_threshold_dbp: int = 80,
):
    """
    Build a dataset from CAS-BP sample folders.

    Each measurement (e.g. BA2001_1_3) becomes one row with:
      - age, gender
      - basic PPW statistics
      - binary label: 1 = high BP, 0 = normal
    """

    rows = []

    for subject_folder in casbp_root.glob("BA*"):
        if not subject_folder.is_dir():
            continue

        for session_folder in subject_folder.glob("*"):
            if not session_folder.is_dir():
                continue

            desc_file = session_folder / "desc.csv"
            ppw_file = session_folder / "ppw.csv"

            if not desc_file.exists() or not ppw_file.exists():
                continue

            # --- Load desc.csv (metadata + BP values) ---
            desc = pd.read_csv(desc_file)

            # Safety: handle single-row desc
            age = int(desc["age"].iloc[0])
            gender_str = str(desc["gender"].iloc[0]).lower()
            height = float(desc["hight"].iloc[0])   # note: typo 'hight'
            weight = float(desc["weight"].iloc[0])
            sbp_pre = float(desc["sbppre"].iloc[0])
            dbp_pre = float(desc["dbppre"].iloc[0])

            # --- Define label: high BP vs normal ---
            label = 1 if (sbp_pre >= bp_threshold_sbp or dbp_pre >= bp_threshold_dbp) else 0

            # --- Load ppw.csv (pulse wave features) ---
            ppw = pd.read_csv(ppw_file)

            # compute basic PPW statistics
            ppw_mean = ppw["PPW"].mean()
            ppw_std = ppw["PPW"].std()
            ppw_min = ppw["PPW"].min()
            ppw_max = ppw["PPW"].max()

            # numeric gender (0 = female, 1 = male, else 2)
            if gender_str.startswith("m"):
                gender = 1
            elif gender_str.startswith("f"):
                gender = 0
            else:
                gender = 2

            # simple BMI
            bmi = weight / ((height / 100.0) ** 2)

            row = {
                "subject": subject_folder.name,
                "session": session_folder.name,
                "age": age,
                "gender": gender,
                "height_cm": height,
                "weight_kg": weight,
                "bmi": bmi,
                "sbp_pre": sbp_pre,
                "dbp_pre": dbp_pre,
                "ppw_mean": ppw_mean,
                "ppw_std": ppw_std,
                "ppw_min": ppw_min,
                "ppw_max": ppw_max,
                "label_high_bp": label,
            }

            rows.append(row)

    if not rows:
        raise RuntimeError("No valid sessions found in CAS-BP root folder.")

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved dataset with {len(df)} samples to {output_csv}")

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]  # go up from src to project root
    casbp_root = project_root / "casbp_sample"
    output_csv = project_root / "data" / "casbp_dataset.csv"

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df = build_casbp_dataset(casbp_root, output_csv)

    print(df.head())
