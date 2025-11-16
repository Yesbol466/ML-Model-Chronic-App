import joblib
import pandas as pd
from pathlib import Path

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "casbp_rf.joblib"
    dataset_csv = project_root / "data" / "casbp_dataset.csv"

    bundle = joblib.load(model_path)
    clf = bundle["model"]
    scaler = bundle["scaler"]

    df = pd.read_csv(dataset_csv)

    feature_cols = [
        "age",
        "gender",
        "bmi",
        "ppw_mean",
        "ppw_std",
        "ppw_min",
        "ppw_max",
    ]

    sample = df.iloc[0]  # first patient/session
    X_sample = sample[feature_cols].to_frame().T

    X_scaled = scaler.transform(X_sample)
    pred = clf.predict(X_scaled)[0]

    print("Sample features:")
    print(X_sample)
    print(f"\nPredicted high BP label: {pred} (1 = high, 0 = normal)")
