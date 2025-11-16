import joblib
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


def load_fft_dataset(csv_path: Path):
    df = pd.read_csv(csv_path)

    if "Disease" not in df.columns:
        raise ValueError("Expected 'Disease' column as label.")
    label_col = "Disease"

    X = df.drop(columns=[label_col])
    y = df[label_col]

    return X, y, df


def train_fft_model(X, y, model_path: Path):
    # ------------------ train / test split ------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ------------------ scaling ------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ------------------ classifier ------------------
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )

    # ----- cross-validated metrics on ALL data -----
    X_all_scaled = scaler.fit_transform(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(clf, X_all_scaled, y, cv=cv)

    print("=== FFT dataset: 5-fold cross-validated metrics ===")
    print(classification_report(y, y_pred_cv, zero_division=0))
    print("Confusion matrix (CV):")
    print(confusion_matrix(y, y_pred_cv))

    # ----- final train & test split metrics -----
    clf.fit(X_train_scaled, y_train)
    y_pred_test = clf.predict(X_test_scaled)

    print("\n=== FFT dataset: hold-out test metrics ===")
    print(classification_report(y_test, y_pred_test, zero_division=0))
    print("Confusion matrix (test):")
    print(confusion_matrix(y_test, y_pred_test))

    # save model + scaler
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler}, model_path)
    print(f"\nSaved FFT RF model to {model_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    dataset_csv = project_root / "data" / "fft_dataset.csv"
    model_path = project_root / "models" / "fft_rf.joblib"

    if not dataset_csv.exists():
        raise FileNotFoundError(
            f"{dataset_csv} not found. Run 'python -m src.build_fft_dataset' first."
        )

    X, y, df = load_fft_dataset(dataset_csv)
    train_fft_model(X, y, model_path)
