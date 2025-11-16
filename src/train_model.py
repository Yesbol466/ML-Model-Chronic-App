import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.exceptions import UndefinedMetricWarning
import warnings


def load_dataset(csv_path: Path):
    df = pd.read_csv(csv_path)

    feature_cols = [
        "age",
        "gender",
        "bmi",
        "ppw_mean",
        "ppw_std",
        "ppw_min",
        "ppw_max",
    ]
    X = df[feature_cols]
    y = df["label_high_bp"]

    return X, y, df


def train_model(X, y, model_path: Path):
    # ---------------------------------------------------------
    # 1) Train / test split
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---------------------------------------------------------
    # 2) Scale numeric features
    # ---------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------------------------------------------------------
    # 3) Classifier
    # ---------------------------------------------------------
    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)

    # ---------------------------------------------------------
    # 4) Metrics
    #    zero_division=0 avoids the UndefinedMetricWarning
    # ---------------------------------------------------------

    print("=== Classification report ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("=== Confusion matrix ===")
    print(confusion_matrix(y_test, y_pred))

    # ---------------------------------------------------------
    # 5) Save model + scaler
    # ---------------------------------------------------------
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler}, model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]

    dataset_csv = project_root / "data" / "casbp_dataset.csv"
    model_path = project_root / "models" / "casbp_rf.joblib"

    if not dataset_csv.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_csv}. "
            "Run 'python -m src.build_dataset' first."
        )

    X, y, df = load_dataset(dataset_csv)
    train_model(X, y, model_path)
