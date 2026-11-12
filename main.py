"""
ML-based drip irrigation: predicts whether a field needs irrigation.

A logistic regression model is trained on sensor readings (soil moisture,
soil temperature, air temperature and humidity) to predict the
Irrigation(Y/N) label recorded in the 2019-2020 field datasheet.

Usage:
    python main.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Project_datasheet_2019-2020.xlsx"
MODEL_DIR = BASE_DIR / "models"

TARGET = "Irrigation(Y/N)"
FEATURES = ["Soil Moisture", "Soil Temperature", "Temperature", "Humidity"]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the datasheet, drop stray unnamed columns and coerce types."""
    df = pd.read_excel(path)
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]

    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(subset=FEATURES + [TARGET])


def train(df: pd.DataFrame):
    """Split, scale and fit the model. Returns (model, scaler, X_test_scaled, y_test)."""
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=300)
    model.fit(X_train_scaled, y_train)

    return model, scaler, X_test_scaled, y_test


def evaluate(model, X_test_scaled, y_test) -> None:
    """Print accuracy and a per-class classification report."""
    y_pred = model.predict(X_test_scaled)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))


def predict_one(model, scaler, reading: list[float]):
    """Predict for a single reading ordered as FEATURES.

    Returns the predicted label and the class probabilities
    [no irrigation, irrigation].
    """
    sample = pd.DataFrame([reading], columns=FEATURES)
    sample_scaled = scaler.transform(sample)
    label = model.predict(sample_scaled)[0]
    proba = model.predict_proba(sample_scaled)[0]
    return label, proba


def save_artifacts(model, scaler, model_dir: Path = MODEL_DIR) -> None:
    """Persist the trained model and scaler for later inference."""
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "irrigation_model.pkl")
    joblib.dump(scaler, model_dir / "scaler.pkl")


def main() -> None:
    df = load_data()
    model, scaler, X_test_scaled, y_test = train(df)
    print("Model trained successfully")

    evaluate(model, X_test_scaled, y_test)

    # Example reading: soil moisture 120, soil temp 24, air temp 33, humidity 45
    label, proba = predict_one(model, scaler, [120, 24, 33, 45])
    print("Prediction:", label)
    print("Probability [no irrigation, irrigation]:", proba)

    save_artifacts(model, scaler)
    print(f"Saved model and scaler to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
