import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "ml" / "data.csv"
SCALER_PATH = ROOT / "ml" / "scaler.json"
ASSETS_DIR = ROOT / "app" / "src" / "main" / "assets"
MODEL_PATH = ASSETS_DIR / "diagnosis_model.tflite"
FEATURES = ["age", "fever_temp", "headache", "fatigue", "chills"]
TARGET = "diagnosis"


def create_synthetic_data(path: Path, rows: int = 500) -> None:
    rng = np.random.default_rng(42)
    ages = rng.integers(1, 86, size=rows)
    has_fever = rng.random(rows) < 0.32
    fever_temps = np.where(
        has_fever,
        rng.normal(38.1, 0.65, size=rows),
        rng.normal(37.0, 0.38, size=rows),
    )
    fever_temps = np.clip(fever_temps, 35.5, 41.0)

    symptom_probability = np.clip(0.15 + (fever_temps - 36.5) * 0.18, 0.10, 0.80)
    symptoms = (rng.random((rows, 3)) < symptom_probability[:, None]).astype(int)
    risk_score = (
        1.15 * (fever_temps - 37.4)
        + 0.32 * symptoms.sum(axis=1)
        + 0.004 * (ages - 35)
    )
    diagnoses = (risk_score >= 0.95).astype(int)

    dataset = pd.DataFrame(
        {
            "age": ages,
            "fever_temp": np.round(fever_temps, 1),
            "headache": symptoms[:, 0],
            "fatigue": symptoms[:, 1],
            "chills": symptoms[:, 2],
            "diagnosis": diagnoses,
        }
    )
    dataset.to_csv(path, index=False)
    print(f"Generated {rows} synthetic training rows in {path}")


def main() -> None:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATA_PATH.write_text(",".join(FEATURES + [TARGET]) + "\n", encoding="utf-8")

    data = pd.read_csv(DATA_PATH)
    if data.empty:
        create_synthetic_data(DATA_PATH)
        data = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    data = data[required_columns].apply(pd.to_numeric, errors="raise")
    values = data.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains missing or non-finite values.")

    labels = data[TARGET].to_numpy(dtype=np.int32)
    if not np.isin(labels, [0, 1]).all() or np.unique(labels).size != 2:
        raise ValueError("diagnosis must contain both binary labels 0 and 1.")

    features = data[FEATURES].to_numpy(dtype=np.float32)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)

    scaler_data = {
        "features": FEATURES,
        "mean": scaler.mean_.tolist(),
        "std": scaler.scale_.tolist(),
    }
    SCALER_PATH.write_text(json.dumps(scaler_data, indent=2) + "\n", encoding="utf-8")

    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(32, activation="relu", input_shape=(len(FEATURES),)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(x_train_scaled, y_train, epochs=30, verbose=0)

    _, test_accuracy = model.evaluate(x_test_scaled, y_test, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    if test_accuracy <= 0.80:
        raise RuntimeError(
            f"Test accuracy {test_accuracy:.4f} did not exceed the required 0.80."
        )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    MODEL_PATH.write_bytes(converter.convert())
    shutil.copyfile(SCALER_PATH, ASSETS_DIR / "scaler.json")
    print(f"Saved TensorFlow Lite model to {MODEL_PATH}")
    print(f"Saved scaler parameters to {SCALER_PATH} and app assets")


if __name__ == "__main__":
    main()
