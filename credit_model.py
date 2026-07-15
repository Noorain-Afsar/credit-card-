from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).with_name("credit.csv")
ARTIFACTS_DIR = Path(__file__).with_name("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "best_credit_approval_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    data = pd.read_csv(data_path)
    data["Approved"] = data["Approved"].astype(int)
    return data


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    categorical_columns = features.select_dtypes(include="object").columns.tolist()
    numeric_columns = [column for column in features.columns if column not in categorical_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def get_candidate_models() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def train_models(data_path: Path = DATA_PATH) -> dict[str, object]:
    dataset = load_dataset(data_path)
    features = dataset.drop(columns="Approved")
    target = dataset["Approved"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    ARTIFACTS_DIR.mkdir(exist_ok=True)

    metrics: list[dict[str, object]] = []
    best_name = ""
    best_accuracy = -1.0
    best_pipeline: Pipeline | None = None

    for model_name, estimator in get_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(x_train)),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)

        metrics.append(
            {
                "Model": model_name,
                "Accuracy": round(float(accuracy), 4),
            }
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_name = model_name
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No model was trained.")

    payload = {
        "best_model_name": best_name,
        "best_model_accuracy": round(float(best_accuracy), 4),
        "metrics": metrics,
        "feature_columns": features.columns.tolist(),
    }

    joblib.dump(best_pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def ensure_artifacts(data_path: Path = DATA_PATH) -> dict[str, object]:
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return train_models(data_path)


def load_model() -> Pipeline:
    ensure_artifacts()
    return joblib.load(MODEL_PATH)


def predict_approval(input_row: dict[str, object]) -> dict[str, object]:
    model = load_model()
    input_frame = pd.DataFrame([input_row])
    prediction = int(model.predict(input_frame)[0])
    probability = float(model.predict_proba(input_frame)[0][1])
    return {
        "prediction": prediction,
        "probability": probability,
        "label": "Approved" if prediction == 1 else "Rejected",
    }


if __name__ == "__main__":
    results = train_models()
    print(json.dumps(results, indent=2))