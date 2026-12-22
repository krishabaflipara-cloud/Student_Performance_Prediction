"""
ML-Based Student Performance Prediction System
----------------------------------------------
Training script for the Scikit-learn Linear Regression model.

Responsibilities:
1. Ensure the synthetic student dataset (`student_performance.csv`) exists
   (or regenerate it when `--regenerate` is passed).
2. Audit the dataset for missing values, duplicates, and out-of-range records.
3. Split data into training and testing sets BEFORE fitting preprocessing
   (strict featurization ordering to prevent data leakage).
4. Build and train a Scikit-learn Pipeline (ColumnTransformer + LinearRegression).
5. Evaluate against a naive mean baseline using MAE, MSE, RMSE, R2 Score,
   and 5-fold cross-validation.
6. Save the trained pipeline to `student_model.pkl` using Joblib.

Note: `student_performance.csv` contains SYNTHETIC SAMPLE DATA generated for
educational and demonstration purposes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Use relative paths anchored to this script so the project runs on any machine.
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance.csv"
MODEL_PATH = BASE_DIR / "student_model.pkl"

TARGET_COLUMN = "final_exam_marks"
NUMERIC_FEATURES = [
    "age",
    "study_hours_per_day",
    "attendance_percentage",
    "previous_exam_marks",
    "assignment_completion_percentage",
    "sleep_hours",
]
CATEGORICAL_FEATURES = [
    "gender",
    "internet_access",
    "extracurricular_activities",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.20

MALE_FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
    "Krishna", "Ishaan", "Rohan", "Karthik", "Pranav", "Siddharth", "Nikhil",
    "Rahul", "Harsh", "Yash", "Manish", "Deepak", "Suresh", "Vikram",
    "Gaurav", "Akash", "Rajesh", "Mohit", "Varun",
]

FEMALE_FIRST_NAMES = [
    "Ananya", "Diya", "Aadhya", "Saanvi", "Myra", "Kavya", "Isha", "Meera",
    "Pooja", "Priya", "Sneha", "Neha", "Riya", "Tanvi", "Shruti", "Divya",
    "Nandini", "Bhavna", "Swati", "Komal", "Aarti", "Ritika", "Kiran",
]

NEUTRAL_FIRST_NAMES = ["Kiran", "Aarya", "Dev", "Samar", "Ritu", "Noor", "Alex", "Harsh"]

LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Patel", "Kumar", "Singh", "Reddy", "Nair",
    "Iyer", "Joshi", "Mehta", "Desai", "Kulkarni", "Rao", "Pillai", "Chauhan",
    "Yadav", "Mishra", "Pandey", "Tiwari", "Agarwal", "Bansal", "Malhotra",
    "Kapoor", "Menon", "Das", "Bose", "Ghosh", "Choudhary", "Thakur",
]


def categorize_performance(marks: float) -> str:
    """Map exam marks (0-100) to a student performance category."""
    if marks >= 80:
        return "Excellent"
    if marks >= 60:
        return "Good"
    if marks >= 40:
        return "Average"
    return "Poor"


def generate_synthetic_dataset(
    n_samples: int = 600,
    seed: int = RANDOM_STATE,
    output_path: Path = DATA_PATH,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic dataset of college student records.

    All values are computer-generated (synthetic sample data) and designed to
    reflect plausible academic relationships without baking in gender bias.
    """
    rng = np.random.default_rng(seed)

    student_ids = [f"STU{i:03d}" for i in range(1, n_samples + 1)]
    age = rng.integers(18, 25, size=n_samples)
    gender = rng.choice(["Male", "Female", "Other"], size=n_samples, p=[0.50, 0.46, 0.04])

    names = []
    for g in gender:
        if g == "Male":
            first = rng.choice(MALE_FIRST_NAMES)
        elif g == "Female":
            first = rng.choice(FEMALE_FIRST_NAMES)
        else:
            first = rng.choice(NEUTRAL_FIRST_NAMES)
        names.append(f"{first} {rng.choice(LAST_NAMES)}")

    # Create a latent academic consistency factor so features correlate realistically.
    ability = rng.normal(loc=0.0, scale=1.0, size=n_samples)

    study_hours = np.clip(rng.normal(4.2 + 1.3 * ability, 1.3), 0.5, 10.0)
    attendance = np.clip(rng.normal(76.0 + 11.0 * ability, 10.5), 35.0, 100.0)
    previous_marks = np.clip(rng.normal(63.0 + 13.5 * ability, 10.0), 20.0, 98.0)
    assignment_completion = np.clip(rng.normal(72.0 + 13.0 * ability, 12.0), 20.0, 100.0)
    sleep_hours = np.clip(rng.normal(6.8 + 0.3 * ability, 1.1), 4.0, 9.5)

    internet_access = rng.choice(["Yes", "No"], size=n_samples, p=[0.82, 0.18])
    extracurricular = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])

    # Realistic linear signal + small Gaussian noise (no gender bias).
    internet_bonus = np.where(internet_access == "Yes", 2.8, 0.0)
    extra_bonus = np.where(extracurricular == "Yes", 1.2, 0.0)
    noise = rng.normal(0.0, 4.2, size=n_samples)

    raw_marks = (
        -6.5
        + 0.42 * previous_marks
        + 2.75 * study_hours
        + 0.21 * attendance
        + 0.18 * assignment_completion
        + 1.05 * sleep_hours
        + internet_bonus
        + extra_bonus
        + noise
    )
    final_marks = np.clip(raw_marks, 12.0, 100.0)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "student_name": names,
            "age": age.astype(int),
            "gender": gender,
            "study_hours_per_day": np.round(study_hours, 1),
            "attendance_percentage": np.round(attendance, 1),
            "previous_exam_marks": np.round(previous_marks, 1),
            "assignment_completion_percentage": np.round(assignment_completion, 1),
            "sleep_hours": np.round(sleep_hours, 1),
            "internet_access": internet_access,
            "extracurricular_activities": extracurricular,
            TARGET_COLUMN: np.round(final_marks, 1),
        }
    )
    df["performance_category"] = df[TARGET_COLUMN].apply(categorize_performance)

    df.to_csv(output_path, index=False)
    return df


def load_and_audit_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the CSV dataset and report basic data quality checks."""
    df = pd.read_csv(data_path)

    print("=== Dataset Audit ===")
    print(f"Dataset path : {data_path.name}")
    print(f"Rows, Columns: {df.shape[0]}, {df.shape[1]}")

    missing_counts = df.isna().sum()
    total_missing = int(missing_counts.sum())
    print(f"Missing cells: {total_missing}")
    if total_missing > 0:
        print(missing_counts[missing_counts > 0].to_string())

    duplicate_rows = int(df.duplicated().sum())
    print(f"Duplicate rows: {duplicate_rows}")
    if duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Check target availability and valid mark range (0-100).
    missing_target = int(df[TARGET_COLUMN].isna().sum())
    print(f"Rows missing target ({TARGET_COLUMN}): {missing_target}")
    if missing_target > 0:
        df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    invalid_marks = int(((df[TARGET_COLUMN] < 0) | (df[TARGET_COLUMN] > 100)).sum())
    print(f"Out-of-range target rows: {invalid_marks}")
    if invalid_marks > 0:
        df = df[(df[TARGET_COLUMN] >= 0) & (df[TARGET_COLUMN] <= 100)].reset_index(drop=True)

    print("\nPerformance category distribution:")
    print(df["performance_category"].value_counts().to_string())
    return df


def build_pipeline() -> Pipeline:
    """Build preprocessing + Linear Regression pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression evaluation metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def split_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset strictly into training and testing sets."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def train_and_save_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    regenerate_data: bool = False,
    n_samples: int = 600,
) -> tuple[Pipeline, dict[str, float]]:
    """Generate/load data, train Linear Regression pipeline, evaluate, and save."""
    if regenerate_data or not data_path.exists():
        print(f"Generating synthetic dataset ({n_samples} records) -> {data_path.name}")
        generate_synthetic_dataset(n_samples=n_samples, output_path=data_path)

    df = load_and_audit_dataset(data_path)

    # Strict featurization ordering: split BEFORE fitting imputer/scaler/encoder.
    X_train, X_test, y_train, y_test = split_dataset(df)

    # 1. Naive baseline (always predicts training mean)
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_metrics = compute_metrics(y_test, baseline.predict(X_test))

    # 2. Main model: Preprocessing + Linear Regression
    model = build_pipeline()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_metrics(y_train, y_train_pred)
    test_metrics = compute_metrics(y_test, y_test_pred)

    # 3. 5-fold cross-validation on training set only
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_r2 = cross_val_score(build_pipeline(), X_train, y_train, cv=cv, scoring="r2")
    cv_rmse = -cross_val_score(
        build_pipeline(), X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    )

    print("\n=== Model Evaluation (Held-out Test Set: 20%) ===")
    print(f"Split sizes -> Train: {len(X_train)}, Test: {len(X_test)}")
    print("\nNaive Baseline (Mean Predictor):")
    print(
        f"  MAE: {baseline_metrics['MAE']:.2f} | MSE: {baseline_metrics['MSE']:.2f} | "
        f"RMSE: {baseline_metrics['RMSE']:.2f} | R2: {baseline_metrics['R2']:.4f}"
    )
    print("\nLinear Regression (Train Set):")
    print(
        f"  MAE: {train_metrics['MAE']:.2f} | MSE: {train_metrics['MSE']:.2f} | "
        f"RMSE: {train_metrics['RMSE']:.2f} | R2: {train_metrics['R2']:.4f}"
    )
    print("\nLinear Regression (Test Set):")
    print(
        f"  MAE: {test_metrics['MAE']:.2f} | MSE: {test_metrics['MSE']:.2f} | "
        f"RMSE: {test_metrics['RMSE']:.2f} | R2: {test_metrics['R2']:.4f}"
    )
    print("\n5-Fold Cross-Validation (Train Set):")
    print(f"  Mean R2  : {cv_r2.mean():.4f} (+/- {cv_r2.std():.4f})")
    print(f"  Mean RMSE: {cv_rmse.mean():.2f} (+/- {cv_rmse.std():.2f})")

    # Inspect standardized feature coefficients
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    coef_df = pd.DataFrame(
        {"feature": feature_names, "coefficient": regressor.coef_}
    ).sort_values(by="coefficient", key=np.abs, ascending=False)
    print("\nTop Learned Feature Coefficients (Standardized Numeric / One-Hot):")
    print(coef_df.to_string(index=False))

    joblib.dump(model, model_path)
    print(f"\nSaved trained model pipeline -> {model_path.name}")
    return model, test_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Linear Regression model for Student Performance Prediction."
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate student_performance.csv with fresh synthetic records.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=600,
        help="Number of synthetic student records to generate (default: 600).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_save_model(regenerate_data=args.regenerate, n_samples=args.samples)
