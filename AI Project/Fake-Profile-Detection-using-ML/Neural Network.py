# coding: utf-8
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple

# Scikit-learn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score
)

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------
# 1) Data loading
# -----------------------------
def read_datasets(users_path="data/users.csv", fusers_path="data/fusers.csv") -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Reads genuine and fake users from CSV, stacks them, and returns (X, y),
    where y=0 for fake, 1 for genuine (matches your original).
    """
    if not Path(users_path).exists() or not Path(fusers_path).exists():
        raise FileNotFoundError(
            f"CSV files not found. Expected:\n  - {users_path}\n  - {fusers_path}"
        )
    genuine_users = pd.read_csv(users_path)
    fake_users = pd.read_csv(fusers_path)

    X = pd.concat([genuine_users, fake_users], ignore_index=True)
    y = np.array([1] * len(genuine_users) + [0] * len(fake_users), dtype=int)
    return X, y


# -----------------------------
# 2) Gender feature from first name
# -----------------------------
def add_gender_code(df: pd.DataFrame, name_col: str = "name") -> pd.Series:
    """
    Adds a numeric gender code inferred from first name.
    Uses 'gender-guesser' if available; otherwise defaults to 0 (unknown).
    Mapping: {'female': -2, 'mostly_female': -1, 'unknown': 0, 'andy': 0, 'mostly_male': 1, 'male': 2}
    """
    mapping = {'female': -2, 'mostly_female': -1, 'unknown': 0, 'andy': 0, 'mostly_male': 1, 'male': 2}

    try:
        import gender_guesser.detector as gender
        det = gender.Detector(case_sensitive=False)
        first_names = (
            df[name_col].fillna("").astype(str).str.strip().str.split().str[0].replace("", np.nan)
        )
        raw = first_names.apply(lambda s: det.get_gender(s) if pd.notna(s) else "unknown")
        return raw.map(mapping).astype(int)
    except Exception:
        # Fallback if library isn't installed or any error occurs
        return pd.Series(np.zeros(len(df), dtype=int), index=df.index)


# -----------------------------
# 3) Feature engineering
# -----------------------------
def build_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs the working feature frame aligned with your original columns.
    """
    # Add gender code
    X = X.copy()
    X["sex_code"] = add_gender_code(X, name_col="name")

    # Keep close to the original numeric set + 'lang' as categorical
    feature_cols_num = [
        "statuses_count", "followers_count", "friends_count",
        "favourites_count", "listed_count", "sex_code"
    ]
    feature_cols_cat = ["lang"]  # One-hot encode; better than ordinal codes

    # Create missing columns if any are absent (robustness)
    for c in feature_cols_num + feature_cols_cat:
        if c not in X.columns:
            X[c] = np.nan

    return X[feature_cols_num + feature_cols_cat]


# -----------------------------
# 4) Preprocessing pipeline
# -----------------------------
def make_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ]
    )
    return preprocessor


# -----------------------------
# 5) Keras model factory
# -----------------------------
def build_keras_model(input_dim: int, hidden_units=(64, 32), dropout=0.2) -> keras.Model:
    """
    Simple dense network for tabular binary classification.
    """
    inputs = keras.Input(shape=(input_dim,))
    x = inputs
    for h in hidden_units:
        x = layers.Dense(h, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.BatchNormalization()(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")]
    )
    return model


# -----------------------------
# 6) Plot helpers
# -----------------------------
def plot_confusion_matrix(cm, title='Confusion matrix', target_names=('Fake', 'Genuine')):
    plt.figure()
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(target_names))
    plt.xticks(tick_marks, target_names, rotation=45)
    plt.yticks(tick_marks, target_names)
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()


def plot_roc(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    print("False Positive Rate:", fpr)
    print("True Positive Rate :", tpr)
    plt.figure()
    plt.title("Receiver Operating Characteristic")
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.show()


# -----------------------------
# 7) Main training & evaluation
# -----------------------------
def main():
    # Reproducibility
    seed = 42
    np.random.seed(seed)
    tf.random.set_seed(seed)

    print("Reading datasets...")
    X_raw, y = read_datasets("data/users.csv", "data/fusers.csv")

    print("Extracting features...")
    X = build_feature_frame(X_raw)

    numeric_features = ["statuses_count", "followers_count", "friends_count",
                        "favourites_count", "listed_count", "sex_code"]
    categorical_features = ["lang"]

    preprocessor = make_preprocessor(numeric_features, categorical_features)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )

    # Fit preprocessor and transform
    print("Fitting preprocessor...")
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    input_dim = X_train_proc.shape[1]
    print(f"Input feature dimension after preprocessing: {input_dim}")

    # Build & train model
    model = build_keras_model(input_dim=input_dim, hidden_units=(64, 32), dropout=0.2)
    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, monitor="val_auc", mode="max")
    ]

    print("Training neural network...")
    history = model.fit(
        X_train_proc, y_train,
        validation_split=0.15,
        epochs=100,
        batch_size=256,
        callbacks=callbacks,
        verbose=0
    )

    # Save model
    out_path = "fake_profile_nn.keras"
    model.save(out_path)
    print(f"Saved Keras model to: {out_path}")

    # Predict
    y_prob = model.predict(X_test_proc, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"\nClassification Accuracy on Test set: {acc:.4f}")
    print(f"ROC AUC on Test set: {roc:.4f}\n")

    # Confusion matrix & report
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])  # [Fake, Genuine]
    print("Confusion matrix (rows=true, cols=pred):\n", cm)

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    print("\nNormalized confusion matrix:\n", np.round(cm_norm, 3))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Genuine"]))

    # Plots
    plot_confusion_matrix(cm, title="Confusion Matrix (Counts)", target_names=("Fake", "Genuine"))
    plot_confusion_matrix(cm_norm, title="Confusion Matrix (Normalized)", target_names=("Fake", "Genuine"))
    plot_roc(y_test, y_prob)


if __name__ == "__main__":
    main()
