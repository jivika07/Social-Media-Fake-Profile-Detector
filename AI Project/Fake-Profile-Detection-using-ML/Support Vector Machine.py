# coding: utf-8
"""
Detect fake profiles in online social networks using Support Vector Machine (Modern Python 3)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score
)
from sklearn.svm import SVC
import gender_guesser.detector as gender


# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------
def read_datasets(users_path="data/users.csv", fusers_path="data/fusers.csv"):
    genuine = pd.read_csv(users_path)
    fake = pd.read_csv(fusers_path)
    X = pd.concat([genuine, fake], ignore_index=True)
    y = np.array([1] * len(genuine) + [0] * len(fake))
    return X, y


# ---------------------------------------------------------------------
# 2. Predict gender from name
# ---------------------------------------------------------------------
def predict_sex(name_series):
    det = gender.Detector(case_sensitive=False)
    mapping = {'female': -2, 'mostly_female': -1, 'andy': 0,
               'unknown': 0, 'mostly_male': 1, 'male': 2}
    first = name_series.fillna("").astype(str).str.split().str[0]
    return first.apply(lambda n: mapping.get(det.get_gender(n), 0)).astype(int)


# ---------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------
def extract_features(df):
    df = df.copy()
    df["sex_code"] = predict_sex(df["name"])
    df["lang_code"] = df["lang"].astype("category").cat.codes
    cols = ["statuses_count", "followers_count", "friends_count",
            "favourites_count", "listed_count", "sex_code", "lang_code"]
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    return df[cols]


# ---------------------------------------------------------------------
# 4. Plot helpers
# ---------------------------------------------------------------------
def plot_confusion_matrix(cm, title="Confusion Matrix", target_names=("Fake", "Genuine")):
    plt.figure()
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(target_names))
    plt.xticks(tick_marks, target_names, rotation=45)
    plt.yticks(tick_marks, target_names)
    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.show()


def plot_learning_curve(estimator, X, y, cv=5):
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)
    )
    plt.figure()
    plt.plot(train_sizes, train_scores.mean(axis=1), "o-", color="r", label="Training")
    plt.plot(train_sizes, test_scores.mean(axis=1), "o-", color="g", label="Cross-validation")
    plt.xlabel("Training samples")
    plt.ylabel("Score")
    plt.title("Learning Curve (SVM)")
    plt.legend()
    plt.grid()
    plt.show()


def plot_roc(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    print("False Positive Rate:", fpr)
    print("True Positive Rate :", tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.show()


# ---------------------------------------------------------------------
# 5. Train and evaluate SVM
# ---------------------------------------------------------------------
def main():
    print("Reading datasets...")
    X_raw, y = read_datasets()

    print("Extracting features...")
    X = extract_features(X_raw)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X = sc.fit_transform(imp.fit_transform(X))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Tuning and training SVM...")
    param_grid = {"C": np.logspace(-2, 3, 6), "gamma": np.logspace(-2, 3, 6)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    base_svm = SVC(kernel="rbf", probability=True)
    grid = GridSearchCV(base_svm, param_grid, cv=cv, n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)

    best_svm = grid.best_estimator_
    print("Best SVM parameters:", grid.best_params_)

    scores = cross_val_score(best_svm, X_train, y_train, cv=cv)
    print(f"Cross-validation accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

    plot_learning_curve(best_svm, X_train, y_train, cv=5)

    y_pred = best_svm.predict(X_test)
    y_prob = best_svm.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    print(f"\nAccuracy on Test set: {acc:.4f}")
    print(f"ROC AUC: {roc:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion matrix:\n", cm)
    plot_confusion_matrix(cm)

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    print("\nNormalized confusion matrix:\n", np.round(cm_norm, 3))
    plot_confusion_matrix(cm_norm, title="Normalized Confusion Matrix")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Genuine"]))

    plot_roc(y_test, y_prob)


if __name__ == "__main__":
    main()
