# coding: utf-8
"""
Detect fake profiles in online social networks using Random Forest (modern version)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score, learning_curve
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import gender_guesser.detector as gender


# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------
def read_datasets(users_path="data/users.csv", fusers_path="data/fusers.csv"):
    """Reads genuine & fake user CSVs and returns combined frame + label vector."""
    genuine_users = pd.read_csv(users_path)
    fake_users = pd.read_csv(fusers_path)
    X = pd.concat([genuine_users, fake_users], ignore_index=True)
    y = np.array([1] * len(genuine_users) + [0] * len(fake_users))
    return X, y


# ---------------------------------------------------------------------
# 2. Predict gender from name
# ---------------------------------------------------------------------
def predict_sex(name_series):
    det = gender.Detector(case_sensitive=False)
    mapping = {'female': -2, 'mostly_female': -1, 'andy': 0,
               'unknown': 0, 'mostly_male': 1, 'male': 2}
    first_names = name_series.fillna("").astype(str).str.split().str[0]
    return first_names.apply(lambda n: mapping.get(det.get_gender(n), 0)).astype(int)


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
def plot_confusion_matrix(cm, title='Confusion matrix', target_names=('Fake', 'Genuine')):
    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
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
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="r")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.show()


def plot_learning_curve(estimator, X, y, cv=5):
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)
    )
    train_mean = train_scores.mean(axis=1)
    test_mean = test_scores.mean(axis=1)
    plt.figure()
    plt.plot(train_sizes, train_mean, 'o-', color='r', label='Training')
    plt.plot(train_sizes, test_mean, 'o-', color='g', label='Cross-validation')
    plt.xlabel("Training samples")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve (Random Forest)")
    plt.legend()
    plt.grid()
    plt.show()


# ---------------------------------------------------------------------
# 5. Train and evaluate
# ---------------------------------------------------------------------
def main():
    print("Reading datasets...")
    X_raw, y = read_datasets()

    print("Extracting features...")
    X = extract_features(X_raw)

    # Handle missing & scale
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X = sc.fit_transform(imp.fit_transform(X))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=None,
        random_state=42, oob_score=True, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    scores = cross_val_score(rf, X_train, y_train, cv=5)
    print(f"Cross-validation accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

    # Learning curve
    plot_learning_curve(rf, X_train, y_train, cv=5)

    # Predictions
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    print(f"\nAccuracy on test set: {acc:.4f}")
    print(f"ROC AUC: {roc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion matrix:\n", cm)
    plot_confusion_matrix(cm)

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    print("\nNormalized confusion matrix:\n", np.round(cm_norm, 3))
    plot_confusion_matrix(cm_norm, title="Normalized confusion matrix")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Genuine"]))

    plot_roc(y_test, y_prob)


if __name__ == "__main__":
    main()
