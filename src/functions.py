from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# I have barely sorted any of this

SEED = 42

columns = [
    "age", "workclass", "fnlwgt", "education",
    "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country",
    "income"
]

def load_adult_data():
    data_path = Path.cwd() / "adult" / "adult.data"

    df = pd.read_csv(
        data_path,
        names=columns,
        skipinitialspace=True,
        na_values="?"
    )

    return df

def preprocess_data(data):
    #as asked in the project pdf we binarise age, we choose 40 approximatively for now
    data["age"] = (data["age"] >= 40).astype(int)

    #we want a binary classifier on income so we also binarise income
    data["income"] = (data["income"] == ">50K").astype(int)

    #features 
    X = data.drop(columns=["income"])
    #target
    y = data["income"]

    return X, y

def split_80_10_10(X, y):
    """Same split as in base.ipynb: 80% train, 10% validation, 10% test (stratified on y)."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=SEED,
        stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

#######################

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

def get_transformers(X):
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["str", "object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), categorical_features)
    ])

    return numeric_features, categorical_features, preprocessor

def get_classifier(preprocessor):
    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=SEED
        ))
    ])

###########################

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix
)
import matplotlib.pyplot as plt


def evaluate_classifier(model, X, y, name="Classifier"):
    y_pred = model.predict(X)

    # Classification metrics
    print(f"\n===== {name} =====")
    print(f"Accuracy: {accuracy_score(y, y_pred):.4f}")
    print(classification_report(y, y_pred, zero_division=0))

    #confusion matrix to get tp tn fp fn
    ConfusionMatrixDisplay.from_predictions(
        y,
        y_pred,
        labels=[0, 1],
        display_labels=["<=50K", ">50K"],
        cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.show()

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    total = tn + fp + fn + tp

    print(f"True Positives:  {tp} ({tp / total * 100:.2f}%)")
    print(f"True Negatives:  {tn} ({tn / total * 100:.2f}%)")
    print(f"False Positives: {fp} ({fp / total * 100:.2f}%)")
    print(f"False Negatives: {fn} ({fn / total * 100:.2f}%)")

    print("\n--- Classification Rates ---")
    print(f"TPR (Recall): {tp / (tp + fn) * 100:.2f}%")
    print(f"TNR:          {tn / (tn + fp) * 100:.2f}%")
    print(f"FPR:          {fp / (fp + tn) * 100:.2f}%")
    print(f"FNR:          {fn / (fn + tp) * 100:.2f}%")