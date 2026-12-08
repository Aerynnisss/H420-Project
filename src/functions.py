from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# I have barely sorted any of this

SEED = 42

data_path = Path.cwd() / "adult" / "adult.data"

columns = [
    "age", "workclass", "fnlwgt", "education",
    "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country",
    "income"
]

def load_adult_data():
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


#############################
#          Fairness         #
#############################
    
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.metrics import MetricFrame, true_positive_rate

def protected_groups(X):
    #returns a dataframe with the two protected attributes as readable labels
    return pd.DataFrame({
        "sex": X["sex"],
        "age": X["age"].map({0: "<40", 1: ">=40"})
    }, index=X.index)
    
def make_fair(model, X_fit, y_fit, sensitive_fit, constraint="true_positive_rate_parity"):
    #post-processing: one threshold per group, on top of an already trained model
    fair_model = ThresholdOptimizer(
        estimator=model,
        constraints=constraint,
        objective="accuracy_score",
        prefit=True,
        predict_method="predict_proba"
    )
    fair_model.fit(X_fit, y_fit, sensitive_features=sensitive_fit)
    return fair_model
    
#group labels used by the fair classifier: the 4 Sex x Age groups
def sex_age(groups):
    return groups[["sex", "age"]]

def tpr_difference(y_true, y_pred, sensitive):
    return MetricFrame(
        metrics=true_positive_rate,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive
    ).difference()

def print_tpr(y_test, y_pred, groups_test, title=""):
    print(f"Equal opportunity (TPR difference) of the {title} classifier on the test set:")
    print(f"  Sex:       {tpr_difference(y_test, y_pred, groups_test['sex']):.3f}")
    print(f"  Age:       {tpr_difference(y_test, y_pred, groups_test['age']):.3f}")
    print(f"  Sex x Age: {tpr_difference(y_test, y_pred, groups_test[['sex', 'age']]):.3f}")

#############################
#          Privacy          #
#############################
    
import numpy as np
    
EPSILON_PRIVATE = 1

EPSILONS = [0.1, 0.5, 1, 2, 5, 10]
K = 4  #number of possible answers: 2 ages x 2 sexes


def encode(age, sex):
    """(age, sex) -> one code between 0 and 3
    0 = (<40, Female), 1 = (<40, Male), 2 = (>=40, Female), 3 = (>=40, Male)"""
    return 2 * age + (sex == "Male").astype(int)


def decode(codes):
    """code between 0 and 3 -> (age, sex)"""
    age = codes // 2
    sex = np.where(codes % 2 == 1, "Male", "Female")
    return age, sex


def probabilities(epsilon):
    """p = probability to tell the truth, q = probability to give one specific other answer"""
    p = np.exp(epsilon) / (np.exp(epsilon) + K - 1)
    q = 1 / (np.exp(epsilon) + K - 1)
    return p, q


def randomized_response(codes, epsilon, rng):
    """Generalized randomized response: each person keeps their true code with probability p,
    otherwise they report one of the 3 other codes at random."""
    p, q = probabilities(epsilon)

    #True = this person tells the truth
    keep = rng.random(len(codes)) < p

    #adding 1, 2 or 3 (modulo 4) always gives a different code, each with the same probability
    other = (codes + rng.integers(1, K, size=len(codes))) % K

    return np.where(keep, codes, other)


def make_private_data(X, epsilon, seed=SEED):
    """Copy of X where age and sex are replaced by their randomized values (same index as X)."""
    rng = np.random.default_rng(seed)

    true_codes = encode(X["age"].to_numpy(), X["sex"].to_numpy())
    noisy_codes = randomized_response(true_codes, epsilon, rng)

    X_private = X.copy()
    X_private["age"], X_private["sex"] = decode(noisy_codes)
    return X_private

#############################
#       Explainability      #
#############################

feature_cols = [
    "age", "Workclass", "Education", "Occupation", "Relationship",
    "Race", "sex", "Capital Gain", "Capital Loss", "Hours per week", "Country"
]

class_names = ["<=50K", ">50K"]

def preprocess_for_explainability():
    feature_names = [
        "age", "Workclass", "Education", "Occupation", "Relationship",
        "Race", "sex", "Capital Gain", "Capital Loss", "Hours per week", "Country",
        "label"
    ]

    df = pd.DataFrame(
        np.genfromtxt(data_path, delimiter=", ", dtype=str, usecols=(0, 1, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14)),
        columns=feature_names
    )

    # Drop missing values denoted as '?'
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)

    for col in ["age", "Capital Gain", "Capital Loss", "Hours per week"]:
        df[col] = df[col].astype(int)

    # Discretize Age and Hours per week into interpretable bins
    # df["age"] = pd.cut(df["age"], bins=[16, 35, 90], labels=["Younger", "Older"]).astype(str)
    df["age"] = (df["age"] >= 40).astype(int)
    df["Hours per week"] = pd.cut(
        x=df["Hours per week"],
        bins=[0.9, 25, 39, 40, 55, 100],
        labels=["PartTime", "MidTime", "FullTime", "OverTime", "Excessive"]
    ).astype(str)

    # Replace "Husband" and "Wife" values with the unisex "Married"
    df["Relationship"] = df["Relationship"].replace({"Husband": "Married", "Wife": "Married"})

    # Binary target: 1 for >50K, 0 for <=50K
    df["label"] = (df["label"] == ">50K").astype(int)

    return df.drop(columns=["label"]), df["label"]

