"""
LOAN APPROVAL PREDICTOR - the machine learning part (no screens, no graphs).

Jaypee Institute of Information Technology, Noida | MCA 1st Year | ML Lab
Course Code: 24M15CA114
Team: Kriti Tiwari (MCG260259), Somesh Tripathi (MCG260404),
      Vinayak Gupta (MCG260409), Rakshita Adhikari (MCG260438)

The steps of the project, in order:
    1. load_data()      read the CSV file
    2. clean_data()     fix the data (remove duplicates, '3+' -> 3, Y/N -> 1/0)
    3. split_data()     keep some applicants aside for testing
    4. train_model()    fill missing values, encode text, train the model
    5. evaluate()       measure how good the predictions are
    6. predict_one()    predict for one new applicant

app.py imports these functions and shows everything in the browser.
You can also run this file directly:   python loan_model.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------------------
# Settings (change the file name or column names here only)
# ----------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "loan_data.csv"
TARGET = "Loan_Status"            # Y = approved, N = rejected
TEXT_COLUMNS = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
NUMBER_COLUMNS = ["Dependents", "ApplicantIncome", "CoapplicantIncome",
                  "LoanAmount", "Loan_Amount_Term", "Credit_History"]
ALL_FEATURES = TEXT_COLUMNS + NUMBER_COLUMNS
MODEL_NAMES = ["Logistic Regression", "Decision Tree"]


# ----------------------------------------------------------------------------
# Step 1 - load the data
# ----------------------------------------------------------------------------
def load_data():
    return pd.read_csv(DATA_PATH)


# ----------------------------------------------------------------------------
# Step 2 - clean the data
# ----------------------------------------------------------------------------
def clean_data(df):
    df = df.drop_duplicates().copy()
    df = df.drop(columns="Loan_ID")                       # an ID is not useful for learning
    df["Dependents"] = df["Dependents"].replace("3+", "3")   # '3+' -> '3'
    df["Dependents"] = pd.to_numeric(df["Dependents"])       # text -> number
    df[TARGET] = df[TARGET].map({"Y": 1, "N": 0})            # Approved = 1, Rejected = 0
    return df


# ----------------------------------------------------------------------------
# Step 3 - split into training data and test data
# ----------------------------------------------------------------------------
def split_data(df, test_size=0.2):
    X = df[ALL_FEATURES]          # the inputs
    y = df[TARGET]                # the answer we want to predict
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)


# ----------------------------------------------------------------------------
# Step 4 - build and train a model
# ----------------------------------------------------------------------------
def train_model(X_train, y_train, name="Logistic Regression", tree_depth=4):
    # numbers: fill empty cells with the median, then bring to the same scale
    number_steps = Pipeline([("fill", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())])
    # text: fill empty cells with the most common value, then turn into 0/1 columns
    text_steps = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prepare = ColumnTransformer([("numbers", number_steps, NUMBER_COLUMNS),
                                 ("text", text_steps, TEXT_COLUMNS)])

    if name == "Logistic Regression":
        algorithm = LogisticRegression(max_iter=1000)
    else:
        algorithm = DecisionTreeClassifier(max_depth=tree_depth, min_samples_leaf=10,
                                           random_state=42)

    model = Pipeline([("prepare", prepare), ("algorithm", algorithm)])
    model.fit(X_train, y_train)
    return model


# ----------------------------------------------------------------------------
# Step 5 - evaluate the model
# ----------------------------------------------------------------------------
def evaluate(y_true, probability, threshold=0.5):
    """probability = chance of approval (0 to 1) for every test applicant.
    An applicant is predicted 'Approved' when probability >= threshold."""
    predicted = (np.asarray(probability) >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, predicted),
        "Precision": precision_score(y_true, predicted, zero_division=0),
        "Recall": recall_score(y_true, predicted, zero_division=0),
        "F1-score": f1_score(y_true, predicted, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probability),
        "Confusion matrix": confusion_matrix(y_true, predicted, labels=[0, 1]),
    }


def important_features(model):
    """Which inputs matter most? Returns a table of feature names and scores."""
    names = model.named_steps["prepare"].get_feature_names_out()
    names = [n.split("__")[1] for n in names]             # 'numbers__LoanAmount' -> 'LoanAmount'
    algorithm = model.named_steps["algorithm"]
    if hasattr(algorithm, "coef_"):                       # Logistic Regression
        scores = algorithm.coef_[0]                       # + helps approval, - hurts approval
    else:                                                 # Decision Tree
        scores = algorithm.feature_importances_
    table = pd.DataFrame({"Feature": names, "Score": scores})
    return table.reindex(table["Score"].abs().sort_values().index)   # smallest -> biggest


# ----------------------------------------------------------------------------
# Step 6 - predict for one new applicant
# ----------------------------------------------------------------------------
def predict_one(model, details):
    """details = dict with one value for every column in ALL_FEATURES."""
    row = pd.DataFrame([details])[ALL_FEATURES]
    probability = model.predict_proba(row)[0, 1]
    return probability


# ----------------------------------------------------------------------------
# Run this file directly for a quick text-only check:  python loan_model.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    data = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(data)
    for model_name in MODEL_NAMES:
        trained = train_model(X_train, y_train, model_name)
        result = evaluate(y_test, trained.predict_proba(X_test)[:, 1])
        print(f"\n{model_name}")
        for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
            print(f"  {metric:<10}: {result[metric]:.3f}")
        print("  Confusion matrix [[TN FP] [FN TP]]:", result["Confusion matrix"].tolist())
