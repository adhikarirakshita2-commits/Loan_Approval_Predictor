# Loan Approval Predictor

An interactive Streamlit app for exploring loan application data, trying applicant details, and comparing Logistic Regression and Decision Tree models.

This is a machine learning class project for learning and demonstration. Its predictions should not be used to make real lending decisions.

## Features

- **Predict:** Enter applicant details and see the model’s estimated approval probability and prediction.
- **Data Analysis:** Explore the included dataset with interactive filters, charts, and summary statistics.
- **Model Performance:** Compare the two models and adjust the test data size, approval threshold, and Decision Tree depth. View evaluation metrics, a confusion matrix, ROC curve, and feature importance.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface with prediction, data analysis, and model performance tabs |
| `loan_model.py` | Data preparation, model training, evaluation, and single applicant prediction |
| `loan_data.csv` | Dataset used by the app |
| `requirements.txt` | Python packages required to run the project |
| `run_loan.bat` | Windows launcher that installs the required packages and starts the app |

## Models and workflow

The project compares Logistic Regression and Decision Tree classifiers. It loads the CSV, removes duplicate rows, converts the target (`Y`/`N`) to numeric labels, and prepares the input features.

Numerical missing values are filled with the median and scaled. Categorical missing values are filled with the most common value and encoded. The data is split into training and test sets, and the app reports metrics such as accuracy, precision, recall, F1-score, and ROC-AUC.

## Requirements

- Python 3.10 or later
- The packages listed in `requirements.txt`

## Run on Windows

Download or extract the repository, open the project folder, and double-click `run_loan.bat`.

## Run manually

From the project folder, install dependencies and start the app:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To print a text-only evaluation of both models:

```bash
python loan_model.py
```

## Dataset

The project uses `loan_data.csv`. Check the dataset’s original source and license before redistributing it. Add the source and attribution here once confirmed.
