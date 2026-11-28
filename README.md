# Loan Approval Predictor
Predicts whether a loan will be **approved (1)** or **rejected (0)** using
**Logistic Regression** and **Decision Tree**.

## How to run
**Windows:** extract the zip, then double-click `run_loan.bat`.

**Manual:**
```
pip install -r requirements.txt
streamlit run app.py          # opens the app in your browser
python loan_model.py          # (optional) quick text-only results
```

## The two files
| File | What it does |
|---|---|
| `loan_model.py` | The machine learning: load -> clean -> split -> train -> evaluate -> predict. Short functions with comments; start reading here. |
| `app.py` | The browser screen with 3 tabs (Predict, Data Analysis, Model Performance). |

## What is dynamic?
* **Data Analysis tab** - change the filters and every graph and number is recalculated.
* **Model Performance tab** - choose the model, test-data size, approval threshold
  (and tree depth); the metrics, confusion matrix, ROC curve and model comparison update instantly.
