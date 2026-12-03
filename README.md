# Predictive Modeling and Risk Scoring for Bank Customer Churn

End-to-end churn prediction: data prep, feature engineering, 5 models, explainability (feature importance, SHAP, partial dependence), a Streamlit dashboard, a research paper and an executive summary.

## Project structure
```
churn_project/
├── app.py                    # Streamlit dashboard
├── requirements.txt
├── data/European_Bank.csv    # dataset
├── src/
│   ├── features.py           # preprocessing + feature engineering (shared by training and app)
│   ├── train_model.py        # trains/evaluates models, saves model + figures + metrics
│   └── build_reports.py      # builds Research_Paper and Executive_Summary
├── models/churn_model.joblib # trained model (Gradient Boosting) + threshold
├── reports/                  # Research_Paper (.docx/.pdf), Executive_Summary (.docx/.pdf), CSVs, figures/
└── .vscode/launch.json       # one-click Run/Debug in VS Code
```

## Run in VS Code (Windows / macOS / Linux)
Requires Python 3.9+ (tested on 3.13). Open the `churn_project` folder in VS Code, then in the integrated terminal:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python src/train_model.py      # optional: retrain (about 1-2 min); a trained model is already included
python src/build_reports.py    # optional: rebuild the report documents
streamlit run app.py           # opens http://localhost:8501
```
In VS Code you can also press F5 and choose **Streamlit app** or **Train models**. Select the `.venv` interpreter (Ctrl+Shift+P > "Python: Select Interpreter").

> If you run the app with a different scikit-learn version than the one used for training, run `python src/train_model.py` once to regenerate the model file.

## Dashboard modules
1. **Risk Calculator** - enter customer features, get churn probability, gauge and flag.
2. **What-if Simulator** - change products / activity / balance and see the probability change.
3. **Probability Distribution** - test-set score histogram, risk bands, batch CSV scoring.
4. **Feature Importance** - permutation importance, SHAP, partial dependence.
5. **Model Performance** - model comparison, ROC, confusion matrix, EDA.

## Results (held-out 20% test set)
| Model | ROC-AUC | F1 @0.5 |
|---|---|---|
| Gradient Boosting (selected) | 0.870 | 0.603 |
| Random Forest | 0.864 | 0.616 |
| XGBoost | 0.863 | 0.609 |
| Decision Tree | 0.838 | 0.576 |
| Logistic Regression | 0.776 | 0.494 |

Selected threshold 0.37: accuracy 0.862, precision 0.685, recall 0.597, F1 0.638.
Top drivers: Age, NumOfProducts, Geography (Germany), Balance, IsActiveMember.

## Submission checklist
- [x] Research paper (EDA, insights, recommendations): `reports/Research_Paper.pdf` / `.docx`
- [x] Streamlit dashboard: `app.py`
- [x] Executive summary: `reports/Executive_Summary.pdf` / `.docx`
- [x] Source code, trained model, dataset and README
