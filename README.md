# Predicting Students' Dropout and Academic Success

DataLab Analytics final project. A machine-learning model that predicts whether a university student will
**drop out**, still be **enrolled**, or **graduate**, and a Streamlit web app that shows the prediction as
probabilities and explains it.

**Live app: https://juliet-dropout-predictor.streamlit.app**

Author: Uzoeto Juliet

## Results
- Best model: **XGBoost**, with test accuracy 75.1%, macro-F1 0.706 and ROC-AUC 0.886 (Dropout vs rest: 0.906)
- Main dropout drivers: first-year units passed, tuition fees not up to date, no scholarship, age at enrolment

## Files
| File | Purpose |
|---|---|
| `Predicting Students Dropout and Academic Success.ipynb` | Full analysis: cleaning, feature engineering, EDA, scaling, SMOTE, feature selection, 4 models, evaluation |
| `app.py` | Streamlit web app |
| `student_features.py` | Shared cleaning / feature code used by the notebook and the app |
| `model_artifacts/dropout_model.joblib` | Trained model and preprocessing |
| `figures/` | Charts produced by the notebook |
| `data.csv` | Dataset (4,424 students) |

## Run the app locally
```
pip install -r requirements.txt
streamlit run app.py
```
