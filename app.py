"""Student Dropout Risk Predictor - Streamlit web app.

Run from the project folder:   streamlit run app.py
Requires model_artifacts/dropout_model.joblib (created by the notebook).
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from student_features import (APPLICATION_MODE_NAMES, CLASS_NAMES, COURSE_NAMES, MARITAL_NAMES,
                              OCCUPATION_NAMES, PARENT_QUAL_NAMES, PREV_QUAL_NAMES, pretty,
                              transform_for_model)

st.set_page_config(page_title="Student Dropout Risk Predictor", page_icon="🎓", layout="wide")

CLASS_COLORS = {"Dropout": "#C0392B", "Enrolled": "#E59E1B", "Graduate": "#2E8B57"}
ARTIFACT_PATH = os.path.join("model_artifacts", "dropout_model.joblib")
FIG_DIR = "figures"

# Plain-English names and value formats for the explanation section
FRIENDLY = {
    "Approval rate 2nd sem": ("Share of 2nd-semester units passed", "pct"),
    "Approval rate 1st sem": ("Share of 1st-semester units passed", "pct"),
    "Evaluation pass rate": ("Units passed per exam taken", "pct"),
    "Curricular units 2nd sem (approved)": ("Units passed – 2nd semester", "int"),
    "Curricular units 2nd sem (grade)": ("Average grade – 2nd semester (0-20)", "num"),
    "Curricular units 1st sem (grade)": ("Average grade – 1st semester (0-20)", "num"),
    "Curricular units 2nd sem (evaluations)": ("Exams taken – 2nd semester", "int"),
    "Curricular units 1st sem (evaluations)": ("Exams taken – 1st semester", "int"),
    "Total units enrolled": ("Units enrolled in the first year", "int"),
    "Grade trend": ("Change in grade from 1st to 2nd semester", "signed"),
    "Age at enrollment": ("Age at enrolment", "int"),
    "Previous qualification (grade)": ("Previous qualification grade (0-200)", "num"),
    "Admission grade": ("Admission grade (0-200)", "num"),
    "Tuition fees up to date": ("Tuition fees up to date", "yesno"),
    "Debtor": ("Owes money to the institution", "yesno"),
    "Scholarship holder": ("Scholarship holder", "yesno"),
    "Gender": ("Gender", "gender"),
    "Mother education level": ("Mother's education level (0-5)", "edu"),
    "Father education level": ("Father's education level (0-5)", "edu"),
    "GDP": ("GDP growth in enrolment year (%)", "num"),
    "Inflation rate": ("Inflation in enrolment year (%)", "num"),
    "Unemployment rate": ("Unemployment in enrolment year (%)", "num"),
}
EDU_WORDS = {0: "no schooling", 1: "basic", 2: "some secondary", 3: "secondary",
             4: "post-secondary", 5: "higher education"}


def friendly_name(f):
    return FRIENDLY.get(f, (pretty(f), "num"))[0]


def friendly_value(f, v):
    kind = FRIENDLY.get(f, (None, "num"))[1]
    if kind == "pct":
        return f"{v:.0%}"
    if kind == "int":
        return f"{v:.0f}"
    if kind == "signed":
        return f"{v:+.1f}"
    if kind == "yesno":
        return "Yes" if v >= 0.5 else "No"
    if kind == "gender":
        return "Male" if v >= 0.5 else "Female"
    if kind == "edu":
        return EDU_WORDS.get(int(round(v)), f"{v:.0f}")
    return f"{v:.2f}"


@st.cache_resource
def load_artifacts():
    art = joblib.load(ARTIFACT_PATH)
    model = art["model"]
    if hasattr(model, "feature_importances_"):          # tree models (XGBoost / Random Forest)
        explainer = shap.TreeExplainer(model)
    else:                                                # fallback for other model types
        explainer = shap.Explainer(model.predict_proba, art["background"])
    return art, explainer


if not os.path.exists(ARTIFACT_PATH):
    st.error("Model file not found. Run the notebook first to create `model_artifacts/dropout_model.joblib`.")
    st.stop()

art, explainer = load_artifacts()
RAW_DEFAULTS = art["raw_defaults"]
RAW_COLS = list(RAW_DEFAULTS.keys())
ECON_COLS = ["Unemployment rate", "Inflation rate", "GDP"]
# The 10 enrolment-year economic scenarios present in the data
ECON_OPTIONS = sorted({(9.4, -0.8, -3.12), (7.6, 2.6, 0.32), (8.9, 1.4, 3.51), (10.8, 1.4, 1.74),
                       (11.1, 0.6, 2.02), (12.4, 0.5, 1.79), (12.7, 3.7, -1.7), (13.9, -0.3, 0.79),
                       (15.5, 2.8, -4.06), (16.2, 0.3, -0.92)})


# ---------------------------------------------------------------- session state
FLOAT_COLS = {"Previous qualification (grade)", "Admission grade", "Curricular units 1st sem (grade)",
              "Curricular units 2nd sem (grade)", "Unemployment rate", "Inflation rate", "GDP"}


def set_inputs(values):
    for c in RAW_COLS:
        st.session_state[c] = float(values[c]) if c in FLOAT_COLS else int(round(float(values[c])))
    st.session_state["econ"] = tuple(float(values[c]) for c in ("Unemployment rate", "Inflation rate", "GDP"))
    st.session_state.pop("result", None)


if "initialised" not in st.session_state:
    set_inputs(RAW_DEFAULTS)
    if st.session_state["econ"] not in ECON_OPTIONS:
        st.session_state["econ"] = ECON_OPTIONS[0]
    st.session_state["initialised"] = True

YES_NO = {1: "Yes", 0: "No"}

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🎓 Dropout Risk Predictor")
page = st.sidebar.radio("Go to", ["Predict a student", "Model performance", "About"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Model in use: **{art['model_name']}**  \n"
                   f"Test accuracy {art['test_metrics'].loc[art['model_name'], 'Accuracy']:.1%} · "
                   f"ROC-AUC {art['test_metrics'].loc[art['model_name'], 'ROC-AUC (OvR macro)']:.3f}")


# ================================================================= PREDICT PAGE
def predict_page():
    st.title("Predict a student's outcome")
    st.write("Enter the student's details and click **Predict**. The model returns the probability of each "
             "outcome – *Dropout*, *Enrolled* (still studying after the normal course duration) or *Graduate* – "
             "and explains which factors drove the prediction.")

    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("Load high-risk example", use_container_width=True):
        set_inputs(art["examples"]["High-risk example"]); st.rerun()
    if c2.button("Load low-risk example", use_container_width=True):
        set_inputs(art["examples"]["Low-risk example"]); st.rerun()
    c3.caption("Examples are real students from the held-out test set.")

    with st.form("student_form"):
        t1, t2, t3, t4, t5 = st.tabs(["📚 Academic background", "📝 1st & 2nd semester results",
                                      "💶 Financial", "👤 Personal & family", "📈 Enrolment year"])
        with t1:
            a, b = st.columns(2)
            a.selectbox("Course", list(COURSE_NAMES), format_func=COURSE_NAMES.get, key="Course")
            a.selectbox("Application mode", list(APPLICATION_MODE_NAMES), format_func=APPLICATION_MODE_NAMES.get,
                        key="Application mode")
            a.number_input("Application order (0 = first choice, 9 = last)", 0, 9, key="Application order")
            a.radio("Attendance", [1, 0], format_func={1: "Daytime", 0: "Evening"}.get, horizontal=True,
                    key="Daytime/evening attendance")
            b.selectbox("Previous qualification", list(PREV_QUAL_NAMES), format_func=PREV_QUAL_NAMES.get,
                        key="Previous qualification")
            b.number_input("Previous qualification grade (0-200)", 0.0, 200.0, step=1.0,
                           key="Previous qualification (grade)")
            b.number_input("Admission grade (0-200)", 0.0, 200.0, step=1.0, key="Admission grade")

        with t2:
            s1, s2 = st.columns(2)
            for col, sem in [(s1, "1st"), (s2, "2nd")]:
                col.markdown(f"**{sem} semester**")
                col.number_input("Units credited (from previous studies)", 0, 30, key=f"Curricular units {sem} sem (credited)")
                col.number_input("Units enrolled", 0, 30, key=f"Curricular units {sem} sem (enrolled)")
                col.number_input("Evaluations (exams) taken", 0, 50, key=f"Curricular units {sem} sem (evaluations)")
                col.number_input("Units approved (passed)", 0, 30, key=f"Curricular units {sem} sem (approved)")
                col.number_input("Average grade (0-20)", 0.0, 20.0, step=0.1, key=f"Curricular units {sem} sem (grade)")
                col.number_input("Units without evaluations", 0, 30, key=f"Curricular units {sem} sem (without evaluations)")

        with t3:
            st.radio("Tuition fees up to date?", [1, 0], format_func=YES_NO.get, horizontal=True,
                     key="Tuition fees up to date")
            st.radio("Debtor (owes money to the institution)?", [0, 1], format_func=YES_NO.get, horizontal=True,
                     key="Debtor")
            st.radio("Scholarship holder?", [0, 1], format_func=YES_NO.get, horizontal=True, key="Scholarship holder")

        with t4:
            a, b = st.columns(2)
            a.number_input("Age at enrolment", 16, 75, key="Age at enrollment")
            a.radio("Gender", [0, 1], format_func={0: "Female", 1: "Male"}.get, horizontal=True, key="Gender")
            a.selectbox("Marital status", list(MARITAL_NAMES), format_func=MARITAL_NAMES.get, key="Marital status")
            a.radio("Displaced (studies away from home)?", [0, 1], format_func=YES_NO.get, horizontal=True,
                    key="Displaced")
            a.radio("Educational special needs?", [0, 1], format_func=YES_NO.get, horizontal=True,
                    key="Educational special needs")
            a.radio("International student?", [0, 1], format_func=YES_NO.get, horizontal=True, key="International")
            b.selectbox("Mother's qualification", list(PARENT_QUAL_NAMES), format_func=PARENT_QUAL_NAMES.get,
                        key="Mother's qualification")
            b.selectbox("Father's qualification", list(PARENT_QUAL_NAMES), format_func=PARENT_QUAL_NAMES.get,
                        key="Father's qualification")
            b.selectbox("Mother's occupation", list(OCCUPATION_NAMES), format_func=OCCUPATION_NAMES.get,
                        key="Mother's occupation")
            b.selectbox("Father's occupation", list(OCCUPATION_NAMES), format_func=OCCUPATION_NAMES.get,
                        key="Father's occupation")

        with t5:
            st.selectbox("Economic conditions in the year of enrolment",
                         ECON_OPTIONS, key="econ",
                         format_func=lambda o: f"Unemployment {o[0]}% · Inflation {o[1]}% · GDP growth {o[2]}%")
            st.caption("These describe the student's enrolment cohort (year), not the student personally.")

        submitted = st.form_submit_button("🔮 Predict", type="primary", use_container_width=True)

    if submitted:
        values = {c: st.session_state[c] for c in RAW_COLS if c not in ECON_COLS}
        values.update(dict(zip(ECON_COLS, st.session_state["econ"])))
        st.session_state["result"] = values

    if "result" in st.session_state:
        show_prediction(st.session_state["result"])


def input_warnings(v):
    msgs = []
    for sem in ["1st", "2nd"]:
        enr, app = v[f"Curricular units {sem} sem (enrolled)"], v[f"Curricular units {sem} sem (approved)"]
        grade = v[f"Curricular units {sem} sem (grade)"]
        if app > enr:
            msgs.append(f"{sem} semester: units approved ({app}) is greater than units enrolled ({enr}).")
        if app > 0 and grade == 0:
            msgs.append(f"{sem} semester: units were approved but the average grade is 0.")
    return msgs


def show_prediction(values):
    for m in input_warnings(values):
        st.warning("Please check: " + m)

    raw = pd.DataFrame([values])[RAW_COLS]
    X_scaled, X_unscaled = transform_for_model(raw, art)
    proba = art["model"].predict_proba(X_scaled)[0]
    p_drop = proba[0]
    predicted = CLASS_NAMES[int(np.argmax(proba))]

    st.markdown("---")
    st.header("Prediction")
    if p_drop >= 0.5:
        level, box = "HIGH RISK", st.error
    elif p_drop >= 0.3:
        level, box = "MODERATE RISK", st.warning
    else:
        level, box = "LOW RISK", st.success
    box(f"### The model predicts a **{p_drop:.2%}** probability that this student will drop out — {level}")
    st.write(f"Most likely outcome: **{predicted}** ({proba.max():.2%}).")

    m1, m2, m3 = st.columns(3)
    for col, name, p in zip([m1, m2, m3], CLASS_NAMES, proba):
        col.metric(f"P({name})", f"{p:.2%}")

    fig, ax = plt.subplots(figsize=(8, 1.6))
    left = 0
    for name, p in zip(CLASS_NAMES, proba):
        ax.barh([0], [p], left=left, color=CLASS_COLORS[name])
        if p > 0.06:
            ax.text(left + p / 2, 0, f"{name}\n{p:.0%}", ha="center", va="center", color="white", fontweight="bold")
        left += p
    ax.set_xlim(0, 1); ax.axis("off")
    st.pyplot(fig, use_container_width=True)
    st.caption("Risk bands: High ≥ 50% · Moderate 30–50% · Low < 30% dropout probability. "
               "A 30% alert threshold catches about 80% of dropouts on the test set.")

    # ------------------------------------------------------------ explanation
    st.header("Why did the model make this prediction?")
    sv = explainer(X_scaled)
    vals = np.asarray(sv.values)
    contrib = vals[0, :, 0] if vals.ndim == 3 else vals[0]
    exp = pd.DataFrame({"feature": art["selected_features"], "value": X_unscaled.iloc[0].values,
                        "contribution": contrib})
    exp["label"] = [f"{friendly_name(f)} = {friendly_value(f, v)}" for f, v in zip(exp.feature, exp.value)]
    top = exp.reindex(exp.contribution.abs().sort_values(ascending=False).index).head(10)

    st.write("Each bar shows how much a factor pushed **this student's** dropout risk up (red) or down (green), "
             "compared with an average student. Longer bars = bigger influence. (Method: SHAP values.)")
    plot_df = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(plot_df.label, plot_df.contribution,
            color=["#C0392B" if c > 0 else "#2E8B57" for c in plot_df.contribution])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("← lowers dropout risk          raises dropout risk →")
    ax.set_title("Top 10 factors for this prediction")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    up = top[top.contribution > 0].head(3)
    down = top[top.contribution < 0].head(3)
    a, b = st.columns(2)
    with a:
        st.subheader("🔺 Factors increasing risk")
        if up.empty:
            st.write("None of the main factors increase the risk.")
        for _, r in up.iterrows():
            st.write(f"- **{friendly_name(r.feature)}** is {friendly_value(r.feature, r.value)}")
    with b:
        st.subheader("🔻 Factors reducing risk")
        if down.empty:
            st.write("None of the main factors reduce the risk.")
        for _, r in down.iterrows():
            st.write(f"- **{friendly_name(r.feature)}** is {friendly_value(r.feature, r.value)}")

    st.header("Suggested support actions")
    actions = suggested_actions(values, X_unscaled.iloc[0], p_drop)
    for act in actions:
        st.write(f"- {act}")
    st.caption("This tool supports – but does not replace – the judgement of academic and student-support staff.")


def suggested_actions(v, x, p_drop):
    acts = []
    if v["Tuition fees up to date"] == 0 or v["Debtor"] == 1:
        acts.append("**Financial support:** fees are overdue or the student owes money – refer to the financial "
                    "aid office for a payment plan or emergency fund.")
    if v["Scholarship holder"] == 0 and p_drop >= 0.3:
        acts.append("**Scholarship check:** the student has no scholarship – check eligibility "
                    "(scholarship holders drop out far less often).")
    if x.get("Approval rate 1st sem", 1) < 0.5 or x.get("Approval rate 2nd sem", 1) < 0.5:
        acts.append("**Academic support:** fewer than half of the enrolled units were passed in a semester – "
                    "arrange tutoring and a study-plan meeting with an academic advisor.")
    if v["Curricular units 2nd sem (evaluations)"] == 0 and v["Curricular units 2nd sem (enrolled)"] > 0:
        acts.append("**Engagement alert:** the student took no exams in the 2nd semester – contact them urgently.")
    if v["Age at enrollment"] > 23 or v["Daytime/evening attendance"] == 0:
        acts.append("**Flexible learning:** mature/evening student – offer flexible timetables and mentoring.")
    if v["Curricular units 1st sem (enrolled)"] == 0 and v["Curricular units 2nd sem (enrolled)"] == 0:
        acts.append("**Data check:** no curricular units are recorded – verify the student's academic record.")
    if not acts:
        acts.append("No specific risk factors detected – continue normal monitoring each semester.")
    return acts


# ================================================================= PERFORMANCE PAGE
def performance_page():
    st.title("Model performance")
    st.write(f"The deployed model is **{art['model_name']}**, chosen because it had the highest cross-validated "
             "macro-F1 score. All results below are on the **unseen test set** (20% of students, never used for training).")
    st.subheader("Test-set metrics (all models)")
    st.dataframe(art["test_metrics"].style.format("{:.3f}").highlight_max(axis=0, color="#c6efce"),
                 use_container_width=True)
    st.subheader("5-fold cross-validation (training set)")
    st.dataframe(art["cv_metrics"], use_container_width=True)

    figures = [("15_confusion_matrices.png", "Confusion matrices"), ("16_roc_curves.png", "ROC curves (one-vs-rest)"),
               ("18_model_feature_importance.png", "Feature importance per model"),
               ("19_shap_summary.png", "SHAP – global drivers of dropout")]
    for file, title in figures:
        path = os.path.join(FIG_DIR, file)
        if os.path.exists(path):
            st.subheader(title)
            st.image(path, use_container_width=True)


# ================================================================= ABOUT PAGE
def about_page():
    st.title("About this tool")
    st.markdown("""
This prototype was built for the **DataLab Analytics final project – Predicting Students' Dropout and Academic Success**.

**Data.** 4,424 undergraduate students from a Portuguese higher-education institution: enrolment background,
demographics, socio-economic factors and 1st/2nd semester academic results. Outcome at the end of the normal
course duration: *Dropout*, *Enrolled* or *Graduate*.

**Method.** Data cleaning → feature engineering (approval rates, evaluation pass rate, grade trend, financial risk, …)
→ stratified train/test split → train-only imputation, one-hot encoding and scaling → SMOTE on the training set →
feature selection (22 features) → Logistic Regression, KNN, Random Forest and XGBoost tuned with 5-fold
cross-validation → evaluation on the test set → explanations with SHAP.

**How to use.** Fill in the student's details on the *Predict* page (or load an example) and click **Predict**.
The app shows the probability of each outcome, a risk level, the factors behind the prediction and suggested actions.

**Responsible use.** Predictions are probabilities, not certainties (test accuracy ≈ 75%). Use them to decide
*who to talk to first*, never to make automatic or punitive decisions about a student.
""")


if page == "Predict a student":
    predict_page()
elif page == "Model performance":
    performance_page()
else:
    about_page()
