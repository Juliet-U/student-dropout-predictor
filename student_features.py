"""Shared cleaning + feature-engineering code.
Used by BOTH the notebook and the Streamlit app, so a new student is processed
exactly the same way as the training data."""
import numpy as np
import pandas as pd

TARGET_MAP = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]

COURSE_NAMES = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
    9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
    9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education",
    9991: "Management (evening)"}
APPLICATION_MODE_NAMES = {
    1: "1st phase - general contingent", 2: "Ordinance No. 612/93",
    5: "1st phase - special contingent (Azores)", 7: "Holders of other higher courses",
    10: "Ordinance No. 854-B/99", 15: "International student (bachelor)",
    16: "1st phase - special contingent (Madeira)", 17: "2nd phase - general contingent",
    18: "3rd phase - general contingent", 26: "Ordinance No. 533-A/99 b2 (Different Plan)",
    27: "Ordinance No. 533-A/99 b3 (Other Institution)", 39: "Over 23 years old",
    42: "Transfer", 43: "Change of course", 44: "Technological specialization diploma holders",
    51: "Change of institution/course", 53: "Short cycle diploma holders",
    57: "Change of institution/course (International)"}
MARITAL_NAMES = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced",
                 5: "Facto union", 6: "Legally separated"}
PREV_QUAL_NAMES = {
    1: "Secondary education", 2: "Higher education - bachelor's degree",
    3: "Higher education - degree", 4: "Higher education - master's",
    5: "Higher education - doctorate", 6: "Frequency of higher education",
    9: "12th year - not completed", 10: "11th year - not completed",
    12: "Other - 11th year", 14: "10th year", 15: "10th year - not completed",
    19: "Basic education 3rd cycle (9th-11th year)", 38: "Basic education 2nd cycle (6th-8th year)",
    39: "Technological specialization course", 40: "Higher education - degree (1st cycle)",
    42: "Professional higher technical course", 43: "Higher education - master (2nd cycle)"}
PARENT_QUAL_NAMES = {
    1: "Secondary education - 12th year", 2: "Higher education - bachelor's",
    3: "Higher education - degree", 4: "Higher education - master's",
    5: "Higher education - doctorate", 6: "Frequency of higher education",
    9: "12th year - not completed", 10: "11th year - not completed", 11: "7th year (old)",
    12: "Other - 11th year", 13: "2nd year complementary high school", 14: "10th year",
    18: "General commerce course", 19: "Basic education 3rd cycle (9th-11th year)",
    20: "Complementary high school course", 22: "Technical-professional course",
    25: "Complementary high school - not concluded", 26: "7th year of schooling",
    27: "2nd cycle of general high school", 29: "9th year - not completed",
    30: "8th year of schooling", 31: "General course of administration and commerce",
    33: "Supplementary accounting and administration", 34: "Unknown",
    35: "Can't read or write", 36: "Can read without having a 4th year",
    37: "Basic education 1st cycle (4th/5th year)", 38: "Basic education 2nd cycle (6th-8th year)",
    39: "Technological specialization course", 40: "Higher education - degree (1st cycle)",
    41: "Specialized higher studies course", 42: "Professional higher technical course",
    43: "Higher education - master (2nd cycle)", 44: "Higher education - doctorate (3rd cycle)"}
OCCUPATION_NAMES = {
    0: "Student", 1: "Legislative/executive directors & managers", 2: "Intellectual & scientific specialists",
    3: "Intermediate-level technicians", 4: "Administrative staff", 5: "Personal services, security & sellers",
    6: "Farmers & skilled agriculture/fishery workers", 7: "Skilled industry & construction workers",
    8: "Machine operators & assembly workers", 9: "Unskilled workers", 10: "Armed forces",
    90: "Other situation", 99: "(blank)", 101: "Armed forces officers", 102: "Armed forces sergeants",
    103: "Other armed forces personnel", 112: "Directors of administrative & commercial services",
    114: "Hotel, catering & trade directors", 121: "Physical sciences / engineering specialists",
    122: "Health professionals", 123: "Teachers", 124: "Finance & administration specialists",
    125: "ICT specialists", 131: "Intermediate science & engineering technicians",
    132: "Intermediate health technicians", 134: "Intermediate legal/social/cultural technicians",
    135: "ICT technicians", 141: "Office workers & secretaries", 143: "Data, accounting & financial operators",
    144: "Other administrative support staff", 151: "Personal service workers", 152: "Sellers",
    153: "Personal care workers", 154: "Protection & security services",
    161: "Market-oriented farmers", 163: "Subsistence farmers & fishermen",
    171: "Skilled construction workers", 172: "Skilled metalworkers", 173: "Skilled printing/precision workers",
    174: "Skilled electricity & electronics workers", 175: "Food, wood, clothing & craft workers",
    181: "Fixed plant & machine operators", 182: "Assembly workers", 183: "Vehicle drivers",
    191: "Cleaning workers", 192: "Unskilled agriculture workers", 193: "Unskilled industry/transport workers",
    194: "Meal preparation assistants", 195: "Street vendors"}

# Parents' qualification code -> ordinal education level
#   0 = no formal schooling, 1 = basic (up to 9th year), 2 = some secondary,
#   3 = completed secondary, 4 = post-secondary / technical, 5 = higher-education degree
#   34 ("Unknown") is deliberately NOT mapped -> becomes NaN and is imputed later.
EDUCATION_LEVEL = {35: 0, 36: 0,
                   37: 1, 38: 1, 11: 1, 26: 1, 30: 1, 29: 1,
                   9: 2, 10: 2, 12: 2, 13: 2, 14: 2, 18: 2, 19: 2, 20: 2, 22: 2, 25: 2, 27: 2, 31: 2, 33: 2,
                   1: 3,
                   6: 4, 39: 4, 41: 4, 42: 4,
                   2: 5, 3: 5, 4: 5, 5: 5, 40: 5, 43: 5, 44: 5}

CATEGORICAL_FEATURES = ["Marital status", "Application mode", "Course", "Previous qualification",
                        "Mother's occupation", "Father's occupation"]
# Replaced by better features (International flag / ordinal education levels)
DROPPED_FEATURES = ["Nationality", "Mother's qualification", "Father's qualification"]

ENGINEERED_FEATURES = [
    "Approval rate 1st sem", "Approval rate 2nd sem", "Total units enrolled", "Total units approved",
    "Overall approval rate", "Evaluation pass rate", "Average semester grade", "Grade trend",
    "Total units without evaluations", "Financial risk", "Mature student", "No academic record",
    "Mother education level", "Father education level", "Parents highest education"]


def clean_column_names(df):
    df = df.copy()
    df.columns = df.columns.str.strip()          # removes the hidden tab character
    return df.rename(columns={"Nacionality": "Nationality"})


def _ratio(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.zeros_like(num)
    np.divide(num, den, out=out, where=den > 0)   # 0 when the denominator is 0
    return out


def add_engineered_features(df):
    """Row-by-row features only (no statistics from other rows) -> no data leakage."""
    df = df.copy()
    e1, e2 = df["Curricular units 1st sem (enrolled)"], df["Curricular units 2nd sem (enrolled)"]
    a1, a2 = df["Curricular units 1st sem (approved)"], df["Curricular units 2nd sem (approved)"]
    v1, v2 = df["Curricular units 1st sem (evaluations)"], df["Curricular units 2nd sem (evaluations)"]
    g1, g2 = df["Curricular units 1st sem (grade)"], df["Curricular units 2nd sem (grade)"]
    w1, w2 = (df["Curricular units 1st sem (without evaluations)"],
              df["Curricular units 2nd sem (without evaluations)"])

    df["Approval rate 1st sem"] = _ratio(a1, e1)
    df["Approval rate 2nd sem"] = _ratio(a2, e2)
    df["Total units enrolled"] = e1 + e2
    df["Total units approved"] = a1 + a2
    df["Overall approval rate"] = _ratio(a1 + a2, e1 + e2)
    df["Evaluation pass rate"] = _ratio(a1 + a2, v1 + v2)
    df["Average semester grade"] = (g1 + g2) / 2
    df["Grade trend"] = g2 - g1
    df["Total units without evaluations"] = w1 + w2
    df["Financial risk"] = ((df["Debtor"] == 1) | (df["Tuition fees up to date"] == 0)).astype(int)
    df["Mature student"] = (df["Age at enrollment"] > 23).astype(int)
    df["No academic record"] = ((e1 == 0) & (e2 == 0)).astype(int)
    df["Mother education level"] = df["Mother's qualification"].map(EDUCATION_LEVEL).astype(float)
    df["Father education level"] = df["Father's qualification"].map(EDUCATION_LEVEL).astype(float)
    df["Parents highest education"] = df[["Mother education level", "Father education level"]].max(axis=1)
    return df


def transform_for_model(raw_df, art):
    """Apply the SAME fitted preprocessing used in training to new (raw) rows.
    Returns (scaled selected features, unscaled selected features)."""
    df = add_engineered_features(clean_column_names(raw_df))
    X = df.drop(columns=[c for c in ["Target"] + DROPPED_FEATURES if c in df.columns])
    X[art["num_cols"]] = art["imputer"].transform(X[art["num_cols"]])
    enc = art["encoder"]
    oh = pd.DataFrame(enc.transform(X[CATEGORICAL_FEATURES]),
                      columns=enc.get_feature_names_out(CATEGORICAL_FEATURES), index=X.index)
    X = pd.concat([X.drop(columns=CATEGORICAL_FEATURES), oh], axis=1)[art["feature_columns"]]
    scaled = pd.DataFrame(art["scaler"].transform(X), columns=X.columns, index=X.index)
    sel = art["selected_features"]
    return scaled[sel], X[sel]


def pretty(name):
    """Readable label for one-hot encoded column names (used in charts / app)."""
    lookups = {"Course": COURSE_NAMES, "Application mode": APPLICATION_MODE_NAMES,
               "Marital status": MARITAL_NAMES, "Previous qualification": PREV_QUAL_NAMES,
               "Mother's occupation": OCCUPATION_NAMES, "Father's occupation": OCCUPATION_NAMES}
    for col, names in lookups.items():
        if name.startswith(col + "_"):
            code = name[len(col) + 1:]
            if code == "infrequent_sklearn":
                return f"{col}: other (rare)"
            try:
                return f"{col}: {names.get(int(float(code)), code)}"
            except ValueError:
                return f"{col}: {code}"
    return name
