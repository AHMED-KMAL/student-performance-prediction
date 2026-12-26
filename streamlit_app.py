"""Streamlit port of the Student Project Explorer predictor in app.py."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import r2_score, f1_score, silhouette_score

SEED = 42
PASS_MARK = 10
ABSENCE_CAP = 20.0

# Weak-correlation noise features dropped based on our Correlation Matrix analysis
DROPPED = ["free_time_after_school", "travel_time_to_school"]
POLY_TOP_FEATURES = [
    "past_class_failures",
    "mother_education_level",
    "father_education_level",
    "weekly_study_time",
    "school_absences",
]
CLUSTER_K = 3  # keep equal to BEST_K in student_performance.ipynb
CLUSTER_FEATURES = [
    "past_class_failures",
    "weekly_study_time",
    "mother_education_level",
    "father_education_level",
    "school_absences",
    "going_out_with_friends",
    "workday_alcohol_consumption",
]


def clean_pipeline_df(raw_df):
    """Applies Median Imputation, Deduplication, and Outlier Clipping (school_absences <= 20)."""
    d = raw_df.copy()
    for col in d.select_dtypes(np.number).columns:
        if d[col].isnull().sum() > 0:
            d[col] = d[col].fillna(d[col].median())
    for col in d.select_dtypes(exclude=np.number).columns:
        if d[col].isnull().sum() > 0:
            d[col] = d[col].fillna(d[col].mode()[0])
    d.drop_duplicates(inplace=True)
    if "school_absences" in d.columns:
        d["school_absences"] = d["school_absences"].clip(upper=ABSENCE_CAP)
    d.reset_index(drop=True, inplace=True)
    return d


# ------------------------------------------------------------------ models
class Models:
    def __init__(self, raw_df):
        self.raw_df = raw_df.copy()
        d = self.df = clean_pipeline_df(raw_df)
        d["pass_status"] = (d["final_grade"] >= PASS_MARK).astype(int)

        self.features = [c for c in d.columns if c not in ["final_grade", "pass_status"] + DROPPED]
        X = d[self.features]
        self.num = X.select_dtypes(np.number).columns.tolist()
        self.cat = X.select_dtypes(exclude=np.number).columns.tolist()

        Xa, Xb, ya, yb = train_test_split(X, d["final_grade"], test_size=0.2, random_state=SEED)
        Xc, Xd, yca, ycb = train_test_split(
            X, d["pass_status"], test_size=0.2, random_state=SEED, stratify=d["pass_status"]
        )

        self.m, self.score = {}, {}

        # 1. Linear Regression (all selected features)
        lr = Pipeline([("p", self._pre()), ("m", LinearRegression())])
        lr.fit(Xa, ya)
        self.m["Linear Regression"] = lr
        self.score["Linear Regression"] = (
            "Predicts final grade (0-20) on all selected features. Test R² = %.3f." % r2_score(yb, lr.predict(Xb))
        )

        # 2. Polynomial Regression (degree=2 on top correlated predictors)
        poly_cols = [c for c in POLY_TOP_FEATURES if c in self.features]
        self.poly_cols = poly_cols
        pr = Pipeline([
            ("i", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("s", StandardScaler()),
            ("m", LinearRegression()),
        ])
        pr.fit(Xa[poly_cols], ya)
        self.m["Polynomial Regression"] = pr
        self.score["Polynomial Regression"] = (
            "Degree-2 polynomial fit on top correlated features. Test R² = %.3f." % r2_score(yb, pr.predict(Xb[poly_cols]))
        )

        # 3. Logistic Regression (Pass / Fail)
        logr = Pipeline([("p", self._pre()), ("m", LogisticRegression(max_iter=2000, random_state=SEED))])
        logr.fit(Xc, yca)
        self.m["Logistic Regression"] = logr
        self.score["Logistic Regression"] = (
            "Classifies Pass/Fail (>=10). Test F1 = %.3f." % f1_score(ycb, logr.predict(Xd))
        )

        # 4. K-Means Clustering (K=3 on the same 7 features as the notebook)
        cl_cols = [c for c in CLUSTER_FEATURES if c in self.features]
        self.cl_cols = cl_cols
        self.kpre = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())])
        X_cl = self.kpre.fit_transform(d[cl_cols])
        self.km = KMeans(n_clusters=CLUSTER_K, random_state=SEED, n_init=10).fit(X_cl)
        d["cluster"] = self.km.labels_
        self.cl = d.groupby("cluster")["final_grade"].agg(["size", "mean"])
        sil = silhouette_score(X_cl, self.km.labels_)
        self.score["K-Means"] = (
            "Groups students into %d clusters (Silhouette = %.3f)." % (CLUSTER_K, sil)
        )

        # 5. Naive Bayes (GaussianNB)
        nb = Pipeline([("p", self._pre(dense=True)), ("m", GaussianNB())])
        nb.fit(Xc, yca)
        self.m["Naive Bayes"] = nb
        self.score["Naive Bayes"] = (
            "Probabilistic Pass/Fail classifier (GaussianNB). Test F1 = %.3f." % f1_score(ycb, nb.predict(Xd))
        )

        # 6. Decision Tree Classifier
        dt = Pipeline([
            ("p", self._pre(scale=False)),
            ("m", DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=SEED, class_weight="balanced")),
        ])
        dt.fit(Xc, yca)
        self.m["Decision Tree"] = dt
        self.score["Decision Tree"] = (
            "Rule-based Pass/Fail tree (max_depth=5). Test F1 = %.3f." % f1_score(ycb, dt.predict(Xd))
        )

        self.names = [
            "Linear Regression",
            "Polynomial Regression",
            "Logistic Regression",
            "K-Means",
            "Naive Bayes",
            "Decision Tree",
        ]

    def _pre(self, scale=True, dense=False):
        try:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
        except TypeError:
            enc = OneHotEncoder(handle_unknown="ignore", sparse=not dense)
        num_steps = [("i", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("s", StandardScaler()))
        return ColumnTransformer([
            ("n", Pipeline(num_steps), self.num),
            ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", enc)]), self.cat),
        ])

    def predict(self, algo, row):
        x = pd.DataFrame([row])[self.features]
        if algo == "K-Means":
            c = int(self.km.predict(self.kpre.transform(x[self.cl_cols]))[0])
            n, mean = int(self.cl.loc[c, "size"]), float(self.cl.loc[c, "mean"])
            return dict(
                main="Cluster %d" % c,
                sub="%d similar students, avg grade %.1f / 20" % (n, mean),
                ok=None,
                p=mean / 20.0,
            )
        if algo == "Linear Regression":
            g = float(np.clip(self.m[algo].predict(x)[0], 0, 20))
            return dict(
                main="%.1f / 20" % g,
                sub="Predicted final grade (Linear)",
                ok=g >= PASS_MARK,
                p=g / 20.0,
            )
        if algo == "Polynomial Regression":
            g = float(np.clip(self.m[algo].predict(x[self.poly_cols])[0], 0, 20))
            return dict(
                main="%.1f / 20" % g,
                sub="Predicted final grade (Polynomial deg=2)",
                ok=g >= PASS_MARK,
                p=g / 20.0,
            )
        pr = float(self.m[algo].predict_proba(x)[0][1])
        return dict(
            main="PASS" if pr >= 0.5 else "FAIL",
            sub="Probability of passing: %.0f%%" % (pr * 100),
            ok=pr >= 0.5,
            p=pr,
        )


# --------------------------------------------------------------------- Web UI
QUICK_INPUTS = ["subject", "weekly_study_time", "past_class_failures", "school_absences"]
INPUT_GROUPS = {
    "Personal & family": [
        "student_gender", "student_age", "home_area", "family_size", "parent_status",
        "mother_education_level", "father_education_level",
    ],
    "Study & school": ["extra_paid_classes", "wants_higher_education", "internet_access"],
    "Lifestyle & activities": [
        "going_out_with_friends", "workday_alcohol_consumption", "weekend_alcohol_consumption",
        "extracurricular_activities", "attended_nursery_school",
    ],
}
INPUT_HELP = {
    "weekly_study_time": "1: under 2 hours, 2: 2 to 5 hours, 3: 5 to 10 hours, 4: over 10 hours.",
    "school_absences": "The desktop app caps absences at 20 when it cleans the dataset.",
}


@st.cache_resource(show_spinner="Training the six models…")
def fit_models(csv_data):
    # Use the bytes as the cache key so replacing the CSV triggers retraining.
    raw_df = pd.read_csv(BytesIO(csv_data))
    return Models(raw_df)


def student_input(feature, series, categorical):
    label = feature.replace("_", " ").capitalize()
    help_text = INPUT_HELP.get(feature)
    if categorical:
        choices = sorted(series.astype(str).unique())
        return st.selectbox(label, choices, index=choices.index(str(series.mode()[0])),
                            help=help_text, key=feature)
    return float(st.number_input(label, min_value=int(series.min()), max_value=int(series.max()),
                                 value=int(series.median()), step=1, help=help_text, key=feature))


def sidebar_inputs(models):
    with st.sidebar:
        st.header("Student profile")
        st.caption("Edit a value to update all six predictions.")
        row = {}

        def add_fields(fields):
            for feature in fields:
                if feature in models.features:
                    row[feature] = student_input(feature, models.df[feature], feature in models.cat)

        add_fields(QUICK_INPUTS)
        for group, fields in INPUT_GROUPS.items():
            with st.expander(group):
                add_fields(fields)
        remaining = [feature for feature in models.features if feature not in row]
        if remaining:
            with st.expander("Other inputs"):
                add_fields(remaining)
        return row


def result_card(column, name, result):
    with column.container(border=True):
        st.metric(name, result["main"])
        st.caption(result["sub"])
        if name in ("Logistic Regression", "Naive Bayes", "Decision Tree"):
            st.progress(result["p"])


def main():
    st.set_page_config(page_title="Student Performance Explorer", layout="wide",
                       initial_sidebar_state="expanded")
    st.title("Student Performance Explorer")
    st.write("Compare six machine learning models on the same student profile.")
    st.caption("Coursework demo · Passing grade: 10 out of 20")

    # Streamlit Community Cloud starts the app in the repository root.
    data_file = Path("student.csv")
    if not data_file.is_file():
        st.error("student.csv was not found. Start Streamlit from the repository root, next to student.csv.")
        st.stop()
    models = fit_models(data_file.read_bytes())
    profile = sidebar_inputs(models)
    results = {name: models.predict(name, profile) for name in models.names}

    st.subheader("Predicted final grade")
    grades = ("Linear Regression", "Polynomial Regression")
    for column, name in zip(st.columns(len(grades)), grades):
        result_card(column, name, results[name])

    st.subheader("Pass or fail")
    classifiers = ("Logistic Regression", "Naive Bayes", "Decision Tree")
    for column, name in zip(st.columns(len(classifiers)), classifiers):
        result_card(column, name, results[name])

    st.subheader("Cluster assignment")
    result_card(st, "K-Means", results["K-Means"])

    with st.expander("About the models"):
        st.caption(
            f"Trained on student.csv ({len(models.raw_df):,} rows before cleaning, "
            f"{len(models.df):,} after). Cluster IDs are group labels, not rankings."
        )
        for name in models.names:
            st.markdown(f"**{name}:** {models.score[name]}")
        st.caption("For learning and comparison, not for making decisions about individual students.")


if __name__ == "__main__":
    main()
