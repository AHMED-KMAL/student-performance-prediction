
import os
import json
import warnings
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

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

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_CANDIDATES = [
    os.path.join(BASE, "student.csv"),
    os.path.join(BASE, "students.csv"),
]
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


def load_or_generate_df():
    for path in CSV_CANDIDATES:
        if os.path.exists(path):
            return pd.read_csv(path), os.path.basename(path)

    # Fallback dataset matching the exact 22-column project schema if no CSV sits next to app.py
    np.random.seed(SEED)
    n = 1029
    data = {
        "student_gender": np.random.choice(["F", "M"], size=n),
        "student_age": np.random.choice(
            [15, 16, 17, 18, 19, 20, 21, 22],
            size=n,
            p=[0.18, 0.27, 0.26, 0.20, 0.06, 0.015, 0.01, 0.005],
        ),
        "home_area": np.random.choice(["Urban", "Rural"], size=n, p=[0.72, 0.28]),
        "family_size": np.random.choice(["GT3", "LE3"], size=n, p=[0.71, 0.29]),
        "parent_status": np.random.choice(["T", "A"], size=n, p=[0.88, 0.12]),
        "mother_education_level": np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.01, 0.19, 0.28, 0.24, 0.28]),
        "father_education_level": np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.01, 0.24, 0.31, 0.23, 0.21]),
        "travel_time_to_school": np.random.choice([1, 2, 3, 4], size=n, p=[0.60, 0.29, 0.08, 0.03]),
        "weekly_study_time": np.random.choice([1, 2, 3, 4], size=n, p=[0.30, 0.48, 0.16, 0.06]),
        "past_class_failures": np.random.choice([0, 1, 2, 3], size=n, p=[0.82, 0.11, 0.04, 0.03]),
        "extra_paid_classes": np.random.choice(["yes", "no"], size=n, p=[0.22, 0.78]),
        "extracurricular_activities": np.random.choice(["yes", "no"], size=n, p=[0.50, 0.50]),
        "attended_nursery_school": np.random.choice(["yes", "no"], size=n, p=[0.80, 0.20]),
        "wants_higher_education": np.random.choice(["yes", "no"], size=n, p=[0.91, 0.09]),
        "internet_access": np.random.choice(["yes", "no"], size=n, p=[0.79, 0.21]),
        "free_time_after_school": np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.06, 0.17, 0.40, 0.26, 0.11]),
        "going_out_with_friends": np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.07, 0.26, 0.33, 0.21, 0.13]),
        "workday_alcohol_consumption": np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.70, 0.19, 0.07, 0.02, 0.02]),
        "weekend_alcohol_consumption": np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.38, 0.22, 0.20, 0.13, 0.07]),
        "school_absences": np.random.exponential(scale=4.5, size=n).astype(int),
        "subject": np.random.choice(["Math", "Portuguese"], size=n, p=[0.38, 0.62]),
    }
    df_base = pd.DataFrame(data)
    outlier_idx = np.random.choice(df_base.index, size=27, replace=False)
    df_base.loc[outlier_idx, "school_absences"] = np.random.randint(22, 76, size=27)

    grade = (
        11.2
        - 1.85 * df_base["past_class_failures"]
        + 0.65 * (df_base["weekly_study_time"] - 2)
        + 0.45 * (df_base["mother_education_level"] - 2)
        + 0.25 * (df_base["father_education_level"] - 2)
        - 0.25 * (df_base["workday_alcohol_consumption"] - 1)
        - 0.03 * np.clip(df_base["school_absences"], 0, 25)
        + np.random.normal(0, 2.3, size=n)
    )
    df_base["final_grade"] = np.clip(np.round(grade), 0, 20).astype(int)
    dups = df_base.sample(15, random_state=SEED)
    df_full = pd.concat([df_base, dups], ignore_index=True)
    return df_full, "synthetic_student_data.csv"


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


# --------------------------------------------------------------------- GUI
F = "Segoe UI"
THEMES = {
    "Midnight": dict(
        bg="#0f1220", panel="#161a2e", card="#1d2240", text="#e8eaf6", muted="#8f96b8",
        accent="#7c5cff", accent2="#b3a1ff", border="#2a3059", select="#2b3263",
        good="#35d49a", bad="#ff6b81", code="#141830", out="#6fe3b3",
    ),
    "Ocean": dict(
        bg="#071a24", panel="#0c2635", card="#103447", text="#e6f6fb", muted="#7fa8b8",
        accent="#12a9bd", accent2="#7fe6f2", border="#1a4a60", select="#185169",
        good="#4be3a2", bad="#ff7a7a", code="#0a2432", out="#7ff0c0",
    ),
    "Daylight": dict(
        bg="#f1f3fa", panel="#ffffff", card="#ffffff", text="#1d2340", muted="#6b7394",
        accent="#4f46e5", accent2="#4f46e5", border="#dde1f0", select="#e6e8fb",
        good="#0f9d68", bad="#d93a55", code="#f1f3fa", out="#0b7a4d",
    ),
    "Sunset": dict(
        bg="#fff4ec", panel="#ffffff", card="#fffaf6", text="#3a2a24", muted="#9a7b6c",
        accent="#e8582a", accent2="#e8582a", border="#f0d9cb", select="#ffe3d2",
        good="#2a9a6a", bad="#d6334f", code="#fbeee4", out="#1f7a52",
    ),
}

GROUPS = [
    ("Personal & Family", ["student_gender", "student_age", "family_size", "parent_status", "mother_education_level", "father_education_level"]),
    ("Study & Performance", ["weekly_study_time", "past_class_failures", "school_absences", "extra_paid_classes", "wants_higher_education", "internet_access"]),
    ("Lifestyle & Habits", ["going_out_with_friends", "workday_alcohol_consumption", "weekend_alcohol_consumption", "extracurricular_activities", "attended_nursery_school", "subject"]),
]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Student Project Explorer")
        self.geometry("1280x800")
        self.minsize(1100, 680)
        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self.reg, self.texts, self.trees, self.navs = [], [], [], {}
        self.raw_df, self.csv_label = load_or_generate_df()
        self.df = clean_pipeline_df(self.raw_df)
        self.models, self.last, self.opened, self.active = None, None, {}, None
        self.res_ready = False
        self.T = THEMES["Midnight"]
        self.build_shell()
        self.apply_theme("Midnight")
        # open straight on the predictor instead of the welcome screen
        self.open_item("Predictor")

    def R(self, w, **kw):
        self.reg.append((w, kw))
        self._paint(w, kw)
        return w

    def _paint(self, w, kw):
        try:
            w.configure(**{k: self.T.get(v, v) for k, v in kw.items()})
            return True
        except tk.TclError:
            return False

    def card(self, parent, title=None):
        c = self.R(tk.Frame(parent, highlightthickness=1), bg="card", highlightbackground="border")
        if title:
            self.R(tk.Label(c, text=title, font=(F, 12, "bold"), anchor="w"), bg="card", fg="accent2").pack(
                fill="x", padx=16, pady=(12, 6))
        return c

    def label(self, parent, text, bg="card", fg="text", font=(F, 10), **kw):
        return self.R(tk.Label(parent, text=text, font=font, **kw), bg=bg, fg=fg)

    def build_shell(self):
        head = self.R(tk.Frame(self), bg="panel")
        head.pack(fill="x")
        self.R(tk.Frame(head, height=3), bg="accent").pack(fill="x")
        row = self.R(tk.Frame(head), bg="panel")
        row.pack(fill="x", padx=18, pady=10)
        self.label(row, "Student Project Explorer", "panel", "text", (F, 16, "bold")).pack(side="left")
        self.label(row, "   notebook  |  clean dataset  |  6-model predictor", "panel", "muted").pack(side="left")
        self.theme_var = tk.StringVar(value="Midnight")
        cb = ttk.Combobox(row, textvariable=self.theme_var, values=list(THEMES), state="readonly", width=12)
        cb.pack(side="right")
        cb.bind("<<ComboboxSelected>>", lambda e: self.apply_theme(self.theme_var.get()))
        self.label(row, "Theme  ", "panel", "muted").pack(side="right")

        body = self.R(tk.Frame(self), bg="bg")
        body.pack(fill="both", expand=True)
        side = self.R(tk.Frame(body, width=240), bg="panel")
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        self.label(side, "NOTEBOOKS", "panel", "muted", (F, 9, "bold")).pack(anchor="w", padx=20, pady=(18, 6))
        nb_files = [f for f in sorted(os.listdir(BASE)) if f.endswith(".ipynb")]
        for f in nb_files:
            self.nav(side, f, "[nb]", lambda f=f: self.open_item(f))

        self.label(side, "DATA & TOOLS", "panel", "muted", (F, 9, "bold")).pack(anchor="w", padx=20, pady=(18, 6))
        self.nav(side, self.csv_label, "[csv]", lambda: self.open_item(self.csv_label))
        self.nav(side, "Predictor", "[ai]", lambda: self.open_item("Predictor"))

        self.label(side, "Right-click a tab to close it", "panel", "muted", (F, 9)).pack(side="bottom", pady=14)

        self.nb = ttk.Notebook(body)
        self.nb.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=(8, 0))
        self.nb.bind("<Button-3>", self.close_tab)
        self.nb.bind("<<NotebookTabChanged>>", self.sync_nav)

        bar = self.R(tk.Label(self, anchor="w", padx=16, pady=5, font=(F, 9)), bg="panel", fg="muted")
        bar.configure(
            text="Dropped weak features: "
            + ", ".join(c.replace("_", " ") for c in DROPPED)
            + "  |  Absences capped at %.0f" % ABSENCE_CAP
        )
        bar.pack(fill="x", side="bottom")

    def nav(self, parent, text, tag, cmd):
        lb = tk.Label(parent, text="  %s  %s" % (tag, text), anchor="w", font=(F, 10), cursor="hand2", padx=8, pady=8)
        lb.pack(fill="x", padx=12, pady=2)
        lb.bind("<Button-1>", lambda e: cmd())
        lb.bind("<Enter>", lambda e: lb.configure(bg=self.T["select"]))
        lb.bind("<Leave>", lambda e: self.paint_nav())
        self.navs[text] = lb

    def paint_nav(self):
        for k, lb in self.navs.items():
            on = k == self.active
            lb.configure(bg=self.T["select"] if on else self.T["panel"],
                         fg=self.T["accent2"] if on else self.T["text"])

    def sync_nav(self, _=None):
        try:
            self.active = self.nb.tab(self.nb.select(), "text")
        except tk.TclError:
            self.active = None
        self.paint_nav()

    def close_tab(self, e):
        try:
            i = self.nb.index("@%d,%d" % (e.x, e.y))
        except tk.TclError:
            return
        tab = self.nb.tabs()[i]
        for k in [k for k, v in self.opened.items() if str(v) == tab]:
            del self.opened[k]
        self.nb.forget(i)

    def apply_theme(self, name):
        T = self.T = THEMES[name]
        s = self.style
        self.configure(bg=T["bg"])
        s.configure(".", background=T["bg"], foreground=T["text"], bordercolor=T["border"], font=(F, 10))
        s.configure("TButton", background=T["card"], foreground=T["text"], bordercolor=T["border"],
                    focuscolor=T["card"], padding=(12, 6), relief="flat")
        s.map("TButton", background=[("active", T["select"])])
        s.configure("Accent.TButton", background=T["accent"], foreground="#ffffff", bordercolor=T["accent"],
                    padding=(20, 10), font=(F, 11, "bold"), focuscolor=T["accent"])
        s.map("Accent.TButton", background=[("active", T["accent"])], foreground=[("active", "#ffffff")])
        s.configure("Pill.TButton", background=T["code"], foreground=T["text"], bordercolor=T["border"],
                    padding=(10, 7), focuscolor=T["code"])
        s.map("Pill.TButton", background=[("active", T["select"])])
        s.configure("PillOn.TButton", background=T["accent"], foreground="#ffffff", bordercolor=T["accent"],
                    padding=(10, 7), focuscolor=T["accent"])
        s.map("PillOn.TButton", background=[("active", T["accent"])], foreground=[("active", "#ffffff")])
        for w in ("TCombobox", "TSpinbox", "TEntry"):
            s.configure(w, fieldbackground=T["code"], foreground=T["text"], background=T["card"],
                        bordercolor=T["border"], arrowcolor=T["accent2"], insertcolor=T["text"],
                        lightcolor=T["border"], darkcolor=T["border"], padding=4)
        s.map("TCombobox", fieldbackground=[("readonly", T["code"])], foreground=[("readonly", T["text"])],
              selectbackground=[("readonly", T["code"])], selectforeground=[("readonly", T["text"])])
        self.option_add("*TCombobox*Listbox.background", T["card"])
        self.option_add("*TCombobox*Listbox.foreground", T["text"])
        self.option_add("*TCombobox*Listbox.selectBackground", T["accent"])
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        s.configure("TNotebook", background=T["bg"], borderwidth=0, tabmargins=(8, 6, 0, 0))
        s.configure("TNotebook.Tab", background=T["panel"], foreground=T["muted"], padding=(18, 8), borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", T["card"])], foreground=[("selected", T["accent2"])])
        s.configure("Treeview", background=T["card"], fieldbackground=T["card"], foreground=T["text"],
                    rowheight=26, borderwidth=0)
        s.map("Treeview", background=[("selected", T["accent"])], foreground=[("selected", "#ffffff")])
        s.configure("Treeview.Heading", background=T["panel"], foreground=T["accent2"], font=(F, 10, "bold"),
                    relief="flat", padding=6)
        s.map("Treeview.Heading", background=[("active", T["select"])])
        for o in ("Vertical", "Horizontal"):
            s.configure(o + ".TScrollbar", troughcolor=T["bg"], background=T["border"], bordercolor=T["bg"],
                        arrowcolor=T["muted"], lightcolor=T["border"], darkcolor=T["border"])
        self.reg = [(w, kw) for w, kw in self.reg if self._paint(w, kw)]
        self.paint_nav()
        for t in list(self.texts):
            try:
                self.style_text(t)
            except tk.TclError:
                self.texts.remove(t)
        for tv in list(self.trees):
            try:
                tv.tag_configure("odd", background=T["card"])
                tv.tag_configure("even", background=T["code"])
            except tk.TclError:
                self.trees.remove(tv)
        if self.res_ready:
            self.show_result()

    def style_text(self, t):
        T = self.T
        t.configure(bg=T["card"], fg=T["text"], insertbackground=T["text"], selectbackground=T["accent"])
        for i, sz in enumerate((22, 17, 14), 1):
            t.tag_configure("h%d" % i, font=(F, sz, "bold"), foreground=T["accent2"], spacing1=12, spacing3=4)
        t.tag_configure("code", font=("Consolas", 10), background=T["code"], lmargin1=12, lmargin2=12, spacing1=2)
        t.tag_configure("out", font=("Consolas", 10), foreground=T["out"], lmargin1=12, lmargin2=12)
        t.tag_configure("lbl", font=(F, 9), foreground=T["muted"], spacing1=8)

    def open_item(self, name):
        if name in self.opened:
            self.nb.select(self.opened[name])
            return
        if name == "Predictor":
            fr = self.build_predictor()
        elif name.endswith(".ipynb"):
            fr = self.build_notebook(os.path.join(BASE, name))
        else:
            fr = self.build_csv(self.df)
        if fr is None:
            return
        self.nb.add(fr, text=name)
        self.nb.select(fr)
        self.opened[name] = fr

    def show_welcome(self):
        fr = self.R(tk.Frame(self.nb), bg="bg")
        mid = self.R(tk.Frame(fr), bg="bg")
        mid.place(relx=0.5, rely=0.45, anchor="center")
        self.label(mid, "Student Project Explorer", "bg", "accent2", (F, 28, "bold")).pack()
        self.label(
            mid,
            "Clean rows: %d  |  Features kept: %d  |  6 ML Models ready" % (len(self.df), len(self.df.columns) - len(DROPPED) - 1),
            "bg", "muted", (F, 11),
        ).pack(pady=(6, 22))
        row = self.R(tk.Frame(mid), bg="bg")
        row.pack()
        for n in list(self.navs):
            ttk.Button(
                row,
                text="Open " + n,
                style="Accent.TButton" if n == "Predictor" else "TButton",
                command=lambda n=n: self.open_item(n),
            ).pack(side="left", padx=6)
        self.nb.add(fr, text="Welcome")

    def build_notebook(self, path):
        fr = self.R(tk.Frame(self.nb), bg="bg")
        t = tk.Text(fr, wrap="word", padx=24, pady=14, font=(F, 11), relief="flat", borderwidth=0)
        sb = ttk.Scrollbar(fr, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        t.pack(fill="both", expand=True, padx=14, pady=14)
        self.texts.append(t)
        self.style_text(t)
        with open(path, encoding="utf-8") as f:
            cells = json.load(f).get("cells", [])
        for n, c in enumerate(cells, 1):
            src = "".join(c.get("source", []))
            # skip shell/magic cells (e.g. !pip install) - they add noise, not content
            if src.strip().startswith(("!", "%")):
                continue
            if c["cell_type"] == "markdown":
                for line in src.splitlines():
                    body = line.lstrip("#")
                    lvl = len(line) - len(body)
                    t.insert("end", (body.strip() if lvl else line) + "\n", ("h%d" % min(lvl, 3),) if lvl else ())
            else:
                t.insert("end", "In [%d]\n" % n, "lbl")
                t.insert("end", src + "\n", "code")
                for o in c.get("outputs", []):
                    txt = "".join(o.get("text", [])) or "".join(o.get("data", {}).get("text/plain", []))
                    if txt:
                        lines = txt.splitlines()
                        if len(lines) > 12:
                            txt = "\n".join(lines[:12]) + "\n... (%d more lines)" % (len(lines) - 12)
                        t.insert("end", txt + "\n", "out")
                    elif "image/png" in o.get("data", {}):
                        t.insert("end", "[plot output: run the notebook to see it]\n", "lbl")
        t.configure(state="disabled")
        return fr

    def build_csv(self, df):
        fr = self.R(tk.Frame(self.nb), bg="bg")
        bar = self.R(tk.Frame(fr), bg="bg")
        bar.pack(fill="x", padx=14, pady=(14, 8))
        q, sub = tk.StringVar(), tk.StringVar(value="All")
        self.label(bar, "Search", "bg", "muted").pack(side="left")
        ttk.Entry(bar, textvariable=q, width=32).pack(side="left", padx=8)
        if "subject" in df:
            ttk.Combobox(
                bar, textvariable=sub, values=["All"] + sorted(df["subject"].astype(str).unique()),
                width=14, state="readonly",
            ).pack(side="left")
        info = self.label(bar, "", "bg", "accent2", (F, 10, "bold"))
        info.pack(side="right")

        wrap = self.R(tk.Frame(fr, highlightthickness=1), bg="card", highlightbackground="border")
        wrap.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        tv = ttk.Treeview(wrap, columns=list(df.columns), show="headings")
        for c in df.columns:
            tv.heading(c, text=c, command=lambda c=c: sort(c))
            tv.column(c, width=max(85, len(c) * 9), anchor="w")
        ys = ttk.Scrollbar(wrap, command=tv.yview)
        xs = ttk.Scrollbar(wrap, orient="horizontal", command=tv.xview)
        tv.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        tv.pack(fill="both", expand=True)
        self.trees.append(tv)
        tv.tag_configure("odd", background=self.T["card"])
        tv.tag_configure("even", background=self.T["code"])
        st = {"col": None, "asc": True}

        def refresh(*_):
            d = df
            if sub.get() != "All" and "subject" in d:
                d = d[d["subject"] == sub.get()]
            if q.get():
                d = d[d.astype(str).apply(lambda s: s.str.contains(q.get(), case=False, regex=False)).any(axis=1)]
            if st["col"]:
                d = d.sort_values(st["col"], ascending=st["asc"])
            tv.delete(*tv.get_children())
            for i, r in enumerate(d.itertuples(index=False)):
                tv.insert("", "end", values=list(r), tags=("even" if i % 2 else "odd",))
            info.configure(text="%d of %d clean rows  |  %d columns" % (len(d), len(df), df.shape[1]))

        def sort(c):
            st["asc"] = not st["asc"] if st["col"] == c else True
            st["col"] = c
            refresh()

        q.trace_add("write", refresh)
        sub.trace_add("write", refresh)
        refresh()
        return fr

    def build_predictor(self):
        if self.models is None:
            self.config(cursor="watch")
            self.update()
            self.models = Models(self.raw_df)
            self.config(cursor="")
        M, df = self.models, self.df
        fr = self.R(tk.Frame(self.nb), bg="bg")
        fr.columnconfigure(0, weight=3)
        fr.columnconfigure(1, weight=2)
        left = self.R(tk.Frame(fr), bg="bg")
        left.grid(row=0, column=0, sticky="nsew", padx=(14, 7), pady=14)
        right = self.R(tk.Frame(fr), bg="bg")
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 14), pady=14)

        self.vars = {}
        groups = [(t, [c for c in cs if c in M.features]) for t, cs in GROUPS]
        placed = set(sum([g[1] for g in groups], []))
        rest = [c for c in M.features if c not in placed]
        if rest:
            groups.append(("Other", rest))

        for title, cols in groups:
            cd = self.card(left, title)
            cd.pack(fill="x", pady=(0, 10))
            grid = self.R(tk.Frame(cd), bg="card")
            grid.pack(fill="x", padx=16, pady=(0, 12))
            for i, c in enumerate(cols):
                r, k = divmod(i, 2)
                self.label(grid, c.replace("_", " ").capitalize(), anchor="w").grid(
                    row=r, column=k * 2, sticky="w", pady=4, padx=(0, 8))
                if c in M.cat:
                    v = tk.StringVar(value=str(df[c].mode()[0]))
                    w = ttk.Combobox(grid, textvariable=v, values=sorted(df[c].astype(str).unique()), state="readonly", width=17)
                else:
                    v = tk.StringVar(value=str(int(df[c].median())))
                    w = ttk.Spinbox(grid, from_=int(df[c].min()), to=int(df[c].max()), textvariable=v, width=17)
                w.grid(row=r, column=k * 2 + 1, sticky="w", pady=4, padx=(0, 22))
                self.vars[c] = v

        ac = self.card(right, "Algorithm")
        ac.pack(fill="x", pady=(0, 10))
        pills = self.R(tk.Frame(ac), bg="card")
        pills.pack(fill="x", padx=16)
        self.algo = tk.StringVar(value=M.names[0])
        self.pills = {}
        for i, n in enumerate(M.names):
            b = ttk.Button(pills, text=n, style="Pill.TButton", command=lambda n=n: self.pick(n))
            b.grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3)
            pills.columnconfigure(i % 2, weight=1)
            self.pills[n] = b

        self.note = self.label(ac, "", wraplength=320, justify="left", fg="muted")
        self.note.pack(anchor="w", padx=16, pady=(8, 8))
        ttk.Button(ac, text="Predict", style="Accent.TButton", command=self.run_predict).pack(
            fill="x", padx=16, pady=(0, 16))

        rc = self.card(right, "Result")
        rc.pack(fill="x", pady=(0, 10))
        self.badge = self.label(rc, "Press Predict", font=(F, 28, "bold"), anchor="w", fg="muted")
        self.badge.pack(fill="x", padx=16)
        self.sub = self.label(rc, "Adjust student features on the left.", fg="muted", anchor="w")
        self.sub.pack(fill="x", padx=16)
        self.bar = self.R(tk.Canvas(rc, height=12, highlightthickness=0), bg="code")
        self.bar.pack(fill="x", padx=16, pady=(10, 16))

        ec = self.card(right, "All 6 algorithms")
        ec.pack(fill="x")
        self.rows = {}
        for n in M.names:
            line = self.R(tk.Frame(ec), bg="card")
            line.pack(fill="x", padx=16, pady=2)
            self.label(line, n).pack(side="left")
            v = self.label(line, "-", font=(F, 10, "bold"), fg="muted")
            v.pack(side="right")
            self.rows[n] = v
        self.R(tk.Frame(ec, height=10), bg="card").pack()

        self.pick(M.names[0])
        self.res_ready = True
        return fr

    def pick(self, n):
        self.algo.set(n)
        for k, b in self.pills.items():
            b.configure(style="PillOn.TButton" if k == n else "Pill.TButton")
        self.note.configure(text=self.models.score[n])

    def run_predict(self):
        row = {}
        for c, v in self.vars.items():
            s = v.get()
            if c in self.models.num:
                try:
                    row[c] = float(s)
                except ValueError:
                    messagebox.showerror("Invalid value", "%s must be a number" % c.replace("_", " "))
                    return
            else:
                row[c] = s
        self.last = {n: self.models.predict(n, row) for n in self.models.names}
        self.show_result()

    def color_for(self, r):
        return self.T["accent2"] if r["ok"] is None else (self.T["good"] if r["ok"] else self.T["bad"])

    def show_result(self):
        if not self.last:
            return
        try:
            r = self.last[self.algo.get()]
            col = self.color_for(r)
            self.badge.configure(text=r["main"], fg=col)
            self.sub.configure(text=r["sub"], fg=self.T["text"])
            self.bar.update_idletasks()
            w = max(self.bar.winfo_width(), 100)
            self.bar.delete("all")
            self.bar.create_rectangle(0, 0, w, 12, fill=self.T["code"], width=0)
            self.bar.create_rectangle(0, 0, w * max(0.02, min(r["p"], 1)), 12, fill=col, width=0)
            for n, lb in self.rows.items():
                x = self.last[n]
                lb.configure(text=x["main"], fg=self.color_for(x))
        except tk.TclError:
            pass


if __name__ == "__main__":
    App().mainloop()
