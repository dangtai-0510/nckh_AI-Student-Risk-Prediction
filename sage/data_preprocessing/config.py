"""Paths, constants and feature groups shared by every module."""


import os, sys, re, gc, time, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import precision_score, recall_score, f1_score, fbeta_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SAGE_DATA", REPO / "data"))   # oulad/ (7 CSV files) and uci_697/data.csv
ROOT = Path(os.environ.get("SAGE_ROOT", REPO))
CACHE, RES = ROOT / "cache", ROOT / "results" / "runs"
for p in (CACHE, RES): p.mkdir(parents=True, exist_ok=True)
FEAT_SEED = 42                     # seed khi chọn đặc trưng và khi tính GRK-Means++ cố định cho OULAD (như tuần 3)
Q_MAX = 0.60                       # trần tỷ lệ cảnh báo (tuần 4: 50% → 60%)
BASE = ["LogReg", "DecisionTree", "RandomForest", "XGBoost"]
COMPS = BASE + ["XGB+Cluster", "ClusterRisk"]
MODELS = BASE + ["SAGE"]
N_RUNS, N_CURVE = 100, 10          # số lần chạy chính / số lần chạy cho đường cong theo mốc


ENR = ["code_module", "code_presentation", "id_student"]; CRS = ["code_module", "code_presentation"]
EDU = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2, "HE Qualification": 3, "Post Graduate Qualification": 4}
IMD = {f"{i*10}-{i*10+10}%": i for i in range(10)} | {"10-20": 1}
AGE = {"0-35": 0, "35-55": 1, "55<=": 2}
OULAD_GROUPS = {
    "G1": ["gender_M", "age_ord", "disability_Y", "imd_ord", "edu_ord"],
    "G2": ["num_of_prev_attempts", "studied_credits", "date_registration", "code_module"],
    "G3": ["mean_score", "min_score", "weighted_score", "n_fail_assess", "score_rel_course"],
    "G4": ["clicks_total", "active_days", "clicks_pct_in_course", "active_pct_in_course", "clicks_prestart",
           "activity_diversity", "forum_share", "quiz_share"],
    "G5": ["n_submitted", "n_missed", "submit_rate", "mean_days_early"],
    "G6": ["clicks_last14", "active_days_last14", "recent_share", "clicks_week_slope", "weeks_inactive",
           "days_since_last_active", "engagement_cv"]}
UCI_CAT = ["Application mode", "Course", "Previous qualification", "Marital status", "Mother's qualification", "Father's qualification"]
UCI_GROUPS = {
    "G1": ["Gender", "Age at enrollment", "Marital status", "International", "Displaced", "Educational special needs",
           "Mother's qualification", "Father's qualification"],
    "G2": ["Application mode", "Application order", "Course", "Daytime/evening attendance", "Previous qualification",
           "Previous qualification (grade)", "Admission grade", "admission_gap"],
    "G3": ["approved_1", "grade_1", "pass_ratio_1", "approved_2", "grade_2", "pass_ratio_2"],
    "G4": ["enrolled_1", "eval_per_unit_1", "credited_share_1", "enrolled_2", "eval_per_unit_2", "credited_share_2"],
    "G5": ["no_eval_ratio_1", "no_eval_ratio_2", "Debtor", "Tuition fees up to date", "Scholarship holder", "financial_risk_index"],
    "G6": ["grade_delta", "pass_ratio_delta", "approved_delta"]}
UCI_STAGE = {"Nhập học": lambda c: not re.search(r"_(1|2)$|delta", c),
             "Sau HK1": lambda c: not re.search(r"_2$|delta", c),
             "Sau HK2": lambda c: True}
CL_U = {"Nhập học": ["Age at enrollment", "Admission grade", "Previous qualification (grade)", "financial_risk_index",
                     "Tuition fees up to date", "Scholarship holder", "Debtor", "Displaced", "Application order"],
        "Sau HK1": ["pass_ratio_1", "grade_1", "eval_per_unit_1", "no_eval_ratio_1", "enrolled_1"],
        "Sau HK2": ["pass_ratio_2", "grade_2", "grade_delta", "pass_ratio_delta"]}
UCI_CUT = {"NH": "Nhập học", "HK1": "Sau HK1", "HK2": "Sau HK2"}
