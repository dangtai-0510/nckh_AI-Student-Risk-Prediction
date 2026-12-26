"""The four base models (logistic regression, decision tree, random forest, XGBoost) and their preprocessing pipeline."""
from data_preprocessing.config import *

def make_baselines(pw, seed):
    return {"LogReg": LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"),
            "DecisionTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=seed),
            "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                                   n_jobs=1, random_state=seed),
            "XGBoost": XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=.8, colsample_bytree=.8,
                                     scale_pos_weight=pw, eval_metric="logloss", n_jobs=1, random_state=seed)}


def make_pipe(model, num, cat, scale):
    nst = [("imp", SimpleImputer(strategy="median", add_indicator=True))] + ([("sc", StandardScaler())] if scale else [])
    tr = [("num", Pipeline(nst), num)]
    if cat: tr.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="NA")),
                                        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False))]), cat))
    return Pipeline([("pre", ColumnTransformer(tr)), ("clf", model)])


def split_cols(df, feats, cat_list):
    cat = [c for c in feats if c in cat_list or df[c].dtype == object]; return [c for c in feats if c not in cat], cat
