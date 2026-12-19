import json
import time
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUM = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
       "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CAT = ["line", "contract"]

df = pd.read_csv("outputs/subscriber_features.csv")          # file order, never sorted
for c in ("tickets_90d", "high_priority_tickets"):
    df[c] = df[c].fillna(0)
X = pd.get_dummies(df[NUM + CAT], columns=CAT, drop_first=True).astype(float)
y = df["churned"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr(**kw):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kw)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


# ---- Task 1: split and baseline
base = {"train_rows": len(X_tr), "test_rows": len(X_te),
        "train_churners": int(y_tr.sum()), "test_churners": int(y_te.sum()),
        "lazy_accuracy": round(float((y_te == 0).mean()), 4), "lazy_recall": 0}

# ---- Task 2: leakage scan and comparison
scan = df[NUM].copy()
scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(scan["avg_resolution_hours"].median())
scan["retention_offer_declined"] = df["retention_offer_declined"]
scan["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
rows = []
for c in scan.columns:
    a = roc_auc_score(y, scan[c])
    auc = max(a, 1 - a)
    rows.append((c, round(auc, 4), bool(auc >= 0.90)))
pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
    "outputs/leakage_scan.csv", index=False)

X_leak = X.copy()
X_leak["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
X_leak["cancellation_reason"] = df["cancellation_reason"].notna().astype(float)
comp = []
for variant, XX in (("clean", X), ("with_leaks", X_leak)):
    m = pipe(lr()).fit(XX.loc[X_tr.index], y_tr)
    auc = roc_auc_score(y_te, m.predict_proba(XX.loc[X_te.index])[:, 1])
    coef = np.abs(m[-1].coef_[0])
    top = int(np.argmax(coef))
    comp.append((variant, round(auc, 4), round(float(coef[top]), 4),
                 round(float(np.median(np.delete(coef, top))), 4)))
pd.DataFrame(comp, columns=["variant", "test_auc", "largest_abs_coefficient",
                            "median_abs_other_coefficients"]).to_csv(
    "outputs/leakage_model_comparison.csv", index=False)

# ---- Task 3: sixteen models by cross-validation (clean features only)
MODELS = {"lr": lambda: lr()}
for k in (3, 5, 7, 9, 11):
    MODELS["knn_k%d" % k] = lambda k=k: KNeighborsClassifier(n_neighbors=k)
MODELS["knn_k7_manhattan"] = lambda: KNeighborsClassifier(n_neighbors=7, p=1)
MODELS["dt_entropy"] = lambda: DecisionTreeClassifier(criterion="entropy", random_state=SEED)
MODELS["dt_gini"] = lambda: DecisionTreeClassifier(random_state=SEED)
MODELS["dt_entropy_d4"] = lambda: DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
for n in (10, 20, 50, 100):
    MODELS["rf_%d" % n] = lambda n=n: RandomForestClassifier(n_estimators=n, random_state=SEED)
for r in (0.1, 0.5):
    MODELS["gb_lr%s" % r] = lambda r=r: GradientBoostingClassifier(
        learning_rate=r, max_depth=3, n_estimators=100, random_state=SEED)

out = []
for name, make in MODELS.items():
    r = cross_validate(pipe(make()), X_tr, y_tr, cv=cv(), return_train_score=True,
                       scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"})
    auc_m, auc_s = r["test_auc"].mean(), r["test_auc"].std(ddof=1)
    out.append((name, r["test_f1"].mean(), r["test_f1"].std(ddof=1), auc_m, auc_s,
                auc_m - 2 * auc_s, auc_m + 2 * auc_s, r["test_acc"].mean(),
                r["train_acc"].mean(), r["fit_time"].mean()))
pd.DataFrame(out, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
                           "cv_auc_low", "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean",
                           "fit_seconds_mean"]).round(4).to_csv("outputs/model_comparison.csv", index=False)

# ---- Task 4: imbalance three ways
imp = SimpleImputer(strategy="median").fit(X_tr)
sc = StandardScaler().fit(imp.transform(X_tr))
Xs_tr, Xs_te = sc.transform(imp.transform(X_tr)), sc.transform(imp.transform(X_te))
Xs_sm, y_sm = SMOTE(random_state=SEED).fit_resample(Xs_tr, y_tr)       # training rows only
base["smote_train_rows"], base["smote_train_churners"] = int(len(y_sm)), int(y_sm.sum())


def scores(model):
    p, pr = model.predict(Xs_te), model.predict_proba(Xs_te)[:, 1]
    return (accuracy_score(y_te, p), precision_score(y_te, p, zero_division=0),
            recall_score(y_te, p), f1_score(y_te, p), roc_auc_score(y_te, pr))


imb = [("none",) + scores(lr().fit(Xs_tr, y_tr)),
       ("class_weight_balanced",) + scores(lr(class_weight="balanced").fit(Xs_tr, y_tr)),
       ("smote",) + scores(lr().fit(Xs_sm, y_sm))]
pd.DataFrame(imb, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
    "outputs/imbalance_comparison.csv", index=False)
with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(base, f, indent=2)

# ---- Task 5: threshold by money
lr_pipe = pipe(lr()).fit(X_tr, y_tr)
proba = lr_pipe.predict_proba(X_te)[:, 1]
yt = y_te.to_numpy()
CONTACT, RETAIN, VALUE = 500, 0.35, 4800
thr_rows = []
for i in range(13):
    t = round(0.10 + 0.05 * i, 2)
    pred = proba >= t
    tp = int((pred & (yt == 1)).sum())
    fp = int((pred & (yt == 0)).sum())
    fn = int((~pred & (yt == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    thr_rows.append((t, tp, fp, fn, round(prec, 4), round(rec, 4), round(f1, 4),
                     tp * RETAIN * VALUE - (tp + fp) * CONTACT))
thr = pd.DataFrame(thr_rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])
thr.to_csv("outputs/threshold_table.csv", index=False)
dbl = thr[["threshold", "tp", "fp"]].copy()
dbl["net_value_inr_cost1000"] = dbl["tp"] * RETAIN * VALUE - (dbl["tp"] + dbl["fp"]) * 1000
dbl.to_csv("outputs/threshold_doubled_cost.csv", index=False)
best, f1best = thr.loc[thr["net_value_inr"].idxmax()], thr.loc[thr["f1"].idxmax()]   # idxmax: first = lower threshold
T = float(best["threshold"])
with open("outputs/chosen_threshold.json", "w") as f:
    json.dump({"threshold": T, "net_value_inr": float(best["net_value_inr"]),
               "f1_optimal_threshold": float(f1best["threshold"]),
               "net_value_at_f1_optimal_inr": float(f1best["net_value_inr"])}, f, indent=2)

# ---- Task 6: coefficients and out-of-fold scores
pd.DataFrame({"feature": X.columns, "coefficient": lr_pipe[-1].coef_[0]}).round(4).to_csv(
    "outputs/lr_coefficients.csv", index=False)
oof = cross_val_predict(pipe(lr()), X, y, cv=cv(), method="predict_proba")[:, 1].round(4)
band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band}).to_csv(
    "outputs/churn_scores.csv", index=False)
bands = pd.Series(band)
with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump({"oof_roc_auc": float(roc_auc_score(y, oof)), "threshold": T,
               "rows_per_band": {b: int((bands == b).sum()) for b in ("High", "Medium", "Low")},
               "churn_rate_per_band": {b: float(y[bands == b].mean()) for b in ("High", "Medium", "Low")}},
              f, indent=2)
print("part D done, threshold", T)