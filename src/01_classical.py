"""C1 audit + split, C2 baseline router, B1 tuning runs, B2 error analysis and grouped re-split.
Everything is logged to MLflow. Run: python src/01_classical.py
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from common import *  # noqa: F403

warnings.filterwarnings("ignore")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

df = load_sample()
ev = load_eval40()

# ------------------------------------------------------------------ C1 audit
shares = df["desk"].value_counts(normalize=True)
length = df["narrative"].str.len()
f60 = df["narrative"].str[:60]
shared_n = int(f60.duplicated(keep=False).sum())
audit = {
    "rows": len(df),
    "desk_share": shares.round(4).to_dict(),
    "majority_desk": shares.index[0],
    "majority_accuracy": round(float(shares.iloc[0]), 4),
    "median_len": float(length.median()),
    "p99_len": float(length.quantile(0.99)),
    "share_with_XXXX": round(float(df["narrative"].str.contains("XXXX").mean()), 4),
    "narratives_sharing_first60": shared_n,
}
(OUT / "c1_audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))

train, test = stratified_split(df)
print("split", len(train), len(test))


# ------------------------------------------------------------------ helpers
def build(ngram=(1, 1), C=1.0, class_weight=None, min_df=1):
    return make_pipeline(
        TfidfVectorizer(ngram_range=ngram, min_df=min_df, sublinear_tf=True),
        LogisticRegression(C=C, class_weight=class_weight, max_iter=1000))


def evaluate(model, X, y):
    p = model.predict(X)
    return p, accuracy_score(y, p), f1_score(y, p, average="macro", labels=DESKS)


def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(8), DESKS, rotation=45, ha="right")
    ax.set_yticks(range(8), DESKS)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run(name, params, split=None, notes=""):
    """Train on the train part, score on held-out part and eval-40, log everything."""
    tr, te = split if split else (train, test)
    model = build(**params)
    model.fit(tr["narrative"], tr["desk"])
    p, acc, f1 = evaluate(model, te["narrative"], te["desk"])
    pe, acc_e, f1_e = evaluate(model, ev["narrative"], ev["desk"])
    cm = confusion_matrix(te["desk"], p, labels=DESKS)
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**{k: str(v) for k, v in params.items()}, "seed": SEED,
                           "split": "grouped_first60" if split else "stratified_80_20",
                           "train_rows": len(tr), "test_rows": len(te)})
        mlflow.set_tag("notes", notes)
        mlflow.log_metrics({"accuracy": acc, "macro_f1": f1, "eval40_accuracy": acc_e,
                            "eval40_macro_f1": f1_e,
                            "eval40_misroutes_per_1000": (1 - acc_e) * 1000})
        pd.DataFrame(cm, index=DESKS, columns=DESKS).to_csv(OUT / f"cm_{name}.csv")
        plot_cm(cm, OUT / f"cm_{name}.png", name)
        mlflow.log_artifact(str(OUT / f"cm_{name}.csv"))
        mlflow.log_artifact(str(OUT / f"cm_{name}.png"))
    pd.DataFrame({"complaint_id": ev["complaint_id"], "true": ev["desk"], "pred": pe}).to_csv(
        OUT / f"eval40_pred_{name}.csv", index=False)
    print(f"{name:28s} acc={acc:.4f} macroF1={f1:.4f} | eval40 acc={acc_e:.3f} F1={f1_e:.3f}")
    return model, p, dict(name=name, accuracy=acc, macro_f1=f1, eval40_acc=acc_e, eval40_f1=f1_e), cm


results = []

# ------------------------------------------------------ C2 baseline (stratified)
base_params = dict(ngram=(1, 1), C=1.0, class_weight=None, min_df=1)
m0, p0, r0, cm0 = run("c2_baseline", base_params, notes="C2: TF-IDF + LR, defaults")
results.append(r0)

# ------------------------------------------- B1: change ONE thing at a time
variants = {
    "b1_balanced_weights": dict(base_params, class_weight="balanced"),
    "b1_ngram_1_2": dict(base_params, ngram=(1, 2)),
    "b1_C_10": dict(base_params, C=10.0),
    "b1_C_0.1": dict(base_params, C=0.1),
}
for n, prm in variants.items():
    _, _, r, _ = run(n, prm, notes="B1: one change vs c2_baseline")
    results.append(r)
res = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
res.to_csv(OUT / "b1_results.csv", index=False)
print(res.to_string(index=False))
winner = res.iloc[0]["name"]
print("WINNER by macro-F1:", winner)
win_params = base_params if winner == "c2_baseline" else variants[winner]
json.dump({"winner": winner, "params": {k: str(v) for k, v in win_params.items()}},
          open(OUT / "b1_winner.json", "w"), indent=2)

# ----------------------------------------------- B2: confused pairs (baseline)
off = cm0.copy().astype(int)
np.fill_diagonal(off, 0)
pairs = []
for i in range(8):
    for j in range(i + 1, 8):
        pairs.append((off[i, j] + off[j, i], DESKS[i], DESKS[j]))
pairs.sort(reverse=True)
top3 = pairs[:3]
print("top confused pairs:", top3)

mis = test.assign(pred=p0)
mis = mis[mis["desk"] != mis["pred"]]
lines = ["# Misrouted complaints for the top-3 confused desk pairs (baseline, stratified held-out)\n"]
for n, a, b in top3:
    lines.append(f"\n## {a} <-> {b}  ({n} misroutes)\n")
    sub = mis[((mis.desk == a) & (mis.pred == b)) | ((mis.desk == b) & (mis.pred == a))]
    for _, r in sub.sample(min(5, len(sub)), random_state=SEED).iterrows():
        lines.append(f"- true **{r.desk}**, predicted **{r.pred}** (product: {r['product']}): "
                     f"{r.narrative[:500].replace(chr(10), ' ')}\n")
(OUT / "b2_misroutes_to_read.md").write_text("".join(lines))

# ------------------------------------- B2: grouped re-split on first 60 chars
groups = df["narrative"].str[:60]
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_i, te_i = next(gss.split(df, df["desk"], groups))
gsplit = (df.iloc[tr_i], df.iloc[te_i])
_, _, rg, _ = run("b2_grouped_baseline", base_params, split=gsplit, notes="B2: grouped split, baseline params")
# how many held-out complaints share an opening with a training complaint in the stratified split
tr_open = set(train["narrative"].str[:60])
leak = int(test["narrative"].str[:60].isin(tr_open).sum())
b2 = {"stratified": r0, "grouped": rg, "stratified_test_rows_sharing_opening_with_train": leak,
      "top3_pairs": [[int(n), a, b] for n, a, b in top3]}
json.dump(b2, open(OUT / "b2_results.json", "w"), indent=2, default=float)
print(json.dumps(b2, indent=2, default=float))
