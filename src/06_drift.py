"""A3 drift check: the winning classical router vs drift_window.csv (Nov-Dec 2025).
Run: python src/06_drift.py
"""
import json
import warnings

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

from common import *  # noqa: F403

warnings.filterwarnings("ignore")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

win = json.load(open(OUT / "b1_winner.json"))
print("winner:", win)
P = win["params"]


def build():
    return make_pipeline(
        TfidfVectorizer(ngram_range=eval(P["ngram"]), min_df=int(P["min_df"]), sublinear_tf=True),
        LogisticRegression(C=float(P["C"]), class_weight=None if P["class_weight"] == "None" else P["class_weight"],
                           max_iter=1000))


df, drift = load_sample(), load_drift()
train, test = stratified_split(df)

m = build().fit(train["narrative"], train["desk"])
ph = m.predict(test["narrative"])
pd_ = m.predict(drift["narrative"])
held = dict(accuracy=accuracy_score(test["desk"], ph), macro_f1=f1_score(test["desk"], ph, average="macro", labels=DESKS))
dr = dict(accuracy=accuracy_score(drift["desk"], pd_), macro_f1=f1_score(drift["desk"], pd_, average="macro", labels=DESKS))

mix = pd.DataFrame({
    "sample_share": df["desk"].value_counts(normalize=True),
    "drift_share": drift["desk"].value_counts(normalize=True),
}).reindex(DESKS)
mix["diff_pts"] = (mix["drift_share"] - mix["sample_share"]) * 100
f1h = pd.Series(f1_score(test["desk"], ph, average=None, labels=DESKS), index=DESKS)
f1d = pd.Series(f1_score(drift["desk"], pd_, average=None, labels=DESKS), index=DESKS)
mix["f1_heldout"], mix["f1_drift"] = f1h, f1d
mix.round(4).to_csv(OUT / "a3_drift_by_desk.csv")

length = {
    "sample_median": float(df["narrative"].str.len().median()), "drift_median": float(drift["narrative"].str.len().median()),
    "sample_p99": float(df["narrative"].str.len().quantile(.99)), "drift_p99": float(drift["narrative"].str.len().quantile(.99)),
    "sample_XXXX_share": float(df["narrative"].str.contains("XXXX").mean()),
    "drift_XXXX_share": float(drift["narrative"].str.contains("XXXX").mean()),
}
# overlap of vocabulary: share of drift tokens unseen in training vocabulary
vec = m.steps[0][1]
vocab = set(vec.vocabulary_)
an = vec.build_analyzer()
toks = [t for s in drift["narrative"].head(2000) for t in an(s)]
oov = sum(t not in vocab for t in toks) / len(toks)

# model trained on the full sample (what would be in production)
mf = build().fit(df["narrative"], df["desk"])
pf = mf.predict(drift["narrative"])
full = dict(accuracy=accuracy_score(drift["desk"], pf), macro_f1=f1_score(drift["desk"], pf, average="macro", labels=DESKS))

out = {"heldout_train_split_model": held, "drift_train_split_model": dr, "drift_full_sample_model": full,
       "length": length, "oov_token_share_drift": oov,
       "drift_dates": [drift["date_received"].min(), drift["date_received"].max()],
       "sample_dates": [df["date_received"].min(), df["date_received"].max()]}
json.dump(out, open(OUT / "a3_drift.json", "w"), indent=2, default=float)
with mlflow.start_run(run_name="a3_drift_check"):
    mlflow.log_params({"model": win["winner"], **P})
    mlflow.log_metrics({"heldout_accuracy": held["accuracy"], "heldout_macro_f1": held["macro_f1"],
                        "drift_accuracy": dr["accuracy"], "drift_macro_f1": dr["macro_f1"],
                        "drift_full_model_accuracy": full["accuracy"], "drift_full_model_macro_f1": full["macro_f1"],
                        "oov_token_share": oov})
    mlflow.log_artifact(str(OUT / "a3_drift_by_desk.csv"))
print(json.dumps(out, indent=2, default=float))
print(mix.round(3).to_string())
