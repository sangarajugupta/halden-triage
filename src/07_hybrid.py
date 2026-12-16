"""Bonus: hybrid router. The classical model answers when it is confident; otherwise the complaint goes to the LLM.
Uses the LLM answers already saved for the eval-40, so it costs no extra calls.
Run: python src/07_hybrid.py
"""
import json
import warnings

import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from common import *  # noqa: F403

warnings.filterwarnings("ignore")
mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

df, ev = load_sample(), load_eval40()
train, test = stratified_split(df)
m = make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(C=10.0, max_iter=1000))
m.fit(train["narrative"], train["desk"])
llm = pd.read_csv(OUT / "c3_llm_answers.csv", keep_default_na=False)

proba_e = m.predict_proba(ev["narrative"])
conf_e = proba_e.max(1)
cls_e = m.classes_[proba_e.argmax(1)]
proba_h = m.predict_proba(test["narrative"])
conf_h = proba_h.max(1)
cls_h = m.classes_[proba_h.argmax(1)]

rows = []
for thr in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]:
    use_llm = conf_e < thr
    pred = np.where(use_llm, llm["pred"].values, cls_e)
    rows.append({"threshold": thr, "eval40_llm_calls": int(use_llm.sum()),
                 "eval40_calls_saved_pct": round(100 * (1 - use_llm.mean()), 1),
                 "eval40_accuracy": round(accuracy_score(ev["desk"], pred), 3),
                 "eval40_macro_f1": round(f1_score(ev["desk"], pred, average="macro", labels=DESKS), 3),
                 "heldout_share_sent_to_llm": round(float((conf_h < thr).mean()), 3),
                 "heldout_classical_acc_on_confident": round(float((cls_h[conf_h >= thr] == test["desk"].values[conf_h >= thr]).mean()), 3) if (conf_h >= thr).any() else None})
t = pd.DataFrame(rows)
t.to_csv(OUT / "bonus_hybrid.csv", index=False)
print(t.to_markdown(index=False))
with mlflow.start_run(run_name="bonus_hybrid"):
    mlflow.log_artifact(str(OUT / "bonus_hybrid.csv"))
    for _, r in t.iterrows():
        mlflow.log_metric(f"eval40_acc_thr_{r.threshold}", r.eval40_accuracy)
