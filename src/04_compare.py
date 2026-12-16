"""C4 comparison table: classical routers vs LLM router on the same eval-40.
Run: python src/04_compare.py
"""
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import *  # noqa: F403

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT)

ev = load_eval40()
rows = []


def add(name, pred):
    acc = accuracy_score(ev["desk"], pred)
    rows.append({"router": name, "accuracy": round(acc, 3),
                 "macro_f1": round(f1_score(ev["desk"], pred, average="macro", labels=DESKS), 3),
                 "misroutes_per_1000": round((1 - acc) * 1000)})


add("TF-IDF + LR baseline (C2)", pd.read_csv(OUT / "eval40_pred_c2_baseline.csv")["pred"])
add("TF-IDF + LR winner (C=10, B1)", pd.read_csv(OUT / "eval40_pred_b1_C_10.csv")["pred"])
add(f"LLM ({LLM_CONFIG['router']['model']})", pd.read_csv(OUT / "c3_llm_answers.csv", keep_default_na=False)["pred"])
t = pd.DataFrame(rows)
t.to_csv(OUT / "c4_comparison.csv", index=False)
(OUT / "c4_comparison.md").write_text(t.to_markdown(index=False))
print(t.to_markdown(index=False))

# per-desk correct counts out of 5 (eval-40 is 5 per desk)
llm = pd.read_csv(OUT / "c3_llm_answers.csv", keep_default_na=False)
cl = pd.read_csv(OUT / "eval40_pred_b1_C_10.csv")
per = pd.DataFrame({"classical_correct": (cl.true == cl.pred).groupby(cl.true).sum(),
                    "llm_correct": (llm.true == llm.pred).groupby(llm.true).sum()}).reindex(DESKS)
per.to_csv(OUT / "c4_per_desk_correct_of_5.csv")
print(per)
with mlflow.start_run(run_name="c4_comparison"):
    mlflow.log_artifact(str(OUT / "c4_comparison.csv"))
    mlflow.log_artifact(str(OUT / "c4_per_desk_correct_of_5.csv"))
