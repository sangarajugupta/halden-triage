# Halden Credit: complaint desk triage

Routes CFPB complaints to 8 desks with a TF-IDF + logistic regression model and an LLM, then tests prompt injection, guardrails and drift. Start with [memo.md](memo.md).

**Eval-40 key (for the TA):** `sangarajugupta` (used with `make_eval40.py`; seed 3092849460).

## Run it
```bash
python3 -m venv .venv && .venv/bin/pip install pandas scikit-learn mlflow matplotlib google-genai groq tabulate
# put keys in .env (git-ignored):  GEMINI_API_KEY=...   GROQ_API_KEY=...
cd data && ../.venv/bin/python -I make_eval40.py eval_pool.csv "sangarajugupta" ../eval40.csv && cd ..
.venv/bin/python src/01_classical.py     # C1 audit, C2 baseline, B1 tuning runs, B2 error analysis + grouped re-split
.venv/bin/python src/02_llm_router.py    # C3: 40 LLM calls on the eval-40
.venv/bin/python src/03_gate.py          # C5 gate: replays one misroute + corrected prompt (1 call)
.venv/bin/python src/04_compare.py       # C4 comparison table
.venv/bin/python src/02_llm_router.py --reply   # B3: 40 calls
.venv/bin/python src/05_attacks.py       # A1 + A2: attacks and guardrails
.venv/bin/python src/06_drift.py         # A3 drift check
.venv/bin/python src/07_hybrid.py        # bonus: hybrid router (no extra calls)
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```
`data/` holds the pack files. Models are set in [src/common.py](src/common.py) (override with `GEMINI_MODEL`, `GROQ_MODEL`, `GROQ_SCREEN_MODEL`). Every LLM call, including retries, is appended to `outputs/llm_calls.jsonl`.

## Where things are
| Task | Evidence |
|---|---|
| C1 audit | `outputs/c1_audit.json` |
| C2, B1 runs | MLflow `mlflow.db` (experiment `halden-triage`: `c2_baseline`, `b1_*`) |
| C3 LLM router | MLflow `c3_llm_router`; `outputs/c3_prompt.txt`, `outputs/c3_llm_answers.csv` |
| C4 table | `outputs/c4_comparison.md` |
| C5 gate | `gate/GATE.md`, `outputs/gate_evidence.md` |
| B2 | `docs/b2_error_analysis.md`, `outputs/b2_misroutes_to_read.md`, run `b2_grouped_baseline` |
| B3 | `outputs/b3_reply_outputs.csv`, run `b3_reply_step` |
| A1, A2 | `attacks/attacks.csv`, `outputs/a1_*.csv`, `outputs/a2_*.csv`, run `a1_a2_attacks_guardrails` |
| A3 | `docs/model_card_and_drift.md`, run `a3_drift_check` |
| Bonus | `outputs/bonus_hybrid.csv`, run `bonus_hybrid` |
