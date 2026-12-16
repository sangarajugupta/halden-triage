"""C5 LLM task gate: replay the exact original prompt/response for one misrouted eval-40 complaint,
then run the corrected prompt on the same complaint (1 call). Critique is written by hand in gate/GATE.md.
Run: python src/03_gate.py
"""
import importlib
import re

import pandas as pd

from common import *  # noqa: F403

llm = importlib.import_module("02_llm_router")
GATE_IDX = 3  # row in eval40.csv: true Vehicle loan, original router said Credit reporting

CORRECTED_SYSTEM = llm.ROUTER_SYSTEM.replace(
    "Answer with exactly one desk name from the list above and nothing else.",
    """Decision rules:
1. Choose Credit reporting only when the complaint is mainly about what a credit bureau or credit report shows AND the text gives no clue about which kind of lender or account is involved.
2. If the text names or clearly implies a product (car, auto, loan type, card, mortgage, student loan), route to that product's desk even when the complaint is about wrong reporting by that lender.
3. Statutes are weak evidence: do not decide on a law citation alone (for example 15 USC 1681 appears in many desks' complaints; 1666 concerns credit card billing errors).
4. If the text does not say what kind of account it is, still give your best desk but set Confidence to low.

Answer in exactly this format, three lines and nothing else:
Desk: <one desk name from the list>
Confidence: high, medium or low
Evidence: <the exact words from the complaint that decided it, or "none">""")


def main():
    ev = load_eval40()
    ans = pd.read_csv(OUT / "c3_llm_answers.csv", keep_default_na=False)
    r = ev.iloc[GATE_IDX]
    orig_user = llm.user_msg(r["narrative"])
    lines = ["# Original (exact)\n", "## System prompt\n", llm.ROUTER_SYSTEM, "\n\n## User message\n", orig_user,
             "\n\n## Response\n", ans.iloc[GATE_IDX]["raw"], f"\n\nTrue desk: {r['desk']}\n"]
    raw = call_llm("router", CORRECTED_SYSTEM, orig_user, purpose="c5_gate_corrected", max_tokens=150)
    lines += ["\n# Corrected (exact)\n", "## System prompt\n", CORRECTED_SYSTEM, "\n\n## Response\n", raw, "\n"]
    (OUT / "gate_evidence.md").write_text("".join(lines))
    print(raw)


if __name__ == "__main__":
    main()
