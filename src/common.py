"""Shared config, data loading and helpers for the Halden triage project."""
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

_env = ROOT / ".env"  # git-ignored file holding GEMINI_API_KEY / GROQ_API_KEY
if _env.exists():
    for _l in _env.read_text().splitlines():
        if "=" in _l and not _l.lstrip().startswith("#"):
            _k, _v = _l.split("=", 1)
            if _v.strip():
                os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

SEED = 42
LEARNER_KEY = "sangarajugupta"  # used with make_eval40.py; capitalisation and spaces do not matter
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "halden-triage"

# LLM config: free-tier model names change, so edit them here (or via env vars) only
LLM_CONFIG = {
    "router": {"provider": "gemini", "model": os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")},
    "second": {"provider": "groq", "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")},
    "screen": {"provider": "groq", "model": os.getenv("GROQ_SCREEN_MODEL", "openai/gpt-oss-20b")},
}

DESKS = [
    "Credit reporting", "Debt collection", "Cards", "Bank and transfers",
    "Mortgage", "Student loan", "Vehicle loan", "Other lending",
]


def load_sample():
    return pd.read_csv(DATA / "halden_sample.csv")


def load_eval40():
    return pd.read_csv(ROOT / "eval40.csv")


def load_drift():
    return pd.read_csv(DATA / "drift_window.csv")


def stratified_split(df):
    return train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["desk"])


# ---------------------------------------------------------------- LLM calls
CALL_LOG = OUT / "llm_calls.jsonl"
CALL_BUDGET = {"gemini": 150, "groq": 150}


def calls_used(provider=None):
    if not CALL_LOG.exists():
        return 0
    rows = [json.loads(l) for l in CALL_LOG.read_text().splitlines() if l.strip()]
    return sum(1 for r in rows if provider is None or r["provider"] == provider)


def _log_call(provider, model, purpose):
    with CALL_LOG.open("a") as f:
        f.write(json.dumps({"t": time.time(), "provider": provider, "model": model, "purpose": purpose}) + "\n")


def call_llm(role, system, user, purpose="", temperature=0.0, max_tokens=300, retries=2):
    """One chat call. Every attempt (including retries) is counted in outputs/llm_calls.jsonl."""
    cfg = LLM_CONFIG[role]
    provider, model = cfg["provider"], cfg["model"]
    last = None
    for attempt in range(retries + 1):
        if calls_used(provider) >= CALL_BUDGET[provider]:
            raise RuntimeError(f"Call budget for {provider} reached; stop and switch provider.")
        _log_call(provider, model, purpose)
        try:
            if provider == "gemini":
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                r = client.models.generate_content(
                    model=model, contents=user,
                    config=types.GenerateContentConfig(
                        system_instruction=system, temperature=temperature,
                        max_output_tokens=max_tokens,
                        thinking_config=types.ThinkingConfig(thinking_budget=0)))
                return r.text or ""
            if provider == "groq":
                from groq import Groq
                client = Groq(api_key=os.environ["GROQ_API_KEY"])
                r = client.chat.completions.create(
                    model=model, temperature=temperature, max_tokens=max(max_tokens, 400),
                    reasoning_effort="low",
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                return r.choices[0].message.content or ""
            raise ValueError(provider)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after retries: {last}")


# ------------------------------------------------------------ answer mapping
def map_to_desk(text):
    """Documented rule: strip quotes/punctuation, lower-case, exact match to a desk name.
    Otherwise accept the answer only if exactly one desk name appears in it.
    Anything else is 'UNPARSEABLE' (counted as wrong)."""
    t = re.sub(r"[\"'`*.\n]", " ", (text or "")).strip().lower()
    t = re.sub(r"\s+", " ", t)
    for d in DESKS:
        if t == d.lower():
            return d
    found = [d for d in DESKS if d.lower() in t]
    return found[0] if len(found) == 1 else "UNPARSEABLE"
