#!/usr/bin/env python3
"""
Deterministic evaluation harness for satlib-ai with AICR-SEC-06 inline PII/secret scrubbing.
"""

import json
import pathlib
import re
from generate_reward import score_prompt_completion

_PII_SCRUB = [
    (re.compile(r"\bsc1\.[A-Za-z0-9_\-\.]+"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsc_(?:cid|sec|rt)_[A-Za-z0-9_\-]+"), "[REDACTED_CLIENT_CRED]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-\.:=]+"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"), "[REDACTED_JWT]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9_\-]{12,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_\-]{12,}"), "[REDACTED_KEY]"),
    (re.compile(r"postgres(?:ql)?://[^\s'\"]+", re.I), "[REDACTED_DB_URL]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
]


def scrub_trace(text: str) -> str:
    out = text
    for pat, repl in _PII_SCRUB:
        out = pat.sub(repl, out)
    return out


def evaluate_dataset(jsonl_path: pathlib.Path) -> float:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scores = []
    for r in rows:
        sector = r.get("sector", "")
        assistant_text = scrub_trace(r["messages"][-1]["content"])
        scores.append(score_prompt_completion(assistant_text, expected_sector=sector))
    avg = round(sum(scores) / max(1, len(scores)), 4)
    print(f"EVAL_SAMPLES={len(scores)} AVG_REWARD={avg} MIN_REWARD={min(scores)}")
    assert avg >= 0.95, f"Average reward below threshold: {avg}"
    return avg


if __name__ == "__main__":
    ds_path = pathlib.Path(__file__).resolve().parent / "data" / "sample_train.jsonl"
    evaluate_dataset(ds_path)
    # Negative leak check
    leaked_score = score_prompt_completion("Role: Dev\nContext: C\nTask: T\nConstraints: C\nOutput Format: O\nsk-1234567890abcdef", "dev-general")
    assert leaked_score < 0.7, f"Expected penalty on secret leak, got {leaked_score}"
    print("EVAL_HARNESS_PASS")
