"""WHISP-464: Vector search & hybrid RAG accuracy benchmark."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.rag_helper import rag_answer


CORPUS = [
    ("Whisper Lang compiles to native executables.", "native executables"),
    ("Haversine calculates great-circle distance.", "great-circle distance"),
    ("ChatSession manages bounded token windows.", "token windows"),
    ("ToolApprovalGuard enforces human-approval hooks.", "human-approval hooks"),
]


def run_vec_rag_benchmark() -> Dict[str, float]:
    docs = [d for d, _ in CORPUS]
    hits = 0
    t0 = time.perf_counter()
    for doc, query in CORPUS:
        res = rag_answer(query, docs, top_k=1)
        if res.citations and docs[int(res.citations[0]["index"])] == doc:
            hits += 1
    elapsed_s = time.perf_counter() - t0
    return {
        "queries": float(len(CORPUS)),
        "top1_accuracy": hits / len(CORPUS),
        "elapsed_s": round(elapsed_s, 6),
    }


def main() -> int:
    print(json.dumps(run_vec_rag_benchmark(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
