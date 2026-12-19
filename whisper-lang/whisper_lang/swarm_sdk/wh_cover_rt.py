"""Runtime hit recorder for instrumented .wh programs (WHISP2-097-R2).

wh_coverage.py inserts `cov.hit("<file id>", <line>)` before each executable line of
an instrumented copy of a .wh file. This module counts those calls and writes the
counts as JSON to the path in WH_COVER_OUT when the process exits, including when
the program exits through a failed assertion.
"""
import atexit
import json
import os

_HITS = {}


def hit(file_id, line):
    key = str(file_id) + ":" + str(line)
    _HITS[key] = _HITS.get(key, 0) + 1


def _flush():
    path = os.environ.get("WH_COVER_OUT")
    if not path:
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_HITS, handle, sort_keys=True)


atexit.register(_flush)
