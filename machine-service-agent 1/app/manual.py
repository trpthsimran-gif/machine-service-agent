"""Finds the right pages in a service manual (BM25 keyword search)."""
import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Plus

from app.machines import MachineType

DATA = Path(__file__).parent.parent / "data"
SMALL_WORDS = set("a an and are as at be by for from if in is it of on or out than that the this to up when with "
                  "machine normal normally now page rises falls high low wearing failing".split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


@lru_cache
def _built_in(key: str) -> list[dict]:
    return json.loads((DATA / f"manual_{key}.json").read_text("utf-8"))


def search(machine: MachineType, question: str, own_manual: list[dict] | None = None, limit: int = 3) -> list[dict]:
    """Uses the uploaded manual when there is one, otherwise the demo manual."""
    pages = own_manual or [s for s in _built_in(machine.key) if s["id"] not in machine.safety]
    texts = [_words(p["title"] + " " + p["title"] + " " + p["text"]) for p in pages]
    asked = _words(question)
    scores = BM25Plus(texts).get_scores(asked)
    # A page must share at least two real words with the question. Otherwise it is not an answer.
    useful = [i for i, t in enumerate(texts) if len((set(asked) & set(t)) - SMALL_WORDS) >= 2]
    return [pages[i] for i in sorted(useful, key=lambda i: scores[i], reverse=True)[:limit]]


def safety(machine: MachineType) -> list[dict]:
    return [s for s in _built_in(machine.key) if s["id"] in machine.safety]
