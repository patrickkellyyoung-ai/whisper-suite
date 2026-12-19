"""WHISP-440: std.memory - agent long-term episodic & semantic memory.

Two memory kinds in one store:

* **Episodic** - timestamped experience records (:class:`Episode`):
  free text, tags, metadata, and an importance weight in [0, 1].
* **Semantic** - structured facts (:class:`Fact`):
  ``(subject, predicate, object)`` triples with a confidence, often
  distilled from an episode via
  :meth:`AgentMemory.promote_episode_to_fact`.

>>> mem = AgentMemory()
... ep = mem.remember_episode("User asked about deque performance", tags=["qa"])
... mem.remember_fact("collections.deque", "append complexity", "O(1)", confidence=0.9)
... [r.id for r in mem.recall("deque performance")]
[...]

Recall ranks episodes and facts together by a transparent blend of
hash-embedding cosine similarity and token overlap (F1); scores are
comparable across kinds.  The store round-trips through JSON
(:meth:`AgentMemory.save` / :meth:`AgentMemory.load`, shared stdlib
``Result``), with stable sequential ids (``ep_0001``, ``fact_0001``).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from whisper_lang.stdlib.fs import Err, FsError, Ok
from whisper_lang.stdlib.vec_lib import cosine_similarity, hash_embed, tokenize

__all__ = ["AgentMemory", "Episode", "Fact", "RecallHit"]


def _check_unit(name: str, value: float) -> float:
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return v


@dataclass(frozen=True)
class Episode:
    id: str
    text: str
    tags: tuple = ()
    importance: float = 0.5
    ts: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "tags": list(self.tags),
                "importance": self.importance, "ts": self.ts,
                "metadata": dict(self.metadata)}

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        return cls(id=str(d["id"]), text=str(d["text"]),
                   tags=tuple(d.get("tags") or ()),
                   importance=float(d.get("importance", 0.5)),
                   ts=float(d.get("ts", 0.0)),
                   metadata=dict(d.get("metadata") or {}))


@dataclass(frozen=True)
class Fact:
    id: str
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source_episode: Optional[str] = None
    ts: float = 0.0

    @property
    def text(self) -> str:
        return f"{self.subject} {self.predicate} {self.object}"

    def to_dict(self) -> dict:
        return {"id": self.id, "subject": self.subject,
                "predicate": self.predicate, "object": self.object,
                "confidence": self.confidence,
                "source_episode": self.source_episode, "ts": self.ts}

    @classmethod
    def from_dict(cls, d: dict) -> "Fact":
        return cls(id=str(d["id"]), subject=str(d["subject"]),
                   predicate=str(d["predicate"]), object=str(d["object"]),
                   confidence=float(d.get("confidence", 1.0)),
                   source_episode=d.get("source_episode"),
                   ts=float(d.get("ts", 0.0)))


@dataclass(frozen=True)
class RecallHit:
    kind: str            # "episode" | "fact"
    id: str
    text: str
    score: float         # blended relevance in ~[0, 1], higher is better
    importance: float    # episode importance or fact confidence
    ts: float = 0.0
    tags: tuple = ()


class AgentMemory:
    """Episodic + semantic store with blended recall and JSON persistence."""

    def __init__(self, embed_dim: int = 128):
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        self._embed_dim = embed_dim
        self._episodes: dict = {}
        self._facts: dict = {}
        self._ep_seq = 0
        self._fact_seq = 0

    # -- storing --
    def remember_episode(self, text: str, tags=(), importance: float = 0.5,
                         metadata=None, ts: Optional[float] = None) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("episode text must be a non-empty string")
        self._ep_seq += 1
        ep_id = f"ep_{self._ep_seq:04d}"
        self._episodes[ep_id] = Episode(
            ep_id, text.strip(), tuple(tags),
            _check_unit("importance", importance),
            time.time() if ts is None else float(ts),
            dict(metadata or {}))
        return ep_id

    def remember_fact(self, subject: str, predicate: str, object_: str,
                      confidence: float = 1.0,
                      source_episode: Optional[str] = None,
                      ts: Optional[float] = None) -> str:
        parts = (subject, predicate, object_)
        if any(not isinstance(p, str) or not p.strip() for p in parts):
            raise ValueError("fact subject/predicate/object must be non-empty strings")
        if source_episode is not None and source_episode not in self._episodes:
            raise ValueError(f"source_episode {source_episode!r} does not exist")
        self._fact_seq += 1
        fact_id = f"fact_{self._fact_seq:04d}"
        self._facts[fact_id] = Fact(
            fact_id, subject.strip(), predicate.strip(), object_.strip(),
            _check_unit("confidence", confidence), source_episode,
            time.time() if ts is None else float(ts))
        return fact_id

    def promote_episode_to_fact(self, episode_id: str, subject: str,
                                predicate: str, object_: str,
                                confidence: float = 1.0) -> str:
        """Distill a fact whose provenance points back at the episode."""
        if episode_id not in self._episodes:
            raise KeyError(f"unknown episode {episode_id!r}")
        return self.remember_fact(subject, predicate, object_,
                                  confidence=confidence,
                                  source_episode=episode_id)

    # -- access --
    def get_episode(self, episode_id: str) -> Optional[Episode]:
        return self._episodes.get(episode_id)

    def get_fact(self, fact_id: str) -> Optional[Fact]:
        return self._facts.get(fact_id)

    def episodes(self, tag: Optional[str] = None) -> list:
        eps = [self._episodes[k] for k in sorted(self._episodes)]
        if tag is not None:
            eps = [e for e in eps if tag in e.tags]
        return eps

    def facts(self, subject=None, predicate=None, object_=None) -> list:
        out = [self._facts[k] for k in sorted(self._facts)]
        if subject is not None:
            out = [f for f in out if f.subject == subject]
        if predicate is not None:
            out = [f for f in out if f.predicate == predicate]
        if object_ is not None:
            out = [f for f in out if f.object == object_]
        return out

    def forget(self, item_id: str) -> bool:
        if item_id in self._episodes:
            del self._episodes[item_id]
            # facts distilled from it keep their provenance string but
            # the episode is gone; provenance is historical, not a FK.
            return True
        if item_id in self._facts:
            del self._facts[item_id]
            return True
        return False

    def forget_below_importance(self, threshold: float) -> int:
        """Drop episodes with importance < threshold. Returns count removed."""
        _check_unit("threshold", threshold)
        doomed = [i for i, e in self._episodes.items() if e.importance < threshold]
        for i in doomed:
            del self._episodes[i]
        return len(doomed)

    def stats(self) -> dict:
        return {"episodes": len(self._episodes), "facts": len(self._facts),
                "episode_seq": self._ep_seq, "fact_seq": self._fact_seq}

    def __len__(self) -> int:
        return len(self._episodes) + len(self._facts)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._episodes or item_id in self._facts

    # -- recall --
    def _score(self, query_text: str, q_tokens: set, q_vec, text: str) -> float:
        t_tokens = set(tokenize(text))
        if not q_tokens or not t_tokens:
            overlap_f1 = 0.0
        else:
            hits = len(q_tokens & t_tokens)
            precision = hits / len(t_tokens)
            recall = hits / len(q_tokens)
            overlap_f1 = (2 * precision * recall / (precision + recall)
                          if precision + recall > 0 else 0.0)
        cosine = cosine_similarity(q_vec, hash_embed(text, dim=self._embed_dim))
        cos01 = (cosine + 1.0) / 2.0  # map [-1, 1] -> [0, 1]
        return 0.6 * overlap_f1 + 0.4 * cos01

    def recall(self, query: str, limit: int = 5, kinds=("episode", "fact"),
               min_importance: Optional[float] = None) -> list:
        """Blended relevance search across episodes and/or facts."""
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        for k in kinds:
            if k not in ("episode", "fact"):
                raise ValueError(f"unknown memory kind {k!r}")
        q_tokens = set(tokenize(query))
        q_vec = hash_embed(query, dim=self._embed_dim)
        hits: list = []
        if "episode" in kinds:
            for ep in self._episodes.values():
                if min_importance is not None and ep.importance < min_importance:
                    continue
                hits.append(RecallHit(
                    "episode", ep.id, ep.text,
                    self._score(query, q_tokens, q_vec, ep.text),
                    ep.importance, ep.ts, ep.tags))
        if "fact" in kinds:
            for fact in self._facts.values():
                if min_importance is not None and fact.confidence < min_importance:
                    continue
                hits.append(RecallHit(
                    "fact", fact.id, fact.text,
                    self._score(query, q_tokens, q_vec, fact.text),
                    fact.confidence, fact.ts, ()))
        hits.sort(key=lambda h: (-h.score, -h.ts, h.id))
        return hits[:limit]

    # -- persistence (stdlib Result) --
    def save(self, path: Union[str, Path]):
        payload = {
            "format": "whisp-memory-v1",
            "embed_dim": self._embed_dim,
            "episode_seq": self._ep_seq,
            "fact_seq": self._fact_seq,
            "episodes": [self._episodes[k].to_dict() for k in sorted(self._episodes)],
            "facts": [self._facts[k].to_dict() for k in sorted(self._facts)],
        }
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            return Err(FsError("EIO", f"cannot save memory: {exc}"))
        return Ok(str(path))

    @classmethod
    def load(cls, path: Union[str, Path]):
        p = Path(path)
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Err(FsError("ENOENT", f"memory file not found: {p}"))
        except (OSError, json.JSONDecodeError) as exc:
            return Err(FsError("EIO", f"cannot read memory file: {exc}"))
        if not isinstance(payload, dict) or payload.get("format") != "whisp-memory-v1":
            return Err(FsError("EFORMAT", "not a whisp-memory-v1 file"))
        mem = cls(embed_dim=int(payload.get("embed_dim", 128)))
        try:
            for d in payload.get("episodes", []):
                ep = Episode.from_dict(d)
                mem._episodes[ep.id] = ep
            for d in payload.get("facts", []):
                fact = Fact.from_dict(d)
                mem._facts[fact.id] = fact
            mem._ep_seq = int(payload.get("episode_seq", 0))
            mem._fact_seq = int(payload.get("fact_seq", 0))
        except (KeyError, TypeError, ValueError) as exc:
            return Err(FsError("EFORMAT", f"corrupt memory entry: {exc}"))
        return Ok(mem)
