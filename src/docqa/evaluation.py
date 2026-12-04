"""Retrieval evaluation: Hit@k and Mean Reciprocal Rank over a labelled question set."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .retrieval import Retriever
from .text import fold


@dataclass(frozen=True)
class Case:
    question: str
    document: str  # file name the answer lives in
    contains: str  # a phrase the relevant chunk must contain


@dataclass
class Report:
    k: int
    total: int = 0
    hits: int = 0
    reciprocal_ranks: list[float] = field(default_factory=list)
    misses: list[str] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    @property
    def mrr(self) -> float:
        return sum(self.reciprocal_ranks) / self.total if self.total else 0.0


def load_cases(path: Path) -> list[Case]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            cases.append(Case(raw["question"], raw["document"], raw["contains"]))
    return cases


def evaluate(retriever: Retriever, cases: list[Case], k: int = 5) -> Report:
    report = Report(k=k)
    for case in cases:
        report.total += 1
        hits = retriever.search(case.question, k)
        rank = next(
            (
                i
                for i, h in enumerate(hits, start=1)
                if h.chunk.document_name == case.document and fold(case.contains) in fold(h.chunk.text)
            ),
            None,
        )
        if rank is None:
            report.reciprocal_ranks.append(0.0)
            report.misses.append(case.question)
        else:
            report.hits += 1
            report.reciprocal_ranks.append(1.0 / rank)
    return report
