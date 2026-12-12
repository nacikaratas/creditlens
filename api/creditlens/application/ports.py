from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from creditlens.domain.applicant import Applicant, AuditProfile
from creditlens.domain.reasons import Reason
from creditlens.domain.recourse import Recourse


class ScoringModel(Protocol):
    version: str

    def predict_pd(self, applicant: Applicant) -> float: ...

    def contributions(self, applicant: Applicant) -> tuple[dict[str, float], float]: ...


@dataclass(frozen=True, slots=True)
class LoadedModel:
    model: ScoringModel
    cutoff_pd: float
    card: dict[str, Any] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return self.model.version


@dataclass(frozen=True, slots=True)
class ActiveModels:
    champion: LoadedModel
    shadows: tuple[LoadedModel, ...]


class ModelProvider(Protocol):
    def active(self) -> ActiveModels: ...


@dataclass(frozen=True, slots=True)
class ShadowResult:
    model_version: str
    outcome: str
    pd: float
    score: int


@dataclass(frozen=True, slots=True)
class NoticeFact:
    feature: str
    text: str
    your_value: float | str
    typical_approved_value: float | str


@dataclass(frozen=True, slots=True)
class NoticeFacts:
    score: int
    reasons: tuple[NoticeFact, ...]
    recourse: tuple[Recourse, ...]


class NoticeWriter(Protocol):
    def write(self, facts: NoticeFacts) -> tuple[str, str]:
        """(notice text, source: 'template' | 'llm')"""
        ...


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    applicant: Applicant
    audit: AuditProfile | None
    external_ref: str | None
    model_version: str
    outcome: str
    pd: float
    score: int
    cutoff_pd: float
    base_log_odds: float
    contributions: dict[str, float]
    reasons: tuple[Reason, ...]
    notice: str | None
    notice_source: str | None
    recourse: tuple[Recourse, ...]
    shadows: tuple[ShadowResult, ...]


class DecisionRepository(Protocol):
    def save(self, record: DecisionRecord) -> tuple[int, bool]:
        """(decision id, created). Idempotent on external_ref: a replay returns the existing decision, created=False."""
        ...
