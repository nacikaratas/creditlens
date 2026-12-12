"""The use case: score an application, explain it, and persist the immutable decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from creditlens.application.ports import (
    DecisionRecord,
    DecisionRepository,
    LoadedModel,
    ModelProvider,
    NoticeFact,
    NoticeFacts,
    NoticeWriter,
    ShadowResult,
)
from creditlens.domain.applicant import Applicant, AuditProfile
from creditlens.domain.reasons import Reason, principal_reasons
from creditlens.domain.recourse import Recourse, find_recourse
from creditlens.domain.scorecard import decide, pd_to_score

PD_DECIMALS = 7  # the precision the database stores; decisions are taken on the stored value, never on float dust
CUTOFF_DECIMALS = 6


@dataclass(frozen=True, slots=True)
class Scored:
    version: str
    pd: float
    score: int
    outcome: str
    cutoff_pd: float
    base_log_odds: float
    contributions: dict[str, float]
    reasons: tuple[Reason, ...]


def score_with(loaded: LoadedModel, applicant: Applicant) -> Scored:
    pd = round(loaded.model.predict_pd(applicant), PD_DECIMALS)
    cutoff = round(loaded.cutoff_pd, CUTOFF_DECIMALS)
    contributions, base = loaded.model.contributions(applicant)
    outcome = decide(pd, cutoff)
    reasons = tuple(principal_reasons(contributions)) if outcome == "decline" else ()
    return Scored(loaded.version, pd, pd_to_score(pd), outcome, cutoff, base, contributions, reasons)


def _display(feature: str, value: Any) -> float | str:
    return round(float(value), 2) if isinstance(value, int | float) else str(value)


class DecisionService:
    def __init__(self, models: ModelProvider, repo: DecisionRepository, notices: NoticeWriter) -> None:
        self._models = models
        self._repo = repo
        self._notices = notices

    def preview(self, applicant: Applicant) -> tuple[Scored, tuple[Recourse, ...]]:
        """Score without persisting anything (the 'what if' tool)."""
        champion = self._models.active().champion
        scored = score_with(champion, applicant)
        recourse = self._recourse(champion, applicant) if scored.outcome == "decline" else ()
        return scored, recourse

    def decide(
        self, applicant: Applicant, audit: AuditProfile | None = None, external_ref: str | None = None
    ) -> tuple[int, DecisionRecord, bool]:
        active = self._models.active()
        scored = score_with(active.champion, applicant)
        shadows = tuple(
            ShadowResult(s.version, s.outcome, s.pd, s.score)
            for s in (score_with(m, applicant) for m in active.shadows)
        )
        notice = source = None
        recourse: tuple[Recourse, ...] = ()
        if scored.outcome == "decline":
            recourse = self._recourse(active.champion, applicant)
            facts = self._facts(scored, applicant, active.champion, recourse)
            notice, source = self._notices.write(facts)
        record = DecisionRecord(
            applicant=applicant,
            audit=audit,
            external_ref=external_ref,
            model_version=scored.version,
            outcome=scored.outcome,
            pd=scored.pd,
            score=scored.score,
            cutoff_pd=scored.cutoff_pd,
            base_log_odds=scored.base_log_odds,
            contributions=scored.contributions,
            reasons=scored.reasons,
            notice=notice,
            notice_source=source,
            recourse=recourse,
            shadows=shadows,
        )
        decision_id, created = self._repo.save(record)
        return decision_id, record, created

    @staticmethod
    def _recourse(champion: LoadedModel, applicant: Applicant) -> tuple[Recourse, ...]:
        cutoff = round(champion.cutoff_pd, CUTOFF_DECIMALS)
        return tuple(find_recourse(applicant, lambda a: round(champion.model.predict_pd(a), PD_DECIMALS), cutoff)[:2])

    @staticmethod
    def _facts(
        scored: Scored, applicant: Applicant, champion: LoadedModel, recourse: tuple[Recourse, ...]
    ) -> NoticeFacts:
        reference = champion.card.get("reference_approved_median", {})
        values = {**applicant.to_dict(), "loan_to_income": applicant.loan_to_income}
        return NoticeFacts(
            score=scored.score,
            reasons=tuple(
                NoticeFact(
                    r.feature,
                    r.text,
                    _display(r.feature, values.get(r.feature, "")),
                    _display(r.feature, reference.get(r.feature, "")),
                )
                for r in scored.reasons
            ),
            recourse=recourse,
        )
