"""The loan application, its validation and the model feature vector.

Protected attributes (gender, age) are deliberately NOT part of `FEATURE_NAMES`: they are carried as an `AuditProfile`
used only for fairness auditing, never for scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any


class InvalidApplication(ValueError):
    pass


class Purpose(StrEnum):
    DEBT_CONSOLIDATION = "debt_consolidation"
    HOME_IMPROVEMENT = "home_improvement"
    CAR = "car"
    EDUCATION = "education"
    BUSINESS = "business"
    OTHER = "other"


class HomeOwnership(StrEnum):
    RENT = "rent"
    MORTGAGE = "mortgage"
    OWN = "own"


class Gender(StrEnum):
    FEMALE = "female"
    MALE = "male"


PURPOSE_CODE = {p: i for i, p in enumerate(Purpose)}
HOME_CODE = {h: i for i, h in enumerate(HomeOwnership)}

# The model input, in order. Derived columns (loan_to_income) are computed, never user supplied.
FEATURE_NAMES: tuple[str, ...] = (
    "annual_income",
    "employment_years",
    "credit_history_years",
    "debt_to_income",
    "credit_utilization",
    "delinquencies_2y",
    "recent_inquiries_6m",
    "open_accounts",
    "loan_amount",
    "loan_term_months",
    "loan_to_income",
    "loan_purpose",
    "home_ownership",
)

# -1 / +1 forces the model to be monotonically decreasing / increasing in the feature (regulators like it; so do
# customers who ask "why did my score go DOWN when I paid more?"). 0 = unconstrained.
MONOTONE: dict[str, int] = {
    "annual_income": -1,
    "employment_years": -1,
    "credit_history_years": -1,
    "debt_to_income": 1,
    "credit_utilization": 1,
    "delinquencies_2y": 1,
    "recent_inquiries_6m": 1,
    "loan_to_income": 1,
}

ALLOWED_TERMS = (12, 24, 36, 48, 60, 72)
MIN_AGE = 18
MAX_AGE = 100


@dataclass(frozen=True, slots=True)
class AuditProfile:
    """Protected attributes. Used only to measure fairness, never as model input."""

    gender: Gender
    age: int

    @property
    def age_band(self) -> str:
        if self.age < 30:
            return "18-29"
        if self.age < 50:
            return "30-49"
        return "50+"


@dataclass(frozen=True, slots=True)
class Applicant:
    annual_income: float
    employment_years: float
    credit_history_years: float
    debt_to_income: float
    credit_utilization: float
    delinquencies_2y: int
    recent_inquiries_6m: int
    open_accounts: int
    loan_amount: float
    loan_term_months: int
    loan_purpose: Purpose
    home_ownership: HomeOwnership

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.annual_income <= 0:
            problems.append("annual_income must be positive")
        if self.employment_years < 0 or self.credit_history_years < 0:
            problems.append("years cannot be negative")
        if not 0 <= self.debt_to_income <= 3:
            problems.append("debt_to_income must be between 0 and 3")
        if not 0 <= self.credit_utilization <= 1.5:
            problems.append("credit_utilization must be between 0 and 1.5")
        if min(self.delinquencies_2y, self.recent_inquiries_6m, self.open_accounts) < 0:
            problems.append("counts cannot be negative")
        if self.loan_amount <= 0:
            problems.append("loan_amount must be positive")
        if self.loan_term_months not in ALLOWED_TERMS:
            problems.append(f"loan_term_months must be one of {ALLOWED_TERMS}")
        if problems:
            raise InvalidApplication("; ".join(problems))

    @property
    def loan_to_income(self) -> float:
        return self.loan_amount / self.annual_income

    def as_row(self) -> list[float]:
        return [
            self.annual_income,
            self.employment_years,
            self.credit_history_years,
            self.debt_to_income,
            self.credit_utilization,
            float(self.delinquencies_2y),
            float(self.recent_inquiries_6m),
            float(self.open_accounts),
            self.loan_amount,
            float(self.loan_term_months),
            self.loan_to_income,
            float(PURPOSE_CODE[self.loan_purpose]),
            float(HOME_CODE[self.home_ownership]),
        ]

    def with_changes(self, **changes: Any) -> Applicant:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "annual_income": self.annual_income,
            "employment_years": self.employment_years,
            "credit_history_years": self.credit_history_years,
            "debt_to_income": self.debt_to_income,
            "credit_utilization": self.credit_utilization,
            "delinquencies_2y": self.delinquencies_2y,
            "recent_inquiries_6m": self.recent_inquiries_6m,
            "open_accounts": self.open_accounts,
            "loan_amount": self.loan_amount,
            "loan_term_months": self.loan_term_months,
            "loan_purpose": self.loan_purpose.value,
            "home_ownership": self.home_ownership.value,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Applicant:
        return Applicant(
            annual_income=float(d["annual_income"]),
            employment_years=float(d["employment_years"]),
            credit_history_years=float(d["credit_history_years"]),
            debt_to_income=float(d["debt_to_income"]),
            credit_utilization=float(d["credit_utilization"]),
            delinquencies_2y=int(d["delinquencies_2y"]),
            recent_inquiries_6m=int(d["recent_inquiries_6m"]),
            open_accounts=int(d["open_accounts"]),
            loan_amount=float(d["loan_amount"]),
            loan_term_months=int(d["loan_term_months"]),
            loan_purpose=Purpose(d["loan_purpose"]),
            home_ownership=HomeOwnership(d["home_ownership"]),
        )
