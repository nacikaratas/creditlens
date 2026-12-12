from __future__ import annotations

from creditlens.domain.applicant import Applicant, HomeOwnership, Purpose


def good_applicant(**over: object) -> Applicant:
    base: dict[str, object] = {
        "annual_income": 90_000.0,
        "employment_years": 9.0,
        "credit_history_years": 14.0,
        "debt_to_income": 0.15,
        "credit_utilization": 0.15,
        "delinquencies_2y": 0,
        "recent_inquiries_6m": 0,
        "open_accounts": 6,
        "loan_amount": 8_000.0,
        "loan_term_months": 36,
        "loan_purpose": Purpose.HOME_IMPROVEMENT,
        "home_ownership": HomeOwnership.OWN,
    }
    return Applicant(**{**base, **over})  # type: ignore[arg-type]


def risky_applicant(**over: object) -> Applicant:
    base: dict[str, object] = {
        "annual_income": 22_000.0,
        "employment_years": 0.8,
        "credit_history_years": 1.5,
        "debt_to_income": 0.62,
        "credit_utilization": 0.92,
        "delinquencies_2y": 3,
        "recent_inquiries_6m": 5,
        "open_accounts": 2,
        "loan_amount": 25_000.0,
        "loan_term_months": 60,
        "loan_purpose": Purpose.BUSINESS,
        "home_ownership": HomeOwnership.RENT,
    }
    return Applicant(**{**base, **over})  # type: ignore[arg-type]
