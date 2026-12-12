"""Adverse-action reason codes derived from SHAP contributions.

Under ECOA / Regulation B (US) and similar rules (GDPR art. 22, EU consumer-credit rules) a declined applicant gets
the *principal reasons*, at most four. Here they are the features that pushed the log-odds of default up the most.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_REASONS = 4
MIN_CONTRIBUTION = 0.02  # log-odds; ignore numerical dust

REASON_TEXT: dict[str, str] = {
    "annual_income": "Annual income is low relative to the credit requested",
    "employment_years": "Length of current employment is short",
    "credit_history_years": "Length of credit history is short",
    "debt_to_income": "Existing debt payments are high relative to income",
    "credit_utilization": "Balances on revolving credit are high relative to credit limits",
    "delinquencies_2y": "Delinquent payments on credit accounts in the last 2 years",
    "recent_inquiries_6m": "Too many recent applications for credit",
    "open_accounts": "Number of open credit accounts",
    "loan_amount": "The amount of credit requested is high",
    "loan_term_months": "The requested repayment term",
    "loan_to_income": "The loan amount is high relative to income",
    "loan_purpose": "The stated purpose of the loan",
    "home_ownership": "Housing status",
}


@dataclass(frozen=True, slots=True)
class Reason:
    feature: str
    text: str
    contribution: float  # log-odds added to the probability of default


def principal_reasons(contributions: dict[str, float], limit: int = MAX_REASONS) -> list[Reason]:
    """Features that raised risk, most influential first."""
    raising = [(f, c) for f, c in contributions.items() if c >= MIN_CONTRIBUTION and f in REASON_TEXT]
    raising.sort(key=lambda fc: -fc[1])
    return [Reason(f, REASON_TEXT[f], round(c, 4)) for f, c in raising[:limit]]
