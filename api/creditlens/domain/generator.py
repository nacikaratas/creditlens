"""Deterministic synthetic loan book with a known data-generating process.

It is synthetic on purpose (no real customer data in a public portfolio), and it has two deliberate properties:
 * the true probability of default does NOT depend on gender or age;
 * women earn ~12% less in the generator and young applicants have shorter histories, so *proxies* for the protected
   attributes exist. That is what makes the fairness audit meaningful: "we dropped gender" does not guarantee parity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from creditlens.domain.applicant import (
    ALLOWED_TERMS,
    FEATURE_NAMES,
    HOME_CODE,
    PURPOSE_CODE,
    Applicant,
    AuditProfile,
    Gender,
    HomeOwnership,
    Purpose,
)

TARGET_DEFAULT_RATE = 0.12
FEMALE_INCOME_FACTOR = 0.88
PURPOSE_RISK = {
    Purpose.DEBT_CONSOLIDATION: 0.15,
    Purpose.HOME_IMPROVEMENT: -0.25,
    Purpose.CAR: -0.05,
    Purpose.EDUCATION: 0.10,
    Purpose.BUSINESS: 0.45,
    Purpose.OTHER: 0.20,
}
HOME_RISK = {HomeOwnership.RENT: 0.25, HomeOwnership.MORTGAGE: 0.0, HomeOwnership.OWN: -0.30}

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Dataset:
    x: FloatArray  # columns in FEATURE_NAMES order
    y: FloatArray  # 1 = defaulted
    gender: list[str]
    age: npt.NDArray[np.int64]

    @property
    def age_band(self) -> list[str]:
        return [AuditProfile(Gender(g), int(a)).age_band for g, a in zip(self.gender, self.age, strict=True)]

    def __len__(self) -> int:
        return int(self.y.shape[0])


def _sigmoid(z: FloatArray) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)


def _intercept_for(rest: FloatArray, target: float) -> float:
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(rest + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate(n: int, seed: int = 7) -> Dataset:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(41, 12, n), 21, 75).round().astype(np.int64)
    female = rng.random(n) < 0.5
    income = (
        rng.lognormal(np.log(46_000), 0.45, n) * (1 + 0.006 * (age - 40)) * np.where(female, FEMALE_INCOME_FACTOR, 1)
    )
    income = np.clip(income, 9_000, 400_000)
    employment = np.clip(rng.gamma(2.0, 4.5, n), 0, age - 19)
    history = np.clip(rng.gamma(2.4, 4.0, n), 0.3, age - 18)
    dti = np.clip(rng.beta(2.2, 5.0, n) * 0.95, 0.0, 1.2)
    util = np.clip(rng.beta(2.0, 3.0, n), 0.0, 1.0)
    delinq = rng.poisson(0.12 + 0.9 * util * (dti + 0.2), n)
    inquiries = rng.poisson(1.1, n)
    accounts = rng.poisson(5.0, n) + 1
    amount = np.clip(rng.lognormal(np.log(10_000), 0.65, n), 1_000, 80_000)
    term = rng.choice(np.array(ALLOWED_TERMS), n, p=[0.1, 0.15, 0.3, 0.2, 0.2, 0.05])
    purposes = rng.choice(len(Purpose), n, p=[0.35, 0.15, 0.15, 0.08, 0.07, 0.20])
    homes = rng.choice(len(HomeOwnership), n, p=[0.45, 0.35, 0.20])
    lti = amount / income

    purpose_effect = np.array([PURPOSE_RISK[p] for p in Purpose])[purposes]
    home_effect = np.array([HOME_RISK[h] for h in HomeOwnership])[homes]
    rest = (
        2.3 * dti
        + 1.7 * util
        + 0.55 * np.minimum(delinq, 6)
        + 0.12 * np.minimum(inquiries, 8)
        + 1.2 * np.minimum(lti, 2.0)
        - 0.05 * np.minimum(employment, 15)
        - 0.06 * np.minimum(history, 20)
        - 0.85 * np.log(income / 46_000)
        + 0.008 * (term - 36)
        + purpose_effect
        + home_effect
        + rng.normal(0, 0.45, n)  # what no bureau field captures
    )
    p_default = _sigmoid(rest + _intercept_for(rest, TARGET_DEFAULT_RATE))
    y = (rng.random(n) < p_default).astype(np.float64)

    columns = {
        "annual_income": income.round(0),
        "employment_years": employment.round(1),
        "credit_history_years": history.round(1),
        "debt_to_income": dti.round(3),
        "credit_utilization": util.round(3),
        "delinquencies_2y": delinq.astype(np.float64),
        "recent_inquiries_6m": inquiries.astype(np.float64),
        "open_accounts": accounts.astype(np.float64),
        "loan_amount": amount.round(0),
        "loan_term_months": term.astype(np.float64),
        "loan_to_income": (amount.round(0) / income.round(0)),
        "loan_purpose": purposes.astype(np.float64),
        "home_ownership": homes.astype(np.float64),
    }
    x = np.column_stack([columns[name] for name in FEATURE_NAMES]).astype(np.float64)
    return Dataset(x=x, y=y, gender=["female" if f else "male" for f in female], age=age)


def row_to_applicant(row: FloatArray) -> Applicant:
    v = dict(zip(FEATURE_NAMES, row.tolist(), strict=True))
    purposes = list(PURPOSE_CODE)
    homes = list(HOME_CODE)
    return Applicant(
        annual_income=v["annual_income"],
        employment_years=v["employment_years"],
        credit_history_years=v["credit_history_years"],
        debt_to_income=v["debt_to_income"],
        credit_utilization=v["credit_utilization"],
        delinquencies_2y=int(v["delinquencies_2y"]),
        recent_inquiries_6m=int(v["recent_inquiries_6m"]),
        open_accounts=int(v["open_accounts"]),
        loan_amount=v["loan_amount"],
        loan_term_months=int(v["loan_term_months"]),
        loan_purpose=purposes[int(v["loan_purpose"])],
        home_ownership=homes[int(v["home_ownership"])],
    )
