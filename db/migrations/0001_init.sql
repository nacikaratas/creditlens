-- creditlens schema. Business rules live in the database as well as in code: constraints, immutability, and the
-- "exactly one champion model" invariant are enforced here so no code path can break them.

CREATE TABLE model_versions (
    version      text PRIMARY KEY,
    status       text NOT NULL DEFAULT 'candidate' CHECK (status IN ('candidate', 'shadow', 'champion', 'retired')),
    model_text   text NOT NULL,
    card         jsonb NOT NULL,
    cutoff_pd    numeric(8, 6) NOT NULL CHECK (cutoff_pd > 0 AND cutoff_pd < 1),
    created_at   timestamptz NOT NULL DEFAULT now(),
    promoted_at  timestamptz
);
-- At most one row may be the champion, whatever races happen in the application.
CREATE UNIQUE INDEX one_champion ON model_versions ((true)) WHERE status = 'champion';

CREATE TABLE applications (
    id                   bigserial PRIMARY KEY,
    external_ref         text UNIQUE,
    annual_income        numeric(12, 2) NOT NULL CHECK (annual_income > 0),
    employment_years     numeric(5, 1) NOT NULL CHECK (employment_years >= 0),
    credit_history_years numeric(5, 1) NOT NULL CHECK (credit_history_years >= 0),
    debt_to_income       numeric(5, 3) NOT NULL CHECK (debt_to_income BETWEEN 0 AND 3),
    credit_utilization   numeric(5, 3) NOT NULL CHECK (credit_utilization BETWEEN 0 AND 1.5),
    delinquencies_2y     int NOT NULL CHECK (delinquencies_2y >= 0),
    recent_inquiries_6m  int NOT NULL CHECK (recent_inquiries_6m >= 0),
    open_accounts        int NOT NULL CHECK (open_accounts >= 0),
    loan_amount          numeric(12, 2) NOT NULL CHECK (loan_amount > 0),
    loan_term_months     int NOT NULL CHECK (loan_term_months IN (12, 24, 36, 48, 60, 72)),
    loan_purpose         text NOT NULL CHECK (loan_purpose IN
        ('debt_consolidation', 'home_improvement', 'car', 'education', 'business', 'other')),
    home_ownership       text NOT NULL CHECK (home_ownership IN ('rent', 'mortgage', 'own')),
    created_at           timestamptz NOT NULL DEFAULT now()
);

-- Protected attributes are kept apart from the scoring inputs: the serving path never reads this table, and a
-- reporting role could be granted it alone. age_band is derived by the database, so every report buckets identically.
CREATE TABLE audit_attributes (
    application_id bigint PRIMARY KEY REFERENCES applications (id),
    gender         text NOT NULL CHECK (gender IN ('female', 'male')),
    age            int NOT NULL CHECK (age BETWEEN 18 AND 100),
    age_band       text GENERATED ALWAYS AS (
        CASE WHEN age < 30 THEN '18-29' WHEN age < 50 THEN '30-49' ELSE '50+' END
    ) STORED
);

CREATE TABLE decisions (
    id             bigserial PRIMARY KEY,
    application_id bigint NOT NULL UNIQUE REFERENCES applications (id),
    model_version  text NOT NULL REFERENCES model_versions (version),
    outcome        text NOT NULL CHECK (outcome IN ('approve', 'decline')),
    pd             numeric(9, 7) NOT NULL CHECK (pd >= 0 AND pd <= 1),
    score          int NOT NULL CHECK (score BETWEEN 300 AND 850),
    cutoff_pd      numeric(8, 6) NOT NULL,
    base_log_odds  double precision NOT NULL,
    contributions  jsonb NOT NULL,
    reasons        jsonb NOT NULL DEFAULT '[]',
    created_at     timestamptz NOT NULL DEFAULT now(),
    -- A decline without principal reasons (1..4) cannot be stored: adverse action notices require them.
    CONSTRAINT decline_needs_reasons CHECK (
        outcome = 'approve' OR jsonb_array_length(reasons) BETWEEN 1 AND 4
    ),
    -- The decision must follow the recorded cutoff.
    CONSTRAINT outcome_follows_cutoff CHECK ((outcome = 'approve') = (pd <= cutoff_pd)),
    UNIQUE (id, outcome)
);
CREATE INDEX decisions_model_created ON decisions (model_version, created_at DESC);

-- A notice can only hang off a DECLINE: the composite FK pins outcome = 'decline'.
CREATE TABLE adverse_notices (
    decision_id bigint PRIMARY KEY,
    outcome     text NOT NULL DEFAULT 'decline' CHECK (outcome = 'decline'),
    body        text NOT NULL CHECK (length(body) BETWEEN 20 AND 4000),
    source      text NOT NULL CHECK (source IN ('template', 'llm')),
    recourse    jsonb NOT NULL DEFAULT '[]',
    created_at  timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (decision_id, outcome) REFERENCES decisions (id, outcome)
);

-- Shadow models score every application too, but their output never reaches the applicant.
CREATE TABLE shadow_scores (
    decision_id   bigint NOT NULL REFERENCES decisions (id),
    model_version text NOT NULL REFERENCES model_versions (version),
    outcome       text NOT NULL CHECK (outcome IN ('approve', 'decline')),
    pd            numeric(9, 7) NOT NULL CHECK (pd >= 0 AND pd <= 1),
    score         int NOT NULL CHECK (score BETWEEN 300 AND 850),
    PRIMARY KEY (decision_id, model_version)
);
-- The comparison report filters by shadow version; the PK leads with decision_id and cannot serve it.
CREATE INDEX shadow_scores_by_version ON shadow_scores (model_version) INCLUDE (decision_id, outcome, pd);

-- Immutability: a credit decision is a legal record. Corrections are new rows, never updates.
CREATE FUNCTION forbid_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is append-only (% not allowed)', TG_TABLE_NAME, TG_OP USING ERRCODE = 'integrity_constraint_violation';
END $$;

CREATE TRIGGER decisions_immutable BEFORE UPDATE OR DELETE ON decisions
    FOR EACH ROW EXECUTE FUNCTION forbid_change();
CREATE TRIGGER notices_immutable BEFORE UPDATE OR DELETE ON adverse_notices
    FOR EACH ROW EXECUTE FUNCTION forbid_change();
CREATE TRIGGER shadow_scores_immutable BEFORE UPDATE OR DELETE ON shadow_scores
    FOR EACH ROW EXECUTE FUNCTION forbid_change();
CREATE TRIGGER applications_immutable BEFORE UPDATE ON applications
    FOR EACH ROW EXECUTE FUNCTION forbid_change();
