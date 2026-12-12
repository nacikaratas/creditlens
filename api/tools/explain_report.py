"""EXPLAIN evidence for docs/database.md.

Loads 300k synthetic decisions with shadow scores from 6 historical shadow models into a scratch database, then runs the
monitoring queries with and without the index that serves them. Usage:  python tools/explain_report.py <admin dsn>
"""

from __future__ import annotations

import sys

import psycopg

from creditlens.infrastructure.migrate import migrate

SCRATCH = "creditlens_explain"
ROWS = 300_000
VERSIONS = 6

COMPARE = """
SELECT s.model_version, d.model_version, count(*), avg((s.outcome = d.outcome)::int),
       percentile_cont(0.95) WITHIN GROUP (ORDER BY abs(s.pd - d.pd))
FROM shadow_scores s JOIN decisions d ON d.id = s.decision_id
WHERE s.model_version <> d.model_version AND s.model_version = 'shadow-3'
GROUP BY 1, 2"""
SLICE = "SELECT count(*), avg(pd), count(*) FILTER (WHERE outcome = 'approve') FROM shadow_scores WHERE model_version = 'shadow-3'"
LISTING = """
SELECT id, outcome, pd FROM decisions WHERE model_version = 'champ' ORDER BY created_at DESC LIMIT 50"""


def explain(conn: psycopg.Connection, sql: str) -> str:
    rows = conn.execute("EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF, SUMMARY ON) " + sql).fetchall()
    return "\n".join(r[0] for r in rows)


def main(admin_dsn: str) -> None:
    base, _, _ = admin_dsn.rpartition("/")
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH} WITH (FORCE)")
        conn.execute(f"CREATE DATABASE {SCRATCH}")
    dsn = f"{base}/{SCRATCH}"
    migrate(dsn)
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO model_versions (version, status, model_text, card, cutoff_pd) VALUES ('champ','champion','x','{}',0.142857)"
        )
        for i in range(VERSIONS):
            conn.execute(
                "INSERT INTO model_versions (version, status, model_text, card, cutoff_pd) VALUES (%s,'retired','x','{}',0.142857)",
                (f"shadow-{i}",),
            )
        conn.execute(
            """INSERT INTO applications (annual_income, employment_years, credit_history_years, debt_to_income, credit_utilization,
                   delinquencies_2y, recent_inquiries_6m, open_accounts, loan_amount, loan_term_months, loan_purpose, home_ownership)
               SELECT 50000, 3, 5, 0.3, 0.3, 0, 0, 4, 5000, 36, 'car', 'rent' FROM generate_series(1, %s)""",
            (ROWS,),
        )
        conn.execute(
            """INSERT INTO decisions (application_id, model_version, outcome, pd, score, cutoff_pd, base_log_odds, contributions, reasons, created_at)
               SELECT a.id, 'champ', CASE WHEN p <= 0.142857 THEN 'approve' ELSE 'decline' END, p, 600, 0.142857, 0, '{}',
                      CASE WHEN p <= 0.142857 THEN '[]'::jsonb ELSE '[{"feature":"x"}]'::jsonb END,
                      now() - (a.id || ' seconds')::interval
               FROM (SELECT id, random() * 0.4 AS p FROM applications) a"""
        )
        conn.execute(
            """INSERT INTO shadow_scores (decision_id, model_version, outcome, pd, score)
               SELECT d.id, 'shadow-' || ((d.id - 1) * %s / %s), CASE WHEN p <= 0.142857 THEN 'approve' ELSE 'decline' END, p, 600
               FROM (SELECT id, random() * 0.4 AS p FROM decisions) d""",
            (VERSIONS, ROWS),
        )
        conn.execute("VACUUM ANALYZE")  # sets the visibility map, which index-only scans need
        out = [
            f"# {ROWS:,} decisions, {ROWS:,} shadow scores in {VERSIONS} contiguous blocks (each shadow model scored one time window, as in real life)\n"
        ]
        out.append("## 1. Shadow comparison for ONE shadow version, WITHOUT shadow_scores_by_version\n")
        conn.execute("DROP INDEX shadow_scores_by_version")
        out.append(explain(conn, COMPARE))
        out.append("\n\n## 1b. Just the slice of one shadow version, WITHOUT the index\n")
        out.append(explain(conn, SLICE))
        conn.execute(
            "CREATE INDEX shadow_scores_by_version ON shadow_scores (model_version) INCLUDE (decision_id, outcome, pd)"
        )
        conn.execute("VACUUM ANALYZE shadow_scores")
        out.append("\n\n## 2. Same query WITH shadow_scores_by_version (index-only scan on the covering index)\n")
        out.append(explain(conn, COMPARE))
        out.append("\n\n## 2b. Just the slice of one shadow version, WITH the index\n")
        out.append(explain(conn, SLICE))
        out.append("\n\n## 3. Latest 50 decisions of a model version, using decisions_model_created (no sort node)\n")
        out.append(explain(conn, LISTING))
        out.append("\n\n## 4. Sizes\n")
        for table in ("decisions", "shadow_scores", "applications"):
            size = conn.execute("SELECT pg_size_pretty(pg_total_relation_size(%s))", (table,)).fetchone()
            out.append(f"{table:15s} {size[0] if size else '?'}")
    text = "\n".join(out)
    print(text)
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH} WITH (FORCE)")
    with open("../docs/explain-queries.txt", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "postgresql://postgres:postgres@localhost:5435/postgres")
