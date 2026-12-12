export const API = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

export type Applicant = {
  annual_income: number; employment_years: number; credit_history_years: number; debt_to_income: number;
  credit_utilization: number; delinquencies_2y: number; recent_inquiries_6m: number; open_accounts: number;
  loan_amount: number; loan_term_months: number; loan_purpose: string; home_ownership: string;
};
export type Contribution = { feature: string; log_odds: number };
export type Reason = { feature: string; text: string; contribution: number };
export type Change = { feature: string; from: number; to: number };
export type Recourse = { changes: Change[]; resulting_pd: number };
export type Preview = {
  model_version: string; outcome: 'approve' | 'decline'; pd: number; score: number; cutoff_pd: number; base_log_odds: number;
  contributions: Contribution[]; reasons: Reason[]; recourse: Recourse[];
};
export type Decision = {
  id: number; created_at: string; external_ref: string | null; outcome: 'approve' | 'decline'; pd: number; score: number;
  cutoff_pd: number; model_version: string; base_log_odds: number; contributions: Contribution[]; reasons: Reason[];
  notice: { text: string; source: string; recourse: Recourse[] } | null;
  shadows: { model_version: string; outcome: string; pd: number; score: number }[]; applicant: Applicant;
};
export type ModelRow = {
  version: string; status: 'candidate' | 'shadow' | 'champion' | 'retired'; cutoff_pd: number; roc_auc: number; ks: number;
  approval_rate: number; recipe: string; decisions: number; shadow_scores: number; promoted_at: string | null;
};
export type ShadowRow = {
  shadow_version: string; champion_version: string; n: number; agreement: number; newly_declined: number; newly_approved: number;
  champion_approval_rate: number; shadow_approval_rate: number; champion_mean_pd: number; shadow_mean_pd: number;
  mean_abs_pd_diff: number; p95_abs_pd_diff: number;
};
export type GroupStats = {
  group: string; n: number; approval_rate: number; default_rate_of_approved: number | null; tpr: number | null; fpr: number | null;
  mean_pd: number; observed_default_rate: number; calibration_ratio: number | null; disparate_impact: number;
  equal_opportunity_gap: number | null; false_approval_gap: number | null; flagged: boolean;
};
export type LiveFairness = { attribute: string; grp: string; n: number; approval_rate: number; mean_pd: number; disparate_impact: number; flagged: boolean };
export type Card = {
  version: string; status: string; recipe: string; intended_use: string; features: string[]; monotone_constraints: Record<string, number>;
  training_data: { source: string; rows: Record<string, number>; default_rate: number; split: string };
  metrics: { roc_auc: number; ks: number; gini: number; brier: number; log_loss: number; calibration: { mean_predicted: number; observed: number; n: number }[]; score_min: number; score_median: number; score_max: number };
  policy: { cutoff_pd: number; profit_if_repaid: number; loss_if_default: number; rule: string; approval_rate: number; default_rate_of_approved: number; profit_per_application: number; profit_per_application_approve_all: number };
  fairness: { gender: GroupStats[]; age_band: GroupStats[] };
  feature_importance_gain: Record<string, number>; limitations: string[];
};
export type Stats = { decisions: Record<string, number>; total: number; avg_score: number; avg_pd: number; notices: Record<string, number> };

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, { ...init, headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) }, cache: 'no-store' });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { detail?: unknown };
    throw new Error(typeof body.detail === 'string' ? body.detail : `${res.status} ${res.statusText}`);
  }
  return (await res.json()) as T;
}

export const api = {
  preview: (a: Applicant) => call<Preview>('/v1/preview', { method: 'POST', body: JSON.stringify(a) }),
  apply: (a: Applicant, gender: string, age: number) =>
    call<Decision>('/v1/applications', { method: 'POST', body: JSON.stringify({ ...a, audit_gender: gender, audit_age: age }) }),
  decisions: (outcome?: string) => call<Decision[]>(`/v1/applications?limit=40${outcome ? `&outcome=${outcome}` : ''}`),
  models: () => call<ModelRow[]>('/v1/models'),
  promote: (version: string) => call<{ champion: string; previous_champion: string | null }>(`/v1/models/${encodeURIComponent(version)}/promote`, { method: 'POST' }),
  shadow: () => call<ShadowRow[]>('/v1/shadow'),
  liveFairness: () => call<LiveFairness[]>('/v1/fairness/live'),
  card: () => call<Card>('/v1/model-card'),
  stats: () => call<Stats>('/v1/stats'),
  simulate: (count: number, seed: number) => call<{ decided: number; approved: number; declined: number }>('/v1/simulate', { method: 'POST', body: JSON.stringify({ count, seed }) }),
};
