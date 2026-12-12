'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  api, type Applicant, type Card, type Contribution, type Decision, type GroupStats, type LiveFairness, type ModelRow,
  type Preview, type Recourse, type ShadowRow, type Stats,
} from '../lib/api';

const pct = (x: number | null | undefined, d = 1) => (x == null ? '–' : `${(x * 100).toFixed(d)}%`);
const money = (x: number) => x.toLocaleString('en-US', { maximumFractionDigits: 0 });
const LABEL: Record<string, string> = {
  annual_income: 'Annual income', employment_years: 'Years employed', credit_history_years: 'Credit history (yrs)',
  debt_to_income: 'Debt-to-income', credit_utilization: 'Credit utilization', delinquencies_2y: 'Delinquencies (2y)',
  recent_inquiries_6m: 'Inquiries (6m)', open_accounts: 'Open accounts', loan_amount: 'Loan amount', loan_term_months: 'Term (months)',
  loan_to_income: 'Loan / income', loan_purpose: 'Loan purpose', home_ownership: 'Home',
};
const PRESETS: Record<string, Applicant> = {
  'Strong applicant': { annual_income: 90000, employment_years: 9, credit_history_years: 14, debt_to_income: 0.15, credit_utilization: 0.15, delinquencies_2y: 0, recent_inquiries_6m: 0, open_accounts: 6, loan_amount: 8000, loan_term_months: 36, loan_purpose: 'home_improvement', home_ownership: 'own' },
  'Borderline': { annual_income: 52000, employment_years: 3, credit_history_years: 6, debt_to_income: 0.38, credit_utilization: 0.6, delinquencies_2y: 1, recent_inquiries_6m: 2, open_accounts: 5, loan_amount: 16000, loan_term_months: 48, loan_purpose: 'debt_consolidation', home_ownership: 'rent' },
  'Declined (fixable)': { annual_income: 45000, employment_years: 3, credit_history_years: 5, debt_to_income: 0.5, credit_utilization: 0.85, delinquencies_2y: 0, recent_inquiries_6m: 2, open_accounts: 5, loan_amount: 24000, loan_term_months: 48, loan_purpose: 'debt_consolidation', home_ownership: 'rent' },
  'High risk': { annual_income: 22000, employment_years: 0.8, credit_history_years: 1.5, debt_to_income: 0.62, credit_utilization: 0.92, delinquencies_2y: 3, recent_inquiries_6m: 5, open_accounts: 2, loan_amount: 25000, loan_term_months: 60, loan_purpose: 'business', home_ownership: 'rent' },
};
type Num = { key: keyof Applicant; min: number; max: number; step: number; fmt?: (v: number) => string };
const SLIDERS: Num[] = [
  { key: 'annual_income', min: 10000, max: 250000, step: 1000, fmt: (v) => `$${money(v)}` },
  { key: 'employment_years', min: 0, max: 30, step: 0.5 },
  { key: 'credit_history_years', min: 0, max: 40, step: 0.5 },
  { key: 'debt_to_income', min: 0, max: 1, step: 0.01 },
  { key: 'credit_utilization', min: 0, max: 1, step: 0.01 },
  { key: 'delinquencies_2y', min: 0, max: 8, step: 1 },
  { key: 'recent_inquiries_6m', min: 0, max: 10, step: 1 },
  { key: 'open_accounts', min: 0, max: 20, step: 1 },
  { key: 'loan_amount', min: 1000, max: 80000, step: 500, fmt: (v) => `$${money(v)}` },
];
const TERMS = [12, 24, 36, 48, 60, 72];

function Gauge({ score, pd, cutoff }: { score: number; pd: number; cutoff: number }) {
  const pos = ((score - 300) / 550) * 100;
  // the score at the cutoff PD (same scaling as the backend: +50 points doubles the good:bad odds)
  const cutScore = 600 + (50 / Math.LN2) * (Math.log((1 - cutoff) / cutoff) - Math.log(20));
  const cut = ((Math.min(850, Math.max(300, cutScore)) - 300) / 550) * 100;
  return (
    <div>
      <div className="gauge"><span className="cut" style={{ left: `${cut}%` }} /><span className="mark" style={{ left: `calc(${pos}% - 1px)` }} /></div>
      <div className="muted" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
        <span>300</span><span>approval line ≈ {Math.round(cutScore)} (PD ≤ {pct(cutoff)})</span><span>850</span>
      </div>
      <div className="muted" style={{ marginTop: 4 }}>probability of default {pct(pd, 2)}</div>
    </div>
  );
}

function Waterfall({ c }: { c: Contribution[] }) {
  const rows = c.slice(0, 9);
  const max = Math.max(0.5, ...rows.map((r) => Math.abs(r.log_odds)));
  return (
    <div data-testid="shap">
      {rows.map((r) => (
        <div className="contrib" key={r.feature}>
          <span className="muted">{LABEL[r.feature] ?? r.feature}</span>
          <span className="track">
            <span className="mid" />
            <i className={r.log_odds >= 0 ? 'pos' : 'neg'} style={r.log_odds >= 0 ? { left: '50%', width: `${(r.log_odds / max) * 50}%` } : { right: '50%', width: `${(-r.log_odds / max) * 50}%` }} />
          </span>
          <span className="num">{r.log_odds > 0 ? '+' : ''}{r.log_odds.toFixed(2)}</span>
        </div>
      ))}
      <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>red = pushes default risk up · green = pushes it down (log-odds, exact TreeSHAP)</div>
    </div>
  );
}

function RecourseList({ r }: { r: Recourse[] }) {
  if (!r.length) return null;
  return (
    <div style={{ marginTop: 12 }}>
      <h2>What would change the outcome</h2>
      {r.map((o, i) => (
        <div key={i} className="reason" style={{ borderLeftColor: 'var(--ok)' }}>
          {o.changes.map((c) => `${LABEL[c.feature] ?? c.feature}: ${c.from >= 100 ? money(c.from) : c.from} → ${c.to >= 100 ? money(c.to) : c.to}`).join('  +  ')}
          <span className="muted"> (PD would be {pct(o.resulting_pd, 1)})</span>
        </div>
      ))}
    </div>
  );
}

function ApplyTab({ onDecided }: { onDecided: () => void }) {
  const [a, setA] = useState<Applicant>(PRESETS['Declined (fixable)']!);
  const [gender, setGender] = useState('female');
  const [age, setAge] = useState(34);
  const [pv, setPv] = useState<Preview | null>(null);
  const [decision, setDecision] = useState<Decision | null>(null);
  const [err, setErr] = useState('');
  const seq = useRef(0);

  useEffect(() => {
    const id = ++seq.current;
    const t = setTimeout(() => {
      api.preview(a).then((p) => { if (id === seq.current) { setPv(p); setErr(''); } }).catch((e: Error) => setErr(e.message));
    }, 150);
    return () => clearTimeout(t);
  }, [a]);

  const set = <K extends keyof Applicant>(k: K, v: Applicant[K]) => { setA((p) => ({ ...p, [k]: v })); setDecision(null); };
  const submit = async () => {
    try { setDecision(await api.apply(a, gender, age)); onDecided(); } catch (e) { setErr((e as Error).message); }
  };
  return (
    <div className="apply">
      <div className="card">
        <h2>Applicant</h2>
        <div className="presets">
          {Object.entries(PRESETS).map(([name, p]) => <button key={name} className="act neutral" onClick={() => { setA(p); setDecision(null); }}>{name}</button>)}
        </div>
        {SLIDERS.map((s) => (
          <label className="field" key={s.key}>
            <span className="muted">{LABEL[s.key]}</span>
            <input type="range" min={s.min} max={s.max} step={s.step} value={a[s.key] as number} onChange={(e) => set(s.key, Number(e.target.value) as never)} aria-label={LABEL[s.key]} />
            <span className="val">{s.fmt ? s.fmt(a[s.key] as number) : a[s.key]}</span>
          </label>
        ))}
        <label className="field sel"><span className="muted">Term</span>
          <select value={a.loan_term_months} onChange={(e) => set('loan_term_months', Number(e.target.value))}>{TERMS.map((t) => <option key={t}>{t}</option>)}</select></label>
        <label className="field sel"><span className="muted">Purpose</span>
          <select value={a.loan_purpose} onChange={(e) => set('loan_purpose', e.target.value)}>
            {['debt_consolidation', 'home_improvement', 'car', 'education', 'business', 'other'].map((t) => <option key={t}>{t}</option>)}</select></label>
        <label className="field sel"><span className="muted">Home</span>
          <select value={a.home_ownership} onChange={(e) => set('home_ownership', e.target.value)}>{['rent', 'mortgage', 'own'].map((t) => <option key={t}>{t}</option>)}</select></label>
        <div className="muted" style={{ fontSize: 11, margin: '10px 0 4px' }}>FOR FAIRNESS REPORTING ONLY: never sent to the model</div>
        <div className="controls">
          <select value={gender} onChange={(e) => setGender(e.target.value)} aria-label="gender"><option>female</option><option>male</option></select>
          <input type="number" min={18} max={100} value={age} onChange={(e) => setAge(Number(e.target.value))} style={{ width: 70 }} aria-label="age" />
          <span className="spacer" />
          <button className="act" onClick={submit}>Submit application</button>
        </div>
        {err && <div className="err">{err}</div>}
      </div>
      <div>
        {pv && (
          <div className="card" data-testid="result">
            <div style={{ display: 'flex', alignItems: 'baseline', gap: 16 }}>
              <span className={`big ${pv.outcome === 'approve' ? 'approve' : 'decline'}`} data-testid="score">{pv.score}</span>
              <span className={`big ${pv.outcome === 'approve' ? 'approve' : 'decline'}`} style={{ fontSize: 24 }}>{pv.outcome === 'approve' ? 'APPROVED' : 'DECLINED'}</span>
              <span className="muted spacer mono">live preview · {pv.model_version}</span>
            </div>
            <Gauge score={pv.score} pd={pv.pd} cutoff={pv.cutoff_pd} />
            <div className="cols" style={{ marginTop: 14 }}>
              <div><h2>Why (SHAP)</h2><Waterfall c={pv.contributions} /></div>
              <div>
                {pv.outcome === 'decline' && (<><h2>Principal reasons (adverse action)</h2>{pv.reasons.map((r) => <div key={r.feature} className="reason">{r.text}</div>)}</>)}
                {pv.outcome === 'approve' && <div className="muted">Approved: no adverse-action reasons are needed. Try the “High risk” preset.</div>}
                <RecourseList r={pv.recourse} />
              </div>
            </div>
          </div>
        )}
        {decision && (
          <div className="card" data-testid="decision">
            <h2>Stored decision #{decision.id} (immutable)</h2>
            <div className="muted" style={{ marginBottom: 8 }}>champion <span className="mono">{decision.model_version}</span>
              {decision.shadows.map((s) => <span key={s.model_version}> · shadow <span className="mono">{s.model_version}</span> would have {s.outcome === 'approve' ? 'approved' : 'declined'} (PD {pct(s.pd, 1)})</span>)}</div>
            {decision.notice ? <><h2>Adverse action notice <span className="pill src">{decision.notice.source}</span></h2><div className="notice">{decision.notice.text}</div></> : <div className="okc">Approved. No notice required.</div>}
          </div>
        )}
      </div>
    </div>
  );
}

function DecisionsTab({ tick }: { tick: number }) {
  const [rows, setRows] = useState<Decision[]>([]);
  const [filter, setFilter] = useState('');
  const [sel, setSel] = useState<Decision | null>(null);
  useEffect(() => { api.decisions(filter || undefined).then(setRows).catch(() => setRows([])); }, [filter, tick]);
  return (
    <div className="layout" style={{ gridTemplateColumns: '1fr 520px' }}>
      <div className="card">
        <div className="controls" style={{ marginBottom: 8 }}>
          <h2 style={{ margin: 0 }}>Decisions</h2><span className="spacer" />
          <select value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="outcome filter"><option value="">all</option><option>approve</option><option>decline</option></select>
        </div>
        <table><thead><tr><th>#</th><th>Outcome</th><th className="num">Score</th><th className="num">PD</th><th>Income</th><th className="num">Loan</th><th>Model</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.id} className="row-click" onClick={() => setSel(r)}>
              <td className="mono">{r.id}</td><td className={r.outcome === 'approve' ? 'approve' : 'decline'}>{r.outcome}</td>
              <td className="num">{r.score}</td><td className="num">{pct(r.pd)}</td><td className="num">${money(r.applicant.annual_income)}</td>
              <td className="num">${money(r.applicant.loan_amount)}</td><td className="mono muted">{r.model_version}</td></tr>))}</tbody></table>
        {rows.length === 0 && <div className="empty">No decisions yet: submit an application or simulate traffic on the Models tab.</div>}
      </div>
      <div className="card">
        {sel ? (<>
          <h2>Decision #{sel.id}</h2>
          <div className="big" style={{ fontSize: 30 }}>{sel.score} <span className={sel.outcome === 'approve' ? 'approve' : 'decline'} style={{ fontSize: 18 }}>{sel.outcome}</span></div>
          <Gauge score={sel.score} pd={sel.pd} cutoff={sel.cutoff_pd} />
          <h2 style={{ marginTop: 12 }}>SHAP contributions</h2><Waterfall c={sel.contributions} />
          {sel.notice && <><h2 style={{ marginTop: 12 }}>Notice</h2><div className="notice">{sel.notice.text}</div></>}
        </>) : <div className="empty">Select a decision</div>}
      </div>
    </div>
  );
}

function ModelsTab({ onChanged }: { onChanged: () => void }) {
  const [models, setModels] = useState<ModelRow[]>([]);
  const [shadow, setShadow] = useState<ShadowRow[]>([]);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');
  const load = useCallback(() => { api.models().then(setModels).catch(() => {}); api.shadow().then(setShadow).catch(() => {}); }, []);
  useEffect(load, [load]);
  const simulate = async () => {
    setBusy(true);
    try { const r = await api.simulate(300, Math.floor(Math.random() * 1e6)); setMsg(`decided ${r.decided}: ${r.approved} approved, ${r.declined} declined`); load(); onChanged(); }
    catch (e) { setMsg((e as Error).message); } finally { setBusy(false); }
  };
  const promote = async (v: string) => { try { const r = await api.promote(v); setMsg(`promoted ${r.champion}; ${r.previous_champion} keeps shadow-scoring`); load(); onChanged(); } catch (e) { setMsg((e as Error).message); } };
  return (
    <>
      <div className="card">
        <div className="controls"><h2 style={{ margin: 0 }}>Model registry</h2><span className="spacer" />
          <span className="muted">{msg}</span><button className="act" disabled={busy} onClick={simulate}>{busy ? 'Scoring…' : 'Simulate 300 applicants'}</button></div>
        <table style={{ marginTop: 8 }}><thead><tr><th>Version</th><th>Status</th><th>Recipe</th><th className="num">AUC</th><th className="num">KS</th><th className="num">Approval</th><th className="num">Decisions</th><th className="num">Shadow scores</th><th /></tr></thead>
          <tbody>{models.map((m) => (
            <tr key={m.version}><td className="mono">{m.version}</td><td><span className={`statusp ${m.status}`}>{m.status}</span></td><td>{m.recipe}</td>
              <td className="num">{m.roc_auc.toFixed(3)}</td><td className="num">{m.ks.toFixed(3)}</td><td className="num">{pct(m.approval_rate)}</td>
              <td className="num">{m.decisions}</td><td className="num">{m.shadow_scores}</td>
              <td>{m.status !== 'champion' && <button className="act neutral" onClick={() => promote(m.version)}>Promote</button>}</td></tr>))}</tbody></table>
      </div>
      <div className="card" data-testid="shadow">
        <h2>Shadow vs champion on the same applications</h2>
        {shadow.length === 0 ? <div className="empty">No traffic scored yet.</div> : (
          <table><thead><tr><th>Shadow</th><th>Champion</th><th className="num">n</th><th className="num">Agreement</th><th className="num">Newly declined</th><th className="num">Newly approved</th><th className="num">Approval (champ → shadow)</th><th className="num">Mean |ΔPD|</th><th className="num">p95 |ΔPD|</th></tr></thead>
            <tbody>{shadow.map((s) => (
              <tr key={s.shadow_version + s.champion_version}><td className="mono">{s.shadow_version}</td><td className="mono">{s.champion_version}</td><td className="num">{s.n}</td>
                <td className="num">{pct(s.agreement)}</td><td className="num decline">{s.newly_declined}</td><td className="num approve">{s.newly_approved}</td>
                <td className="num">{pct(s.champion_approval_rate)} → {pct(s.shadow_approval_rate)}</td><td className="num">{pct(s.mean_abs_pd_diff, 2)}</td><td className="num">{pct(s.p95_abs_pd_diff, 2)}</td></tr>))}</tbody></table>)}
      </div>
    </>
  );
}

function DiBar({ v, flagged }: { v: number; flagged: boolean }) {
  return <div className="di"><i className={flagged ? 'bad' : ''} style={{ width: `${Math.min(100, v * 100)}%` }} /><span className="line" /></div>;
}

function GroupTable({ title, rows }: { title: string; rows: GroupStats[] }) {
  return (
    <div style={{ marginBottom: 16 }}>
      <h2>{title}</h2>
      <table><thead><tr><th>Group</th><th className="num">n</th><th className="num">Approval</th><th>Disparate impact (line = 0.80)</th><th className="num">Equal-opp. gap</th><th className="num">False-approval gap</th><th className="num">Calibration</th><th /></tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.group}><td>{r.group}</td><td className="num">{r.n}</td><td className="num">{pct(r.approval_rate)}</td>
            <td><DiBar v={r.disparate_impact} flagged={r.flagged} /> <span className="mono">{r.disparate_impact.toFixed(2)}</span></td>
            <td className="num">{r.equal_opportunity_gap == null ? '–' : `${(r.equal_opportunity_gap * 100).toFixed(1)} pp`}</td>
            <td className="num">{r.false_approval_gap == null ? '–' : `${(r.false_approval_gap * 100).toFixed(1)} pp`}</td>
            <td className="num">{r.calibration_ratio?.toFixed(2) ?? '–'}</td><td>{r.flagged ? <span className="flag">⚠ below four-fifths</span> : <span className="okc">ok</span>}</td></tr>))}</tbody></table>
    </div>
  );
}

function FairnessTab({ tick }: { tick: number }) {
  const [card, setCard] = useState<Card | null>(null);
  const [live, setLive] = useState<LiveFairness[]>([]);
  useEffect(() => { api.card().then(setCard).catch(() => {}); api.liveFairness().then(setLive).catch(() => {}); }, [tick]);
  return (
    <>
      <div className="card" data-testid="fairness-test">
        <h2>Held-out test set (champion {card?.version})</h2>
        {card && <><GroupTable title="Gender (never a model input)" rows={card.fairness.gender} /><GroupTable title="Age band (never a model input)" rows={card.fairness.age_band} /></>}
        <div className="muted">Gender and age are excluded from the model, yet the youngest band falls under the four-fifths line: short credit history and tenure act as proxies. The audit measures it; it does not decide whether it is justified.</div>
      </div>
      <div className="card">
        <h2>Live decisions made by the API</h2>
        {live.length === 0 ? <div className="empty">No decisions with audit attributes yet.</div> : (
          <table><thead><tr><th>Attribute</th><th>Group</th><th className="num">n</th><th className="num">Approval</th><th>Disparate impact</th><th /></tr></thead>
            <tbody>{live.map((r) => (<tr key={r.attribute + r.grp}><td>{r.attribute}</td><td>{r.grp}</td><td className="num">{r.n}</td><td className="num">{pct(r.approval_rate)}</td>
              <td><DiBar v={r.disparate_impact} flagged={r.flagged} /> <span className="mono">{r.disparate_impact.toFixed(2)}</span></td><td>{r.flagged ? <span className="flag">⚠</span> : <span className="okc">ok</span>}</td></tr>))}</tbody></table>)}
      </div>
    </>
  );
}

function CardTab({ tick }: { tick: number }) {
  const [c, setC] = useState<Card | null>(null);
  useEffect(() => { api.card().then(setC).catch(() => {}); }, [tick]);
  if (!c) return <div className="empty">Loading…</div>;
  const imp = Object.entries(c.feature_importance_gain).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const maxImp = imp[0]?.[1] ?? 1;
  return (
    <div className="cols">
      <div className="card" data-testid="model-card">
        <h2>Model card · <span className="mono">{c.version}</span></h2>
        <p className="muted">{c.intended_use}</p>
        <table><tbody>
          <tr><td>ROC AUC / Gini</td><td className="num">{c.metrics.roc_auc.toFixed(3)} / {c.metrics.gini.toFixed(3)}</td></tr>
          <tr><td>KS</td><td className="num">{c.metrics.ks.toFixed(3)}</td></tr>
          <tr><td>Brier / log-loss</td><td className="num">{c.metrics.brier.toFixed(4)} / {c.metrics.log_loss.toFixed(4)}</td></tr>
          <tr><td>Approval cutoff</td><td className="num">PD ≤ {pct(c.policy.cutoff_pd, 2)} ({c.policy.rule})</td></tr>
          <tr><td>Approval rate</td><td className="num">{pct(c.policy.approval_rate)}</td></tr>
          <tr><td>Default rate: approved vs everyone</td><td className="num">{pct(c.policy.default_rate_of_approved)} vs {pct(c.training_data.default_rate)}</td></tr>
          <tr><td>Profit / application (policy vs approve-all)</td><td className="num">{c.policy.profit_per_application.toFixed(3)} vs {c.policy.profit_per_application_approve_all.toFixed(3)}</td></tr>
        </tbody></table>
        <h2 style={{ marginTop: 14 }}>Calibration (predicted vs observed, by decile)</h2>
        <div className="cal">{c.metrics.calibration.map((b, i) => (
          <div className="b" key={i} title={`predicted ${pct(b.mean_predicted)} observed ${pct(b.observed)}`}>
            <i className="p" style={{ height: `${Math.min(100, (b.mean_predicted / 0.5) * 100)}%` }} /><i className="o" style={{ height: `${Math.min(100, (b.observed / 0.5) * 100)}%` }} /></div>))}</div>
        <div className="muted" style={{ fontSize: 11 }}>blue = predicted, amber = observed default rate (scale 0–50%)</div>
      </div>
      <div className="card">
        <h2>Feature importance (gain)</h2>
        <div className="bars">{imp.map(([k, v]) => (<div className="row" key={k}><span className="muted">{k}</span><span className="t"><i style={{ width: `${(v / maxImp) * 100}%` }} /></span><span className="num">{pct(v, 0)}</span></div>))}</div>
        <h2 style={{ marginTop: 14 }}>Monotone constraints</h2>
        <div className="muted">{Object.keys(c.monotone_constraints).length ? Object.entries(c.monotone_constraints).filter(([, d]) => d !== 0).map(([k, d]) => `${k} ${d > 0 ? '↑ risk' : '↓ risk'}`).join(' · ') : 'none (flexible model)'}</div>
        <h2 style={{ marginTop: 14 }}>Limitations</h2>
        <ul style={{ margin: 0, paddingLeft: 18 }}>{c.limitations.map((l) => <li key={l} className="muted" style={{ marginBottom: 4 }}>{l}</li>)}</ul>
      </div>
    </div>
  );
}

export default function Home() {
  const [tab, setTab] = useState<'apply' | 'decisions' | 'models' | 'fairness' | 'card'>('apply');
  const [tick, setTick] = useState(0);
  const [stats, setStats] = useState<Stats | null>(null);
  const bump = useCallback(() => setTick((t) => t + 1), []);
  useEffect(() => { api.stats().then(setStats).catch(() => {}); }, [tick]);
  const tabs: [typeof tab, string][] = [['apply', 'Apply & explain'], ['decisions', 'Decisions'], ['models', 'Models & shadow'], ['fairness', 'Fairness'], ['card', 'Model card']];
  return (
    <main>
      <header>
        <h1>creditlens</h1><span className="muted">explainable credit scoring · SHAP reason codes · fairness audit · shadow scoring</span><span className="spacer" />
        {stats && <span className="muted">{stats.total} decisions · {stats.decisions.approve ?? 0} approved · {stats.decisions.decline ?? 0} declined · avg score {Math.round(stats.avg_score)}</span>}
      </header>
      <div className="tabs">{tabs.map(([id, label]) => <button key={id} className={`tab ${tab === id ? 'on' : ''}`} onClick={() => setTab(id)}>{label}</button>)}</div>
      {tab === 'apply' && <ApplyTab onDecided={bump} />}
      {tab === 'decisions' && <DecisionsTab tick={tick} />}
      {tab === 'models' && <ModelsTab onChanged={bump} />}
      {tab === 'fairness' && <FairnessTab tick={tick} />}
      {tab === 'card' && <CardTab tick={tick} />}
    </main>
  );
}
