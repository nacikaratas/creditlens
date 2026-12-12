// Produces docs/screenshots/* from the running compose stack (docker compose up -d).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const here = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.resolve(here, '../../docs/screenshots');
const WEB = process.env.WEB_URL ?? 'http://localhost:3004';
const API = process.env.API_URL ?? 'http://localhost:8000';
fs.mkdirSync(OUT, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1560, height: 1000 } });
const shot = async (name, opts = {}) => {
  await page.screenshot({ path: path.join(OUT, name), ...opts });
  console.log('wrote', name);
};

// traffic for the monitoring screens: deterministic synthetic applicants (idempotent, same seed = same refs)
const sim = await (await fetch(`${API}/v1/simulate`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ count: 1500, seed: 2026 }) })).json();
console.log('simulated', sim);

await page.goto(WEB);
// 1. a fixable decline: live SHAP waterfall, principal reasons and counterfactual recourse
await page.click('button:has-text("Declined (fixable)")');
await page.waitForSelector('[data-testid="result"]:has-text("DECLINED")');
await page.waitForSelector('text=What would change the outcome');
await sleep(500);
await shot('01-apply-decline-shap-recourse.png');

// 2. submit: stored immutable decision, adverse action notice and the shadow model's verdict
await page.click('button:has-text("Submit application")');
await page.waitForSelector('[data-testid="decision"]');
await sleep(400);
await shot('02-adverse-action-notice.png', { fullPage: true });

// 3. an approval
await page.click('button:has-text("Strong applicant")');
await page.waitForSelector('[data-testid="result"]:has-text("APPROVED")');
await sleep(400);
await shot('03-apply-approved.png');

// 4. decisions list with one opened
await page.click('button.tab:has-text("Decisions")');
await page.waitForSelector('tr.row-click');
await page.selectOption('select[aria-label="outcome filter"]', 'decline');
await sleep(600);
await page.click('tr.row-click >> nth=0');
await sleep(500);
await shot('04-decisions.png');

// 5. registry + shadow comparison
await page.click('button.tab:has-text("Models & shadow")');
await page.waitForSelector('[data-testid="shadow"] table');
await sleep(500);
await shot('05-model-registry-shadow.png');

// 6. fairness audit
await page.click('button.tab:has-text("Fairness")');
await page.waitForSelector('[data-testid="fairness-test"] table');
await sleep(600);
await shot('06-fairness-audit.png', { fullPage: true });

// 7. model card
await page.click('button.tab:has-text("Model card")');
await page.waitForSelector('[data-testid="model-card"]');
await sleep(500);
await shot('07-model-card.png', { fullPage: true });

// 8. Swagger UI
await page.goto(`${API}/docs`);
await page.waitForSelector('.opblock-tag');
await shot('08-swagger-ui.png', { fullPage: false });

await browser.close();
