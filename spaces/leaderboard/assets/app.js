(function () {
"use strict";
/* MemROI Leaderboard: renders data/leaderboard.json (booked metadata and arm
   list; byte-identical snapshot of revision v9-season1 of dataset
   memroi/memroi-benchmark), data/field-outcomes.json (three field outcomes
   correct / wrong / unknown) and data/cost-simulated.json (simulated
   empty-cache prices, summary v4, per repeat; judge excluded).
   All calculations use the pure model in assets/model.js (window.MemROIModel);
   booked prices appear only in the §04 comparison table.
   Accuracy comes solely from the independent rubric review of recorded
   values (reviewer model: opencode/deepseek-v4.1-flash, 2026-12-15), not
   from a human audit. */

const MODEL = window.MemROIModel;
const LAYER1 = MODEL.LAYER1;
const GH = "https://github.com/sl4m3/memroi";
const HF_DATASET = "https://huggingface.co/datasets/memroi/memroi-benchmark";
const CANONICAL_DATASET = MODEL.CANONICAL_DATASET;
const canonicalDataset = MODEL.canonicalDataset;

/* kindLabel/blurb from the Arms table in the repo README.
   hue: permanent color slot per arm — the only place arm colors are defined.
   lightL: lightness used in the light theme with S = 85% (dark stays 65%/62%). */
const ARM_META = {
  no_memory:    { group: "built-in", kindLabel: "offline control",       blurb: "Lower-bound control, no injection",                  hue: 42,  lightL: 34, hasConfig: false },
  raw_history:  { group: "built-in", kindLabel: "offline",               blurb: "Whole event prefix, bounded by context window",      hue: 210, lightL: 49, hasConfig: false },
  sqlite_fts5:  { group: "built-in", kindLabel: "offline",               blurb: "FTS5 BM25, top_k=8, 4096-token injection budget",    hue: 114, lightL: 30, hasConfig: false },
  mem0_oss:     { group: "external", kindLabel: "in-process",            blurb: "pip install '.[mem0]'",                              hue: 282, lightL: 56, hasConfig: true },
  ledgermind:   { group: "external", kindLabel: "local hooks/binary",    blurb: "Local hooks/binary",                                 hue: 186, lightL: 32, hasConfig: true },
  reme:         { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 138, lightL: 30, hasConfig: true },
  hindsight:    { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 330, lightL: 53, hasConfig: true },
  cognee:       { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 90,  lightL: 29, hasConfig: true },
  claude_mem:   { group: "external", kindLabel: "local worker/plugin",   blurb: "Local worker/plugin",                                hue: 18,  lightL: 47, hasConfig: true, doc: "CLAUDE_MEM" },
  memobase:     { group: "external", kindLabel: "local service + SDK",   blurb: "pip install '.[memobase]'",                          hue: 234, lightL: 58, hasConfig: true },
  honcho:       { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 162, lightL: 30, hasConfig: true },
  letta:        { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 258, lightL: 58, hasConfig: true },
  supermemory:  { group: "external", kindLabel: "local server/plugin",   blurb: "Local server/plugin",                                hue: 66,  lightL: 27, hasConfig: true, doc: "SUPERMEMORY" },
  graphiti:     { group: "external", kindLabel: "local service",         blurb: "pip install '.[graphiti]'",                          hue: 306, lightL: 50, hasConfig: true, doc: "GRAPHITI" },
  langmem:      { group: "external", kindLabel: "in-process",            blurb: "pip install '.[langmem]'",                           hue: 354, lightL: 55, hasConfig: true, doc: "LANGMEM" },
};
for (const arm of Object.keys(ARM_META)) {
  const m = ARM_META[arm];
  m.shape = m.group === "built-in" ? "diamond-hatched" : "circle";
}
const FALLBACK_META = { group: "external", kindLabel: "external", blurb: "", hue: 0, lightL: 35, hasConfig: false, shape: "circle" };
function meta(arm) { return ARM_META[arm] || FALLBACK_META; }
function isBuiltin(arm) { return meta(arm).group === "built-in"; }
function armMetaOf(x) {
  if (typeof x === "string") return meta(x);
  if (!x) return FALLBACK_META;
  if (x.hue == null && x.lightL == null && typeof x.arm === "string") return meta(x.arm);
  return x;
}
function armStyle(x) {
  const m = armMetaOf(x);
  return "--h:" + (m.hue == null ? FALLBACK_META.hue : m.hue) + ";--l:" + (m.lightL == null ? FALLBACK_META.lightL : m.lightL);
}
function setArmVars(el, x) {
  if (!el) return;
  const m = armMetaOf(x);
  el.style.setProperty("--h", String(m.hue == null ? FALLBACK_META.hue : m.hue));
  el.style.setProperty("--l", String(m.lightL == null ? FALLBACK_META.lightL : m.lightL));
}
function markerHtml(x) {
  const arm = typeof x === "string" ? x : x.arm;
  const cls = isBuiltin(arm) ? "marker marker-builtin hatch" : "marker marker-ext";
  return '<span class="' + cls + '" style="' + armStyle(x) + '" aria-hidden="true"></span>';
}

const STATUS_SHORT = {
  not_applicable: "local build (no API charge)",
  metered_proxy: "metered · proxy",
  metered_generation_gate: "metered · gen gate",
  metered_gateway_decision_telemetry: "metered · gateway",
};
function statusList(list) { return Array.isArray(list) ? list : (list == null ? [] : [list]); }
function statusShort(list) {
  const arr = statusList(list);
  return arr.length ? arr.map((s) => STATUS_SHORT[s] || s).join(" · ") : "—";
}
function statusFull(list) { return statusList(list).join(", "); }
function prettyStatus(value) {
  if (value == null) return "—";
  const arr = Array.isArray(value) ? value : String(value).split(", ").filter(Boolean);
  return arr.length ? statusShort(arr) : "—";
}

const state = {
  data: null,
  simulated: null,
  outcomes: null,
  fieldOutcomes: null,
  baseK: null,
  rows: [],
  rowsLayer1: [],
  index: null,
  booked: null,
  horizon: 10,
  lambdaErr: 10,
  agentPrice: 1,
  filter: "all",         // all | built-in | external (memory arms only)
  sortKey: "rank",
  sortDir: 1,
  indexSortKey: "I_final",
  indexSortDir: -1,
  expanded: new Set(),
};
state.horizon = storedHorizon();
state.lambdaErr = storedLambda();
state.agentPrice = storedAgentPrice();
state.w = storedW();

/* ---------- formatting ---------- */
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function fmt1(v) { return v == null ? "—" : Number(v).toFixed(1); }
function fmt2(v) { return v == null ? "—" : Number(v).toFixed(2); }
function fmtIdx(v, digits) {
  if (v == null) return "—";
  return Number(v).toFixed(digits == null ? 1 : digits).replace("-", "−");
}
function fmtIdx1(v) { return fmtIdx(v, 1); }
function fmtIdx2(v) { return fmtIdx(v, 2); }
function fmtIdx3(v) { return fmtIdx(v, 3); }
function fmtMult(v) { return v == null ? "—" : Number(v).toFixed(2) + "×"; }
function fmtPct1Signed(frac) {
  if (frac == null) return "—";
  const v = Number(frac) * 100;
  const s = v.toFixed(1);
  if (s === "-0.0") return "0.0%";
  return s.replace("-", "−") + "%";
}
function fmtT(lam) {
  if (!(Number(lam) > 0)) return "—";
  const pct = (1 - 1 / Number(lam)) * 100;
  const s = Math.abs(pct - Math.round(pct)) < 1e-9 ? String(Math.round(pct)) : pct.toFixed(1);
  return s + "%";
}
function fmtPct(frac) { return frac == null ? "—" : (Number(frac) * 100).toFixed(2) + "%"; }
function fmtPct1(frac) { return frac == null ? "—" : (Number(frac) * 100).toFixed(1) + "%"; }
function fmtFields(v) {
  if (v == null) return "—";
  return Number.isInteger(Number(v)) ? String(Number(v)) : fmt1(v);
}
function fmtMoney(v) { return v == null ? "—" : "$" + Number(v).toFixed(4); }
function fmtMoneyExact(v, digits) { return v == null ? "—" : "$" + Number(v).toFixed(digits == null ? 5 : digits); }
function fmtPerField(v) {
  if (v == null) return "—";
  let s = Number(v).toFixed(6).replace(/0+$/, "").replace(/\.$/, ".0");
  return "$" + s;
}
function fmtK(k) { return String(Number(k)); }
function fmtSignedFields(v) {
  if (v == null) return "—";
  const n = Number(v);
  if (Math.abs(n) < 0.05) return "0.0";
  return (n > 0 ? "+" : "−") + Math.abs(n).toFixed(1);
}
function fmtRangeFields(min, max) {
  if (min == null || max == null) return "—";
  return fmtFields(min) + "–" + fmtFields(max);
}
function fmtRangeMoney(min, max) {
  if (min == null || max == null) return "—";
  return fmtMoney(min) + "–" + fmtMoney(max);
}
function fmtRatio(v) { return v == null ? "—" : Number(v).toFixed(2) + "×"; }
function fmtROIValue(roi) {
  if (roi == null) return "—";
  if (Number(roi) === -1) return "−100%";
  const pct = Number(roi) * 100;
  const s = pct.toFixed(1);
  if (s === "0.0" || s === "-0.0") return "0%";
  return (pct > 0 ? "+" + s : s.replace("-", "−")) + "%";
}
function fmtROI(row) { return row ? fmtROIValue(row.roi) : "—"; }
function fmtROIRange(range) {
  if (!range || range[0] == null || range[1] == null) return "—";
  return fmtROIValue(range[0]) + "…" + fmtROIValue(range[1]);
}
function fmtLambda(v) { return v == null ? "—" : String(Number(v)); }
function fmtLambdaStar(v) {
  if (v == null) return "—";
  return Number(v).toFixed(1).replace("-", "−");
}
function fmtQ(v) {
  if (v == null) return "—";
  const s = Number.isInteger(Number(v)) ? String(Number(v)) : Number(v).toFixed(1);
  return s.replace("-", "−");
}
function ceilOf(v) { return MODEL.ceilNStar(v); }
function fmtNStarContinuous(row) {
  if (!row || row.role === "baseline") return "—";
  if (row.role === "calibration") return "never";
  if (row.nstarKind === "never") return "never";
  if (row.nstarKind === "zero") return "0";
  if (row.nstarValue == null) return "never";
  return Number(row.nstarValue).toFixed(2);
}
function fmtNStarSub(row) {
  if (!row || row.role === "baseline") return "";
  if (row.role === "calibration" || row.nstarKind === "never") return "";
  if (row.nstarKind === "zero") return "from 1st use; C_build=$0";
  const c = ceilOf(row.nstarValue);
  return row.nstarValue <= 1 ? "ceil " + c + " · from 1st use" : "ceil " + c;
}
function fmtDeltaMoney(v) {
  if (v == null) return "—";
  const n = Number(v);
  if (n > 0) return "$+" + n.toFixed(4);
  if (n < 0) return "$−" + Math.abs(n).toFixed(4);
  return "$0.0000";
}
function corpusShort(v) {
  const m = /v(\d+)$/.exec(String(v || ""));
  return m ? "v" + m[1] : String(v || "");
}
function sepRow(colspan, label) {
  return '<tr class="ref-sep"><td colspan="' + colspan + '">' + esc(label || "Reference — not ranked") + "</td></tr>";
}

/* ---------- tooltip ---------- */
const tooltipEl = document.getElementById("tooltip");
let tipTarget = null;
function tipHtml(arm, text) {
  return '<div class="tip-head">' + markerHtml(arm) + esc(arm) + "</div>" + esc(text).replace(/\n/g, "<br>");
}
function showTip(el, x, y) {
  const arm = el.getAttribute("data-arm");
  const text = el.getAttribute("data-tip");
  if (!arm || !text) return;
  tipTarget = el;
  tooltipEl.innerHTML = tipHtml(arm, text);
  tooltipEl.hidden = false;
  moveTip(x, y);
}
function moveTip(x, y) {
  if (tooltipEl.hidden) return;
  const pad = 14, w = tooltipEl.offsetWidth, h = tooltipEl.offsetHeight;
  let left = x + pad, top = y + pad;
  if (left + w > window.innerWidth - 8) left = x - w - pad;
  if (top + h > window.innerHeight - 8) top = y - h - pad;
  tooltipEl.style.left = Math.max(8, left) + "px";
  tooltipEl.style.top = Math.max(8, top) + "px";
}
function hideTip() { tipTarget = null; tooltipEl.hidden = true; }
document.addEventListener("mouseover", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t && t !== tipTarget) showTip(t, e.clientX, e.clientY);
});
document.addEventListener("mousemove", (e) => { if (tipTarget) moveTip(e.clientX, e.clientY); });
document.addEventListener("mouseout", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t && !(t.contains(e.relatedTarget))) hideTip();
});
document.addEventListener("focusin", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t) { const r = t.getBoundingClientRect(); showTip(t, r.left + r.width / 2, r.bottom); }
});
document.addEventListener("focusout", (e) => {
  const t = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (t && t === tipTarget) hideTip();
});

/* ---------- derived rows / controls ---------- */
function decorateRows(rows) {
  for (const r of rows) {
    const m = meta(r.arm);
    r.group = m.group;
    r.kindLabel = m.kindLabel;
    r.blurb = m.blurb;
    r.hue = m.hue;
    r.lightL = m.lightL == null ? FALLBACK_META.lightL : m.lightL;
    r.hasConfig = m.hasConfig;
    r.doc = m.doc || null;
  }
  return rows;
}
function refreshDerived() {
  if (!state.data || !state.outcomes || !state.simulated) { state.rows = []; state.rowsLayer1 = []; state.index = null; state.booked = null; return; }
  const k = state.agentPrice;
  state.baseK = MODEL.baselineOf(state.simulated, state.outcomes.fields_total || 110, k);
  state.rowsLayer1 = decorateRows(MODEL.deriveArms(state.data, state.outcomes, state.simulated, LAYER1.N, LAYER1.lambda, LAYER1.k));
  state.rows = decorateRows(MODEL.deriveArms(state.data, state.outcomes, state.simulated, state.horizon, state.lambdaErr, k));
  state.booked = MODEL.bookedComparison(state.data, state.outcomes, state.simulated, { N: LAYER1.N, lambda: LAYER1.lambda, k: LAYER1.k });
  state.index = MODEL.memroiIndex(state.data, state.outcomes, state.simulated, { lambda: state.lambdaErr, w: state.w });
  document.querySelectorAll(".js-roi-n").forEach((el) => { el.textContent = String(state.horizon); });
  document.querySelectorAll(".js-roi-lambda").forEach((el) => { el.textContent = fmtLambda(state.lambdaErr); });
  document.querySelectorAll(".js-agent-price").forEach((el) => { el.textContent = fmtK(k); });
  document.querySelectorAll(".js-index-lambda").forEach((el) => { el.textContent = fmtLambda(state.lambdaErr); });
  document.querySelectorAll(".js-index-w").forEach((el) => { el.textContent = Number(state.w).toFixed(2); });
  document.querySelectorAll(".js-index-t").forEach((el) => { el.textContent = fmtT(state.lambdaErr); });
  const readout = document.getElementById("agent-price-readout");
  if (readout) {
    readout.textContent = "k = " + fmtK(k) + "× · scales C_agent and C_R/V; C_build fixed";
  }
  updateLambdaReadout();
  updateWReadout();
  const scenario = document.getElementById("controls-scenario");
  if (scenario) {
    scenario.textContent = "Current: λ=" + fmtLambda(state.lambdaErr) + " (t=" + fmtT(state.lambdaErr) +
      "), w=" + Number(state.w).toFixed(2) + ", N=" + state.horizon + ", k=" + fmtK(k) + "×" +
      " · λ → §01–§04 · w → §01–§02 · N/k/filter → §03–§04 · simulated empty-cache prices, judge excluded.";
  }
  const summary03 = document.getElementById("controls-summary-03");
  if (summary03) {
    summary03.innerHTML = "Controls: N=" + esc(state.horizon) + ", λ=" + esc(fmtLambda(state.lambdaErr)) +
      ", k=" + esc(fmtK(k)) + "× (<a href=\"#controls-panel\">edit in the controls panel above</a>)";
  }
  updateStickyMetrics();
}
function updateStickyMetrics() {
  const mast = document.querySelector(".masthead");
  if (mast) {
    document.documentElement.style.setProperty("--masthead-height", mast.getBoundingClientRect().height.toFixed(2) + "px");
  }
  const wrap = document.getElementById("controls-panel");
  if (!wrap) return;
  const h = wrap.getBoundingClientRect().height;
  document.documentElement.style.setProperty("--controls-sticky-height", h.toFixed(2) + "px");
}
function realignHashTarget() {
  const id = (location.hash || "").replace(/^#/, "");
  if (["memroi-index", "verdict", "why", "robustness", "method", "data"].indexOf(id) === -1) return;
  const target = document.getElementById(id);
  if (!target) return;
  requestAnimationFrame(() => {
    updateStickyMetrics();
    target.scrollIntoView({ block: "start" });
  });
}
function clampHorizon(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1) return null;
  return n;
}
function clampLambda(raw) { return clampHorizon(raw); }
function clampAgentPrice(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n) || !(n > 0)) return null;
  return n;
}
function storedHorizon() {
  try { const n = clampHorizon(localStorage.getItem("memroi-roi-n")); return n == null ? 10 : n; } catch (e) { return 10; }
}
function storedLambda() {
  try { const n = clampLambda(localStorage.getItem("memroi-roi-lambda")); return n == null ? 10 : n; } catch (e) { return 10; }
}
function storedAgentPrice() {
  try { const k = clampAgentPrice(localStorage.getItem("memroi-agent-price")); return k == null ? 1 : k; } catch (e) { return 1; }
}
function clampW(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n < 0 || n > 1) return null;
  return n;
}
function storedW() {
  try { const w = clampW(localStorage.getItem("memroi-index-w")); return w == null ? 0.5 : w; } catch (e) { return 0.5; }
}
function updateLambdaReadout() {
  const el = document.getElementById("lambda-readout");
  if (el) el.textContent = "t = 1 − 1/λ = " + fmtT(state.lambdaErr);
}
function updateWReadout() {
  const el = document.getElementById("index-w-readout");
  if (el) el.textContent = "w = " + Number(state.w).toFixed(2);
}
function visibleMemoryRows() {
  return state.rows.filter((r) => r.role === "memory" && (state.filter === "all" || r.group === state.filter));
}

/* ---------- tooltips ---------- */
function buildText(row) {
  return fmtMoney(row.buildUsed);
}
function roiTip(row) {
  return "ROI@" + state.horizon + ", λ=" + fmtLambda(state.lambdaErr) + ", k=" + fmtK(state.agentPrice) + "×: " + fmtROI(row) +
    "\nCorrect: " + fmt1(row.P) + " · Wrong: " + fmt1(row.W) + " · Unknown: " + fmt1(row.U) +
    "\nQ: " + fmtQ(row.Q) + " effective fields" +
    "\nC_build: " + buildText(row) + "\nC_agent(k): " + fmtMoney(row.agent) +
    "\nC_total(k): " + fmtMoney(row.total) +
    "\nΔ$@" + state.horizon + ": " + fmtDeltaMoney(row.deltaAtN) +
    "\nN*: " + fmtNStarContinuous(row) + (fmtNStarSub(row) ? " (" + fmtNStarSub(row) + ")" : "") +
    "\nSimulated empty-cache prices; judge excluded." +
    (row.localBuild ? "\nlocal build (no API charge)" : "");
}

/* ---------- hero / footer ---------- */
function renderHero(d) {
  document.getElementById("hero-badge").textContent = "v" + d.benchmark_version + " · " + d.dataset_revision;
  document.getElementById("masthead-meta").textContent =
    "Benchmark " + d.benchmark_version + " · " + String(d.dataset_revision).toUpperCase();
  document.getElementById("sp-arms").textContent = String(d.arms_total);
  document.getElementById("sp-repeats").textContent = String(d.repeats_per_arm);
  document.getElementById("sp-fields").textContent = String(d.fields_total);
  document.getElementById("sp-protocol").textContent = "v" + d.protocol_version;
  document.getElementById("sp-rubric").textContent = "v" + d.rubric_version;
  document.getElementById("sp-corpus").textContent = corpusShort(d.corpus_version);
  document.getElementById("sp-benchmark").textContent = String(d.benchmark_version);
  document.getElementById("sp-generated").textContent = String(d.generated_at);
  document.getElementById("sp-revision").textContent = String(d.dataset_revision);
  document.getElementById("sp-dataset").textContent = canonicalDataset(d.dataset);
  document.getElementById("hero-snapshot-line").textContent =
    "Snapshot generated " + d.generated_at + " from " + CANONICAL_DATASET + " @ " + d.dataset_revision +
    " (historical JSON field: " + (d.dataset === MODEL.HISTORICAL_DATASET ? MODEL.HISTORICAL_DATASET : canonicalDataset(d.dataset)) +
    "; the canonical name is " + CANONICAL_DATASET + "). Simulated empty-cache prices; source of truth is the dataset, not this page.";
  document.getElementById("footer-meta").innerHTML =
    "MemROI benchmark " + esc(d.benchmark_version) + " · dataset revision " + esc(d.dataset_revision) +
    " · snapshot " + esc(d.generated_at) +
    " · simulated empty-cache prices · Space code Apache-2.0 · data CC BY 4.0 · source: <code>spaces/leaderboard/</code> in the GitHub repo";
  document.querySelectorAll(".js-protocol").forEach((el) => { el.textContent = "v" + d.protocol_version; });
  document.querySelectorAll(".js-rubric").forEach((el) => { el.textContent = "v" + d.rubric_version; });
  document.querySelectorAll(".js-corpus").forEach((el) => { el.textContent = corpusShort(d.corpus_version); });
  const memoryArms = d.arms.filter((a) => MODEL.roleOf(a.arm) === "memory");
  const cB = memoryArms.filter((a) => isBuiltin(a.arm)).length;
  document.getElementById("count-all").textContent = String(memoryArms.length);
  document.getElementById("count-builtin").textContent = String(cB);
  document.getElementById("count-external").textContent = String(memoryArms.length - cB);
}

/* ---------- §01 MemROI Index / main table / §02 planes ---------- */
const INDEX_SORT_KEYS = {
  rank: (r) => r.rank,
  arm: (r) => r.arm,
  I_final: (r) => r.I_final,
  S_build: (r) => r.S_build,
  S_agent: (r) => r.S_agent,
  accuracy: (r) => r.accuracy,
  errors: (r) => r.errors,
  unknown: (r) => r.unknown,
  Q: (r) => r.Q,
  buildMult: (r) => r.buildMult,
  agentMult: (r) => r.agentMult,
  agentPct: (r) => r.agentRatioRaw,
};
function indexSortedRows(rows) {
  const key = state.indexSortKey;
  const get = INDEX_SORT_KEYS[key] || INDEX_SORT_KEYS.I_final;
  const dir = state.indexSortDir;
  return rows.slice().sort((a, b) => {
    const va = get(a), vb = get(b);
    let c = 0;
    if (typeof va === "string" || typeof vb === "string") {
      c = String(va == null ? "" : va).localeCompare(String(vb == null ? "" : vb));
    } else {
      const na = va == null ? -Infinity : Number(va);
      const nb = vb == null ? -Infinity : Number(vb);
      if (na !== nb) c = na - nb;
    }
    if (c === 0) return MODEL.compareIndexRows(a, b);
    return c * dir;
  });
}
function updateIndexSortHeaders() {
  document.querySelectorAll("#index-table thead th[data-index-sort]").forEach((th) => {
    const active = th.getAttribute("data-index-sort") === state.indexSortKey;
    if (active) th.setAttribute("aria-sort", state.indexSortDir === 1 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
    const arrow = th.querySelector(".sort-arrow");
    if (arrow) arrow.textContent = active ? (state.indexSortDir === 1 ? "▲" : "▼") : "";
  });
}
function niceIndexTop(v) {
  if (!(v > 0)) return 10;
  const mag = Math.pow(10, Math.floor(Math.log10(v)));
  const steps = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
  for (const m of steps) {
    if (m * mag >= v - 1e-9) return m * mag;
  }
  return 10 * mag;
}
function signedAxisTicks(floor, top) {
  const span = top - floor;
  if (!(span > 0)) return [0];
  const rawStep = span / 5;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  const ticks = [];
  const start = Math.ceil((floor - 1e-9) / step) * step;
  for (let v = start; v <= top + 1e-9; v += step) ticks.push(Math.round(v * 1e6) / 1e6);
  if (!ticks.some((v) => Math.abs(v - floor) < 1e-9)) ticks.unshift(floor);
  if (!ticks.some((v) => Math.abs(v - top) < 1e-9)) ticks.push(top);
  if (!ticks.some((v) => Math.abs(v) < 1e-9) && floor < 0 && top > 0) ticks.push(0);
  return ticks.sort((a, b) => a - b);
}
function buildSignedScale(items, extraValues) {
  const vals = [];
  for (const it of items) {
    vals.push(it.value, it.range.min, it.range.max);
  }
  for (const v of extraValues || []) vals.push(v);
  vals.push(0);
  const minAll = Math.min.apply(null, vals);
  const maxAll = Math.max.apply(null, vals);
  const floor = minAll < 0 ? -10 : 0;
  const top = niceIndexTop(maxAll);
  const span = top - floor || 1;
  const pct = (v) => ((Math.max(floor, Math.min(top, v)) - floor) / span) * 100;
  return { floor: floor, top: top, pct: pct, zeroPct: pct(0), ticks: signedAxisTicks(floor, top) };
}
function fmtSignedTick(v) {
  const n = Number(v);
  return (Math.abs(n) < 1e-9 ? 0 : n).toString().replace("-", "−");
}
function indexTip(r, reference, mode) {
  const planeKey = mode === "build" ? "S_build" : mode === "agent" ? "S_agent" : null;
  const med = state.index ? state.index.medians : { build: r.M_build, agent: r.M_agent };
  const lines = [];
  lines.push((reference ? "Reference anchor, not ranked" : "Rank " + r.rank) +
    " · " + r.arm + " · I_final = " + fmtIdx3(r.I_final) +
    " · S_build = " + fmtIdx3(r.S_build) + " · S_agent = " + fmtIdx3(r.S_agent));
  lines.push("P (correct_mean) = " + fmt1(r.P) + " / " + r.F + " = accuracy " + fmtPct1Signed(r.accuracy) +
    " · W (incorrect_mean) = " + fmt1(r.W) + " = errors " + fmtPct1Signed(r.errors) +
    " · U (unknown_mean) = " + fmt1(r.U) + " = unknown " + fmtPct1Signed(r.unknown));
  lines.push("Q = (F − U − λ·W)/F = (" + r.F + " − " + fmt1(r.U) + " − " + fmtLambda(r.lambda) + "×" + fmt1(r.W) + ")/" +
    r.F + " = " + fmtIdx3(r.Q) + " (" + fmtPct1Signed(r.Q) + ")");
  lines.push("C_build = " + fmtMoney(r.C_build) + " · C_agent = " + fmtMoney(r.C_agent) +
    (r.localBuild ? " · local build (no API charge)" : ""));
  lines.push("M_build = median(C_build over 13 memory arms) = " + fmtMoney(med.build) +
    " · M_agent = median(C_agent over 13 memory arms) = " + fmtMoney(med.agent));
  lines.push("buildMult = C_build/M_build = " + Number(r.buildMult).toFixed(3) +
    " · agentMult = C_agent/M_agent = " + Number(r.agentMult).toFixed(3));
  lines.push("D_build = 1 + C_build/M_build = " + Number(r.D_build).toFixed(3) +
    " · D_agent = 1 + C_agent/M_agent = " + Number(r.D_agent).toFixed(3));
  lines.push("S_build = Q ≥ 0 ? 100·Q/D_build : 100·Q·D_build = " + fmtIdx3(r.S_build) +
    " · S_agent = Q ≥ 0 ? 100·Q/D_agent : 100·Q·D_agent = " + fmtIdx3(r.S_agent));
  lines.push("I_final = Q = 0 ? 0 : sign(Q)·|S_build|^(1−w)·|S_agent|^w; λ = " + fmtLambda(r.lambda) +
    ", w = " + Number(r.w).toFixed(2) + ", t = 1 − 1/λ = " + fmtT(r.lambda) + " → I_final = " + fmtIdx3(r.I_final));
  lines.push("Agent % of raw = C_agent / C_agent(raw_history) × 100% = " + fmtPct1Signed(r.agentRatioRaw));
  if (!planeKey || planeKey === "S_build") {
    lines.push("S_build_r (5 repeats): " + r.S_build_r.map((v) => fmtIdx3(v)).join(", ") +
      " · min–max " + fmtIdx2(r.S_buildRange.min) + "…" + fmtIdx2(r.S_buildRange.max));
  }
  if (!planeKey || planeKey === "S_agent") {
    lines.push("S_agent_r (5 repeats): " + r.S_agent_r.map((v) => fmtIdx3(v)).join(", ") +
      " · min–max " + fmtIdx2(r.S_agentRange.min) + "…" + fmtIdx2(r.S_agentRange.max));
  }
  if (!planeKey) {
    lines.push("I_final_r (5 repeats): " + r.I_final_r.map((v) => fmtIdx3(v)).join(", ") +
      " · min–max " + fmtIdx2(r.I_finalRange.min) + "…" + fmtIdx2(r.I_finalRange.max) +
      " (descriptive range, not a confidence interval)");
  }
  lines.push("Q_r: " + r.Q_r.map((v) => fmtIdx3(v)).join(", "));
  lines.push("5 repeats; headline S_build/S_agent/I_final from mean fields; per-repeat values use the same fixed medians M_build/M_agent from mean fields" +
    (planeKey ? " (whiskers on this plane = 5-repeat min–max of " + planeKey + "_r)." : " (mean(I_final_r) can differ slightly from headline)."));
  lines.push("cold-start prefix-cache simulation: simulated empty-cache prices, deterministic, judge excluded; k=1; means over 5 repeats; whiskers = 5-repeat min–max, not a confidence interval.");
  if (!planeKey && (r.I_final < -10 || r.I_finalRange.min < -10)) {
    lines.push("Visual cap: values below the −10 floor are drawn at the floor with a break marker" +
      (r.I_final < -10 ? "; exact I_final = " + fmtIdx3(r.I_final) : "") +
      (r.I_finalRange.min < -10 ? "; whisker below the floor is truncated on the plot, exact range " +
        fmtIdx2(r.I_finalRange.min) + "…" + fmtIdx2(r.I_finalRange.max) : "") +
      " (exact values in this tooltip and aria label).");
  }
  if (reference) lines.push("Reference anchors only: not ranked; excluded from the median set.");
  return lines.join("\n");
}
function indexAria(r, reference, mode) {
  const planeKey = mode === "build" ? "S_build" : mode === "agent" ? "S_agent" : null;
  const prefix = reference ? "Reference anchor, not ranked. " : "Rank " + r.rank + ". ";
  return prefix + r.arm + ": MemROI Index I_final " + fmtIdx3(r.I_final) +
    "; Build Efficiency S_build " + fmtIdx3(r.S_build) + "; Agent Efficiency S_agent " + fmtIdx3(r.S_agent) +
    ". Q = (F − U − λ·W)/F = " + fmtIdx3(r.Q) + " (" + fmtPct1Signed(r.Q) + "); P " + fmt1(r.P) + " of " + r.F +
    " correct fields, W " + fmt1(r.W) + ", U " + fmt1(r.U) + "; accuracy " + fmtPct1Signed(r.accuracy) +
    ", errors " + fmtPct1Signed(r.errors) + ", unknown " + fmtPct1Signed(r.unknown) +
    ". C_build " + fmtMoney(r.C_build) + "; C_agent " + fmtMoney(r.C_agent) +
    "; M_build " + fmtMoney(r.M_build) + "; M_agent " + fmtMoney(r.M_agent) +
    "; D_build " + Number(r.D_build).toFixed(3) + "; D_agent " + Number(r.D_agent).toFixed(3) +
    "; buildMult " + Number(r.buildMult).toFixed(3) + "; agentMult " + Number(r.agentMult).toFixed(3) +
    ". Formulas: Q = (F − U − λ·W)/F; D = 1 + C/median; S = Q ≥ 0 ? 100·Q/D : 100·Q·D; I_final = sign(Q)·|S_build|^(1−w)·|S_agent|^w (0 at Q = 0)" +
    " with λ " + fmtLambda(r.lambda) + ", w " + Number(r.w).toFixed(2) + ", t = 1 − 1/λ " + fmtT(r.lambda) +
    ". 5-repeat ranges: " +
    (planeKey === "S_build"
      ? "S_build " + fmtIdx2(r.S_buildRange.min) + " to " + fmtIdx2(r.S_buildRange.max)
      : planeKey === "S_agent"
        ? "S_agent " + fmtIdx2(r.S_agentRange.min) + " to " + fmtIdx2(r.S_agentRange.max)
        : "S_build " + fmtIdx2(r.S_buildRange.min) + " to " + fmtIdx2(r.S_buildRange.max) +
          "; S_agent " + fmtIdx2(r.S_agentRange.min) + " to " + fmtIdx2(r.S_agentRange.max) +
          "; I_final " + fmtIdx2(r.I_finalRange.min) + " to " + fmtIdx2(r.I_finalRange.max)) +
    " (descriptive min–max over 5 repeats, not a confidence interval; fixed medians from mean fields)" +
    ". Agent % of raw " + fmtPct1Signed(r.agentRatioRaw) +
    ". cold-start prefix-cache simulation, simulated empty-cache prices, judge excluded, k=1, mean of 5 repeats" +
    (r.localBuild ? "; local build (no API charge)" : "") +
    ((!planeKey && (r.I_final < -10 || r.I_finalRange.min < -10)) ? "; visual cap at −10: exact I_final " + fmtIdx3(r.I_final) +
      ", exact I_final range " + fmtIdx2(r.I_finalRange.min) + " to " + fmtIdx2(r.I_finalRange.max) +
      (r.I_finalRange.min < -10 ? " (whisker truncated on plot)" : "") : "") +
    (reference ? ". Reference anchors only: not ranked; excluded from the median set." : ".");
}
function indexColHtml(r, scale) {
  const m = meta(r.arm);
  const value = r.I_final, range = r.I_finalRange;
  const y0 = scale.zeroPct, yv = scale.pct(value);
  const barBottom = Math.min(y0, yv), barHeight = Math.abs(yv - y0);
  const capped = value < scale.floor;
  const wlo = scale.pct(range.min), whi = scale.pct(range.max);
  const wBottom = Math.min(wlo, whi), wHeight = Math.abs(whi - wlo);
  const truncated = range.min < scale.floor;
  return '<div class="index-col" role="listitem" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-value="' + value.toFixed(4) + '" data-tip="' + esc(indexTip(r, false)) +
    '" aria-label="' + esc(indexAria(r, false)) + '">' +
    '<div class="index-col-plot">' +
    '<span class="index-bar' + (capped ? " is-capped" : "") + '" aria-hidden="true" style="bottom:' +
    barBottom.toFixed(3) + '%;height:' + barHeight.toFixed(3) + '%"></span>' +
    (capped ? '<span class="index-cap-break" aria-hidden="true"></span>' : "") +
    '<span class="index-whisker' + (truncated ? " is-truncated" : "") + '" aria-hidden="true" style="bottom:' +
    wBottom.toFixed(3) + '%;height:' + wHeight.toFixed(3) + '%"></span>' +
    "</div>" +
    '<div class="index-col-label">' +
    '<span class="index-rank mono">' + esc(String(r.rank)) + "</span>" +
    markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + "</span>" +
    '<span class="arm-badge">' + esc(m.group) + "</span>" +
    '<span class="index-col-val' + (capped ? " is-capped" : "") + '">' + esc(fmtIdx1(value)) + "</span>" +
    "</div></div>";
}
function indexChartHtml(idx) {
  const ranked = idx.ranked;
  const raw = idx.rows.find((r) => r.arm === "raw_history");
  const noMem = idx.rows.find((r) => r.arm === "no_memory");
  const items = ranked.map((r) => ({ value: r.I_final, range: r.I_finalRange }));
  const extra = [0];
  if (raw) extra.push(raw.I_final, raw.I_finalRange.min, raw.I_finalRange.max);
  if (noMem) extra.push(noMem.I_final);
  const scale = buildSignedScale(items, extra);
  let refs = "";
  if (raw) {
    refs += '<div class="index-ref-line index-ref-raw" style="bottom:' + scale.pct(raw.I_final).toFixed(3) + '%">' +
      "<span>raw_history " + esc(fmtIdx2(raw.I_final)) + "</span></div>";
  }
  refs += '<div class="index-zero-line" style="bottom:' + scale.zeroPct.toFixed(3) + '%">' +
    "<span>no_memory " + esc(fmtIdx1(noMem ? noMem.I_final : 0)) + "</span></div>";
  let overlay = '<div class="index-overlay" aria-hidden="true">';
  for (const tick of scale.ticks) {
    const bottom = scale.pct(tick).toFixed(3);
    overlay += '<div class="index-gridline" style="bottom:' + bottom + '%"></div>' +
      '<span class="index-y-label" style="bottom:' + bottom + '%">' + esc(fmtSignedTick(tick)) + "</span>";
  }
  overlay += refs + "</div>";
  return '<div class="index-chart-area">' + overlay +
    '<div class="index-cols">' + ranked.map((r) => indexColHtml(r, scale)).join("") + "</div></div>";
}
function indexSubRange(range) {
  return fmtIdx2(range.min) + "–" + fmtIdx2(range.max);
}
function indexRowHtml(r) {
  const m = meta(r.arm);
  return '<tr class="index-row" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-tip="' + esc(indexTip(r, false)) + '" aria-label="' + esc(indexAria(r, false)) + '">' +
    '<td class="index-rank-cell mono">' + esc(String(r.rank)) + "</td>" +
    '<td><div class="index-name">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + '</span><span class="arm-badge">' + esc(m.group) + " · " + esc(m.kindLabel) + "</span>" +
    (r.localBuild ? '<span class="index-local">local build (no API charge)</span>' : "") + "</div></td>" +
    '<td class="index-num index-i">' + esc(fmtIdx1(r.I_final)) +
    '<span class="index-subrange">5-rep ' + esc(indexSubRange(r.I_finalRange)) + "</span></td>" +
    '<td class="index-num">' + esc(fmtIdx1(r.S_build)) + "</td>" +
    '<td class="index-num">' + esc(fmtIdx1(r.S_agent)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.accuracy)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.errors)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.unknown)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.Q)) + "</td>" +
    '<td class="index-num">' + esc(fmtMult(r.buildMult)) + "</td>" +
    '<td class="index-num">' + esc(fmtMult(r.agentMult)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.agentRatioRaw)) + "</td></tr>";
}
function renderIndexTable() {
  const tableBody = document.getElementById("index-table-body");
  if (!tableBody) return;
  const idx = state.index;
  if (!idx) { tableBody.innerHTML = ""; return; }
  const rows = indexSortedRows(idx.ranked);
  tableBody.innerHTML = rows.map(indexRowHtml).join("");
  updateIndexSortHeaders();
}
function indexRefRowHtml(r) {
  const roleLabel = r.role === "baseline" ? "baseline" : "calibration";
  const metrics = [
    ["I_final", fmtIdx1(r.I_final)],
    ["S_build", fmtIdx1(r.S_build)],
    ["S_agent", fmtIdx1(r.S_agent)],
    ["Q %", fmtPct1Signed(r.Q)],
    ["D_build", Number(r.D_build).toFixed(2)],
    ["D_agent", Number(r.D_agent).toFixed(2)],
  ].map((pair) => '<span class="index-metric"><span class="index-key">' + esc(pair[0]) +
    '</span><span class="index-val">' + esc(pair[1]) + "</span></span>").join("");
  return '<div class="index-ref-row" role="listitem" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-tip="' + esc(indexTip(r, true)) + '" aria-label="' + esc(indexAria(r, true)) + '">' +
    '<div class="index-name">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + '</span><span class="arm-badge">' + esc(roleLabel) +
    " · reference anchor, not ranked</span></div>" +
    '<div class="index-ref-metrics"><div class="index-values" aria-hidden="true">' + metrics + "</div>" +
    '<span class="index-range-inline" aria-hidden="true">5-repeat I_final min–max ' + esc(indexSubRange(r.I_finalRange)) + "</span></div></div>";
}
function renderIndexReferences() {
  const refs = document.getElementById("index-references");
  if (!refs) return;
  const idx = state.index;
  if (!idx) { refs.innerHTML = ""; return; }
  refs.innerHTML = '<p class="index-ref-head">Reference anchors — not ranked (excluded from medians)</p>' +
    '<div class="index-ref-list" role="list" aria-label="Reference anchors, not ranked">' +
    idx.anchors.map(indexRefRowHtml).join("") + "</div>";
}
function renderIndexRaw() {
  const rawBody = document.getElementById("index-raw-body");
  if (!rawBody) return;
  const idx = state.index;
  if (!idx) { rawBody.innerHTML = ""; return; }
  const allRows = idx.ranked.concat(idx.anchors);
  const head = ["Arm", "Role / Rank", "P", "W", "U", "Q", "C_build", "C_agent", "buildMult", "agentMult",
    "S_build", "S_agent", "I_final", "C_build per repeat (5)", "C_agent per repeat (5)", "I_final_r (5)"];
  const body = allRows.map((r) => {
    const rankLabel = r.rank == null ? r.role : r.rank;
    return "<tr><td>" + esc(r.arm) + "</td><td>" + esc(String(rankLabel)) + "</td>" +
      "<td>" + esc(fmt1(r.P)) + "</td><td>" + esc(fmt1(r.W)) + "</td><td>" + esc(fmt1(r.U)) + "</td>" +
      "<td>" + esc(fmtIdx3(r.Q)) + "</td>" +
      "<td>" + esc(fmtMoney(r.C_build)) + (r.localBuild ? " (local build, no API charge)" : "") + "</td>" +
      "<td>" + esc(fmtMoney(r.C_agent)) + "</td>" +
      "<td>" + esc(Number(r.buildMult).toFixed(3)) + "</td><td>" + esc(Number(r.agentMult).toFixed(3)) + "</td>" +
      "<td>" + esc(fmtIdx3(r.S_build)) + "</td><td>" + esc(fmtIdx3(r.S_agent)) + "</td>" +
      "<td>" + esc(fmtIdx3(r.I_final)) + "</td>" +
      "<td>" + esc((r.C_build_r || []).map((v) => fmtMoney(v)).join(", ")) + "</td>" +
      "<td>" + esc((r.C_agent_r || []).map((v) => fmtMoney(v)).join(", ")) + "</td>" +
      "<td>" + esc(r.I_final_r.map((v) => fmtIdx3(v)).join(", ")) + "</td></tr>";
  }).join("");
  const med = idx.medians;
  rawBody.innerHTML = '<table class="index-raw-table"><thead><tr>' +
    head.map((h) => "<th>" + esc(h) + "</th>").join("") + "</tr></thead><tbody>" + body + "</tbody></table>" +
    '<p class="index-raw-note">M_build = median(C_build over 13 memory arms, mean fields) = ' + esc(fmtMoney(med.build)) +
    " · M_agent = median(C_agent over 13 memory arms, mean fields) = " + esc(fmtMoney(med.agent)) +
    " · λ = " + esc(fmtLambda(idx.lambda)) + ", w = " + esc(Number(idx.w).toFixed(2)) +
    ", t = 1 − 1/λ = " + esc(fmtT(idx.lambda)) + " · F = " + esc(String(idx.fieldsTotal)) +
    " fields · 5 repeats · cold-start prefix-cache simulation, simulated empty-cache prices, deterministic, judge excluded, k = 1×." +
    " S_build = Q ≥ 0 ? 100·Q/D_build : 100·Q·D_build; S_agent = Q ≥ 0 ? 100·Q/D_agent : 100·Q·D_agent; I_final = Q = 0 ? 0 : sign(Q)·|S_build|^(1−w)·|S_agent|^w." +
    " Headline values use mean fields; per-repeat values use fixed medians from mean fields. Raw data (simulated costs, 5 repeats).</p>";
}
function renderIndex() {
  clearHotArm();
  const chart = document.getElementById("index-chart");
  const refs = document.getElementById("index-references");
  const rangesEl = document.getElementById("index-ranges");
  const tableBody = document.getElementById("index-table-body");
  const rawBody = document.getElementById("index-raw-body");
  const caption = document.getElementById("index-caption");
  const idx = state.index;
  if (!idx) {
    if (chart) chart.innerHTML = "";
    if (refs) refs.innerHTML = "";
    if (rangesEl) rangesEl.textContent = "";
    if (tableBody) tableBody.innerHTML = "";
    if (rawBody) rawBody.innerHTML = "";
    if (caption) caption.textContent = "";
    return;
  }
  if (chart) chart.innerHTML = indexChartHtml(idx);
  renderIndexTable();
  renderIndexReferences();
  renderIndexRaw();
  if (rangesEl) {
    const raw = idx.rows.find((r) => r.arm === "raw_history");
    const noMem = idx.rows.find((r) => r.arm === "no_memory");
    rangesEl.textContent = "λ = " + fmtLambda(idx.lambda) + " · w = " + Number(idx.w).toFixed(2) +
      " · t = 1 − 1/λ = " + fmtT(idx.lambda) +
      " · medians M_build and M_agent over the 13 memory arms only (anchors excluded) · F = " + idx.fieldsTotal +
      " fields · 5 repeats · raw_history I_final = " + fmtIdx2(raw ? raw.I_final : null) +
      " · no_memory = " + fmtIdx1(noMem ? noMem.I_final : 0) +
      " · simulated empty-cache prices, cold-start prefix-cache simulation, judge excluded, k = 1×" +
      " · sortable table: default I_final descending (tie-break I_final desc → S_build desc → S_agent desc → arm).";
  }
}
function planeTip(r, plane) {
  const label = plane === "build" ? "Build Efficiency — S_build" : "Agent Efficiency — S_agent";
  const val = plane === "build" ? r.S_build : r.S_agent;
  const range = plane === "build" ? r.S_buildRange : r.S_agentRange;
  const capNote = (val < -10 || range.min < -10)
    ? "\nPlane visual cap at −10: exact " + label.split(" — ")[1] + " = " + fmtIdx3(val) +
      ", exact 5-repeat range " + fmtIdx2(range.min) + "…" + fmtIdx2(range.max) +
      (range.min < -10 ? " (whisker truncated on plot)" : "")
    : "";
  return label + " = " + fmtIdx3(val) + " (rank " + r.rank + ")" + capNote + "\n" + indexTip(r, false, plane);
}
function planeAria(r, plane) {
  const label = plane === "build" ? "Build Efficiency S_build" : "Agent Efficiency S_agent";
  const val = plane === "build" ? r.S_build : r.S_agent;
  const range = plane === "build" ? r.S_buildRange : r.S_agentRange;
  const capNote = (val < -10 || range.min < -10)
    ? " Plane visual cap at −10: exact range " + fmtIdx2(range.min) + " to " + fmtIdx2(range.max) +
      (range.min < -10 ? " (whisker truncated on plot)" : "") + "."
    : "";
  return label + " chart, " + fmtIdx3(val) + "." + capNote + " " + indexAria(r, false, plane);
}
function planeColHtml(r, plane, scale) {
  const value = plane === "build" ? r.S_build : r.S_agent;
  const range = plane === "build" ? r.S_buildRange : r.S_agentRange;
  const y0 = scale.zeroPct, yv = scale.pct(value);
  const barBottom = Math.min(y0, yv), barHeight = Math.abs(yv - y0);
  const capped = value < scale.floor;
  const wlo = scale.pct(range.min), whi = scale.pct(range.max);
  const wBottom = Math.min(wlo, whi), wHeight = Math.abs(whi - wlo);
  const truncated = range.min < scale.floor;
  return '<div class="plane-col" role="listitem" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-value="' + value.toFixed(4) + '" data-tip="' + esc(planeTip(r, plane)) +
    '" aria-label="' + esc(planeAria(r, plane)) + '">' +
    '<div class="plane-col-plot">' +
    '<span class="plane-bar' + (capped ? " is-capped" : "") + '" aria-hidden="true" style="bottom:' +
    barBottom.toFixed(3) + '%;height:' + barHeight.toFixed(3) + '%"></span>' +
    (capped ? '<span class="plane-cap-break" aria-hidden="true"></span>' : "") +
    '<span class="plane-whisker' + (truncated ? " is-truncated" : "") + '" aria-hidden="true" style="bottom:' +
    wBottom.toFixed(3) + '%;height:' + wHeight.toFixed(3) + '%"></span>' +
    "</div>" +
    '<div class="plane-col-label">' +
    '<span class="index-rank mono">' + esc(String(r.rank)) + "</span>" +
    markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + "</span>" +
    '<span class="plane-col-val' + (capped ? " is-capped" : "") + '">' + esc(fmtIdx1(value)) + "</span>" +
    "</div></div>";
}
function planeChartHtml(idx, plane) {
  const ranked = idx.ranked;
  const key = plane === "build" ? "S_build" : "S_agent";
  const rkey = plane === "build" ? "S_buildRange" : "S_agentRange";
  const items = ranked.map((r) => ({ value: r[key], range: r[rkey] }));
  const scale = buildSignedScale(items, [0]);
  let overlay = '<div class="plane-overlay" aria-hidden="true">';
  for (const tick of scale.ticks) {
    const bottom = scale.pct(tick).toFixed(3);
    overlay += '<div class="plane-gridline" style="bottom:' + bottom + '%"></div>' +
      '<span class="plane-y-label" style="bottom:' + bottom + '%">' + esc(fmtSignedTick(tick)) + "</span>";
  }
  overlay += '<div class="plane-zero-line" style="bottom:' + scale.zeroPct.toFixed(3) + '%"><span>0</span></div></div>';
  return '<div class="plane-chart-area">' + overlay +
    '<div class="plane-cols">' + ranked.map((r) => planeColHtml(r, plane, scale)).join("") + "</div></div>";
}
function renderPlanes() {
  clearHotArm();
  const buildEl = document.getElementById("plane-build-chart");
  const agentEl = document.getElementById("plane-agent-chart");
  const summary = document.getElementById("plane-summary");
  const idx = state.index;
  if (!idx) {
    if (buildEl) buildEl.innerHTML = "";
    if (agentEl) agentEl.innerHTML = "";
    if (summary) summary.textContent = "";
    return;
  }
  if (buildEl) buildEl.innerHTML = planeChartHtml(idx, "build");
  if (agentEl) agentEl.innerHTML = planeChartHtml(idx, "agent");
  if (summary) {
    const raw = idx.rows.find((r) => r.arm === "raw_history");
    summary.textContent = "Two independent planes for the same 13 ranked memory arms in §01 rank order at λ = " +
      fmtLambda(idx.lambda) + ", w = " + Number(idx.w).toFixed(2) + ", t = 1 − 1/λ = " + fmtT(idx.lambda) +
      " · S_build = Q ≥ 0 ? 100·Q/D_build : 100·Q·D_build; S_agent = Q ≥ 0 ? 100·Q/D_agent : 100·Q·D_agent; D_build = 1 + C_build/M_build, D_agent = 1 + C_agent/M_agent (medians over the 13 memory arms)" +
      " · I_final combines them geometrically with w (w = agent share); raw_history reference I_final = " +
      fmtIdx2(raw ? raw.I_final : null) + " at the current w" +
      " · whiskers = 5-repeat min–max (descriptive, not a confidence interval); negative values below −10 are capped with a break marker and exact values in the tooltip/aria label" +
      " · hover/focus highlights the same arm in both planes and in §01 · simulated empty-cache prices, cold-start prefix-cache simulation, judge excluded, k = 1×.";
  }
}
/* ---------- synchronous hover/focus highlight ---------- */
function setHotArm(arm) {
  document.querySelectorAll("#memroi-index [data-arm], #verdict [data-arm]").forEach((el) => {
    if (arm && el.getAttribute("data-arm") === arm) el.classList.add("is-hot");
    else el.classList.remove("is-hot");
  });
}
function clearHotArm() { setHotArm(null); }
function armFromEventTarget(target) {
  if (!target || !target.closest) return null;
  const root = target.closest("#memroi-index, #verdict");
  if (!root) return null;
  const el = target.closest("[data-arm]");
  if (!el || !root.contains(el)) return null;
  const arm = el.getAttribute("data-arm");
  return arm || null;
}
function wireSyncHighlight() {
  for (const root of [document.getElementById("memroi-index"), document.getElementById("verdict")]) {
    if (!root) continue;
    root.addEventListener("mouseover", (e) => {
      const arm = armFromEventTarget(e.target);
      if (arm) setHotArm(arm);
    });
    root.addEventListener("mouseout", (e) => {
      const arm = armFromEventTarget(e.target);
      if (!arm) return;
      const rel = armFromEventTarget(e.relatedTarget);
      if (rel !== arm) setHotArm(rel || null);
    });
    root.addEventListener("focusin", (e) => {
      const arm = armFromEventTarget(e.target);
      if (arm) setHotArm(arm);
    });
    root.addEventListener("focusout", (e) => {
      const arm = armFromEventTarget(e.target);
      if (!arm) return;
      const rel = armFromEventTarget(e.relatedTarget);
      if (rel !== arm) setHotArm(rel || null);
    });
  }
}

/* ---------- reference strips ---------- */
function refStripHtml(row, badge, caption) {
  return '<div class="ref-top">' + markerHtml(row) +
    '<span class="arm-id">' + esc(row.arm) + '</span><span class="arm-badge">' + esc(badge) + "</span></div>" +
    '<div class="ref-stats">' +
    "<span><b>" + esc(fmtFields(row.P)) + "/" + row.F + " · " + esc(fmtPct1(row.A)) + "</b></span>" +
    "<span>Correct <b>" + esc(fmtFields(row.P)) + "</b> · Wrong <b>" + esc(fmtFields(row.W)) +
    "</b> · Unknown <b>" + esc(fmtFields(row.U)) + "</b></span>" +
    "<span>Q <b>" + esc(fmtQ(row.Q)) + "</b></span>" +
    "<span>C_build <b>" + esc(buildText(row)) + "</b></span>" +
    "<span>C_agent(k) <b>" + esc(fmtMoney(row.agent)) + "</b></span>" +
    "<span>C_total(k) <b>" + esc(fmtMoney(row.total)) + "</b></span>" +
    "<span>N* <b>" + esc(fmtNStarContinuous(row)) + "</b></span>" +
    "<span>ROI <b>" + esc(fmtROI(row)) + "</b></span>" +
    "</div>" +
    '<p class="caption">' + esc(caption) + "</p>";
}
function renderReferences(rows) {
  const base = rows.find((r) => r.arm === "raw_history");
  const calib = rows.find((r) => r.arm === "no_memory");
  const baseEl = document.getElementById("baseline-strip");
  const calibEl = document.getElementById("calibration-strip");
  if (base && baseEl) {
    setArmVars(baseEl, base);
    baseEl.innerHTML = refStripHtml(base, "baseline",
      "Baseline: reuse the raw history instead of a memory system — 110 correct · 0 wrong · 0 unknown · Q 110 at any λ; all ROI is relative to this. C_R(k) = " +
      fmtMoney(base.agent) + "/run at k = " + fmtK(state.agentPrice) + "×; simulated empty-cache prices, judge excluded.");
  }
  if (calib && calibEl) {
    setArmVars(calibEl, calib);
    calibEl.innerHTML = refStripHtml(calib, "calibration",
      "Calibration: the fields cannot be guessed without memory — 0 correct · 0 wrong · 110 unknown · Q 0; not ranked. ROI shown is the −100% reference; C_agent(k) and C_total(k) include k = " +
      fmtK(state.agentPrice) + "×.");
  }
}

/* ---------- ROI bars (§03) ---------- */
function renderRoiBars() {
  const wrap = document.getElementById("roi-bars");
  if (!wrap) return;
  const visible = visibleMemoryRows().slice().sort((a, b) =>
    (b.roi - a.roi) || (b.P - a.P) || a.arm.localeCompare(b.arm));
  if (!visible.length) { wrap.innerHTML = '<p class="caption">No arms in this view.</p>'; return; }
  const plotted = visible.filter((r) => !r.destructive);
  const destructiveRows = visible.filter((r) => r.destructive);
  let lo, hi;
  if (plotted.length) {
    lo = Math.min(0, ...plotted.map((r) => r.roi));
    hi = Math.max(0, ...plotted.map((r) => r.roi));
  } else { lo = -1; hi = 0; }
  if (!(hi > lo)) hi = lo + 1;
  const pad = (hi - lo) * 0.05;
  lo -= pad; hi += pad;
  const pctOf = (v) => ((v - lo) / (hi - lo)) * 100;
  const zeroPct = pctOf(0);
  const html = plotted.map((r) => {
    const v = r.roi;
    const pv = pctOf(v);
    const left = v >= 0 ? zeroPct : pv;
    const width = Math.max(0, Math.abs(pv - zeroPct));
    const fillClass = "bar-fill roi-fill arm-fill" + (isBuiltin(r.arm) ? " hatch" : "") + (v === 0 ? " roi-fill-zero" : "");
    return '<div class="bar-row" tabindex="0" role="img" data-arm="' + esc(r.arm) + '" data-tip="' + esc(roiTip(r)) + '"' +
      ' aria-label="' + esc(r.arm + ": ROI at " + state.horizon + " reuses, λ=" + fmtLambda(state.lambdaErr) + ", k=" + fmtK(state.agentPrice) + "×, " + fmtROI(r) + ", Q " + fmtQ(r.Q)) + '">' +
      '<span class="bar-label" title="' + esc(r.arm) + '">' + esc(r.arm) + "</span>" +
      '<span class="bar-track roi-track"><span class="roi-zero" style="left:' + zeroPct.toFixed(2) + '%" aria-hidden="true"></span>' +
      '<span class="' + fillClass + '" style="' + armStyle(r) + ";left:" + left.toFixed(2) + "%;width:" + width.toFixed(2) + '%"></span></span>' +
      '<span class="bar-value">' + esc(fmtROI(r)) + "</span></div>";
  }).join("");
  const destHtml = destructiveRows.map((r) => {
    const tip = roiTip(r) + "\ndestructive: Q ≤ 0, ROI " + fmtROI(r) + " by the formula";
    return '<div class="bar-row roi-destructive" tabindex="0" role="img" data-arm="' + esc(r.arm) + '" data-tip="' + esc(tip) + '"' +
      ' aria-label="' + esc(r.arm + ": destructive at λ=" + fmtLambda(state.lambdaErr) + ", Q " + fmtQ(r.Q) + ", ROI " + fmtROI(r)) + '">' +
      '<span class="bar-label" title="' + esc(r.arm) + '">' + esc(r.arm) + "</span>" +
      '<span class="bar-track roi-track roi-destructive-track hatch" aria-hidden="true">' +
      '<span class="roi-zero" style="left:' + zeroPct.toFixed(2) + '%"></span></span>' +
      '<span class="bar-value destructive">destructive</span></div>';
  }).join("");
  wrap.innerHTML = html + destHtml;
}

/* ---------- triangle table (§03) ---------- */
const SORT_KEYS = {
  rank: (r) => r.rank,
  arm: (r) => r.arm,
  correct: (r) => r.P,
  wrong: (r) => r.W,
  unknown: (r) => r.U,
  q: (r) => r.Q,
  build: (r) => r.buildUsed,
  agent: (r) => r.agent,
  agentpct: (r) => r.agentRatioRaw,
  roi1: (r) => r.roiAt1,
  roi: (r) => r.roi,
  roiinf: (r) => r.roiInf,
  nstar: (r) => r.nstarForSort,
  total: (r) => r.total,
};
function sortArms(rows) {
  const key = state.sortKey;
  const get = SORT_KEYS[key] || SORT_KEYS.rank;
  const dir = state.sortDir;
  return rows.slice().sort((a, b) => {
    const va = get(a), vb = get(b);
    if (va == null && vb == null) return (a.rank || 0) - (b.rank || 0) || a.arm.localeCompare(b.arm);
    if (va == null) return 1;
    if (vb == null) return -1;
    let c = 0;
    if (typeof va === "string" || typeof vb === "string") c = String(va).localeCompare(String(vb));
    else if (va !== vb) c = va - vb;
    if (c === 0) c = (a.rank || 0) - (b.rank || 0) || a.arm.localeCompare(b.arm);
    return c * dir;
  });
}
function triangleRowHtml(r, reference) {
  const expanded = state.expanded.has(r.arm);
  const nstar = fmtNStarContinuous(r);
  const nsub = fmtNStarSub(r);
  const roiVal = fmtROI(r);
  return '<tr class="arm-row' + (reference ? " ref-row" : "") + '" style="' + armStyle(r) + '">' +
    '<td class="mono rank-num">' + (reference ? "—" : esc(String(r.rank))) + "</td>" +
    '<td><div class="arm-cell">' +
    '<button type="button" class="expand-btn" data-expand="' + esc(r.arm) + '" aria-expanded="' + expanded +
    '" aria-label="' + (expanded ? "Hide" : "Show") + " details for " + esc(r.arm) + '">' +
    markerHtml(r) + '<span class="arm-id">' + esc(r.arm) + '</span><span aria-hidden="true">' + (expanded ? "▾" : "▸") + "</span></button>" +
    '<span class="arm-badge">' + esc(r.group) + " · " + esc(r.kindLabel) + "</span>" +
    "</div></td>" +
    '<td><span class="num-main">' + esc(fmt1(r.P)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmt1(r.W)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmt1(r.U)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtQ(r.Q)) + "</span></td>" +
    '<td title="' + esc(prettyStatus(r.memoryStatus)) + '"><span class="num-main">' + esc(fmtMoney(r.buildUsed)) + "</span>" +
    (r.localBuild ? '<span class="sub">local build (no API charge)</span>' : "") + "</td>" +
    '<td><span class="num-main">' + esc(fmtMoney(r.agent)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtPct1(r.agentRatioRaw)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtROIValue(r.roiAt1)) + "</span></td>" +
    '<td><span class="num-main' + (r.destructive ? " destructive" : "") + '" title="' + esc(MODEL.verdictText(r, state.horizon, state.lambdaErr)) + '">' +
    esc(roiVal) + "</span>" + (r.destructive ? '<span class="sub">destructive (Q ≤ 0)</span>' : "") + "</td>" +
    '<td><span class="num-main">' + esc(fmtROIValue(r.roiInf)) + "</span></td>" +
    '<td title="' + esc(MODEL.verdictText(r, state.horizon, state.lambdaErr)) + '"><span class="num-main">' + esc(nstar) + "</span>" +
    (nsub ? '<span class="sub">' + esc(nsub) + "</span>" : "") + "</td></tr>";
}
function detailHtml(row) {
  const m = meta(row.arm);
  let cards = "";
  for (let i = 0; i < row.repeats; i++) {
    const o = row.perRepeatOutcomes[i] || {};
    const b = row.perRepeatBuild[i];
    const a = row.perRepeatAgent[i];
    const t = row.perRepeatTotal[i];
    const roiR = row.perRepeatRoi && row.perRepeatRoi[i] != null ? fmtROIValue(row.perRepeatRoi[i]) : "—";
    const buildLine = fmtMoney(b);
    cards += '<div class="repeat-card"><strong>Repeat ' + (i + 1) + "</strong>" +
      '<div class="sub">' + esc(fmtFields(o.correct)) + " correct · " + esc(fmtFields(o.wrong)) + " wrong · " +
      esc(fmtFields(o.unknown)) + " unknown / " + row.F + "</div>" +
      '<div class="mini-track"><div class="mini-fill" style="' + armStyle(row) + ";width:" +
      (o.correct == null ? 0 : Math.max(0, (Number(o.correct) / row.F) * 100)).toFixed(1) + '%"></div></div>' +
      "<div>C_build: " + esc(buildLine) + "</div>" +
      "<div>C_agent(k): " + esc(fmtMoney(a)) + "</div>" +
      "<div>C_total(k): " + esc(fmtMoney(t)) + "</div>" +
      '<div>ROI@' + esc(String(state.horizon)) + " (repeat): " + esc(roiR) + "</div>" +
      "</div>";
  }
  let links = "";
  if (m.doc) links += '<a href="' + GH + "/blob/main/docs/" + esc(m.doc) + '.md" target="_blank" rel="noopener">docs/' + esc(m.doc) + ".md ↗</a>";
  if (m.hasConfig) links += '<a href="' + GH + "/blob/main/configs/" + esc(row.arm) + '.json" target="_blank" rel="noopener">configs/' + esc(row.arm) + ".json ↗</a>";
  const destNote = row.destructive ? ' · <strong class="destructive">destructive (Q ≤ 0)</strong>' : "";
  return '<div class="detail-card">' +
    "<h4>" + markerHtml(row) + '<span class="arm-id">' + esc(row.arm) + "</span>" +
    '<span class="arm-badge">' + esc(m.group) + " · " + esc(m.kindLabel) + "</span>" +
    "</h4>" +
    '<p class="small" style="margin:0">' + esc(m.blurb) + " · " +
    (row.role === "memory" ? "ROI rank " + row.rank + " · " : "reference · ") + esc(prettyStatus(row.memoryStatus)) + "</p>" +
    '<p class="small" style="margin:10px 0 0">Correct <strong>' + esc(fmt1(row.P)) +
    "</strong> · Wrong <strong>" + esc(fmt1(row.W)) + "</strong> · Unknown <strong>" + esc(fmt1(row.U)) +
    "</strong> · Q <strong>" + esc(fmtQ(row.Q)) + "</strong> · λ*@" + state.horizon + " <strong>" +
    esc(fmtLambdaStar(row.lambdaStar)) + "</strong> · CPCF@" + state.horizon + " <strong>" + esc(fmtPerField(row.cpcfAtN)) +
    "</strong> · N* <strong>" + esc(fmtNStarContinuous(row)) + "</strong> · Δ$@" + state.horizon + " <strong>" +
    esc(fmtDeltaMoney(row.deltaAtN)) + "</strong> · ROI@" + state.horizon + ", λ=" + fmtLambda(state.lambdaErr) +
    ", k=" + fmtK(state.agentPrice) + "× <strong>" + esc(fmtROI(row)) + "</strong>" + destNote +
    " · C_agent vs raw_history <strong>" + esc(fmtRatio(row.agentRatioRaw)) +
    "</strong> · Δ vs raw_history <strong>" + esc(fmtSignedFields(row.correctVsRaw)) + "</strong></p>" +
    '<p class="small" style="margin:8px 0 0">Per-repeat build/agent/total are the direct simulated values of the 5 published summaries (aligned by repeat_ids), not a normalised spread; simulated empty-cache prices, judge excluded.</p>' +
    '<div class="repeats">' + cards + "</div>" +
    (links ? '<div class="detail-links">' + links + "</div>" : "") +
    "</div>";
}
function renderTriangle() {
  const tbody = document.getElementById("triangle-body");
  if (!tbody) return;
  const visible = sortArms(visibleMemoryRows());
  const refs = state.rows.filter((r) => r.role !== "memory");
  const parts = [];
  for (const r of visible) {
    parts.push(triangleRowHtml(r, false));
    if (state.expanded.has(r.arm)) {
      parts.push('<tr class="detail-row" style="' + armStyle(r) + '" id="detail-' + esc(r.arm) + '"><td colspan="13">' + detailHtml(r) + "</td></tr>");
    }
  }
  if (refs.length) {
    parts.push(sepRow(13, "Reference — not ranked"));
    for (const r of refs) {
      parts.push(triangleRowHtml(r, true));
      if (state.expanded.has(r.arm)) {
        parts.push('<tr class="detail-row" style="' + armStyle(r) + '" id="detail-' + esc(r.arm) + '"><td colspan="13">' + detailHtml(r) + "</td></tr>");
      }
    }
  }
  tbody.innerHTML = parts.join("");
  const count = document.getElementById("triangle-count");
  if (count) {
    const totalMemory = state.rows.filter((r) => r.role === "memory").length;
    count.textContent = "Showing " + visible.length + " of " + totalMemory + " memory arms" +
      (state.filter === "all" ? "" : " (" + state.filter + ")") +
      " · sorted by " + state.sortKey + " (" + (state.sortDir === 1 ? "ascending" : "descending") + ")" +
      " · N=" + state.horizon + ", λ=" + fmtLambda(state.lambdaErr) + ", k=" + fmtK(state.agentPrice) + "×";
  }
}
function updateSortHeaders() {
  document.querySelectorAll("#triangle-table thead th[data-sort]").forEach((th) => {
    const active = th.getAttribute("data-sort") === state.sortKey;
    if (active) th.setAttribute("aria-sort", state.sortDir === 1 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
    const arrow = th.querySelector(".sort-arrow");
    if (arrow) arrow.textContent = active ? (state.sortDir === 1 ? "▲" : "▼") : "";
  });
}

/* ---------- Performance & Cost detail (§03) ---------- */
function rangePct(v, scaleMax) {
  if (!(scaleMax > 0)) return 0;
  return Math.max(0, Math.min(100, (Number(v) / scaleMax) * 100));
}
function renderRangeCell(min, max, mean, scaleMax, text, row, ariaLabel) {
  const left = rangePct(min, scaleMax);
  const right = rangePct(max, scaleMax);
  const width = Math.max(0, right - left);
  const meanPct = rangePct(mean, scaleMax);
  return '<td class="range-cell" title="' + esc(ariaLabel) + '" aria-label="' + esc(ariaLabel) + '">' +
    '<span class="range-num">' + esc(text) + "</span>" +
    '<span class="range-track" aria-hidden="true">' +
    '<span class="range-span" style="' + armStyle(row) + ";left:" + left.toFixed(2) + "%;width:" + width.toFixed(2) + '%"></span>' +
    '<span class="range-mean" style="' + armStyle(row) + ";left:" + meanPct.toFixed(2) + '%"></span>' +
    "</span></td>";
}
function rankArmBadge(row, reference) {
  if (reference) {
    if (row.role === "baseline") return "baseline";
    if (row.role === "calibration") return "calibration";
  }
  return row.group;
}
function perfRowHtml(r, rankLabel, reference) {
  const badge = rankArmBadge(r, reference);
  const rangeText = fmtRangeFields(r.correctRange[0], r.correctRange[1]);
  const aria = "Correct range " + rangeText + " fields, mean " + fmt1(r.P) + " of " + r.F;
  return '<tr class="arm-row' + (reference ? " ref-row" : "") + '" style="' + armStyle(r) + '">' +
    '<td class="mono rank-num">' + esc(rankLabel) + "</td>" +
    '<td><div class="arm-cell">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + '</span><span class="arm-badge">' + esc(badge) + "</span></div></td>" +
    '<td><span class="num-main">' + esc(fmt1(r.P)) + " / " + r.F + " · " + esc(fmtPct1(r.A)) + "</span></td>" +
    renderRangeCell(r.correctRange[0], r.correctRange[1], r.P, r.F, rangeText, r, aria) +
    '<td><span class="num-main">' + esc(fmt1(r.W)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmt1(r.U)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtSignedFields(r.correctVsRaw)) + "</span></td></tr>";
}
function renderPerformance() {
  const tbody = document.getElementById("perf-body");
  if (!tbody) return;
  const memory = state.rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (b.P - a.P) || a.arm.localeCompare(b.arm));
  const raw = state.rows.find((r) => r.arm === "raw_history");
  const calib = state.rows.find((r) => r.arm === "no_memory");
  const parts = memory.map((r, i) => perfRowHtml(r, String(i + 1), false));
  if (raw || calib) {
    parts.push(sepRow(7, "Reference — not ranked"));
    if (raw) parts.push(perfRowHtml(raw, "—", true));
    if (calib) parts.push(perfRowHtml(calib, "—", true));
  }
  tbody.innerHTML = parts.join("");
}
function costRowHtml(r, rankLabel, reference, scaleMax) {
  const badge = rankArmBadge(r, reference);
  const rangeText = fmtRangeMoney(r.totalRange[0], r.totalRange[1]);
  const buildMain = fmtMoney(r.buildUsed);
  const aria = "C_total range " + rangeText + ", mean " + fmtMoney(r.total) + ", min–max of 5 published simulated repeats";
  return '<tr class="arm-row' + (reference ? " ref-row" : "") + '" style="' + armStyle(r) + '">' +
    '<td class="mono rank-num">' + esc(rankLabel) + "</td>" +
    '<td><div class="arm-cell">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + '</span><span class="arm-badge">' + esc(badge) + "</span>" +
    "</div></td>" +
    '<td><span class="num-main">' + esc(fmtMoney(r.total)) + "</span></td>" +
    renderRangeCell(r.totalRange[0], r.totalRange[1], r.total, scaleMax, rangeText, r, aria) +
    '<td title="' + esc(prettyStatus(r.memoryStatus)) + '"><span class="num-main">' + esc(buildMain) +
    '</span><span class="sub">' + esc(prettyStatus(r.memoryStatus)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtMoney(r.agent)) + "</span></td>" +
    '<td><span class="num-main">' + esc(fmtRatio(r.agentRatioRaw)) + "</span></td></tr>";
}
function renderCostTable() {
  const tbody = document.getElementById("cost-body");
  if (!tbody) return;
  const scaleMax = Math.max(0, ...state.rows.map((r) => Math.max(r.total, r.totalRange[1]))) || 1;
  const memory = state.rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (a.total - b.total) || a.arm.localeCompare(b.arm));
  const raw = state.rows.find((r) => r.arm === "raw_history");
  const calib = state.rows.find((r) => r.arm === "no_memory");
  const parts = memory.map((r, i) => costRowHtml(r, String(i + 1), false, scaleMax));
  if (raw || calib) {
    parts.push(sepRow(7, "Reference — not ranked"));
    if (raw) parts.push(costRowHtml(raw, "—", true, scaleMax));
    if (calib) parts.push(costRowHtml(calib, "—", true, scaleMax));
  }
  tbody.innerHTML = parts.join("");
  const cap = document.getElementById("cost-caption");
  if (cap) {
    cap.textContent = "One build + one run; C_total(k) = C_build + C_agent(k); C_agent and C_total include k = " +
      fmtK(state.agentPrice) + "× (agent price multiplier); C_build is not scaled. The range is the actual min–max of the 5 published simulated per-repeat costs (direct values, not a derived normalised spread). " +
      "Local computation and storage are not billed as an API charge; sqlite_fts5 has a local build at $0 (no API charge). Components are rounded independently to 4 decimals; totals and CSV use unrounded values. Does not depend on N, λ or the filter.";
  }
}

/* ---------- cost stack (all 15 arms) ---------- */
function renderCostStack() {
  const wrap = document.getElementById("cost-stack");
  if (!wrap) return;
  const sorted = state.rows.slice().sort((a, b) => (b.total - a.total) || a.arm.localeCompare(b.arm));
  const maxTotal = Math.max(0, ...sorted.map((r) => r.total)) || 1;
  wrap.innerHTML = sorted.map((r) => {
    const buildPct = (r.buildUsed / maxTotal) * 100;
    const agentPct = (r.agent / maxTotal) * 100;
    const hatch = isBuiltin(r.arm) ? " hatch" : "";
    const badge = r.role === "baseline" ? ' <span class="arm-badge">baseline</span>'
      : r.role === "calibration" ? ' <span class="arm-badge">calibration</span>' : "";
    const tip = "C_build: " + buildText(r) + "\nC_agent(k=" + fmtK(state.agentPrice) + "×): " + fmtMoney(r.agent) +
      "\nC_total(k=" + fmtK(state.agentPrice) + "×): " + fmtMoney(r.total) +
      "\nSimulated empty-cache prices; judge excluded." +
      (r.memoryStatus ? "\nMetering: " + prettyStatus(r.memoryStatus) : "") +
      (r.localBuild ? "\nlocal build (no API charge)" : "");
    return '<div class="bar-row bar-row-cost" style="' + armStyle(r) + '" tabindex="0" role="img" data-arm="' + esc(r.arm) + '" data-tip="' + esc(tip) + '"' +
      ' aria-label="' + esc(r.arm + ": total cost " + fmtMoney(r.total) + " at k = " + fmtK(state.agentPrice) + "×") + '">' +
      '<span class="bar-label" title="' + esc(r.arm) + '">' + esc(r.arm) + badge + "</span>" +
      '<span class="bar-track stack-track">' +
      '<span class="stack-seg stack-seg-build' + hatch + (r.buildUsed === 0 ? " stack-seg-zero" : "") + '" style="' + armStyle(r) + ";width:" + buildPct.toFixed(2) + '%"></span>' +
      '<span class="stack-seg stack-seg-agent' + hatch + '" style="' + armStyle(r) + ";width:" + agentPct.toFixed(2) + '%"></span>' +
      "</span>" +
      '<span class="bar-value">' + esc(fmtMoney(r.total)) + "</span></div>";
  }).join("");
}

/* ---------- ROI curves ---------- */
function niceTicks(lo, hi) {
  const rawStep = (hi - lo) / 5;
  if (!(rawStep > 0)) return [lo, hi];
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) ticks.push(v);
  if (!ticks.some((v) => Math.abs(v) < 1e-12)) ticks.push(0);
  return ticks.sort((a, b) => a - b);
}
function fmtTickPct(v) {
  const pct = v * 100;
  const s = Number.isInteger(pct) ? String(pct) : pct.toFixed(1);
  return s.replace("-", "−") + "%";
}
function roiAtN(r, n, V) {
  const c = r.buildUsed / n + r.agent;
  return c > 0 ? (r.Q * V) / c - 1 : null;
}
function renderRoiCurves() {
  const wrap = document.getElementById("roi-curves");
  const note = document.getElementById("roi-note");
  if (!wrap || !note) return;
  const base = state.baseK;
  if (!base) { wrap.innerHTML = ""; note.textContent = ""; return; }
  const memory = state.rows.filter((r) => r.role === "memory");
  const plotted = memory.filter((r) => !r.destructive);
  const destructiveArms = memory.filter((r) => r.destructive);
  const series = new Map();
  const allVals = [0];
  for (const r of plotted) {
    const pts = [];
    for (let n = 1; n <= 20; n++) {
      const v = roiAtN(r, n, base.V);
      pts.push(v);
      if (v != null) allVals.push(v);
    }
    series.set(r.arm, pts);
  }
  let lo = Math.min(...allVals), hi = Math.max(...allVals);
  if (!plotted.length) { lo = -0.1; hi = 0.1; }
  else if (!(hi > lo)) hi = lo + 1;
  const pad = (hi - lo) * 0.08;
  lo -= pad; hi += pad;
  const W = 760, H = 440, mg = { l: 66, r: 132, t: 20, b: 52 };
  const iw = W - mg.l - mg.r, ih = H - mg.t - mg.b;
  const X = (n) => mg.l + ((n - 1) / 19) * iw;
  const Y = (v) => mg.t + ih - ((v - lo) / (hi - lo)) * ih;
  const N = state.horizon;
  const inRange = N >= 1 && N <= 20;
  let s = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="ROI curves for 1 to 20 reuses at λ=' + fmtLambda(state.lambdaErr) + ', k=' + fmtK(state.agentPrice) + '×, ' + plotted.length + ' non-destructive memory arms plotted; baseline raw_history is 0%">';
  for (const gy of niceTicks(lo, hi)) {
    const y = Y(gy);
    s += '<line class="gridline" x1="' + mg.l + '" y1="' + y.toFixed(1) + '" x2="' + (W - mg.r) + '" y2="' + y.toFixed(1) + '"/>' +
      '<text class="axis-label" x="' + (mg.l - 8) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end">' + esc(fmtTickPct(gy)) + "</text>";
  }
  for (const gx of [1, 5, 10, 15, 20]) {
    s += '<line class="gridline" x1="' + X(gx).toFixed(1) + '" y1="' + mg.t + '" x2="' + X(gx).toFixed(1) + '" y2="' + (mg.t + ih) + '"/>' +
      '<text class="axis-label" x="' + X(gx).toFixed(1) + '" y="' + (H - mg.b + 18) + '" text-anchor="middle">' + gx + "</text>";
  }
  s += '<text class="axis-title" x="' + (mg.l + iw / 2) + '" y="' + (H - 8) + '" text-anchor="middle">Reuses of the built memory (N)</text>';
  s += '<text class="axis-title" transform="rotate(-90 18 ' + (mg.t + ih / 2) + ')" x="18" y="' + (mg.t + ih / 2) + '" text-anchor="middle">ROI vs raw_history</text>';
  const y0 = Y(0);
  s += '<line class="zero-line" x1="' + mg.l + '" y1="' + y0.toFixed(1) + '" x2="' + (W - mg.r) + '" y2="' + y0.toFixed(1) + '"/>' +
    '<text class="axis-label" x="' + (mg.l + 6) + '" y="' + (y0 - 7).toFixed(1) + '">baseline 0%</text>';
  if (inRange) {
    s += '<line class="now-line" x1="' + X(N).toFixed(1) + '" y1="' + mg.t + '" x2="' + X(N).toFixed(1) + '" y2="' + (mg.t + ih) + '"/>' +
      '<text class="axis-label" x="' + (X(N) + 5).toFixed(1) + '" y="' + (mg.t + 12).toFixed(1) + '">N=' + N + "</text>";
  }
  for (const r of plotted) {
    const pts = series.get(r.arm);
    const d = pts.map((v, i) => (i === 0 ? "M " : " L ") + X(i + 1).toFixed(1) + " " + Y(v).toFixed(1)).join("");
    s += '<path d="' + d + '" fill="none" stroke-width="2" stroke-linejoin="round" class="svg-stroke" style="' + armStyle(r) + '"/>';
  }
  if (inRange) {
    for (const r of plotted) {
      const v = roiAtN(r, N, base.V);
      if (v == null) continue;
      const x = X(N), y = Y(v);
      const label = r.arm + ": ROI at " + N + " reuses, λ=" + fmtLambda(state.lambdaErr) + ", k=" + fmtK(state.agentPrice) + "×, " + fmtROIValue(v) + ", Q " + fmtQ(r.Q);
      let shape;
      if (isBuiltin(r.arm)) {
        const pts = x.toFixed(1) + "," + (y - 6).toFixed(1) + " " + (x + 6).toFixed(1) + "," + y.toFixed(1) + " " +
          x.toFixed(1) + "," + (y + 6).toFixed(1) + " " + (x - 6).toFixed(1) + "," + y.toFixed(1);
        shape = '<polygon class="svg-fill" points="' + pts + '" style="stroke:var(--surface);stroke-width:1.2"/>';
      } else {
        shape = '<circle class="svg-fill" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="4.5" style="stroke:var(--surface);stroke-width:1.2"/>';
      }
      s += '<g class="pt" tabindex="0" role="img" aria-label="' + esc(label) + '" data-arm="' + esc(r.arm) +
        '" data-tip="' + esc(roiTip(r)) + '" style="' + armStyle(r) + '">' +
        '<circle class="focus-ring" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="11"/>' + shape + "</g>";
    }
  }
  const labels = plotted.map((r) => {
    const yEnd = Y(roiAtN(r, 20, base.V));
    return { arm: r.arm, y: yEnd, adj: yEnd };
  }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) {
    if (labels[i].adj < labels[i - 1].adj + 11) labels[i].adj = labels[i - 1].adj + 11;
  }
  const maxY = mg.t + ih - 2;
  if (labels.length && labels[labels.length - 1].adj > maxY) {
    labels[labels.length - 1].adj = maxY;
    for (let i = labels.length - 2; i >= 0; i--) {
      if (labels[i].adj > labels[i + 1].adj - 11) labels[i].adj = labels[i + 1].adj - 11;
    }
  }
  for (const L of labels) {
    const lx = W - mg.r + 10;
    if (Math.abs(L.adj - L.y) > 1.5) {
      s += '<line class="curve-leader" x1="' + (W - mg.r + 1).toFixed(1) + '" y1="' + L.y.toFixed(1) +
        '" x2="' + (lx - 4).toFixed(1) + '" y2="' + L.adj.toFixed(1) + '"/>';
    }
    s += '<text class="curve-label" x="' + lx + '" y="' + (L.adj + 4).toFixed(1) + '">' + esc(L.arm) + "</text>";
  }
  s += "</svg>";
  wrap.innerHTML = s;
  const destText = destructiveArms.length
    ? " Not plotted at λ=" + fmtLambda(state.lambdaErr) + " (Q ≤ 0): " +
      destructiveArms.map((r) => r.arm + " (Q " + fmtQ(r.Q) + ")").join(", ") + "."
    : " All 13 memory arms are non-destructive at λ=" + fmtLambda(state.lambdaErr) + ".";
  note.textContent = "Lines are ROI(N) at λ=" + fmtLambda(state.lambdaErr) + " and agent price × k=" + fmtK(state.agentPrice) +
    "× for N = 1…20 reuses of the " + plotted.length + " non-destructive memory arms, simulated empty-cache prices, judge excluded; raw_history is the 0% line and no_memory (calibration) has no curve. " +
    destText + " " + (inRange ? "The dashed marker is the current horizon N = " + N + "." : "Current N outside chart range — no marker is drawn.");
}

/* ---------- λ sensitivity table (§04) ---------- */
function armCell(r, badge) {
  return '<div class="arm-cell">' + markerHtml(r) + '<span class="arm-id">' + esc(r.arm) + "</span>" +
    (badge ? '<span class="arm-badge">' + esc(badge) + "</span>" : "") + "</div>";
}
function renderLambdaTable() {
  const tbody = document.getElementById("lambda-body");
  if (!tbody) return;
  const axis = [1, 2, 5, 10, 20];
  const result = MODEL.lambdaSensitivity(state.data, state.outcomes, state.simulated, state.horizon, state.agentPrice, axis);
  const current = state.rows.filter((r) => r.role === "memory").slice().sort((a, b) => a.rank - b.rank);
  const byLam = {};
  for (const lam of axis) {
    byLam[lam] = new Map(result[lam].map((r) => [r.arm, r]));
  }
  const parts = [];
  for (const baseRow of current) {
    const arm = baseRow.arm;
    let cells = "";
    for (const lam of axis) {
      const r = byLam[lam].get(arm);
      cells += '<td class="' + (r.destructive ? "destructive" : "") + '"><span class="num-main">' + esc(fmtROI(r)) + "</span> (" + r.rank + ")</td>";
    }
    parts.push('<tr class="arm-row" style="' + armStyle(baseRow) + '"><td>' + armCell(baseRow, null) + "</td>" + cells +
      '<td><span class="num-main">' + esc(fmtLambdaStar(baseRow.lambdaStar)) + "</span></td></tr>");
  }
  parts.push(sepRow(7, "Reference — not ranked"));
  const rawEl = state.rows.find((r) => r.arm === "raw_history");
  const nomemEl = state.rows.find((r) => r.arm === "no_memory");
  if (rawEl) {
    parts.push('<tr class="arm-row ref-row" style="' + armStyle(rawEl) + '"><td>' + armCell(rawEl, "baseline") + "</td>" +
      axis.map(() => '<td><span class="num-main">0% (—)</span></td>').join("") +
      '<td><span class="num-main">—</span></td></tr>');
  }
  if (nomemEl) {
    parts.push('<tr class="arm-row ref-row" style="' + armStyle(nomemEl) + '"><td>' + armCell(nomemEl, "calibration") + "</td>" +
      axis.map(() => '<td><span class="num-main">−100%</span></td>').join("") +
      '<td><span class="num-main">—</span></td></tr>');
  }
  tbody.innerHTML = parts.join("");
  const metaEl = document.getElementById("lambda-meta");
  if (metaEl) metaEl.textContent = "at N=" + state.horizon + ", k=" + fmtK(state.agentPrice) + "×; simulated";
  const cap = document.getElementById("lambda-caption");
  if (cap) {
    const sql1 = byLam[1].get("sqlite_fts5");
    let text = "At N=" + state.horizon + ", k=" + fmtK(state.agentPrice) +
      "×; λ is the scenario axis; values are ROI@" + state.horizon + " (rank among the 13 memory arms), means over 5 repeats, simulated empty-cache prices, judge excluded. " +
      "λ* is the error penalty at which ROI@" + state.horizon + " = 0 at the current N and k (— when W = 0); the verdict rounds N* up (ceil). Reference rows are not ranked.";
    if (sql1) {
      text += " At λ=1 sqlite_fts5 is #" + sql1.rank + " with " + fmtROI(sql1) +
        " because its local build is $0 (no API charge).";
    }
    cap.textContent = text;
  }
}

/* ---------- N* at different λ (§04) ---------- */
function lambdaNStarCell(row, lam) {
  if (!row) return "—";
  if (row.role === "baseline") return "—";
  if (row.role === "calibration") return "never";
  if (row.nstarKind === "never") return "never";
  if (row.nstarKind === "zero") return "0 (from 1st use; C_build=$0)";
  if (row.nstarValue <= 1) return Number(row.nstarValue).toFixed(2) + " (from 1st use)";
  return Number(row.nstarValue).toFixed(2);
}
function renderNStarTable() {
  const tbody = document.getElementById("nstar-body");
  if (!tbody) return;
  const axis = [1, 2, 5, 10, 20];
  const result = MODEL.lambdaSensitivity(state.data, state.outcomes, state.simulated, state.horizon, state.agentPrice, axis);
  const current = state.rows.filter((r) => r.role === "memory").slice().sort((a, b) => a.rank - b.rank);
  const byLam = {};
  for (const lam of axis) byLam[lam] = new Map(result[lam].map((r) => [r.arm, r]));
  const parts = [];
  for (const baseRow of current) {
    let cells = "";
    for (const lam of axis) {
      const r = byLam[lam].get(baseRow.arm);
      const text = lambdaNStarCell(r, lam);
      cells += '<td title="' + esc(r.arm + " at λ=" + lam + ": " + MODEL.verdictText(r, state.horizon, lam)) + '"><span class="num-main">' + esc(text) + "</span></td>";
    }
    parts.push('<tr class="arm-row" style="' + armStyle(baseRow) + '"><td>' + armCell(baseRow, null) + "</td>" + cells + "</tr>");
  }
  parts.push(sepRow(6, "Reference — not ranked"));
  const rawEl = state.rows.find((r) => r.arm === "raw_history");
  const nomemEl = state.rows.find((r) => r.arm === "no_memory");
  if (rawEl) {
    parts.push('<tr class="arm-row ref-row" style="' + armStyle(rawEl) + '"><td>' + armCell(rawEl, "baseline") + "</td>" +
      axis.map(() => '<td><span class="num-main">—</span></td>').join("") + "</tr>");
  }
  if (nomemEl) {
    parts.push('<tr class="arm-row ref-row" style="' + armStyle(nomemEl) + '"><td>' + armCell(nomemEl, "calibration") + "</td>" +
      axis.map(() => '<td><span class="num-main">never</span></td>').join("") + "</tr>");
  }
  tbody.innerHTML = parts.join("");
  const metaEl = document.getElementById("nstar-meta");
  if (metaEl) metaEl.textContent = "at k=" + fmtK(state.agentPrice) + "×; simulated";
}

/* ---------- variation over the 5 repeats (§04) ---------- */
function renderSpreadTable() {
  const tbody = document.getElementById("spread-body");
  if (!tbody) return;
  const memory = state.rows.filter((r) => r.role === "memory").slice().sort((a, b) => a.rank - b.rank);
  const parts = memory.map((r) => {
    const qList = r.perRepeatQ.map((v) => fmtQ(v)).join(" · ");
    const rankRange = r.rankRange[0] != null
      ? (r.rankRange[0] === r.rankRange[1] ? String(r.rankRange[0]) : r.rankRange[0] + "–" + r.rankRange[1])
      : "—";
    return '<tr class="arm-row" style="' + armStyle(r) + '"><td>' + armCell(r, null) + "</td>" +
      '<td><span class="num-main">' + esc(qList) + "</span></td>" +
      '<td><span class="num-main">' + esc(fmtROIRange(r.roiRange)) + "</span></td>" +
      '<td><span class="num-main">' + esc(rankRange) + "</span></td></tr>";
  });
  parts.push(sepRow(4, "Reference — not ranked"));
  for (const r of state.rows.filter((x) => x.role !== "memory")) {
    parts.push('<tr class="arm-row ref-row" style="' + armStyle(r) + '"><td>' + armCell(r, r.role === "baseline" ? "baseline" : "calibration") + "</td>" +
      '<td><span class="num-main">—</span></td><td><span class="num-main">—</span></td><td><span class="num-main">—</span></td></tr>');
  }
  tbody.innerHTML = parts.join("");
  const metaEl = document.getElementById("spread-meta");
  if (metaEl) metaEl.textContent = "λ=" + fmtLambda(state.lambdaErr) + ", N=" + state.horizon + ", k=" + fmtK(state.agentPrice) + "×";
  const cap = document.getElementById("spread-caption");
  if (cap) {
    cap.textContent = "Direct per-repeat values at λ=" + fmtLambda(state.lambdaErr) + ", N=" + state.horizon + ", k=" + fmtK(state.agentPrice) +
      "×: Q_r = F − U_r − λW_r; ROI_r(N) = Q_r·V(k)/(C_build_r/N + C_agent_r(k)) − 1, with C_build_r and agent_r taken directly from the 5 published simulated summaries (aligned by repeat_ids) and V(k) from the baseline mean (repeats are not paired with the baseline). " +
      "Rank over repeats is among the 13 memory arms. Reference rows are not ranked and have no spread. The variation includes both accuracy and price over the published repeats (the old normalised derived spread is retired).";
  }
}

/* ---------- booked vs simulated comparison (§04) ---------- */
function renderBookedTable() {
  const tbody = document.getElementById("booked-body");
  if (!tbody) return;
  const bc = state.booked;
  if (!bc) return;
  const rows = [];
  const raw = bc.rows.find((r) => r.role === "baseline");
  if (raw) rows.push(raw);
  const memory = bc.rows.filter((r) => r.role === "memory").slice().sort((a, b) =>
    (a.rankSim - b.rankSim) || (a.rankBooked - b.rankBooked) || a.arm.localeCompare(b.arm));
  for (const r of memory) rows.push(r);
  tbody.innerHTML = rows.map((r) => {
    const isRef = r.role === "baseline";
    const roiB = isRef ? "0% (—)" : fmtROIValue(r.roiBooked) + " (" + r.rankBooked + ")";
    const roiS = isRef ? "0% (—)" : fmtROIValue(r.roiSim) + " (" + r.rankSim + ")";
    const buildB = fmtMoney(r.bookedBuild);
    const buildS = fmtMoney(r.simBuild);
    return '<tr class="arm-row' + (isRef ? " ref-row" : "") + '" style="' + armStyle(r) + '">' +
      "<td>" + armCell(r, isRef ? "baseline" : null) + "</td>" +
      '<td><span class="num-main">' + esc(buildB) + "</span></td>" +
      '<td><span class="num-main">' + esc(buildS) + "</span></td>" +
      '<td><span class="num-main">' + esc(fmtMoney(r.bookedAgent)) + "</span></td>" +
      '<td><span class="num-main">' + esc(fmtMoney(r.simAgent)) + "</span></td>" +
      '<td><span class="num-main">' + esc(roiB) + "</span></td>" +
      '<td><span class="num-main">' + esc(roiS) + "</span></td></tr>";
  }).join("");
  const summary = document.getElementById("booked-summary");
  if (summary) {
    const g = bc.byArm.get("graphiti");
    const l = bc.byArm.get("letta");
    const swap = g && l
      ? " graphiti and letta swap places (graphiti booked #" + g.rankBooked + " → simulated #" + g.rankSim +
        "; letta booked #" + l.rankBooked + " → simulated #" + l.rankSim + ")."
      : "";
    const lettaText = l
      ? " letta build: booked " + fmtMoney(l.bookedBuild) + " vs simulated " + fmtMoney(l.simBuild) +
        (l.bookedBuild > 0 ? " (" + (l.simBuild / l.bookedBuild).toFixed(1) + "× higher simulated)." : ".")
      : "";
    summary.textContent = "On booked prices " + bc.bookedProfitable + " of " + bc.memoryArms +
      " memory arms are profitable at λ=10, N=10, k=1×; on simulated prices " + bc.simProfitable + " of " + bc.memoryArms +
      " are. Baseline raw_history agent cost: booked " + fmtMoney(bc.C_R_booked) + " → simulated " + fmtMoney(bc.C_R_sim) +
      "; V: booked " + fmtPerField(bc.V_booked) + " → simulated " + fmtPerField(bc.V_sim) + "." + swap + lettaText +
      " Simulated is the comparable, reproducible source (empty cache for every arm, judge excluded); booked reflects the warmed provider cache.";
  }
}

/* ---------- Method example (fixed Layer 1) ---------- */
function renderMethodExample() {
  const el = document.getElementById("method-example");
  if (!el) return;
  const r = state.rowsLayer1.find((x) => x.arm === "ledgermind");
  if (!r) { el.textContent = "Example unavailable."; return; }
  const V = r.V;
  const value = r.Q * V;
  const c10 = r.buildUsed / LAYER1.N + r.agent;
  const first = r.buildUsed + r.agent;
  const ten = r.buildUsed + LAYER1.N * r.agent;
  const gross = value / c10;
  const netPerDollar = gross - 1;
  el.textContent = "V = " + fmtMoney(r.baseK.C_R0) + " / 110 = " + fmtPerField(V) + " per field; Q = 110 − " +
    fmt1(r.U) + " − 10×" + fmt1(r.W) + " = " + fmtQ(r.Q) + "; Q·V = " + fmtQ(r.Q) + " × " + fmtPerField(V) +
    " ≈ " + fmtMoney(value) + "; C(10) = " + fmtMoney(r.buildUsed) + "/10 + " + fmtMoney(r.agent) +
    " ≈ " + fmtMoney(c10) + " (first run C_build + C_agent = " + fmtMoney(first) + "; 10 uses with one build ≈ " +
    fmtMoney(ten) + "; components are rounded independently to 4 decimals); ROI@10 ≈ " + fmtMoney(value) + "/" + fmtMoney(c10) +
    " − 1 = " + fmtROI(r) +
    " (gross value ≈ " + gross.toFixed(2) + "× cost; net +$" + netPerDollar.toFixed(2) + " per $1); N* = " +
    fmtNStarContinuous(r) + " → pays back from reuse " + ceilOf(r.nstarValue) + "; λ*@" + LAYER1.N + " = " +
    fmtLambdaStar(r.lambdaStar) + ". Simulated empty-cache prices, judge excluded.";
}

/* ---------- unified dynamic render ---------- */
function renderDynamic() {
  if (!state.data || !state.rows.length) return;
  renderIndex();
  renderPlanes();
  renderReferences(state.rows);
  renderRoiBars();
  renderTriangle();
  updateSortHeaders();
  renderPerformance();
  renderCostTable();
  renderCostStack();
  renderRoiCurves();
  renderLambdaTable();
  renderNStarTable();
  renderSpreadTable();
  renderBookedTable();
  renderMethodExample();
}

/* ---------- sheet CSV ---------- */
function downloadViewCsv() {
  if (!state.data) return;
  const rows = sortArms(visibleMemoryRows());
  const view = MODEL.csvView(rows, state.rowsLayer1, {
    horizon: state.horizon,
    lambda: state.lambdaErr,
    k: state.agentPrice,
  });
  const blob = new Blob([view.lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = view.filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------- controls ---------- */
function syncHorizonControls(opts) {
  const o = opts || {};
  const input = document.getElementById("horizon-n");
  if (o.updateInput !== false && input) { input.value = String(state.horizon); input.removeAttribute("aria-invalid"); }
  document.querySelectorAll("[data-horizon-preset]").forEach((btn) => {
    const pressed = o.syncPresets !== false && Number(btn.getAttribute("data-horizon-preset")) === state.horizon;
    btn.setAttribute("aria-pressed", String(pressed));
  });
}
function applyHorizon(n, opts) {
  state.horizon = n;
  try { localStorage.setItem("memroi-roi-n", String(n)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncHorizonControls(opts || {});
}
function revertHorizonInput() {
  const input = document.getElementById("horizon-n");
  if (input) { input.value = String(state.horizon); input.removeAttribute("aria-invalid"); }
}
function syncLambdaControls(opts) {
  const o = opts || {};
  const input = document.getElementById("error-penalty-lambda");
  if (o.updateInput !== false && input) { input.value = String(state.lambdaErr); input.removeAttribute("aria-invalid"); }
  document.querySelectorAll("[data-lambda-preset]").forEach((btn) => {
    const pressed = o.syncPresets !== false && Number(btn.getAttribute("data-lambda-preset")) === state.lambdaErr;
    btn.setAttribute("aria-pressed", String(pressed));
  });
  updateLambdaReadout();
}
function applyLambda(lam, opts) {
  state.lambdaErr = lam;
  try { localStorage.setItem("memroi-roi-lambda", String(lam)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncLambdaControls(opts || {});
}
function revertLambdaInput() {
  const input = document.getElementById("error-penalty-lambda");
  if (input) { input.value = String(state.lambdaErr); input.removeAttribute("aria-invalid"); }
}
function syncWControls(opts) {
  const o = opts || {};
  document.querySelectorAll("[data-w-preset]").forEach((btn) => {
    const preset = Number(btn.getAttribute("data-w-preset"));
    const pressed = o.syncPresets !== false && Math.abs(preset - state.w) < 1e-9;
    btn.setAttribute("aria-pressed", String(pressed));
  });
  updateWReadout();
}
function applyW(w, opts) {
  state.w = w;
  try { localStorage.setItem("memroi-index-w", String(w)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncWControls(opts || {});
}
function syncAgentControls(opts) {
  const o = opts || {};
  const input = document.getElementById("agent-price");
  if (o.updateInput !== false && input) { input.value = fmtK(state.agentPrice); input.removeAttribute("aria-invalid"); }
  document.querySelectorAll("[data-agent-preset]").forEach((btn) => {
    const preset = Number(btn.getAttribute("data-agent-preset"));
    const pressed = o.syncPresets !== false && Math.abs(preset - state.agentPrice) < 1e-9;
    btn.setAttribute("aria-pressed", String(pressed));
  });
}
function applyAgentPrice(k, opts) {
  state.agentPrice = k;
  try { localStorage.setItem("memroi-agent-price", String(k)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncAgentControls(opts || {});
}
function revertAgentInput() {
  const input = document.getElementById("agent-price");
  if (input) { input.value = fmtK(state.agentPrice); input.removeAttribute("aria-invalid"); }
}
function wireSegmented(attr, onChange) {
  document.querySelectorAll("[data-" + attr + "]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-" + attr + "]").forEach((b) => b.setAttribute("aria-pressed", "false"));
      btn.setAttribute("aria-pressed", "true");
      onChange(btn.getAttribute("data-" + attr));
    });
  });
}
function syncThemeBtn() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  const btn = document.getElementById("theme-toggle");
  document.getElementById("theme-toggle-label").textContent = isLight ? "☾ Dark" : "☀ Light";
  btn.setAttribute("aria-pressed", String(isLight));
  btn.setAttribute("aria-label", isLight ? "Switch to dark theme" : "Switch to light theme");
}
function initControls() {
  wireSegmented("filter", (v) => {
    state.filter = v;
    if (state.data) { renderRoiBars(); renderTriangle(); updateSortHeaders(); }
  });
  wireSegmented("horizon-preset", (v) => {
    const n = clampHorizon(v);
    if (n != null) applyHorizon(n, {});
  });
  const input = document.getElementById("horizon-n");
  input.addEventListener("input", () => {
    const n = clampHorizon(input.value);
    if (n == null) { input.setAttribute("aria-invalid", "true"); return; }
    input.removeAttribute("aria-invalid");
    applyHorizon(n, { updateInput: false });
  });
  input.addEventListener("change", () => {
    if (clampHorizon(input.value) == null) revertHorizonInput();
    else syncHorizonControls({ updateInput: false });
  });
  input.addEventListener("blur", () => {
    if (clampHorizon(input.value) == null) revertHorizonInput();
  });
  wireSegmented("lambda-preset", (v) => {
    const lam = clampLambda(v);
    if (lam != null) applyLambda(lam, {});
  });
  wireSegmented("w-preset", (v) => {
    const w = clampW(v);
    if (w != null) applyW(w, {});
  });
  const lambdaInput = document.getElementById("error-penalty-lambda");
  lambdaInput.addEventListener("input", () => {
    const lam = clampLambda(lambdaInput.value);
    if (lam == null) { lambdaInput.setAttribute("aria-invalid", "true"); return; }
    lambdaInput.removeAttribute("aria-invalid");
    applyLambda(lam, { updateInput: false });
  });
  lambdaInput.addEventListener("change", () => {
    if (clampLambda(lambdaInput.value) == null) revertLambdaInput();
    else syncLambdaControls({ updateInput: false });
  });
  lambdaInput.addEventListener("blur", () => {
    if (clampLambda(lambdaInput.value) == null) revertLambdaInput();
  });
  wireSegmented("agent-preset", (v) => {
    const k = clampAgentPrice(v);
    if (k != null) applyAgentPrice(k, {});
  });
  const agentInput = document.getElementById("agent-price");
  agentInput.addEventListener("input", () => {
    const k = clampAgentPrice(agentInput.value);
    if (k == null) { agentInput.setAttribute("aria-invalid", "true"); return; }
    agentInput.removeAttribute("aria-invalid");
    applyAgentPrice(k, { updateInput: false });
  });
  agentInput.addEventListener("change", () => {
    if (clampAgentPrice(agentInput.value) == null) revertAgentInput();
    else syncAgentControls({ updateInput: false });
  });
  agentInput.addEventListener("blur", () => {
    if (clampAgentPrice(agentInput.value) == null) revertAgentInput();
  });
  document.getElementById("view-csv-btn").addEventListener("click", () => downloadViewCsv());
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("memroi-theme", next); } catch (e) { /* storage unavailable */ }
    syncThemeBtn();
  });
  syncThemeBtn();
  syncHorizonControls({});
  syncLambdaControls({});
  syncAgentControls({});
  syncWControls({});
  document.querySelectorAll("[data-index-sortbtn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-index-sortbtn");
      if (state.indexSortKey === key) state.indexSortDir = state.indexSortDir === 1 ? -1 : 1;
      else {
        state.indexSortKey = key;
        state.indexSortDir = (key === "arm" || key === "rank") ? 1 : -1;
      }
      updateIndexSortHeaders();
      if (state.index) renderIndexTable();
    });
  });
  wireSyncHighlight();
  document.querySelectorAll("[data-sortbtn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sortbtn");
      if (state.sortKey === key) state.sortDir = state.sortDir === 1 ? -1 : 1;
      else { state.sortKey = key; state.sortDir = 1; }
      updateSortHeaders();
      if (state.data) renderTriangle();
    });
  });
  document.getElementById("triangle-body").addEventListener("click", (e) => {
    const btn = e.target.closest ? e.target.closest("[data-expand]") : null;
    if (!btn || !state.data) return;
    const arm = btn.getAttribute("data-expand");
    if (state.expanded.has(arm)) state.expanded.delete(arm); else state.expanded.add(arm);
    renderTriangle();
    const again = document.querySelector('[data-expand="' + arm + '"]');
    if (again) again.focus();
  });
  updateStickyMetrics();
  window.addEventListener("resize", updateStickyMetrics);
  if (typeof ResizeObserver !== "undefined") {
    try {
      const panel = document.getElementById("controls-panel");
      const mast = document.querySelector(".masthead");
      const observer = new ResizeObserver(updateStickyMetrics);
      if (panel) observer.observe(panel);
      if (mast) observer.observe(mast);
    } catch (e) { /* observer unavailable */ }
  }
}

/* ---------- colorbar ---------- */
function renderColorbar(rows) {
  const names = Object.keys(ARM_META);
  if (rows) {
    for (const r of rows) {
      const name = typeof r === "string" ? r : r.arm;
      if (name && names.indexOf(name) === -1) names.push(name);
    }
  }
  document.getElementById("colorbar").innerHTML = names.map(
    (arm) => '<span class="cb-seg" style="' + armStyle(arm) + '"></span>').join("");
}
renderColorbar();
initControls();
updateSortHeaders();
updateIndexSortHeaders();

/* ---------- data load and error states ---------- */
function fetchJson(url, source) {
  return fetch(url)
    .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
    .catch((e) => { e.source = source; throw e; });
}
function showNotice(id, shown) {
  const el = document.getElementById(id);
  if (el) el.hidden = !shown;
}
function showLoadError(message) {
  showNotice("load-error", true);
  const text = message || "Not rendered: data/leaderboard.json failed to load.";
  const example = document.getElementById("method-example");
  if (example) example.textContent = text;
}
function showOutcomesError() { showNotice("field-outcomes-error", true); }
function showSimulatedError() {
  showNotice("cost-simulated-error", true);
}
function ensureDynamicEmptyOnError() {
  const ids = [
    "index-chart", "index-references", "index-ranges", "index-table-body", "index-caption",
    "index-raw-body", "plane-build-chart", "plane-agent-chart", "plane-summary",
    "triangle-body", "perf-body", "cost-body", "lambda-body", "nstar-body", "spread-body",
    "booked-body", "roi-bars", "roi-curves", "cost-stack",
  ];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = "";
  }
  const rawDetails = document.getElementById("index-raw");
  if (rawDetails) {
    rawDetails.innerHTML = "";
    rawDetails.open = false;
  }
  const summary = document.getElementById("booked-summary");
  if (summary) summary.textContent = "";
  const example = document.getElementById("method-example");
  if (example) example.textContent = "Not rendered: data failed to load or validate.";
}
Promise.allSettled([
  fetchJson("data/leaderboard.json", "leaderboard"),
  fetchJson("data/field-outcomes.json", "outcomes"),
  fetchJson("data/cost-simulated.json", "simulated"),
]).then((results) => {
  const [lbRes, foRes, simRes] = results;
  if (lbRes.status !== "fulfilled") {
    ensureDynamicEmptyOnError();
    showLoadError();
    const sp = document.getElementById("sp-generated");
    if (sp) sp.textContent = "load failed — see dataset";
    updateStickyMetrics();
    return;
  }
  const d = lbRes.value;
  renderHero(d);
  if (foRes.status !== "fulfilled") {
    ensureDynamicEmptyOnError();
    showOutcomesError();
    return;
  }
  if (simRes.status !== "fulfilled") {
    ensureDynamicEmptyOnError();
    showSimulatedError();
    return;
  }
  let outcomes;
  try {
    outcomes = MODEL.validateOutcomes(d, foRes.value);
  } catch (e) {
    ensureDynamicEmptyOnError();
    showOutcomesError();
    return;
  }
  try {
    MODEL.validateSimulated(d, simRes.value);
    baselineCheck(d, outcomes, simRes.value);
  } catch (e) {
    ensureDynamicEmptyOnError();
    showSimulatedError();
    return;
  }
  state.data = d;
  state.fieldOutcomes = foRes.value;
  state.outcomes = outcomes;
  state.simulated = simRes.value;
  try {
    refreshDerived();
  } catch (e) {
    ensureDynamicEmptyOnError();
    showSimulatedError();
    return;
  }
  if (!state.rows.length) {
    ensureDynamicEmptyOnError();
    showSimulatedError();
    return;
  }
  renderColorbar(state.rows);
  renderDynamic();
  syncHorizonControls({});
  syncLambdaControls({});
  syncAgentControls({});
  updateStickyMetrics();
  realignHashTarget();
}).catch(() => {
  ensureDynamicEmptyOnError();
  showLoadError();
  updateStickyMetrics();
});
function baselineCheck(lb, outcomes, sim) {
  const fields = (outcomes && outcomes.fields_total) || 110;
  const raw = sim.arms.find((a) => a.arm === "raw_history");
  if (!raw || !(Number(raw.agent_usd_mean) > 0)) {
    throw new Error("cost-simulated: raw_history.agent_usd_mean must be > 0");
  }
  if (!lb || !Array.isArray(lb.arms) || !lb.arms.length) throw new Error("leaderboard: missing arms");
  return fields;
}

})();
