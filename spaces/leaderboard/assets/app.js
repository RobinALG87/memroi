(function () {
"use strict";
/* MemROI Leaderboard: renders data/leaderboard.json (snapshot metadata and arm
   list; byte-identical snapshot of revision v9-season1 of dataset
   memroi/memroi-benchmark), data/field-outcomes.json (three field outcomes
   correct / wrong / unknown) and data/cost-simulated.json (simulated
   empty-cache prices, summary v4, per repeat; judge excluded).
   All calculations use the pure model in assets/model.js (window.MemROIModel):
   three dimensionless indices (S_build, S_agent, I_final) and two independent
   efficiency planes, each sorted by its own index descending (best left first).
   Accuracy comes solely from the independent rubric review of recorded
   values (reviewer model: opencode/deepseek-v4.1-flash, 2026-12-15), not
   from a human audit. */

const MODEL = window.MemROIModel;
const CANONICAL_DATASET = MODEL.CANONICAL_DATASET;
const canonicalDataset = MODEL.canonicalDataset;
const LAMBDA_STORAGE_KEY = "memroi-index-lambda";
const LEGACY_LAMBDA_STORAGE_KEY = "memroi-roi-lambda";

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
function markerHtml(x) {
  const arm = typeof x === "string" ? x : x.arm;
  const cls = isBuiltin(arm) ? "marker marker-builtin hatch" : "marker marker-ext";
  return '<span class="' + cls + '" style="' + armStyle(x) + '" aria-hidden="true"></span>';
}

const state = {
  data: null,
  simulated: null,
  outcomes: null,
  index: null,
  lambdaErr: 10,
  w: 0.5,
  indexSortKey: "I_final",
  indexSortDir: -1,
};
state.lambdaErr = storedLambda();
state.w = storedW();

/* ---------- formatting ---------- */
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function fmt1(v) { return v == null ? "—" : Number(v).toFixed(1); }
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
function fmtMoney(v) { return v == null ? "—" : "$" + Number(v).toFixed(4); }
function fmtLambda(v) { return v == null ? "—" : String(Number(v)); }
function corpusShort(v) {
  const m = /v(\d+)$/.exec(String(v || ""));
  return m ? "v" + m[1] : String(v || "");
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

/* ---------- derived index / controls ---------- */
function refreshDerived() {
  if (!state.data || !state.outcomes || !state.simulated) { state.index = null; return; }
  state.index = MODEL.memroiIndex(state.data, state.outcomes, state.simulated, { lambda: state.lambdaErr, w: state.w });
  document.querySelectorAll(".js-index-lambda").forEach((el) => { el.textContent = fmtLambda(state.lambdaErr); });
  document.querySelectorAll(".js-index-w").forEach((el) => { el.textContent = Number(state.w).toFixed(2); });
  document.querySelectorAll(".js-index-t").forEach((el) => { el.textContent = fmtT(state.lambdaErr); });
  updateLambdaReadout();
  updateWReadout();
  const scenario = document.getElementById("controls-scenario");
  if (scenario) {
    scenario.textContent = "Current: λ=" + fmtLambda(state.lambdaErr) + " (t = 1 − 1/λ = " + fmtT(state.lambdaErr) +
      "), w=" + Number(state.w).toFixed(2) +
      " · λ and w shape §01–§02 live · simulated empty-cache prices, cold-start prefix-cache simulation, judge excluded.";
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
  if (["memroi-index", "verdict", "method", "data"].indexOf(id) === -1) return;
  const target = document.getElementById(id);
  if (!target) return;
  requestAnimationFrame(() => {
    updateStickyMetrics();
    target.scrollIntoView({ block: "start" });
  });
}
function clampLambda(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n < 1) return null;
  return n;
}
function storedLambda() {
  try {
    const rawCurrent = localStorage.getItem(LAMBDA_STORAGE_KEY);
    if (rawCurrent !== null) {
      const current = clampLambda(rawCurrent);
      if (current != null) return current;
      try { localStorage.setItem(LAMBDA_STORAGE_KEY, "10"); } catch (e) { /* storage unavailable */ }
      return 10;
    }
    const rawLegacy = localStorage.getItem(LEGACY_LAMBDA_STORAGE_KEY);
    if (rawLegacy !== null) {
      const legacy = clampLambda(rawLegacy);
      if (legacy != null) {
        try { localStorage.setItem(LAMBDA_STORAGE_KEY, String(legacy)); } catch (e) { /* storage unavailable */ }
        return legacy;
      }
    }
    return 10;
  } catch (e) { return 10; }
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
  lines.push((reference ? "Reference anchor, not ranked" : (planeKey ? "I_final rank " + r.rank : "Rank " + r.rank)) +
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
  lines.push("cold-start prefix-cache simulation: simulated empty-cache prices, deterministic, judge excluded; means over 5 repeats; whiskers = 5-repeat min–max, not a confidence interval.");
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
  const prefix = reference ? "Reference anchor, not ranked. " : (planeKey ? "I_final rank " + r.rank + ". " : "Rank " + r.rank + ". ");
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
    ". cold-start prefix-cache simulation, simulated empty-cache prices, judge excluded, mean of 5 repeats" +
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
    " fields · 5 repeats · cold-start prefix-cache simulation, simulated empty-cache prices, deterministic, judge excluded." +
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
      " · simulated empty-cache prices, cold-start prefix-cache simulation, judge excluded" +
      " · sortable table: default I_final descending, best left first (tie-break I_final desc → S_build desc → S_agent desc → arm).";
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
  const keyName = plane === "build" ? "S_build" : "S_agent";
  return label + " = " + fmtIdx3(val) + " (I_final rank " + r.rank + ") · sorted by " + keyName + " descending (best left)" +
    capNote + "\n" + indexTip(r, false, plane);
}
function planeAria(r, plane) {
  const label = plane === "build" ? "Build Efficiency S_build" : "Agent Efficiency S_agent";
  const val = plane === "build" ? r.S_build : r.S_agent;
  const range = plane === "build" ? r.S_buildRange : r.S_agentRange;
  const capNote = (val < -10 || range.min < -10)
    ? " Plane visual cap at −10: exact range " + fmtIdx2(range.min) + " to " + fmtIdx2(range.max) +
      (range.min < -10 ? " (whisker truncated on plot)" : "") + "."
    : "";
  const keyName = plane === "build" ? "S_build" : "S_agent";
  return label + " chart, sorted by " + keyName + " descending (best left), " + fmtIdx3(val) + "." + capNote + " " + indexAria(r, false, plane);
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
    markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + "</span>" +
    '<span class="plane-col-val' + (capped ? " is-capped" : "") + '">' + esc(fmtIdx1(value)) + "</span>" +
    "</div></div>";
}
function planeChartHtml(idx, plane) {
  const key = plane === "build" ? "S_build" : "S_agent";
  const rkey = plane === "build" ? "S_buildRange" : "S_agentRange";
  const ranked = MODEL.sortPlaneRows(idx.ranked, key, "desc");
  const items = ranked.map((r) => ({ value: r[key], range: r[rkey] }));
  const scale = buildSignedScale(items, [0]);
  let overlay = '<div class="plane-overlay" aria-hidden="true">';
  for (const tick of scale.ticks) {
    const bottom = scale.pct(tick).toFixed(3);
    overlay += '<div class="plane-gridline" style="bottom:' + bottom + '%"></div>' +
      '<span class="plane-y-label" style="bottom:' + bottom + '%">' + esc(fmtSignedTick(tick)) + "</span>";
  }
  overlay += '<div class="plane-zero-line" style="bottom:' + scale.zeroPct.toFixed(3) + '%"><span>0</span></div></div>';
  return '<div class="plane-chart-area" data-sort-key="' + key + '" data-sort-dir="desc">' + overlay +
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
  if (buildEl) {
    buildEl.setAttribute("data-sort-key", "S_build");
    buildEl.setAttribute("data-sort-dir", "desc");
    buildEl.innerHTML = planeChartHtml(idx, "build");
  }
  if (agentEl) {
    agentEl.setAttribute("data-sort-key", "S_agent");
    agentEl.setAttribute("data-sort-dir", "desc");
    agentEl.innerHTML = planeChartHtml(idx, "agent");
  }
  if (summary) {
    const raw = idx.rows.find((r) => r.arm === "raw_history");
    summary.textContent = "Two independent planes for the same 13 memory arms at λ = " +
      fmtLambda(idx.lambda) + ", w = " + Number(idx.w).toFixed(2) + ", t = 1 − 1/λ = " + fmtT(idx.lambda) +
      " · Build Efficiency is sorted by S_build descending (best left first) and Agent Efficiency by S_agent descending (best left first), independently of the §01 I_final order and of each other" +
      " · S_build = Q ≥ 0 ? 100·Q/D_build : 100·Q·D_build; S_agent = Q ≥ 0 ? 100·Q/D_agent : 100·Q·D_agent; D_build = 1 + C_build/M_build, D_agent = 1 + C_agent/M_agent (medians over the 13 memory arms)" +
      " · I_final combines them geometrically with w (w = agent share); raw_history reference I_final = " +
      fmtIdx2(raw ? raw.I_final : null) + " at the current w" +
      " · whiskers = 5-repeat min–max (descriptive, not a confidence interval); negative values below −10 are capped with a break marker and exact values in the tooltip/aria label" +
      " · hover/focus highlights the same arm in both planes and in §01 · simulated empty-cache prices, cold-start prefix-cache simulation, judge excluded.";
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

/* ---------- unified dynamic render ---------- */
function renderDynamic() {
  if (!state.data || !state.index) return;
  renderIndex();
  renderPlanes();
  updateStickyMetrics();
}

/* ---------- controls ---------- */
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
  try { localStorage.setItem(LAMBDA_STORAGE_KEY, String(lam)); } catch (e) { /* storage unavailable */ }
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
  wireSegmented("lambda-preset", (v) => {
    const lam = clampLambda(v);
    if (lam != null) applyLambda(lam, {});
  });
  wireSegmented("w-preset", (v) => {
    const w = clampW(v);
    if (w != null) applyW(w, {});
  });
  const lambdaInput = document.getElementById("error-penalty-lambda");
  if (lambdaInput) {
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
  }
  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("memroi-theme", next); } catch (e) { /* storage unavailable */ }
      syncThemeBtn();
    });
  }
  syncThemeBtn();
  syncLambdaControls({});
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
function renderColorbar() {
  const names = Object.keys(ARM_META);
  document.getElementById("colorbar").innerHTML = names.map(
    (arm) => '<span class="cb-seg" style="' + armStyle(arm) + '"></span>').join("");
}
renderColorbar();
initControls();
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
function showLoadError() {
  showNotice("load-error", true);
}
function showOutcomesError() { showNotice("field-outcomes-error", true); }
function showSimulatedError() {
  showNotice("cost-simulated-error", true);
}
function ensureDynamicEmptyOnError() {
  const ids = [
    "index-chart", "index-references", "index-ranges", "index-table-body", "index-caption",
    "index-raw-body", "plane-build-chart", "plane-agent-chart", "plane-summary",
  ];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = "";
  }
  const rawDetails = document.getElementById("index-raw");
  if (rawDetails) rawDetails.open = false;
  state.index = null;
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
  state.outcomes = outcomes;
  state.simulated = simRes.value;
  try {
    refreshDerived();
  } catch (e) {
    ensureDynamicEmptyOnError();
    showSimulatedError();
    return;
  }
  if (!state.index || !state.index.rows || !state.index.rows.length) {
    ensureDynamicEmptyOnError();
    showSimulatedError();
    return;
  }
  renderColorbar();
  renderDynamic();
  syncLambdaControls({});
  syncWControls({});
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
