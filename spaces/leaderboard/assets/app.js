(function () {
"use strict";
/* Legacy section anchors: #method and #data moved to details.html. */
if (location.hash === "#method" || location.hash === "#data") {
  location.replace("details.html" + location.hash);
  return;
}
/* MemROI Leaderboard: renders data/leaderboard.json (snapshot metadata and arm
   list; derived Space snapshot of revision v9-season1 of dataset
   memroi/memroi-benchmark (provider-reported cost fields omitted)), data/field-outcomes.json (three field outcomes
   correct / wrong / unknown), data/cost-simulated.json (simulated
   empty-cache prices, summary v4, per repeat; judge excluded) and the optional
   data/stale-split.json (stale means per arm; missing values degrade to "—").
   All calculations use the pure model in assets/model.js (window.MemROIModel):
   one MemROI Index (100 = ideal memory) for the 15 memory arms and its three
   axes (Q, agent cost against no_memory, build cost per turn), each axis
   sorted by its own value (best left first).
   Accuracy comes solely from the independent rubric review of recorded
   values (reviewer model: opencode/deepseek-v4.1-flash, 2026-12-15; honcho re-runs 2026-12-17), not
   from a human audit. */

const BENCHMARK_VERSION = "1.2.0";
const MODEL = window.MemROIModel;
const CANONICAL_DATASET = MODEL.CANONICAL_DATASET;
const canonicalDataset = MODEL.canonicalDataset;
const LAMBDA_STORAGE_KEY = "memroi-index-lambda";
const LEGACY_LAMBDA_STORAGE_KEY = "memroi-roi-lambda";
const K_STORAGE_KEY = "memroi-index-k";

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
  mnemocore:    { group: "external", kindLabel: "in-process",            blurb: "read-only MCP tools",                              hue: 212, lightL: 42, hasConfig: true },
  kyb_journal:  { group: "external", kindLabel: "local hooks + MCP",       blurb: "source build, read-only MCP tools",                  hue: 150, lightL: 45, hasConfig: true, doc: "KYB_JOURNAL" },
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
  stale: null,
  index: null,
  lambdaErr: 10,
  k: 1,
  indexSortKey: "index",
  indexSortDir: -1,
};
state.lambdaErr = storedLambda();
state.k = storedK();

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
/* agent ×, build per turn × and turn ×: two decimals, three below 0.1 */
function fmtRatio(v) {
  if (v == null || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  return n.toFixed(Math.abs(n) < 0.1 ? 3 : 2) + "×";
}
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
function fmtK(v) { return v == null ? "—" : String(Number(v)); }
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
function syncIndexSpans(lam, k) {
  document.querySelectorAll(".js-index-lambda").forEach((el) => { el.textContent = fmtLambda(lam); });
  document.querySelectorAll(".js-index-k").forEach((el) => { el.textContent = fmtK(k); });
  document.querySelectorAll(".js-index-t").forEach((el) => { el.textContent = fmtT(lam); });
}
function refreshDerived() {
  if (!state.data || !state.outcomes || !state.simulated) { state.index = null; return; }
  state.index = MODEL.memroiIndex(state.data, state.outcomes, state.simulated, { lambda: state.lambdaErr, k: state.k });
  syncIndexSpans(state.lambdaErr, state.k);
  updateLambdaReadout();
  updateKReadout();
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
  if (["memroi-index", "axes", "accuracy-cost"].indexOf(id) === -1) return;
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
function clampK(raw) {
  if (raw == null) return null;
  const s = String(raw).trim();
  if (s === "") return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n < 0.1 || n > 1000) return null;
  return n;
}
function storedK() {
  try { const k = clampK(localStorage.getItem(K_STORAGE_KEY)); return k == null ? 10 : k; } catch (e) { return 10; }
}
function updateLambdaReadout() {
  const el = document.getElementById("lambda-readout");
  if (el) el.textContent = "t = 1 − 1/λ = " + fmtT(state.lambdaErr);
}
function updateKReadout() {
  const el = document.getElementById("index-k-readout");
  if (!el) return;
  const R = state.index ? MODEL.ROUNDS_TOTAL + "/" + state.index.probesTotal : "—";
  el.textContent = "k = " + fmtK(state.k) + " · build per turn = C_build / (R·k·C_no), R = " + R;
}

/* ---------- hero / footer ---------- */
function benchmarkLabel(d) {
  return "Benchmark " + BENCHMARK_VERSION + " · " + String(d.dataset_revision).toUpperCase();
}
function renderHero(d) {
  const badge = document.getElementById("hero-badge");
  if (badge) badge.textContent = benchmarkLabel(d);
  const mast = document.getElementById("masthead-meta");
  if (mast) mast.textContent = benchmarkLabel(d);
  const snap = document.getElementById("hero-snapshot-line");
  if (snap) {
    const memoryCount = Array.isArray(d.arms)
      ? d.arms.filter((a) => a && MODEL.roleOf(a.arm) === "memory").length
      : 0;
    const scope = d.manual_audit && d.manual_audit.scope ? String(d.manual_audit.scope) : "";
    const judged = /(\d+)\s+judged field rows/.exec(scope);
    const repeats = d.repeats_per_arm != null ? d.repeats_per_arm : 5;
    snap.textContent =
      (memoryCount ? memoryCount + " memory arms" : "memory arms") +
      " · " + (judged ? judged[1] + " judged rows" : "judged rows") +
      " · " + repeats + " repeats · simulated empty-cache prices";
  }
  const footer = document.getElementById("footer-meta");
  if (footer) footer.innerHTML =
    "MemROI benchmark " + esc(BENCHMARK_VERSION) + " (index methodology) · data snapshot of benchmark " +
    esc(d.benchmark_version) + " (" + esc(d.generated_at) + ")" +
    " · dataset revision " + esc(d.dataset_revision) +
    " · simulated empty-cache prices · cold-start prefix-cache simulation · judge excluded" +
    " · Space code Apache-2.0 · data CC BY 4.0 · source: <code>spaces/leaderboard/</code> in the GitHub repo" +
    ' · <a href="details.html#data">raw data &amp; links</a>';
  document.querySelectorAll(".js-protocol").forEach((el) => { el.textContent = "v" + d.protocol_version; });
  document.querySelectorAll(".js-rubric").forEach((el) => { el.textContent = "v" + d.rubric_version; });
  document.querySelectorAll(".js-corpus").forEach((el) => { el.textContent = corpusShort(d.corpus_version); });
}

/* ---------- §01 MemROI Index / main table / §02 axes ---------- */
const INDEX_SORT_KEYS = {
  rank: (r) => r.rank,
  arm: (r) => r.arm,
  index: (r) => r.index,
  Q: (r) => r.Q,
  agentX: (r) => r.agentX,
  buildX: (r) => r.buildX,
  turnX: (r) => r.turnX,
  lever: (r) => (r.lever ? r.lever.index : null),
  accuracy: (r) => r.accuracy,
  errors: (r) => r.errors,
  stale: (r) => stalePctOf(r),
  unknown: (r) => r.unknown,
};
function indexSortedRows(rows) {
  const key = state.indexSortKey;
  const get = INDEX_SORT_KEYS[key] || INDEX_SORT_KEYS.index;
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
/* Optional stale split: stale_mean per 110 fields (superseded-value answers,
   a subset of the wrong fields). Missing data or an unclassified arm yields
   null, rendered as "—"; it never enters the index computation. */
function staleEntryOf(arm) {
  return state.stale && typeof state.stale.get === "function" ? state.stale.get(arm) || null : null;
}
function stalePctOf(r) {
  const e = r ? staleEntryOf(r.arm) : null;
  if (!e) return null;
  const mean = Number(e.stale_mean);
  if (!Number.isFinite(mean)) return null;
  const F = Number(r.F) || 110;
  if (!(F > 0)) return null;
  return mean / F;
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
function indexRangeText(range) {
  return fmtIdx2(range.min) + "…" + fmtIdx2(range.max);
}
function leverFact(r) {
  const lv = r.lever;
  const what = lv.axis === "accuracy" ? "if accuracy were raw_history's"
    : lv.axis === "build" ? "if build cost were 0"
    : "if agent cost were no_memory's";
  return what + ": " + fmtIdx2(lv.index);
}
function leverText(r) {
  return r.lever ? r.lever.axis + " → " + fmtIdx1(r.lever.index) : "—";
}
function leverTip(r) {
  return leverFact(r) + "\nMemROI Index " + fmtIdx2(r.index) + " now · biggest lever = largest what-if index";
}
function indexTip(r, reference) {
  const range = r.indexRange;
  if (reference) {
    return [
      "reference anchor, not ranked · " + r.arm + " · MemROI Index " + fmtIdx2(r.index),
      "Q " + fmtPct1Signed(r.Q) + " · agent × " + fmtRatio(r.agentX) + " · build per turn × " + fmtRatio(r.buildX) +
        " · turn × " + fmtRatio(r.turnX),
      "5-repeat min–max " + indexRangeText(range) + " not a confidence interval",
    ].join("\n");
  }
  const lines = [
    r.arm + " · MemROI Index " + fmtIdx2(r.index) + " · rank " + r.rank +
      " · 5-repeat min–max " + indexRangeText(range) + " not a confidence interval",
    "Q " + fmtPct1Signed(r.Q) + " · agent × " + fmtRatio(r.agentX) + " · build per turn × " + fmtRatio(r.buildX) +
      " (k = " + fmtK(r.k) + ") · turn × " + fmtRatio(r.turnX),
    "biggest lever: " + leverFact(r),
  ];
  if (r.index < -10 || range.min < -10) {
    lines.push("Cap −10: MemROI Index " + fmtIdx2(r.index) + "; exact range " + indexRangeText(range) +
      (range.min < -10 ? "; whisker truncated" : ""));
  }
  return lines.join("\n");
}
function indexAria(r, reference) {
  return indexTip(r, reference).split("\n").join(" · ");
}
function indexColHtml(r, scale) {
  const m = meta(r.arm);
  const value = r.index, range = r.indexRange;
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
  const items = ranked.map((r) => ({ value: r.index, range: r.indexRange }));
  const extra = [0];
  if (raw) extra.push(raw.index, raw.indexRange.min, raw.indexRange.max);
  if (noMem) extra.push(noMem.index);
  const scale = buildSignedScale(items, extra);
  let refs = "";
  if (raw) {
    refs += '<div class="index-ref-line index-ref-raw" style="bottom:' + scale.pct(raw.index).toFixed(3) + '%">' +
      "<span>raw_history " + esc(fmtIdx2(raw.index)) + "</span></div>";
  }
  refs += '<div class="index-zero-line" style="bottom:' + scale.zeroPct.toFixed(3) + '%">' +
    "<span>no_memory " + esc(fmtIdx1(noMem ? noMem.index : 0)) + "</span></div>";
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
    '<td class="index-num index-i">' + esc(fmtIdx2(r.index)) +
    '<span class="index-subrange">5-rep ' + esc(indexSubRange(r.indexRange)) + "</span></td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.Q)) + "</td>" +
    '<td class="index-num">' + esc(fmtRatio(r.agentX)) + "</td>" +
    '<td class="index-num">' + esc(fmtRatio(r.buildX)) + "</td>" +
    '<td class="index-num">' + esc(fmtRatio(r.turnX)) + "</td>" +
    '<td class="index-num index-lever" data-arm="' + esc(r.arm) + '" data-tip="' + esc(leverTip(r)) +
    '" aria-label="' + esc(leverTip(r).split("\n").join(" · ")) + '">' + esc(leverText(r)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.accuracy)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.errors)) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(stalePctOf(r))) + "</td>" +
    '<td class="index-num">' + esc(fmtPct1Signed(r.unknown)) + "</td></tr>";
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
    ["index", fmtIdx2(r.index)],
    ["Q %", fmtPct1Signed(r.Q)],
    ["agent ×", fmtRatio(r.agentX)],
    ["build ×", fmtRatio(r.buildX)],
    ["turn ×", fmtRatio(r.turnX)],
  ].map((pair) => '<span class="index-metric"><span class="index-key">' + esc(pair[0]) +
    '</span><span class="index-val">' + esc(pair[1]) + "</span></span>").join("");
  return '<div class="index-ref-row" role="listitem" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-tip="' + esc(indexTip(r, true)) + '" aria-label="' + esc(indexAria(r, true)) + '">' +
    '<div class="index-name">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + '</span><span class="arm-badge">' + esc(roleLabel) +
    " · reference anchor, not ranked</span></div>" +
    '<div class="index-ref-metrics"><div class="index-values" aria-hidden="true">' + metrics + "</div>" +
    '<span class="index-range-inline" aria-hidden="true">5-repeat MemROI Index min–max ' + esc(indexSubRange(r.indexRange)) + "</span></div></div>";
}
function renderIndexReferences() {
  const refs = document.getElementById("index-references");
  if (!refs) return;
  const idx = state.index;
  if (!idx) { refs.innerHTML = ""; return; }
  refs.innerHTML = '<p class="index-ref-head">Reference anchors — not ranked</p>' +
    '<div class="index-ref-list" role="list" aria-label="Reference anchors, not ranked">' +
    idx.anchors.map(indexRefRowHtml).join("") + "</div>";
}
function renderIndex() {
  clearHotArm();
  const chart = document.getElementById("index-chart");
  const refs = document.getElementById("index-references");
  const tableBody = document.getElementById("index-table-body");
  const idx = state.index;
  if (!idx) {
    if (chart) chart.innerHTML = "";
    if (refs) refs.innerHTML = "";
    if (tableBody) tableBody.innerHTML = "";
    return;
  }
  if (chart) chart.innerHTML = indexChartHtml(idx);
  renderIndexTable();
  renderIndexReferences();
}

/* §02 axes: the three what-if axes of the index, one independent chart each. */
const AXES = {
  accuracy: {
    key: "Q", rangeKey: "QRange", scale: 100, sort: "accuracy", dir: "desc",
    target: 100, targetLabel: "target 100% · raw_history", label: "Q", unit: "%",
    order: "sorted by Q descending (best left)",
    fmt: (v) => fmtIdx(v, 1) + "%", colFmt: (v) => fmtIdx(v, 1),
  },
  agent: {
    key: "agentX", rangeKey: "agentXRange", scale: 1, sort: "agent", dir: "asc",
    target: 1, targetLabel: "target 1× · no_memory", label: "agent ×", unit: "",
    order: "sorted by agent × ascending (best left)",
    fmt: fmtRatio, colFmt: fmtRatio,
  },
  build: {
    key: "buildX", rangeKey: "buildXRange", scale: 1, sort: "build", dir: "asc",
    target: 0, targetLabel: "target 0 · local build", label: "build per turn ×", unit: "",
    order: "sorted by build per turn × ascending (best left)",
    fmt: fmtRatio, colFmt: fmtRatio,
  },
};
function axisValue(r, axis) { return r[axis.key] * axis.scale; }
function axisRange(r, axis) {
  const rg = r[axis.rangeKey];
  return { min: rg.min * axis.scale, max: rg.max * axis.scale };
}
function axisCapNote(axis, val, rg) {
  return "Cap −10" + axis.unit + ": " + axis.label + " " + axis.fmt(val) + "; exact range " +
    axis.fmt(rg.min) + "…" + axis.fmt(rg.max) + (rg.min < -10 ? "; whisker truncated" : "");
}
function axisTip(r, axis) {
  const val = axisValue(r, axis), rg = axisRange(r, axis);
  const lines = [
    r.arm + " · " + axis.label + " " + axis.fmt(val) + " · 5-repeat min–max " + axis.fmt(rg.min) + "…" +
      axis.fmt(rg.max) + " not a confidence interval",
    axis.order + " · " + axis.targetLabel + " · MemROI rank " + r.rank + " (§01, not this axis)",
  ];
  if (axis === AXES.build) {
    lines.push("at k = " + fmtK(r.k) + (r.localBuild ? " · local build (no API charge)" : ""));
  }
  if (val < -10 || rg.min < -10) lines.push(axisCapNote(axis, val, rg));
  return lines.join("\n");
}
function axisAria(r, axis) {
  return axisTip(r, axis).split("\n").join(" · ");
}
function axisColHtml(r, axis, scale) {
  const value = axisValue(r, axis), range = axisRange(r, axis);
  const y0 = scale.zeroPct, yv = scale.pct(value);
  const barBottom = Math.min(y0, yv), barHeight = Math.abs(yv - y0);
  const capped = value < scale.floor;
  const wlo = scale.pct(range.min), whi = scale.pct(range.max);
  const wBottom = Math.min(wlo, whi), wHeight = Math.abs(whi - wlo);
  const truncated = range.min < scale.floor;
  return '<div class="plane-col" role="listitem" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-value="' + value.toFixed(4) + '" data-tip="' + esc(axisTip(r, axis)) +
    '" aria-label="' + esc(axisAria(r, axis)) + '">' +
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
    '<span class="plane-col-val' + (capped ? " is-capped" : "") + '">' + esc(axis.colFmt(value)) + "</span>" +
    "</div></div>";
}
function axisChartHtml(rows, axis) {
  const target = axis.target; // already in axis units, the same units as axisValue
  const items = rows.map((r) => ({ value: axisValue(r, axis), range: axisRange(r, axis) }));
  const scale = buildSignedScale(items, [0, target]);
  let overlay = '<div class="plane-overlay" aria-hidden="true">';
  for (const tick of scale.ticks) {
    const bottom = scale.pct(tick).toFixed(3);
    overlay += '<div class="plane-gridline" style="bottom:' + bottom + '%"></div>' +
      '<span class="plane-y-label" style="bottom:' + bottom + '%">' + esc(fmtSignedTick(tick)) + "</span>";
  }
  // a label sits above its line in the lower half of the plot and below it in the upper half
  const side = (pct) => (pct < 50 ? " is-low" : "");
  if (axis.target === 0) {
    overlay += '<div class="plane-zero-line' + side(scale.zeroPct) + '" style="bottom:' +
      scale.zeroPct.toFixed(3) + '%"><span>' + esc(axis.targetLabel) + "</span></div>";
  } else {
    overlay += '<div class="plane-zero-line' + side(scale.zeroPct) + '" style="bottom:' +
      scale.zeroPct.toFixed(3) + '%"><span>0</span></div>' +
      '<div class="axis-target-line' + side(scale.pct(target)) + '" style="bottom:' +
      scale.pct(target).toFixed(3) + '%"><span>' + esc(axis.targetLabel) + "</span></div>";
  }
  overlay += "</div>";
  return '<div class="plane-chart-area" data-sort-key="' + axis.key + '" data-sort-dir="' + axis.dir + '">' + overlay +
    '<div class="plane-cols">' + rows.map((r) => axisColHtml(r, axis, scale)).join("") + "</div></div>";
}
function renderAxes(idx) {
  clearHotArm();
  const axisEls = [
    ["axis-accuracy-chart", AXES.accuracy],
    ["axis-agent-chart", AXES.agent],
    ["axis-build-chart", AXES.build],
  ];
  if (!idx) {
    for (const pair of axisEls) {
      const el = document.getElementById(pair[0]);
      if (el) el.innerHTML = "";
    }
    return;
  }
  for (const pair of axisEls) {
    const el = document.getElementById(pair[0]);
    if (!el) continue;
    const sorted = MODEL.sortAxisRows(idx.ranked, pair[1].sort);
    el.innerHTML = axisChartHtml(sorted, pair[1]);
  }
  const agentMeta = document.getElementById("axis-agent-meta");
  const raw = idx.rows.find((r) => r.arm === "raw_history");
  if (agentMeta) {
    agentMeta.textContent = "sorted by agent × ascending (best left)" +
      (raw ? " · raw_history " + fmtRatio(raw.agentX) + " is off-scale" : "");
  }
  const buildMeta = document.getElementById("axis-build-meta");
  if (buildMeta) buildMeta.textContent = "at k = " + fmtK(state.k) + " · sorted by build per turn × ascending (best left)";
}

/* ---------- §03 Accuracy & cost ---------- */
function finiteOrNull(v) {
  if (v === null || v === undefined || v === "" || typeof v === "boolean") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}
function memoryRowsOf(idx) {
  const src = idx && Array.isArray(idx.ranked) ? idx.ranked : (idx && Array.isArray(idx.rows) ? idx.rows : []);
  return src.filter((r) => r && typeof r === "object" && r.role === "memory" && typeof r.arm === "string");
}
function accuracySortedRows(rows) {
  return rows.slice().sort((a, b) => {
    const av = finiteOrNull(a.accuracy), bv = finiteOrNull(b.accuracy);
    const ak = av == null ? -Infinity : av, bk = bv == null ? -Infinity : bv;
    if (ak !== bk) return bk - ak;
    const ae = finiteOrNull(a.errors), be = finiteOrNull(b.errors);
    const aek = ae == null ? Infinity : ae, bek = be == null ? Infinity : be;
    if (aek !== bek) return aek - bek;
    const au = finiteOrNull(a.unknown), bu = finiteOrNull(b.unknown);
    const auk = au == null ? Infinity : au, buk = bu == null ? Infinity : bu;
    if (auk !== buk) return auk - buk;
    return String(a.arm).localeCompare(String(b.arm));
  });
}
function costSortedRows(rows, key) {
  return rows.slice().sort((a, b) => {
    const av = finiteOrNull(a[key]), bv = finiteOrNull(b[key]);
    const ak = av == null ? Infinity : av, bk = bv == null ? Infinity : bv;
    if (ak !== bk) return ak - bk;
    return String(a.arm).localeCompare(String(b.arm));
  });
}
function accuracyRangeOf(r) {
  const o = state.outcomes && typeof state.outcomes.get === "function" ? state.outcomes.get(r.arm) : null;
  if (!o || !Array.isArray(o.correct_per_repeat) || !o.correct_per_repeat.length) return null;
  const F = finiteOrNull(r.F) || (state.outcomes && finiteOrNull(state.outcomes.fields_total)) || 110;
  if (!(F > 0)) return null;
  const vals = [];
  for (let i = 0; i < o.correct_per_repeat.length; i++) {
    const n = finiteOrNull(o.correct_per_repeat[i]);
    if (n != null) vals.push(n / F);
  }
  if (!vals.length) return null;
  return { min: Math.min.apply(null, vals), max: Math.max.apply(null, vals) };
}
function accuracyRangeText(range) {
  return range
    ? "5-repeat accuracy min–max " + fmtPct1Signed(range.min) + "…" + fmtPct1Signed(range.max) +
      " (not a confidence interval)"
    : "5-repeat accuracy min–max unavailable (not a confidence interval)";
}
function staleTipText(r) {
  const e = r ? staleEntryOf(r.arm) : null;
  if (!e) return "";
  return "stale " + fmt1(e.stale_mean) + " per 110 · store-only-old " + fmt1(e.store_only_old_mean) +
    " · both-present " + fmt1(e.both_present_mean) + " · neither " + fmt1(e.neither_mean) +
    " · ambiguous " + fmt1(e.ambiguous_mean);
}
function accuracyTip(r, range) {
  const F = finiteOrNull(r.F) || 110;
  const stale = staleTipText(r);
  return r.arm + " · accuracy " + fmtPct1Signed(r.accuracy) + " · P " + fmt1(r.P) + " / " + F +
    " · errors " + fmtPct1Signed(r.errors) + " · unknown " + fmtPct1Signed(r.unknown) +
    "\n" + accuracyRangeText(range) + (stale ? "\n" + stale : "");
}
function accuracyAria(r, range) {
  const F = finiteOrNull(r.F) || 110;
  const stale = staleTipText(r);
  return r.arm + ": accuracy " + fmtPct1Signed(r.accuracy) + ", P " + fmt1(r.P) + " / " + F +
    ", errors " + fmtPct1Signed(r.errors) + ", unknown " + fmtPct1Signed(r.unknown) +
    "; " + accuracyRangeText(range) + (stale ? "; " + stale : "") + ".";
}
function costValueOf(r, kind) {
  return finiteOrNull(kind === "build" ? r.C_build : r.C_agent);
}
function costRangeOf(r, kind) {
  const arr = kind === "build" ? r.buildRepeat : r.agentRepeat;
  if (!Array.isArray(arr)) return null;
  const vals = [];
  for (let i = 0; i < arr.length; i++) {
    const n = finiteOrNull(arr[i]);
    if (n != null) vals.push(n);
  }
  if (!vals.length) return null;
  return { min: Math.min.apply(null, vals), max: Math.max.apply(null, vals) };
}
function costMultOf(r, kind) {
  return finiteOrNull(kind === "build" ? r.buildX : r.agentX);
}
function costMeanText(r, kind) {
  if (kind === "build" && r.localBuild) return "$0 · local build (no API charge)";
  const v = costValueOf(r, kind);
  return v == null ? "—" : fmtMoney(v);
}
function costRangeText(range) {
  return range ? fmtMoney(range.min) + "…" + fmtMoney(range.max) : "—";
}
function costMultText(r, kind) {
  const v = costMultOf(r, kind);
  if (v == null) return "—";
  return kind === "build"
    ? "build per turn " + fmtRatio(v) + " at k = " + fmtK(r.k)
    : "agent " + fmtRatio(v) + " of no_memory";
}
function costTip(r, kind, range) {
  const title = kind === "build" ? "Memory formation cost" : "Agent work cost";
  return r.arm + " · " + title + " · mean of 5 repeats " + costMeanText(r, kind) +
    " · 5-repeat " + costRangeText(range) + " · " + costMultText(r, kind);
}
function accuracyColHtml(r, range) {
  const F = finiteOrNull(r.F) || 110;
  const p = finiteOrNull(r.P) || 0;
  const w = finiteOrNull(r.W) || 0;
  const u = finiteOrNull(r.U) || 0;
  const pPct = Math.max(0, Math.min(100, (p / F) * 100));
  const wPct = Math.max(0, Math.min(100, (w / F) * 100));
  const uPct = Math.max(0, Math.min(100, (u / F) * 100));
  const staleEntry = staleEntryOf(r.arm);
  let staleMean = staleEntry ? Number(staleEntry.stale_mean) : 0;
  if (!Number.isFinite(staleMean) || staleMean < 0) staleMean = 0;
  if (staleMean > w) staleMean = w;
  const stalePct = Math.max(0, Math.min(100, (staleMean / F) * 100));
  const restPct = Math.max(0, Math.min(100, wPct - stalePct));
  const acc = finiteOrNull(r.accuracy);
  return '<div class="accuracy-col" role="listitem" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-value="' + (acc == null ? "" : acc.toFixed(4)) +
    '" data-tip="' + esc(accuracyTip(r, range)) + '" aria-label="' + esc(accuracyAria(r, range)) + '">' +
    '<div class="accuracy-col-plot">' +
    '<span class="accuracy-seg accuracy-seg-p" aria-hidden="true" style="bottom:0.000%;height:' + pPct.toFixed(3) + '%"></span>' +
    (stalePct > 0 ? '<span class="accuracy-seg accuracy-seg-w-stale" aria-hidden="true" style="bottom:' + pPct.toFixed(3) + '%;height:' + stalePct.toFixed(3) + '%"></span>' : "") +
    '<span class="accuracy-seg accuracy-seg-w" aria-hidden="true" style="bottom:' + (pPct + stalePct).toFixed(3) + '%;height:' + restPct.toFixed(3) + '%"></span>' +
    '<span class="accuracy-seg accuracy-seg-u" aria-hidden="true" style="bottom:' + (pPct + wPct).toFixed(3) + '%;height:' + uPct.toFixed(3) + '%"></span>' +
    "</div>" +
    '<div class="accuracy-col-label">' + markerHtml(r) +
    '<span class="arm-id">' + esc(r.arm) + "</span>" +
    '<span class="accuracy-col-count">' + esc(fmt1(r.P)) + " / " + esc(String(F)) + "</span>" +
    '<span class="accuracy-col-pct">' + esc(fmtPct1Signed(r.accuracy)) + "</span>" +
    "</div></div>";
}
function accuracyChartHtml(rows) {
  const ticks = [0, 20, 40, 60, 80, 100, 110];
  let overlay = '<div class="accuracy-overlay" aria-hidden="true">';
  for (const tick of ticks) {
    const bottom = ((tick / 110) * 100).toFixed(3);
    overlay += '<div class="accuracy-gridline" style="bottom:' + bottom + '%"></div>' +
      '<span class="accuracy-y-label" style="bottom:' + bottom + '%">' + tick + "</span>";
  }
  overlay += "</div>";
  return '<div class="accuracy-chart-area">' + overlay +
    '<div class="accuracy-cols">' +
    rows.map((r) => accuracyColHtml(r, accuracyRangeOf(r))).join("") +
    "</div></div>";
}
function costMeanCellHtml(r, kind) {
  if (kind === "build" && r.localBuild) {
    return '$0 · <span class="cost-local">local build (no API charge)</span>';
  }
  const v = costValueOf(r, kind);
  return esc(v == null ? "—" : fmtMoney(v));
}
function costRowHtml(r, kind) {
  const range = costRangeOf(r, kind);
  const tip = costTip(r, kind, range);
  return '<tr class="cost-row" tabindex="0" style="' + armStyle(r) + '" data-arm="' + esc(r.arm) +
    '" data-tip="' + esc(tip) + '" aria-label="' + esc(tip) + '">' +
    '<td><div class="index-name">' + markerHtml(r) + '<span class="arm-id">' + esc(r.arm) + "</span></div></td>" +
    '<td class="cost-num">' + costMeanCellHtml(r, kind) + "</td>" +
    '<td class="cost-num">' + esc(range ? fmtMoney(range.min) + "–" + fmtMoney(range.max) : "—") + "</td>" +
    '<td class="cost-num">' + esc(fmtRatio(costMultOf(r, kind))) + "</td>" +
    "</tr>";
}
function renderAccuracyCost(idx) {
  clearHotArm();
  const chartEl = document.getElementById("accuracy-chart");
  const buildBody = document.getElementById("build-cost-body");
  const agentBody = document.getElementById("agent-cost-body");
  if (!idx) {
    if (chartEl) chartEl.innerHTML = "";
    if (buildBody) buildBody.innerHTML = "";
    if (agentBody) agentBody.innerHTML = "";
    return;
  }
  const memoryRows = memoryRowsOf(idx);
  if (!memoryRows.length) {
    if (chartEl) chartEl.innerHTML = "";
    if (buildBody) buildBody.innerHTML = "";
    if (agentBody) agentBody.innerHTML = "";
    return;
  }
  if (chartEl) chartEl.innerHTML = accuracyChartHtml(accuracySortedRows(memoryRows));
  if (buildBody) buildBody.innerHTML = costSortedRows(memoryRows, "C_build").map((r) => costRowHtml(r, "build")).join("");
  if (agentBody) agentBody.innerHTML = costSortedRows(memoryRows, "C_agent").map((r) => costRowHtml(r, "agent")).join("");
}
/* ---------- synchronous hover/focus highlight ---------- */
function setHotArm(arm) {
  document.querySelectorAll("#memroi-index [data-arm], #axes [data-arm], #accuracy-cost [data-arm]").forEach((el) => {
    if (arm && el.getAttribute("data-arm") === arm) el.classList.add("is-hot");
    else el.classList.remove("is-hot");
  });
}
function clearHotArm() { setHotArm(null); }
function armFromEventTarget(target) {
  if (!target || !target.closest) return null;
  const root = target.closest("#memroi-index, #axes, #accuracy-cost");
  if (!root) return null;
  const el = target.closest("[data-arm]");
  if (!el || !root.contains(el)) return null;
  const arm = el.getAttribute("data-arm");
  return arm || null;
}
function wireSyncHighlight() {
  for (const root of [document.getElementById("memroi-index"), document.getElementById("axes"), document.getElementById("accuracy-cost")]) {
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
  renderAxes(state.index);
  renderAccuracyCost(state.index);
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
function syncKControls(opts) {
  const o = opts || {};
  const input = document.getElementById("index-k");
  if (o.updateInput !== false && input) { input.value = String(state.k); input.removeAttribute("aria-invalid"); }
  document.querySelectorAll("[data-k-preset]").forEach((btn) => {
    const pressed = o.syncPresets !== false && Math.abs(Number(btn.getAttribute("data-k-preset")) - state.k) < 1e-9;
    btn.setAttribute("aria-pressed", String(pressed));
  });
  updateKReadout();
}
function applyK(k, opts) {
  state.k = k;
  try { localStorage.setItem(K_STORAGE_KEY, String(k)); } catch (e) { /* storage unavailable */ }
  refreshDerived();
  renderDynamic();
  syncKControls(opts || {});
}
function revertKInput() {
  const input = document.getElementById("index-k");
  if (input) { input.value = String(state.k); input.removeAttribute("aria-invalid"); }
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
  const label = document.getElementById("theme-toggle-label");
  if (label) label.textContent = isLight ? "☾ Dark" : "☀ Light";
  if (btn) {
    btn.setAttribute("aria-pressed", String(isLight));
    btn.setAttribute("aria-label", isLight ? "Switch to dark theme" : "Switch to light theme");
  }
}
function initControls() {
  wireSegmented("lambda-preset", (v) => {
    const lam = clampLambda(v);
    if (lam != null) applyLambda(lam, {});
  });
  wireSegmented("k-preset", (v) => {
    const k = clampK(v);
    if (k != null) applyK(k, {});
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
  const kInput = document.getElementById("index-k");
  if (kInput) {
    kInput.addEventListener("input", () => {
      const k = clampK(kInput.value);
      if (k == null) { kInput.setAttribute("aria-invalid", "true"); return; }
      kInput.removeAttribute("aria-invalid");
      applyK(k, { updateInput: false });
    });
    kInput.addEventListener("change", () => {
      if (clampK(kInput.value) == null) revertKInput();
      else syncKControls({ updateInput: false });
    });
    kInput.addEventListener("blur", () => {
      if (clampK(kInput.value) == null) revertKInput();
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
  syncKControls({});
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
  const el = document.getElementById("colorbar");
  if (!el) return;
  const names = Object.keys(ARM_META);
  el.innerHTML = names.map(
    (arm) => '<span class="cb-seg" style="' + armStyle(arm) + '"></span>').join("");
}
renderColorbar();
initControls();
syncIndexSpans(state.lambdaErr, state.k);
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
    "index-chart", "index-references", "index-table-body",
    "axis-accuracy-chart", "axis-agent-chart", "axis-build-chart",
    "accuracy-chart", "build-cost-body", "agent-cost-body",
  ];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = "";
  }
  state.index = null;
  state.stale = null;
}
Promise.allSettled([
  fetchJson("data/leaderboard.json", "leaderboard"),
  fetchJson("data/field-outcomes.json", "outcomes"),
  fetchJson("data/cost-simulated.json", "simulated"),
  fetchJson("data/stale-split.json", "stale"),
]).then((results) => {
  const [lbRes, foRes, simRes, staleRes] = results;
  if (lbRes.status !== "fulfilled") {
    ensureDynamicEmptyOnError();
    showLoadError();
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
  state.stale = null;
  if (staleRes && staleRes.status === "fulfilled" && MODEL && typeof MODEL.parseStaleSplit === "function") {
    try { state.stale = MODEL.parseStaleSplit(staleRes.value); } catch (e) { state.stale = null; }
  }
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
  syncKControls({});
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
