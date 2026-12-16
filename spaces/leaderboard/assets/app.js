"use strict";
/* MemROI Leaderboard: renders data/leaderboard.json (snapshot of dataset
   memroi/memroi-runs @ v9-season1). All numbers come from the JSON;
   ARM_META below carries only display metadata (group, kind, hue, doc). */

const GH = "https://github.com/sl4m3/memroi";
const HF_DATASET = "https://huggingface.co/datasets/memroi/memroi-runs";

/* kindLabel/blurb from the Arms table in the repo README.
   hue: permanent color slot per arm (plan §4) — the only place arm
   colors are defined. hasConfig: configs/<arm>.json exists in the repo
   (the 3 built-in arms ship no per-arm config file). */
const ARM_META = {
  no_memory:    { group: "built-in", kindLabel: "offline control",       blurb: "Lower-bound control, no injection",                  hue: 42,  hasConfig: false },
  raw_history:  { group: "built-in", kindLabel: "offline",               blurb: "Whole event prefix, bounded by context window",      hue: 210, hasConfig: false },
  sqlite_fts5:  { group: "built-in", kindLabel: "offline",               blurb: "FTS5 BM25, top_k=8, 4096-token injection budget",    hue: 114, hasConfig: false },
  mem0_oss:     { group: "external", kindLabel: "in-process",            blurb: "pip install '.[mem0]'",                              hue: 282, hasConfig: true },
  ledgermind:   { group: "external", kindLabel: "local hooks/binary",    blurb: "Local hooks/binary",                                 hue: 186, hasConfig: true },
  reme:         { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 138, hasConfig: true },
  hindsight:    { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 330, hasConfig: true },
  cognee:       { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 90,  hasConfig: true },
  claude_mem:   { group: "external", kindLabel: "local worker/plugin",   blurb: "Local worker/plugin",                                hue: 18,  hasConfig: true, doc: "CLAUDE_MEM" },
  memobase:     { group: "external", kindLabel: "local service + SDK",   blurb: "pip install '.[memobase]'",                          hue: 234, hasConfig: true },
  honcho:       { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 162, hasConfig: true },
  letta:        { group: "external", kindLabel: "local service",         blurb: "Local service",                                      hue: 258, hasConfig: true },
  supermemory:  { group: "external", kindLabel: "local server/plugin",   blurb: "Local server/plugin",                                hue: 66,  hasConfig: true, doc: "SUPERMEMORY" },
  graphiti:     { group: "external", kindLabel: "local service",         blurb: "pip install '.[graphiti]'",                          hue: 306, hasConfig: true, doc: "GRAPHITI" },
  langmem:      { group: "external", kindLabel: "in-process",            blurb: "pip install '.[langmem]'",                           hue: 354, hasConfig: true, doc: "LANGMEM" },
};
for (const arm of Object.keys(ARM_META)) {
  const m = ARM_META[arm];
  m.shape = m.group === "built-in" ? "diamond-hatched" : "circle";
}
/* Pareto label nudges for the dense top cluster (dx/dy in px from the point). */
const PT_LABEL_OFFSET = {
  claude_mem: { dx: 12, dy: -13 },
  ledgermind: { dx: 12, dy: 17 },
  langmem: { dx: 12, dy: 18 },
  honcho: { dx: 12, dy: -12 },
  hindsight: { dx: -12, dy: 5 },
};
const FALLBACK_META = { group: "external", kindLabel: "external", blurb: "", hue: 0, hasConfig: false, shape: "circle" };
function meta(arm) { return ARM_META[arm] || FALLBACK_META; }
function isBuiltin(arm) { return meta(arm).group === "built-in"; }
function markerClass(arm) { return isBuiltin(arm) ? "marker marker-builtin" : "marker marker-ext"; }

const state = {
  data: null,
  perf: "judged",        // judged | manual
  costMode: "run",       // run | field
  paretoAcc: "judged",   // judged | manual
  paretoCost: "run",     // run | field
  filter: "all",         // all | built-in | external
  sortKey: "rank",
  sortDir: 1,
  expanded: new Set(),
};

/* ---------- formatting ---------- */
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function fmt1(v) { return v == null ? "—" : Number(v).toFixed(1); }
function fmtPct(frac) { return frac == null ? "—" : (Number(frac) * 100).toFixed(2) + "%"; }
function fmtMoney(v) { return v == null ? "n/a" : "$" + Number(v).toFixed(4); }
function fmtPerField(v) {
  if (v == null) return "n/a";
  let s = Number(v).toFixed(6).replace(/0+$/, "").replace(/\.$/, ".0");
  return "$" + s;
}
function fmtSigned(v) {
  if (v == null) return "—";
  const s = (v > 0 ? "+" : "") + Number(v).toFixed(1);
  return s.replace("-", "−");
}
function fmtRange(lo, hi, money) {
  const f = money ? fmtMoney : (x) => String(x);
  return esc(f(lo)) + " – " + esc(f(hi));
}
function corpusShort(v) {
  const m = /v(\d+)$/.exec(String(v || ""));
  return m ? "v" + m[1] : String(v || "");
}
function tickLabel(v) {
  if (v >= 1) return "$" + String(Math.round(v));
  const k = Math.round(-Math.log10(v));
  return "$0." + "0".repeat(Math.max(0, k - 1)) + "1";
}

/* ---------- tooltip ---------- */
const tooltipEl = document.getElementById("tooltip");
let tipTarget = null;
function tipHtml(arm, text) {
  return '<div class="tip-head"><span class="' + markerClass(arm) + '" style="--h:' + meta(arm).hue + '" aria-hidden="true"></span>' +
    esc(arm) + "</div>" + esc(text).replace(/\n/g, "<br>");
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

/* ---------- hero / footer / method versions ---------- */
function renderHero(d) {
  document.getElementById("hero-badge").textContent = "v" + d.benchmark_version + " · " + d.dataset_revision;
  document.getElementById("masthead-meta").textContent =
    "Benchmark " + d.benchmark_version + " · " + String(d.dataset_revision).toUpperCase();
  document.getElementById("sp-arms").textContent = String(d.arms_total);
  document.getElementById("sp-repeats").textContent = String(d.repeats_per_arm);
  document.getElementById("sp-probes").textContent = String(d.probes_total);
  document.getElementById("sp-fields").textContent = String(d.fields_total);
  document.getElementById("sp-protocol").textContent = "v" + d.protocol_version;
  document.getElementById("sp-rubric").textContent = "v" + d.rubric_version;
  document.getElementById("sp-corpus").textContent = corpusShort(d.corpus_version);
  document.getElementById("sp-benchmark").textContent = String(d.benchmark_version);
  document.getElementById("sp-generated").textContent = String(d.generated_at);
  document.getElementById("sp-revision").textContent = String(d.dataset_revision);
  document.getElementById("sp-dataset").textContent = String(d.dataset);
  document.getElementById("hero-snapshot-line").textContent =
    "Snapshot generated " + d.generated_at + " from " + d.dataset + " @ " + d.dataset_revision +
    ". Source of truth is the dataset, not this page.";
  document.getElementById("footer-meta").innerHTML =
    "MemROI benchmark " + esc(d.benchmark_version) + " · dataset revision " + esc(d.dataset_revision) +
    " · snapshot " + esc(d.generated_at) +
    " · Space code Apache-2.0 · data CC BY 4.0 · source: <code>spaces/leaderboard/</code> in the GitHub repo";
  document.querySelectorAll(".js-protocol").forEach((el) => { el.textContent = "v" + d.protocol_version; });
  document.querySelectorAll(".js-rubric").forEach((el) => { el.textContent = "v" + d.rubric_version; });
  document.querySelectorAll(".js-corpus").forEach((el) => { el.textContent = corpusShort(d.corpus_version); });
  const cAll = d.arms.length, cB = d.arms.filter((a) => isBuiltin(a.arm)).length;
  document.getElementById("count-all").textContent = String(cAll);
  document.getElementById("count-builtin").textContent = String(cB);
  document.getElementById("count-external").textContent = String(cAll - cB);
}

/* ---------- performance bars ---------- */
function renderPerfBars(d) {
  const wrap = document.getElementById("perf-bars");
  const judged = state.perf === "judged";
  const key = judged ? "judged_fields_correct_mean" : "manual_fields_correct_mean";
  const accKey = judged ? "judged_field_accuracy" : "manual_field_accuracy";
  const total = d.fields_total || 110;
  const rows = [...d.arms].sort((a, b) => (b[key] - a[key]) || (a.rank - b.rank));
  wrap.innerHTML = rows.map((a) => {
    const m = meta(a.arm), v = a[key];
    const tip = (judged
      ? "Judged fields (mean): " + fmt1(v) + " / " + total + "\nAccuracy: " + fmtPct(a[accKey]) +
        "\nRange: " + (judged ? a.judged_fields_correct_min + "–" + a.judged_fields_correct_max : "") +
        "\nCost per run: " + fmtMoney(a.cost_usd_mean) + " · Rank " + a.rank
      : "Manual fields (mean): " + fmt1(v) + " / " + total + "\nAccuracy: " + fmtPct(a[accKey]) +
        "\nΔ manual−judged: " + fmtSigned(a.manual_delta_fields_mean) +
        "\nJudged (headline): " + fmt1(a.judged_fields_correct_mean) + " · Rank " + a.rank);
    const delta = judged ? "" : ' <span class="delta">Δ ' + esc(fmtSigned(a.manual_delta_fields_mean)) + "</span>";
    return '<div class="bar-row" tabindex="0" role="img" data-arm="' + esc(a.arm) + '" data-tip="' + esc(tip) + '"' +
      ' aria-label="' + esc(a.arm + ": " + fmt1(v) + " of " + total + " fields") + '">' +
      '<span class="bar-label" title="' + esc(a.arm) + '">' + esc(a.arm) + "</span>" +
      '<span class="bar-track"><span class="bar-fill arm-fill' + (isBuiltin(a.arm) ? " hatch" : "") +
      '" style="--h:' + m.hue + ";width:" + Math.max(0.8, (v / total) * 100).toFixed(2) + '%"></span></span>' +
      '<span class="bar-value">' + esc(fmt1(v)) + " · " + esc(fmtPct(a[accKey])) + delta + "</span></div>";
  }).join("");
}

/* ---------- cost bars (log scale) ---------- */
function logDomain(values) {
  const logs = values.filter((v) => v != null && v > 0).map((v) => Math.log10(v));
  let lo = Math.min(...logs), hi = Math.max(...logs);
  const pad = Math.max(0.05, (hi - lo) * 0.07);
  lo -= pad; hi += pad;
  if (hi - lo < 0.2) { hi += 0.1; lo -= 0.1; }
  return [lo, hi];
}
function renderCostBars(d) {
  const wrap = document.getElementById("cost-bars");
  const ticksEl = document.getElementById("cost-ticks");
  const perField = state.costMode === "field";
  const key = perField ? "cost_per_correct_field_usd" : "cost_usd_mean";
  const valid = d.arms.filter((a) => a[key] != null);
  const na = d.arms.filter((a) => a[key] == null);
  const rows = [...valid].sort((a, b) => (a[key] - b[key]) || (a.rank - b.rank)).concat(na);
  const [lo, hi] = logDomain(rows.map((a) => a[key]));
  const pctOf = (v) => ((Math.log10(v) - lo) / (hi - lo)) * 100;
  wrap.innerHTML = rows.map((a) => {
    const m = meta(a.arm), v = a[key];
    let valueText, fill, tip;
    if (v == null) {
      valueText = a.judged_fields_correct_mean === 0 ? "n/a (0 correct fields)" : "n/a";
      fill = '<span class="bar-fill arm-na hatch" style="--h:' + m.hue + ';width:100%"></span>';
      tip = (perField ? "Cost per correct field: n/a (0 correct fields)" : "Cost: n/a") +
        "\nCost per run: " + fmtMoney(a.cost_usd_mean) + "\nRank " + a.rank;
    } else {
      valueText = perField ? fmtPerField(v) : fmtMoney(v);
      fill = '<span class="bar-fill arm-fill' + (isBuiltin(a.arm) ? " hatch" : "") +
        '" style="--h:' + m.hue + ";width:" + Math.max(1.5, pctOf(v)).toFixed(2) + '%"></span>';
      tip = (perField ? "Cost per correct field: " : "Cost per run: ") + valueText +
        "\nRange: " + fmtMoney(a.cost_usd_min) + " – " + fmtMoney(a.cost_usd_max) +
        (perField ? "\nCost per run: " + fmtMoney(a.cost_usd_mean) : "") +
        "\nRank " + a.rank;
    }
    return '<div class="bar-row" tabindex="0" role="img" data-arm="' + esc(a.arm) + '" data-tip="' + esc(tip) + '"' +
      ' aria-label="' + esc(a.arm + ": " + valueText) + '">' +
      '<span class="bar-label" title="' + esc(a.arm) + '">' + esc(a.arm) + "</span>" +
      '<span class="bar-track">' + fill + "</span>" +
      '<span class="bar-value">' + esc(valueText) + "</span></div>";
  }).join("");
  let ticks = "";
  for (let k = Math.ceil(lo); k <= Math.floor(hi); k++) {
    const v = Math.pow(10, k);
    ticks += '<span class="tick" style="left:' + pctOf(v).toFixed(2) + '%">' + esc(tickLabel(v)) + "</span>";
  }
  ticksEl.innerHTML = '<div class="cost-ticks-row"><span></span><div class="cost-ticks-track">' + ticks + "</div><span></span></div>";
}

/* ---------- Pareto ---------- */
function paretoFront(points) {
  return points.filter((p) => !points.some((q) => q !== p && q.x <= p.x && q.y >= p.y && (q.x < p.x || q.y > p.y)))
    .sort((a, b) => a.x - b.x);
}
function renderPareto(d) {
  const wrap = document.getElementById("pareto-chart");
  const note = document.getElementById("pareto-note");
  const byManual = state.paretoAcc === "manual";
  const perField = state.paretoCost === "field";
  const accKey = byManual ? "manual_fields_correct_mean" : "judged_fields_correct_mean";
  const accPctKey = byManual ? "manual_field_accuracy" : "judged_field_accuracy";
  const costKey = perField ? "cost_per_correct_field_usd" : "cost_usd_mean";
  const total = d.fields_total || 110;
  const points = [], excluded = [];
  for (const a of d.arms) {
    if (a[costKey] == null) { excluded.push(a.arm); continue; }
    points.push({ arm: a.arm, x: a[costKey], y: a[accKey], acc: a[accPctKey], rank: a.rank, raw: a });
  }
  const front = paretoFront(points);
  const [lo, hi] = logDomain(points.map((p) => p.x));
  const W = 760, H = 440, mg = { l: 58, r: 20, t: 18, b: 54 };
  const iw = W - mg.l - mg.r, ih = H - mg.t - mg.b;
  const X = (v) => mg.l + ((Math.log10(v) - lo) / (hi - lo)) * iw;
  const Y = (v) => mg.t + ih - (v / total) * ih;
  let s = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Pareto frontier: ' +
    esc((byManual ? "manual" : "judged") + " accuracy vs " + (perField ? "cost per correct field" : "cost per run")) + '">';
  s += '<defs><pattern id="hatchPat" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">' +
    '<rect width="2.4" height="6" fill="rgba(255,255,255,.38)"/></pattern></defs>';
  for (const gy of [0, 25, 50, 75, 100, total]) {
    if (gy > total) continue;
    s += '<line class="gridline" x1="' + mg.l + '" y1="' + Y(gy).toFixed(1) + '" x2="' + (W - mg.r) + '" y2="' + Y(gy).toFixed(1) + '"/>' +
      '<text class="axis-label" x="' + (mg.l - 8) + '" y="' + (Y(gy) + 4).toFixed(1) + '" text-anchor="end">' + gy + "</text>";
  }
  let xticks = "";
  for (let k = Math.ceil(lo); k <= Math.floor(hi); k++) {
    const v = Math.pow(10, k), x = X(v);
    xticks += '<text class="axis-label" x="' + x.toFixed(1) + '" y="' + (H - mg.b + 18) + '" text-anchor="middle">' + esc(tickLabel(v)) + "</text>" +
      '<line class="gridline" x1="' + x.toFixed(1) + '" y1="' + mg.t + '" x2="' + x.toFixed(1) + '" y2="' + (mg.t + ih) + '"/>';
  }
  s += xticks;
  s += '<text class="axis-title" x="' + (mg.l + iw / 2) + '" y="' + (H - 8) + '" text-anchor="middle">' +
    (perField ? "Cost USD per correct field (log scale)" : "Cost USD per run (log scale)") + "</text>";
  s += '<text class="axis-title" transform="rotate(-90 18 ' + (mg.t + ih / 2) + ')" x="18" y="' + (mg.t + ih / 2) +
    '" text-anchor="middle">Correct fields, mean / ' + total + " (" + (byManual ? "manual" : "judged") + ")</text>";
  for (let i = 1; i < front.length; i++) {
    const p0 = front[i - 1], p1 = front[i];
    s += '<path d="M ' + X(p0.x).toFixed(1) + " " + Y(p0.y).toFixed(1) + " H " + X(p1.x).toFixed(1) +
      " V " + Y(p1.y).toFixed(1) + '" fill="none" stroke-width="3" stroke-linejoin="round" class="svg-stroke" style="--h:' + meta(p1.arm).hue + '"/>';
  }
  for (const p of points) {
    const x = X(p.x), y = Y(p.y), m = meta(p.arm);
    const tip = (byManual ? "Manual accuracy: " : "Judged accuracy: ") + fmt1(p.y) + " / " + total + " (" + fmtPct(p.acc) + ")\n" +
      (perField ? "Cost per correct field: " : "Cost per run: ") + (perField ? fmtPerField(p.x) : fmtMoney(p.x)) +
      "\nRank " + p.rank + " · " + m.group;
    const label = p.arm + ": " + fmt1(p.y) + " fields at " + (perField ? fmtPerField(p.x) : fmtMoney(p.x)) + ", rank " + p.rank;
    const flip = x > W - 180;
    const off = PT_LABEL_OFFSET[p.arm];
    const lx = off ? x + off.dx : (flip ? x - 12 : x + 12);
    const ly = y + (off ? off.dy : -9);
    const anch = off ? (off.dx < 0 ? "end" : "start") : (flip ? "end" : "start");
    s += '<g class="pt" tabindex="0" role="img" aria-label="' + esc(label) + '" data-arm="' + esc(p.arm) +
      '" data-tip="' + esc(tip) + '" style="--h:' + m.hue + '">';
    s += '<circle class="focus-ring" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="15"/>';
    if (isBuiltin(p.arm)) {
      s += '<circle class="svg-stroke" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="11" fill="none" stroke-width="1.6" opacity=".85"/>';
      const pts = x.toFixed(1) + "," + (y - 8).toFixed(1) + " " + (x + 8).toFixed(1) + "," + y.toFixed(1) + " " +
        x.toFixed(1) + "," + (y + 8).toFixed(1) + " " + (x - 8).toFixed(1) + "," + y.toFixed(1);
      s += '<polygon class="svg-fill" points="' + pts + '" style="stroke:var(--surface);stroke-width:1.2"/>' +
        '<polygon points="' + pts + '" fill="url(#hatchPat)"/>';
    } else {
      s += '<circle class="svg-fill" cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="6.5" style="stroke:var(--surface);stroke-width:1.5"/>';
    }
    s += '<text class="pt-label" x="' + lx.toFixed(1) + '" y="' + ly.toFixed(1) +
      '" text-anchor="' + anch + '">' + esc(p.arm) + "</text></g>";
  }
  s += "</svg>";
  wrap.innerHTML = s;
  /* legend swatch stays flat accent (CSS); segments themselves carry arm hues */
  let noteText = "Pareto frontier: " + front.map((p) => p.arm).join(" → ") +
    " · " + points.length + " arms plotted.";
  if (excluded.length) noteText += " " + excluded.join(", ") + " excluded: cost per correct field is n/a.";
  note.textContent = noteText;
}

/* ---------- table ---------- */
const SORT_KEYS = {
  rank: (a) => a.rank,
  arm: (a) => a.arm,
  judged: (a) => a.judged_fields_correct_mean,
  manual: (a) => a.manual_fields_correct_mean,
  probes: (a) => a.judged_probes_passed_mean,
  upgrades: (a) => a.judge_upgraded_mean,
  cost: (a) => a.cost_usd_mean,
  memorycost: (a) => a.memory_cost_usd_mean,
  perfield: (a) => a.cost_per_correct_field_usd,
};
function sortArms(arms) {
  const get = SORT_KEYS[state.sortKey], dir = state.sortDir;
  return [...arms].sort((a, b) => {
    const va = get(a), vb = get(b);
    if (va == null && vb == null) return a.rank - b.rank;
    if (va == null) return 1;
    if (vb == null) return -1;
    let c = typeof va === "string" ? va.localeCompare(vb) : va - vb;
    if (c === 0) c = a.rank - b.rank;
    return c * dir;
  });
}
function detailHtml(a, d) {
  const m = meta(a.arm), total = d.fields_total || 110, probes = d.probes_total || 24;
  const mem = a.memory_cost_usd_per_repeat || [];
  const memStatus = (a.memory_cost_status || []).join(", ");
  let cards = "";
  for (let i = 0; i < a.repeats; i++) {
    const j = a.judged_fields_correct_per_repeat[i], man = a.manual_fields_correct_per_repeat[i];
    cards += '<div class="repeat-card"><strong>Repeat ' + (i + 1) + "</strong>" +
      '<div class="sub">Judged ' + esc(fmt1(j)) + '</div><div class="mini-track"><div class="mini-fill" style="width:' +
      ((j / total) * 100).toFixed(1) + '%"></div></div>' +
      '<div class="sub">Manual ' + esc(fmt1(man)) + '</div><div class="mini-track"><div class="mini-fill mini-fill-manual" style="width:' +
      ((man / total) * 100).toFixed(1) + '%"></div></div>' +
      '<div>Probes judged/manual: ' + esc(a.judged_probes_passed_per_repeat[i]) + " / " + esc(a.manual_probes_passed_per_repeat[i]) +
      ' <span class="sub">of ' + probes + " probes</span></div>" +
      "<div>Cost: " + esc(fmtMoney(a.cost_usd_per_repeat[i])) + "</div>" +
      "<div>Memory cost: " + (mem[i] == null ? "—" : esc(fmtMoney(mem[i]))) + "</div></div>";
  }
  let links = "";
  if (m.doc) links += '<a href="' + GH + "/blob/main/docs/" + esc(m.doc) + '.md" target="_blank" rel="noopener">docs/' + esc(m.doc) + ".md ↗</a>";
  if (m.hasConfig) links += '<a href="' + GH + "/blob/main/configs/" + esc(a.arm) + '.json" target="_blank" rel="noopener">configs/' + esc(a.arm) + ".json ↗</a>";
  return '<div class="detail-card">' +
    '<h4><span class="' + markerClass(a.arm) + '" style="--h:' + m.hue + '" aria-hidden="true"></span>' +
    '<span class="arm-id">' + esc(a.arm) + "</span>" +
    '<span class="arm-badge" style="--h:' + m.hue + '">' + esc(m.group) + " · " + esc(m.kindLabel) + "</span></h4>" +
    '<p class="small" style="margin:0">' + esc(m.blurb) + " · Rank " + a.rank + " · " + esc(memStatus) + "</p>" +
    '<div class="repeats">' + cards + "</div>" +
    '<p style="margin:12px 0 0">Δ manual−judged (mean): <strong>' + esc(fmtSigned(a.manual_delta_fields_mean)) + " fields</strong></p>" +
    (links ? '<div class="detail-links">' + links + "</div>" : "") +
    "</div>";
}
function renderTable(d) {
  const tbody = document.getElementById("board-body");
  let arms = d.arms;
  if (state.filter !== "all") arms = arms.filter((a) => meta(a.arm).group === state.filter);
  arms = sortArms(arms);
  document.getElementById("board-count").textContent =
    "Showing " + arms.length + " of " + d.arms.length + " arms" +
    (state.filter === "all" ? "" : " (" + state.filter + ")") +
    " · sorted by " + state.sortKey + (state.sortDir === 1 ? " ascending" : " descending") + ".";
  tbody.innerHTML = arms.map((a) => {
    const m = meta(a.arm);
    const memText = a.memory_cost_usd_mean == null ? "—" : fmtMoney(a.memory_cost_usd_mean);
    const expanded = state.expanded.has(a.arm);
    let row = '<tr class="arm-row" style="--h:' + m.hue + '">' +
      '<td class="mono">' + a.rank + "</td>" +
      '<td><div class="arm-cell">' +
      '<button type="button" class="expand-btn" data-expand="' + esc(a.arm) + '" aria-expanded="' + expanded +
      '" aria-label="' + (expanded ? "Hide" : "Show") + " details for " + esc(a.arm) + '">' +
      '<span class="' + markerClass(a.arm) + '" style="--h:' + m.hue + '" aria-hidden="true"></span>' +
      '<span class="arm-id">' + esc(a.arm) + '</span><span aria-hidden="true">' + (expanded ? "▾" : "▸") + "</span></button>" +
      '<span class="arm-badge">' + esc(m.group) + " · " + esc(m.kindLabel) + "</span></div></td>" +
      "<td><span class=\"num-main\">" + esc(fmt1(a.judged_fields_correct_mean)) + " · " + esc(fmtPct(a.judged_field_accuracy)) +
      '</span><span class="sub">' + esc(a.judged_fields_correct_min) + " – " + esc(a.judged_fields_correct_max) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmt1(a.manual_fields_correct_mean)) + " · " + esc(fmtPct(a.manual_field_accuracy)) +
      '</span><span class="sub">Δ ' + esc(fmtSigned(a.manual_delta_fields_mean)) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmt1(a.judged_probes_passed_mean)) +
      '</span><span class="sub">of ' + esc(d.probes_total) + " probes</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmt1(a.judge_upgraded_mean)) +
      '</span><span class="sub">literal ' + esc(fmt1(a.literal_fields_correct_mean)) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmtMoney(a.cost_usd_mean)) +
      '</span><span class="sub">' + esc(fmtMoney(a.cost_usd_min)) + " – " + esc(fmtMoney(a.cost_usd_max)) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(memText) +
      '</span><span class="sub">' + esc((a.memory_cost_status || []).join(", ")) + "</span></td>" +
      "<td><span class=\"num-main\">" + esc(fmtPerField(a.cost_per_correct_field_usd)) + "</span></td></tr>";
    if (expanded) {
      row += '<tr class="detail-row" style="--h:' + m.hue + '" id="detail-' + esc(a.arm) + '"><td colspan="9">' +
        detailHtml(a, d) + "</td></tr>";
    }
    return row;
  }).join("");
}
function updateSortHeaders() {
  document.querySelectorAll("#board-table thead th[data-sort]").forEach((th) => {
    const active = th.getAttribute("data-sort") === state.sortKey;
    if (active) th.setAttribute("aria-sort", state.sortDir === 1 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
    const arrow = th.querySelector(".sort-arrow");
    if (arrow) arrow.textContent = active ? (state.sortDir === 1 ? "▲" : "▼") : "";
  });
}

/* ---------- manual audit ---------- */
function renderAudit(d) {
  const bar = (d.manual_audit && d.manual_audit.score) || {};
  const scope = (d.manual_audit && d.manual_audit.scope) || "";
  const mScope = /(\d+) judge upgrades \+ (\d+) judge refusals/.exec(scope);
  const cardsEl = document.getElementById("audit-cards");
  const cards = [
    { v: fmtPct(bar.agreement), l: "Agreement with manual review", c: "" },
    { v: bar.cohen_kappa == null ? "—" : Number(bar.cohen_kappa).toFixed(4), l: "Cohen's κ", c: "" },
    { v: fmtPct(bar.upgrade_precision), l: "Upgrade precision (judge upgrades that hold up)", c: "good" },
    {
      v: bar.labeled == null ? "—" : String(bar.labeled),
      l: mScope ? "Labeled rows (" + mScope[1] + " upgrades + " + mScope[2] + " refusals)" : "Labeled judge rows",
      c: "",
    },
  ];
  cardsEl.innerHTML = cards.map((c) =>
    '<article class="card stat-card"><div class="stat-value ' + c.c + '">' + esc(c.v) +
    '</div><div class="stat-label">' + esc(c.l) + "</div></article>").join("");
  const cf = bar.confusion || {};
  const cell = (v) => '<td>' + esc(v == null ? "—" : v) + "</td>";
  const bad = cf.human_incorrect__judge_correct;
  document.getElementById("confusion-body").innerHTML =
    '<tr><th scope="row">Manual: correct</th>' + cell(cf.human_correct__judge_correct) + cell(cf.human_correct__judge_incorrect) + "</tr>" +
    '<tr><th scope="row">Manual: incorrect</th><td' + (bad ? ' style="color:var(--warn)" title="Judge upgraded a field the review rejects"' : "") +
    ">" + esc(bad == null ? "—" : bad) + "</td>" + cell(cf.human_incorrect__judge_incorrect) + "</tr>";
  const ma = d.manual_audit || {};
  document.getElementById("audit-note").textContent =
    "Reviewer: " + (ma.reviewer || "—") + " · reviewed " + (ma.reviewed_at || "—") + ". Scope: " + scope;
}

/* ---------- controls ---------- */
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
  wireSegmented("perf", (v) => { state.perf = v; if (state.data) renderPerfBars(state.data); });
  wireSegmented("costmode", (v) => { state.costMode = v; if (state.data) renderCostBars(state.data); });
  wireSegmented("pareto-acc", (v) => { state.paretoAcc = v; if (state.data) renderPareto(state.data); });
  wireSegmented("pareto-cost", (v) => { state.paretoCost = v; if (state.data) renderPareto(state.data); });
  wireSegmented("filter", (v) => { state.filter = v; if (state.data) renderTable(state.data); });
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("memroi-theme", next); } catch (e) { /* storage unavailable */ }
    syncThemeBtn();
  });
  syncThemeBtn();
  document.querySelectorAll("[data-sortbtn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sortbtn");
      if (state.sortKey === key) state.sortDir = state.sortDir === 1 ? -1 : 1;
      else { state.sortKey = key; state.sortDir = 1; }
      updateSortHeaders();
      if (state.data) renderTable(state.data);
    });
  });
  document.getElementById("board-body").addEventListener("click", (e) => {
    const btn = e.target.closest ? e.target.closest("[data-expand]") : null;
    if (!btn || !state.data) return;
    const arm = btn.getAttribute("data-expand");
    if (state.expanded.has(arm)) state.expanded.delete(arm); else state.expanded.add(arm);
    renderTable(state.data);
    const again = document.querySelector('[data-expand="' + arm + '"]');
    if (again) again.focus();
  });
}

/* ---------- init ---------- */
/* Flat 15-segment color bar under the masthead: one segment per arm,
   hues from ARM_META, ordered by headline rank (decorative). */
const ARM_RANK_ORDER = ["raw_history", "claude_mem", "ledgermind", "langmem", "honcho",
  "hindsight", "reme", "graphiti", "sqlite_fts5", "mem0_oss", "cognee", "letta",
  "supermemory", "memobase", "no_memory"];
document.getElementById("colorbar").innerHTML = ARM_RANK_ORDER.map(
  (arm) => '<span class="cb-seg" style="--h:' + meta(arm).hue + '"></span>').join("");
initControls();
updateSortHeaders();
fetch("data/leaderboard.json")
  .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
  .then((d) => {
    state.data = d;
    renderHero(d);
    renderPerfBars(d);
    renderCostBars(d);
    renderPareto(d);
    renderTable(d);
    renderAudit(d);
  })
  .catch(() => {
    document.getElementById("load-error").hidden = false;
    document.getElementById("sp-generated").textContent = "load failed — see dataset";
  });
