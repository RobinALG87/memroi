(function () {
"use strict";
/* MemROI Leaderboard details page: renders the snapshot specification
   (data/leaderboard.json) and the raw simulated-cost table from
   data/leaderboard.json, data/field-outcomes.json and data/cost-simulated.json
   using the pure model in assets/model.js (window.MemROIModel) at the saved
   λ and w (defaults λ=10, w=0.5 from localStorage). Method and data links are
   static; the raw table and dynamic metadata need JavaScript. */

const MODEL = window.MemROIModel;
const LAMBDA_STORAGE_KEY = "memroi-index-lambda";
const LEGACY_LAMBDA_STORAGE_KEY = "memroi-roi-lambda";

/* ---------- storage contract (mirrors the main page) ---------- */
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

/* ---------- theme / masthead height ---------- */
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
function updateMastheadHeight() {
  const mast = document.querySelector(".masthead");
  if (!mast) return;
  document.documentElement.style.setProperty("--masthead-height", mast.getBoundingClientRect().height.toFixed(2) + "px");
}
function initTheme() {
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
}
function fillIndexSpans() {
  const lam = storedLambda();
  const w = storedW();
  document.querySelectorAll(".js-index-lambda").forEach((el) => { el.textContent = fmtLambda(lam); });
  document.querySelectorAll(".js-index-w").forEach((el) => { el.textContent = Number(w).toFixed(2); });
  document.querySelectorAll(".js-index-t").forEach((el) => { el.textContent = fmtT(lam); });
}

/* ---------- spec sheet ---------- */
function renderDetailsSpec(d) {
  const setText = (id, text) => { const el = document.getElementById(id); if (el) el.textContent = text; };
  setText("sp-arms", String(d.arms_total));
  setText("sp-repeats", String(d.repeats_per_arm));
  setText("sp-fields", String(d.fields_total));
  setText("sp-protocol", "v" + d.protocol_version);
  setText("sp-rubric", "v" + d.rubric_version);
  setText("sp-corpus", corpusShort(d.corpus_version));
  setText("sp-benchmark", String(d.benchmark_version));
  setText("sp-generated", String(d.generated_at));
  setText("sp-revision", String(d.dataset_revision));
  setText("sp-dataset", MODEL.canonicalDataset(d.dataset));
  setText("masthead-meta", "Benchmark " + d.benchmark_version + " · " + String(d.dataset_revision).toUpperCase());
  setText("details-snapshot-line",
    "Snapshot generated " + d.generated_at + " from " + MODEL.CANONICAL_DATASET + " @ " + d.dataset_revision +
    " · simulated empty-cache prices, judge excluded.");
  document.querySelectorAll(".js-protocol").forEach((el) => { el.textContent = "v" + d.protocol_version; });
  document.querySelectorAll(".js-rubric").forEach((el) => { el.textContent = "v" + d.rubric_version; });
  document.querySelectorAll(".js-corpus").forEach((el) => { el.textContent = corpusShort(d.corpus_version); });
}

/* ---------- raw table ---------- */
function renderIndexRaw(idx) {
  const rawBody = document.getElementById("index-raw-body");
  if (!rawBody) return;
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
function ensureRawHiddenOnError() {
  const body = document.getElementById("index-raw-body");
  if (body) body.innerHTML = "";
  const raw = document.getElementById("index-raw");
  if (raw) {
    raw.open = false;
    raw.hidden = true;
  }
}

/* ---------- notices / hash ---------- */
function showNotice(id, shown) {
  const el = document.getElementById(id);
  if (el) el.hidden = !shown;
}
function showLoadError() { showNotice("details-load-error", true); }
function showOutcomesError() { showNotice("details-outcomes-error", true); }
function showSimulatedError() { showNotice("details-cost-simulated-error", true); }
function realignHashTarget() {
  const id = (location.hash || "").replace(/^#/, "");
  if (["method", "data"].indexOf(id) === -1) return;
  const target = document.getElementById(id);
  if (!target) return;
  requestAnimationFrame(() => {
    updateMastheadHeight();
    target.scrollIntoView({ block: "start" });
  });
}

/* ---------- fetch / validation / calculation ---------- */
function fetchJson(url, source) {
  return fetch(url)
    .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
    .catch((e) => { e.source = source; throw e; });
}
function baselineCheck(sim) {
  const raw = sim && Array.isArray(sim.arms) ? sim.arms.find((a) => a.arm === "raw_history") : null;
  if (!raw || !(Number(raw.agent_usd_mean) > 0)) {
    throw new Error("cost-simulated: raw_history.agent_usd_mean must be > 0");
  }
}

function initPage() {
  updateMastheadHeight();
  initTheme();
  fillIndexSpans();
  window.addEventListener("resize", updateMastheadHeight);
  window.addEventListener("load", updateMastheadHeight);
  if (typeof ResizeObserver !== "undefined") {
    try {
      const mast = document.querySelector(".masthead");
      if (mast) {
        const observer = new ResizeObserver(updateMastheadHeight);
        observer.observe(mast);
      }
    } catch (e) { /* observer unavailable */ }
  }
  if (!MODEL) {
    ensureRawHiddenOnError();
    showLoadError();
    return;
  }
  Promise.allSettled([
    fetchJson("data/leaderboard.json", "leaderboard"),
    fetchJson("data/field-outcomes.json", "outcomes"),
    fetchJson("data/cost-simulated.json", "simulated"),
  ]).then((results) => {
    const [lbRes, foRes, simRes] = results;
    if (lbRes.status !== "fulfilled") {
      ensureRawHiddenOnError();
      showLoadError();
      return;
    }
    const d = lbRes.value;
    try { renderDetailsSpec(d); } catch (e) { /* keep static spec fallback */ }
    if (foRes.status !== "fulfilled") {
      ensureRawHiddenOnError();
      showOutcomesError();
      return;
    }
    let outcomes;
    try {
      outcomes = MODEL.validateOutcomes(d, foRes.value);
    } catch (e) {
      ensureRawHiddenOnError();
      showOutcomesError();
      return;
    }
    if (simRes.status !== "fulfilled") {
      ensureRawHiddenOnError();
      showSimulatedError();
      return;
    }
    let idx;
    try {
      MODEL.validateSimulated(d, simRes.value);
      baselineCheck(simRes.value);
      idx = MODEL.memroiIndex(d, outcomes, simRes.value, { lambda: storedLambda(), w: storedW() });
    } catch (e) {
      ensureRawHiddenOnError();
      showSimulatedError();
      return;
    }
    if (!idx || !idx.rows || !idx.rows.length) {
      ensureRawHiddenOnError();
      showSimulatedError();
      return;
    }
    try {
      renderIndexRaw(idx);
    } catch (e) {
      ensureRawHiddenOnError();
      showSimulatedError();
      return;
    }
    const raw = document.getElementById("index-raw");
    if (raw) raw.hidden = false;
    updateMastheadHeight();
    realignHashTarget();
  }).catch(() => {
    ensureRawHiddenOnError();
    showLoadError();
  });
}

initPage();
})();
