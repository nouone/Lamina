// src/server/web/app.js - the Lamina web app: Chat, Monitor, About. No framework, no network beyond this server.
// The Monitor tab rebuilds PR #22's dashboard idea (code-martin) on the server's own /metrics.
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "web/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
// a token count, compact: 950, 12.3k -> 12k, 5,563,865 -> 5.6M, 1.2B (k alone made "5,563,865k")
const kfmt = (n) => {
  if (n == null) return "–";
  const step = (v, unit) => `${fmt(v, v >= 10 ? 0 : 1)}${unit}`;
  return n >= 1e9 ? step(n / 1e9, "B") : n >= 1e6 ? step(n / 1e6, "M") : n >= 1000 ? step(n / 1000, "k") : fmt(n);
};
// a context size: 32768 -> "32K" (powers of two), else like kfmt
const ctxfmt = (n) => (n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));   // memory: binary GB, as Windows shows it
// a card's short name for the legend: drop the vendor and product-line prefixes ("NVIDIA GeForce RTX 4090" -> "RTX 4090")
const shortGpu = (n) => String(n || "").replace(/^(?:NVIDIA|AMD)\s+/i, "").replace(/^(?:GeForce|Radeon)\s+/i, "").trim();

const store = {
  get(k, d) { try { const v = localStorage.getItem("lamina." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("lamina." + k, JSON.stringify(v)); } catch (e) { /* private mode: in memory only */ } },
};

// ------------------------------------------------------------------ toasts
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  if (action) {
    const b = document.createElement("button");
    b.className = "st-btn st-btn--secondary";
    b.style.height = "32px";
    b.style.marginLeft = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", "Copied to clipboard", "", 1800);
}

// ------------------------------------------------------------------ theme and tabs
// the system's theme until the user picks one (only a click is saved)
function setTheme(t, save) {
  document.documentElement.dataset.theme = t;
  if (save) try { localStorage.setItem("lamina.theme", t); } catch (e) { /* ignore */ }
  $("theme-icon").setAttribute("href", `${SPRITE}#i-${t === "dark" ? "sun" : "moon"}`);
  $("dark-toggle").setAttribute("aria-checked", String(t === "dark"));
}
const flipTheme = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);
$("theme-btn").onclick = flipTheme;
$("dark-toggle").onclick = flipTheme;
setTheme(document.documentElement.dataset.theme || "light", false);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
  let saved = null;
  try { saved = localStorage.getItem("lamina.theme"); } catch (err) { /* ignore */ }
  if (!saved) setTheme(e.matches ? "dark" : "light", false);
});

let tab = "chat";
const appHeader = $("app-header");
const syncHeader = () => document.documentElement.style.setProperty(
  "--nav-glass-height", `${appHeader.offsetHeight}px`);
new ResizeObserver(syncHeader).observe(appHeader);
syncHeader();
function showTab(name) {
  tab = ["chat", "images", "monitor", "about"].includes(name) ? name : "chat";
  for (const b of document.querySelectorAll(".st-tab")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  for (const v of ["chat", "images", "monitor", "about"]) $(`view-${v}`).hidden = v !== tab;
  $("monitor-header-state").hidden = tab !== "monitor";
  document.body.dataset.tab = tab;   // (the CSS's: one loading dot on the Monitor, the pill's)
  syncHeader();
  if (tab === "images") $("img-prompt").focus();
  if (location.hash.slice(1) !== tab) history.replaceState(null, "", tab === "chat" ? location.pathname : `#${tab}`);
  if (tab === "chat") $("input").focus();
  if (tab === "monitor") loadMcp();
  if (tab === "about") loadConfig();
  if (lastMetrics) render(lastMetrics);
}
for (const b of document.querySelectorAll(".st-tab")) b.onclick = () => showTab(b.dataset.tab);
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ server access
function headers(json = false) {
  const h = {};
  const key = store.get("apikey", "");
  if (key) h.Authorization = "Bearer " + key;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
$("api-key").value = store.get("apikey", "");
$("api-key").onchange = () => { store.set("apikey", $("api-key").value.trim()); toast("success", "API key saved", "Kept in this browser only."); };

// a page left open while the server restarted with a newer build: the server's X-Lamina-Web (a hash of the web
// app's files) changes. It reloads by itself when nothing would be lost, else says so once.
let webStamp = "", webStale = false;
function checkWeb(r) {
  const s = r.headers.get("X-Lamina-Web");
  if (!s || webStale) return;
  if (!webStamp) { webStamp = s; return; }
  if (s === webStamp) return;
  webStale = true;
  if (!busy && !$("input").value.trim() && !$("img-prompt").value.trim()) location.reload();
  else toast("info", "Lamina was updated", "Reload the page for the new version.", 10000, {label: "Reload", run: () => location.reload()});
}

let health = {model: "lamina", images: false, videos: false, max_context: 0};
async function loadHealth() {
  try {
    const hr = await fetch("health");
    checkWeb(hr);
    health = await hr.json();
    $("attach-btn").title = health.videos ? "Attach a text file, a picture or a video (or drop it, or a link to one, here)"
                          : health.images ? "Attach a text file or a picture (or drop it, or a link to one, here)"
                                          : "Attach a text file (or drop it here)";
    $("chat-empty-sub").textContent = `${health.model || "No model"} runs on this PC. Nothing leaves it.`;
    $("tab-btn-images").hidden = !health.image_generation;
    if (location.hash === "#images" && health.image_generation) showTab("images");
    $("model-wrap").hidden = !health.routed;   // a routed server: the model picker
    if (health.routed) loadModels();
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// ------------------------------------------------------------------ the model picker (a routed server: /v1/models)
// one loaded at a time: a pick loads that model, the router swapping the loaded one out. The rows carry the
// profile's own facts (context, cards, vision) before the model is built.
let routedModels = [];
let modelsAt = 0;
let switchingTo = "";   // the model a pick is loading: the bar shows its dot until the router settles it
// the Monitor's switch note: the model being loaded, and why it stopped when the server died or the load failed
let switchShown = "", switchStopped = "", switchName = "", switchFade = 0;
// the Loading bar fills against the swap's usual length (the server keeps each model's last few starts and stops):
// the swap's elapsed
// seconds as the server last said them, counted on here between reads; no usual load yet: the flowing bar
let switchUsual = 0, switchSince = null, switchTick = 0;
function switchFill(done) {
  const track = $("switch-note-track"), bar = track.firstElementChild;
  const fill = switchUsual > 0 && switchSince != null;
  track.dataset.mode = fill || done ? "fill" : "flow";
  if (done) { bar.style.width = "100%"; return; }
  if (!fill) { bar.style.width = ""; return; }
  const elapsed = switchSince.el + (Date.now() - switchSince.at) / 1000;
  bar.style.width = `${(100 * Math.min(elapsed / switchUsual, 0.95)).toFixed(1)}%`;   // a long load waits near the end
}
function renderSwitch(loadingId, failed) {
  const title = (id) => { const m = routedModels.find((x) => x.id === id); return modelTitle((m && (m.name || m.id)) || id).title; };
  const dead = " ";   // a dead server: the bar stops, no words needed (the header pill says it is unreachable)
  if (metricsFailures >= 3) {   // killed or crashed: a pick's request may still be waiting, the note stops anyway
    if (switchShown || loadingId) { switchShown = switchShown || loadingId; switchStopped = switchStopped || dead; }
  } else if (loadingId && !(switchStopped && loadingId === switchingTo)) { switchShown = loadingId; switchStopped = ""; }
  else if (switchShown && !switchStopped) {
    if (failed && failed.id === switchShown) switchStopped = (failed.status && failed.status.message) || "The model could not be loaded.";
    else switchShown = "";   // loaded: the cards come back
  } else if (switchStopped && metricsFailures === 0 && routedModels.some((m) => modelState(m) === "loaded")) {
    switchShown = switchStopped = "";   // a model came up after all (the server restarted, another pick)
  }
  const row = switchShown ? routedModels.find((m) => m.id === switchShown) : null;
  // how long the swap usually takes: the server's own estimate while it runs (the stop of the model it ends and
  // this one's start), else this page's from the rows (before the router has taken the pick up)
  const leaving = routedModels.find((m) => modelState(m) === "loaded" && m.id !== switchShown);
  if (row && row.status && row.status.expected_s) switchUsual = row.status.expected_s;
  else if (!(row && modelState(row) === "loading")) switchUsual = row && row.load_s ? row.load_s + ((leaving && leaving.unload_s) || 0) : 0;
  else switchUsual = 0;
  if (row && modelState(row) === "loading" && row.status.elapsed_s != null) switchSince = {el: row.status.elapsed_s, at: Date.now()};
  else if (!switchShown || switchSince == null) switchSince = switchShown && switchUsual ? {el: 0, at: Date.now()} : null;
  const on = switchShown !== "", note = $("switch-note");
  document.body.toggleAttribute("data-switching", on);   // the cards' blur eases out by itself (a transition)
  document.body.toggleAttribute("data-switch-stopped", on && switchStopped !== "");
  clearTimeout(switchFade);
  clearInterval(switchTick);
  if (!on) {   // done: the bar fills, then the note fades out with the blur and leaves the page
    switchSince = null;
    if (!note.hidden && !note.classList.contains("is-leaving")) {
      switchFill(true);
      note.classList.add("is-leaving");
      switchFade = setTimeout(() => { note.hidden = true; }, 400);
    }
    return;
  }
  note.classList.remove("is-leaving");
  note.hidden = false;
  switchName = title(switchShown);
  // loading: the bar alone (the header pill names the model); a failed load says why, a dead server nothing
  const why = switchStopped.trim();
  $("switch-note-head").innerHTML = why ? `Could not load <b>${esc(switchName)}</b>` : "";
  $("switch-note-head").hidden = !why;
  $("switch-note-sub").textContent = why;
  $("switch-note-sub").hidden = !why;
  note.setAttribute("aria-label", why ? `Could not load ${switchName}` : `Loading ${switchName}`);
  if (!switchStopped) {
    setPill("switching", `Loading · ${switchName}`);
    switchFill(false);
    if (switchUsual > 0) switchTick = setInterval(() => switchFill(false), 250);
  }
}
function kt(n) { return n >= 1048576 ? `${+(n / 1048576).toFixed(1)}M` : n >= 1024 ? `${Math.round(n / 1024)}k` : String(n); }
async function loadModels(force) {
  if (!health.routed) return;
  const now = Date.now();
  if (!force && now - modelsAt < 1500) return;   // (one read at a time, not on every poll)
  modelsAt = now;
  try {
    const r = await fetch("v1/models", {headers: headers()});
    if (r.ok) { routedModels = (await r.json()).data || []; renderModels(); }
  } catch (e) { /* the next poll reads again */ }
}
function modelState(m) {
  const st = m.status && m.status.value;
  return st === "loaded" || st === "loading" || st === "failed" ? st : "unloaded";
}
function renderModels() {
  if (!health.routed) return;
  const cur = routedModels.find((m) => modelState(m) === "loaded");
  const shown = cur ? modelTitle(cur.name || cur.id).title : (health.model || "no model loaded");
  // a swap in flight: this page's pick, or one the router started for another client (its row says "loading")
  const loadingId = switchingTo || ((routedModels.find((m) => modelState(m) === "loading") || {}).id) || "";
  const coming = loadingId ? routedModels.find((m) => m.id === loadingId) : null;
  $("model-btn-name").textContent = loadingId
    ? modelTitle((coming && (coming.name || coming.id)) || loadingId).title : shown;
  $("model-btn").toggleAttribute("data-loading", loadingId !== "");
  renderSwitch(loadingId, routedModels.find((m) => modelState(m) === "failed"));
  $("model-btn").toggleAttribute("data-loaded", !!cur && loadingId === "");   // the title is violet only while loaded
  const rows = routedModels.map((m) => {
    const st = modelState(m), parts = modelTitle(m.name || m.id), v = m.vision && m.vision.image, facts = [
      m.context_length ? `<span>Context <b>${esc(kt(m.context_length))}</b></span>` : "",
      m.gpus ? `<span><b>${m.gpus}</b> GPU${m.gpus > 1 ? "s" : ""}</span>` : "",
      v ? `<span title="pictures">${icon("image", "st-icon st-icon--sm")}</span>` : "",
    ].filter(Boolean).join("");
    const why = st === "failed" && m.status && m.status.message ? `<div class="model-row__why">${esc(m.status.message)}</div>` : "";
    // the quant is the model file's own last segment (a typed model_name can disagree with the file)
    const q = modelTitle(m.file || "").quant || parts.quant;
    const quant = q ? ` <span class="model-row__quant">${esc(q)}</span>` : "";
    return `<div class="model-row" data-state="${st}" role="button" tabindex="0" data-model="${esc(m.id)}">` +
      `<div><div class="model-row__name">${esc(parts.title)}${quant}</div><div class="model-row__facts">${facts}</div></div>` +
      `<div style="display:flex;align-items:center;gap:8px"><span class="model-row__pick">${st === "loaded" ? "Loaded" : st === "failed" ? "Failed" : ""}</span><span class="model-row__dot" title="${esc(st)}"></span></div>${why}</div>`;
  }).join("");
  $("model-menu").innerHTML = rows || `<div class="model-row"><div class="model-row__name">No models configured</div></div>`;
  // the monitor card shows the loaded model's title (violet) with the file's quant in the pill, as before the router
  const card = $("monitor-model"), cardQ = $("monitor-quant");
  if (card) {
    const parts = cur ? modelTitle(cur.name || cur.id) : null;
    card.textContent = parts && parts.title ? parts.title : "Model";
    card.classList.toggle("is-generic", !(parts && parts.title));
    if (cardQ) {
      const q = (cur && modelTitle(cur.file || "").quant) || (parts && parts.quant) || "";
      cardQ.textContent = q;
      cardQ.hidden = !q;
    }
  }
}
async function pickModel(id) {
  const menu = $("model-menu");
  menu.hidden = true;
  $("model-btn").setAttribute("aria-expanded", "false");
  if (busy) { toast("warn", "Still writing", "Stop the answer first."); return; }
  if (switchingTo) return;   // one pick at a time: the router swaps one model at a time
  switchingTo = id;
  renderModels();
  try {
    const r = await fetch("api/switch-model", {method: "POST", headers: headers(true), body: JSON.stringify({model: id})});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || `HTTP ${r.status}`);
    await loadHealth();   // the swapped-in model's facts (context, images, videos)
    await loadModels(true);
  } catch (e) {
    // the note keeps the cards blurred and stops its bar: a dead server (no answer at all) or the load's own error
    if (switchShown) switchStopped = e instanceof TypeError ? " " : String(e.message || e);
    toast("error", "Could not switch the model", String(e.message || e), 6000);
    loadModels(true);
  } finally {
    switchingTo = "";
    renderModels();
  }
}
$("model-btn").onclick = () => {
  const menu = $("model-menu"), open = menu.hidden;
  menu.hidden = !open;
  $("model-btn").setAttribute("aria-expanded", String(open));
  if (open) loadModels(true);
};
$("model-menu").onclick = (e) => { const row = e.target.closest(".model-row[data-model]"); if (row) pickModel(row.dataset.model); };
$("model-menu").onkeydown = (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const row = e.target.closest(".model-row[data-model]");
  if (row) { e.preventDefault(); pickModel(row.dataset.model); }
};
document.addEventListener("click", (e) => {
  if (!$("model-menu").hidden && !e.composedPath().includes($("model-wrap"))) {
    $("model-menu").hidden = true;
    $("model-btn").setAttribute("aria-expanded", "false");
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("model-menu").hidden) {
    $("model-menu").hidden = true;
    $("model-btn").setAttribute("aria-expanded", "false");
  }
});

// ------------------------------------------------------------------ Monitor
let lastMetrics = null, metricsFailures = 0, keyWarned = false, mcpTick = 0;
let reqShowAll = false;
// the conversation under the pointer, in the requests table or the cache list: both lists mark it, and keep
// marking it across the once-a-second re-render (a class set on the old elements would be gone a second later)
let hotConv = "";
let renaming = "";   // the conversation whose name is being edited in the cache list
// one conversation, two spellings: a request carries its full hash, the cache card its short pill id (the
// hash's first characters, as /api/cache-delete matches them); so a prefix either way is the same conversation
const sameConv = (a, b) => a !== "" && b !== "" && (a.startsWith(b) || b.startsWith(a));
function markHot() {
  for (const li of $("cache-hashes").querySelectorAll("li[data-conversation]"))
    li.classList.toggle("pill-hot", sameConv(hotConv, li.dataset.conversation));
  for (const tr of $("req-body").querySelectorAll("tr[data-conversation]"))
    tr.classList.toggle("req-hot", sameConv(hotConv, tr.dataset.conversation));
}
let monitorUptime = "";   // "2h 12m", from the totals: the idle pill shows it
// a request that read most of a long prompt again. Under the cache's minimum (--conversation-cache-min-tokens,
// on the CACHE line) the conversation is kept out on purpose: that is "not kept", not a miss
let cacheMin = null;
// the cache list's tier marks: a chip (VRAM), a RAM stick, a disk, drawn in the tier's color by CSS
const TIER_ICON = {
  gpu: '<svg class="cache-icon cache-icon--gpu" viewBox="0 0 24 24"><rect opacity="0.12" x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg>',
  ram: '<svg class="cache-icon cache-icon--ram" viewBox="0 0 24 24"><path opacity="0.12" d="M2 8C2 6.895 2.895 6 4 6H20C21.105 6 22 6.895 22 8V15H2V8Z" fill="currentColor"></path><path d="M2 8C2 6.895 2.895 6 4 6H20C21.105 6 22 6.895 22 8V15H2V8Z" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"></path><path d="M6 9.5V11.5M10 9.5V11.5M14 9.5V11.5M18 9.5V11.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"></path><path d="M4 15V18M8 15V18M12 15V18M16 15V18M20 15V18" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"></path></svg>',
  disk: '<svg class="cache-icon cache-icon--disk" viewBox="0 0 24 24"><path opacity="0.12" d="M2 9C2 7.343 3.343 6 5 6H19C20.657 6 22 7.343 22 9V15C22 16.657 20.657 18 19 18H5C3.343 18 2 16.657 2 15V9Z" fill="currentColor"></path><path d="M2 9C2 7.343 3.343 6 5 6H19C20.657 6 22 7.343 22 9V15C22 16.657 20.657 18 19 18H5C3.343 18 2 16.657 2 15V9Z" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"></path><path d="M6 12H12.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"></path><path d="M17.5 12H17.51" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"></path></svg>',
};
const rereadMost = (r) => r.prompt_tokens >= 4096 && (r.reused || 0) / r.prompt_tokens < 0.5;
// what decided it is the conversation's length when it was last left: its previous request's prompt and answer
// (requests come newest first); with no earlier request of it in the list, this prompt's length
const belowCacheMin = (r, i, list) => {
  if (cacheMin == null) return false;
  const prev = r.conversation && list ? list.slice(i + 1).find((x) => x.conversation && sameConv(x.conversation, r.conversation)) : null;
  const size = prev ? (prev.prompt_tokens || 0) + (prev.output_tokens || 0) : r.prompt_tokens;
  return size < cacheMin;
};
const cacheMiss = (r, i, list) => rereadMost(r) && !belowCacheMin(r, i, list);
async function poll() {
  try {
    const r = await fetch(reqShowAll ? "metrics?requests=all" : "metrics", {headers: headers()});
    checkWeb(r);
    if (r.status === 401) {
      setPill("error", "API key needed");
      if (!keyWarned) { keyWarned = true; toast("warn", "API key needed", "This server needs a key: add it under About > Settings.", 6000); }
    } else if (r.ok) {
      lastMetrics = await r.json();
      metricsFailures = 0;
      render(lastMetrics);
    } else if (r.status === 503 && health.routed) {
      // a routed server between models (a swap, or none loaded yet) answers 503: it is alive, not unreachable
      metricsFailures = 0;
      if (switchShown && !switchStopped) setPill("switching", `Loading · ${switchName}`);
      else if (!switchShown) setPill("idle", "No model loaded");
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++metricsFailures === 3) { setPill("error", "Server not reachable"); renderSwitch(switchingTo, null); }
  }
  if (++mcpTick % 10 === 0 && tab === "monitor") loadMcp();       // server states change rarely: every 10 s
  if (health.routed) loadModels();   // the picker's rows (a swap can happen from any client)
  setTimeout(poll, 1000);
}

function setPill(state, text) {
  $("pill").dataset.state = state;
  $("pill-text").textContent = text;
}

function render(m) {
  const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {};
  const last = (m.requests || [])[0];
  // the header pill
  if (live.state === "reading") {
    const pct = live.prompt_total ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    setPill("reading", pct != null ? `Reading prompt · ${pct}%` : "Reading prompt");
  } else if (live.state === "generating") {
    setPill("generating", `Generating · ${fmt(live.tok_s, 1)} tok/s`);
  } else if (live.state === "error") {
    setPill("error", "Error");
  } else {
    setPill("idle", monitorUptime ? `Idle · up ${monitorUptime}` : "Idle");
  }
  if (live.state !== "error" && live.queued > 0) setPill("queued", `${live.queued} queued`);
  if (switchShown && !switchStopped) setPill("switching", `Loading · ${switchName}`);
  if (tab === "monitor") renderMonitor(live, hw, st, eng, last, m.requests || [], m.totals, m.requests_kept, m.time);
  if (tab === "about") renderAbout(eng, hw, st);
}

function memoryReading(used, total, decimals = 1) {
  if (used == null && total == null) return "–";
  return total == null ? gb(used, decimals) + " GB" : gb(used, decimals) + " / " + gb(total, 0) + " GB";
}

function withUnit(value, unit, decimals = 0) {
  return Number.isFinite(value) ? fmt(value, decimals) + unit : "–";
}

function diskRate(value) {
  return value >= 1000 ? withUnit(value / 1024, " GB/s", 2) : withUnit(value, " MB/s", 1);
}

// a figure for the hardware card: the number in ink, its unit muted and smaller in the text face, so a row of
// figures reads as numbers first (a mono "GB" or "MB/s" at full weight made the row hard to scan)
function figure(value, unit, decimals = 0) {
  return Number.isFinite(value) ? esc(fmt(value, decimals)) + '<span class="u">' + esc(unit) + '</span>' : "–";
}
function rateFigure(mb) {
  return !Number.isFinite(mb) ? "–" : mb >= 1000 ? figure(mb / 1024, "GB/s", 2) : figure(mb, "MB/s", 1);
}
function memoryFigure(used, total, decimals = 1) {
  if (!Number.isFinite(used)) return "–";
  const share = total > 0 ? " · " + fmt(100 * used / total) + "%" : "";
  return esc(gb(used, decimals)) + '<span class="u">' + (total > 0 ? "/ " + esc(gb(total, 0)) + " GB" : "GB") + esc(share) + '</span>';
}

/// "AMD Ryzen 9 9950X3D 16-Core Processor" -> "Ryzen 9 9950X3D"
const shortCpu = (n) => String(n || "").replace(/\((?:R|TM)\)/gi, "").replace(/^(?:AMD|Intel)\s+/i, "")
  .replace(/\s+(?:\d+-Core\s+)?(?:Processor|CPU)\b.*$/i, "").replace(/\s+/g, " ").trim();

// ---- what uses the RAM: an (i) beside its figure; its card from the server's own figures (the process's RAM, the
// engine's parts of it), the rest of the RAM in use being other programs' and Windows'
let memFacts = null, memOpen = null;   // memOpen: the anchor's data-mem while the card shows, pinned by a click or not
const memInfo = (kind) => '<button type="button" class="mem-info" data-mem="' + kind + '" aria-label="What uses the RAM" ' +
  'aria-describedby="mem-pop">' + icon("info", "st-icon mem-info__i") + '</button>';
function memRows() {
  const f = memFacts;
  if (!f || !Number.isFinite(f.hw.ram_used)) return "";
  const MiB = 1048576, used = f.hw.ram_used, own = f.hw.ram_lamina, eng = f.eng || {}, c = f.cache || {};
  const row = (label, bytes, cls = "") => '<div class="mem-pop__row ' + cls + '"><span>' + esc(label) + '</span><b>' +
    esc(gb(bytes)) + '<span class="u"> GB</span></b></div>';
  let html = '<div class="mem-pop__head">RAM in use<b>' + esc(gb(used)) + '<span class="u"> of ' + esc(gb(f.hw.ram_total, 0)) + ' GB</span></b></div>';
  if (Number.isFinite(own) && own > 0) {
    const parts = [];
    if (eng.arena_mib > 0) parts.push(["A copy of all experts, for the cards", eng.arena_mib * MiB]);
    if (eng.ram_experts_mib > 0) parts.push(["Experts the CPU computes", eng.ram_experts_mib * MiB]);
    if (eng.ple_ram_mib > 0) parts.push(["The model's embedding table", eng.ple_ram_mib * MiB]);
    const chats = (c.parked_bytes || 0) + (c.ckpt_ram_bytes || 0);
    if (chats > 0) parts.push(["Chat cache", chats]);
    const rest = own - parts.reduce((t, p) => t + p[1], 0);
    if (rest >= 0.05 * 1073741824) parts.push([parts.length ? "The rest of the model and buffers" : "The model and its buffers", rest]);
    html += row("Lamina", own, "mem-pop__row--lead") + parts.map(([l, b]) => row(l, b, "mem-pop__row--part")).join("");
    // Windows' own share where it says it (its compressed store holds any program's pages, Lamina's too); the
    // programs are what is left of the RAM in use
    const comp = f.hw.ram_compressed, sys = f.hw.ram_windows;
    if (Number.isFinite(comp) && Number.isFinite(sys)) {
      html += row("Other programs", Math.max(0, used - own - comp - sys), "mem-pop__row--lead");
      if (comp > 0) html += row("Compressed by Windows (any program)", comp, "mem-pop__row--lead");
      html += row("Windows and drivers", sys, "mem-pop__row--lead");
    } else html += row("Other programs and the system", Math.max(0, used - own), "mem-pop__row--lead");
  }
  return html;
}
function memShow() {
  const pop = $("mem-pop");
  const anchor = memOpen && [...document.querySelectorAll('.mem-info[data-mem="' + memOpen.kind + '"]')].find((b) => b.offsetParent);
  const html = anchor ? memRows() : "";
  if (!html) { pop.hidden = true; return; }
  pop.innerHTML = html;
  pop.hidden = false;
  const r = anchor.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
  const left = Math.max(8, Math.min(window.innerWidth - w - 8, r.left + r.width / 2 - 24));
  const below = r.bottom + 8 + h <= window.innerHeight - 8;
  pop.style.left = left + "px";
  pop.style.top = (below ? r.bottom + 8 : Math.max(8, r.top - 8 - h)) + "px";
}
function memHide() { memOpen = null; $("mem-pop").hidden = true; }
document.addEventListener("pointerover", (e) => {
  const b = e.target.closest?.(".mem-info");
  if (b && e.pointerType !== "touch" && !memOpen?.pinned) { memOpen = {kind: b.dataset.mem, pinned: false}; memShow(); }
});
document.addEventListener("pointerout", (e) => {
  const b = e.target.closest?.(".mem-info");
  if (b && !b.contains(e.relatedTarget) && memOpen && !memOpen.pinned && !b.matches(":focus-visible")) memHide();
});
document.addEventListener("focusin", (e) => {
  const b = e.target.closest?.(".mem-info");
  if (b && b.matches(":focus-visible") && !memOpen?.pinned) { memOpen = {kind: b.dataset.mem, pinned: false}; memShow(); }
});
document.addEventListener("focusout", (e) => {
  if (e.target.closest?.(".mem-info") && memOpen && !memOpen.pinned) memHide();
});
document.addEventListener("click", (e) => {
  const b = e.target.closest?.(".mem-info");
  if (b) {
    const same = memOpen?.pinned && memOpen.kind === b.dataset.mem;
    if (same) memHide(); else { memOpen = {kind: b.dataset.mem, pinned: true}; memShow(); }
  } else if (memOpen?.pinned && !e.target.closest?.("#mem-pop")) memHide();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && memOpen) memHide(); });
window.addEventListener("resize", () => { if (memOpen) memShow(); });
window.addEventListener("scroll", () => { if (memOpen) memShow(); }, true);

function renderHardware(hw, st, experts, eng, cache) {
  memFacts = {hw, eng, cache};
  $("hardware-cpu").innerHTML = figure(hw.cpu, "%");
  $("hardware-cpu").title = [st.cpu_name, st.cores && fmt(st.cores) + " cores",
    st.threads && fmt(st.threads) + " threads"].filter(Boolean).join(" · ");
  $("hardware-ram").innerHTML = memoryFigure(hw.ram_used, hw.ram_total, 0);
  $("hardware-disk").innerHTML = rateFigure(hw.disk_read_mb);
  $("hardware-disk").title = "Read " + diskRate(hw.disk_read_mb) + " · Write " + diskRate(hw.disk_write_mb);

  const gpus = hw.gpus || [];   // in the engine's order: the main GPU first
  // where a model's experts are (live.experts; null without a loaded one whose engine says it): a column, and where
  // the RAM holds the rest, its row beside the cards' - its load and RAM then stand there, not in the title too
  const cpuRow = experts?.total > 0;
  // the share leads, in the device's color; the count beside it is short ("4.5K"), whole in the tooltip
  const memoryOf = (used, total, decimals) => !Number.isFinite(used) || !(total > 0) ? memoryFigure(used, total, decimals)
    : '<span class="hw-share"><b>' + fmt(100 * used / total) + '%</b><span class="u">' + esc(gb(used, decimals)) + " / " + esc(gb(total, 0)) + ' GB</span></span>';
  const expertsOf = (count) => {
    if (!experts || !Number.isFinite(count) || !(experts.total > 0)) return "–";
    const share = 100 * count / experts.total;
    return '<span class="hw-share" title="' + fmt(count) + " of " + fmt(experts.total) + ' experts"><b>' +
      (count > 0 && share < 1 ? "&lt;1" : fmt(share)) + '%</b><span class="u">' +
      (count >= 1000 ? (count / 1000).toFixed(1) + "K" : fmt(count)) + '</span></span>';
  };
  $("gpu-table").classList.toggle("has-experts", !!experts);
  $("gpu-head-device").textContent = cpuRow ? "Device" : "GPU";
  $("gpu-head-memory").textContent = cpuRow ? "Memory" : "VRAM";
  $("hw-metric-cpu").hidden = $("hw-metric-ram").hidden = cpuRow;
  syncHwCards();   // (the column moves the width the table needs)
  const loadBar = (util) => Number.isFinite(util) ? '<span class="gpu-load"><span class="gpu-load__track"><span class="gpu-load__fill" style="width:' +
    Math.min(100, Math.max(0, util)) + '%"></span></span><span class="gpu-load__pct">' + figure(util, "%") + '</span></span>' : "–";
  const cpu = {name: esc(shortCpu(st.cpu_name) || "CPU"), title: esc($("hardware-cpu").title),
               memory: memoryOf(hw.ram_used, hw.ram_total, 0) + memInfo("cpu"), load: loadBar(hw.cpu),
               // under 5%, a quiet "<5%" (the count in its tooltip): a few the cards dropped wait in RAM until a chat
               // picks one, which the next step moves to a card, so their count would only come and go
               experts: experts?.total > 0 && (experts.cpu || 0) < 0.05 * experts.total
                 ? '<span class="muted" title="' + fmt(experts.cpu || 0) + " of " + fmt(experts.total) + ' experts in RAM">&lt;5%</span>'
                 : expertsOf(experts?.cpu)};
  // each GPU row names its card, so no color key: VRAM is text (bars sat at 95% all day and said nothing)
  const gpuFacts = (g) => {
    // capability, not the current link: an idle card drops to Gen1 (nvmlDeviceGetCurrPcieLinkGeneration)
    const gen = g.pcie_gen_max || g.pcie_gen;
    const link = [gen && "Gen" + fmt(gen), g.pcie_width && "×" + fmt(g.pcie_width)].filter(Boolean).join(" ");
    const rx = g.pcie_rx_mb == null ? "" : diskRate(g.pcie_rx_mb) + " Rx";
    return {
      name: esc(shortGpu(g.name) || "–"),
      memory: memoryOf(g.mem_used, g.mem_total, 1),
      link: esc(link || "–"), rx: esc(rx || "–"), pcie: esc([link, rx].filter(Boolean).join(" · ") || "–"),
      // load moves (VRAM sits near full all day): a short bar and the figure, both in the card's color
      load: loadBar(g.util),
      experts: expertsOf((experts?.gpus || []).find((e) => e.index === g.index)?.count),
    };
  };
  $("gpu-body").innerHTML = gpus.map((g) => {
    const f = gpuFacts(g);
    return '<tr style="--gpu-color: var(--st-gpu-' + ((g.index % 4) + 1) + ')"><td><span class="gpu-ident"><span class="gpu-name"><span class="gpu-dot"></span><span class="gpu-model">' + f.name + '</span></span>' +
      '<span class="gpu-sub">' + f.pcie + '</span></span></td>' +
      '<td><span class="hardware-memory">' + f.memory + '</span></td>' +
      '<td class="num gpu-experts">' + f.experts + '</td>' +
      '<td class="gpu-load-cell">' + f.load + '</td><td class="num">' + figure(g.temp, "°C") + '</td>' +
      '<td class="num">' + figure(g.power, "W") + '</td><td class="num pcie">' + f.link + '</td><td class="num pcie">' + rateFigure(g.pcie_rx_mb) + '</td></tr>';
  }).join("") + (cpuRow ? '<tr style="--gpu-color: var(--st-warn)"><td title="' + cpu.title + '"><span class="gpu-ident"><span class="gpu-name"><span class="gpu-dot"></span><span class="gpu-model">' + cpu.name + '</span></span></span></td>' +
      '<td><span class="hardware-memory">' + cpu.memory + '</span></td><td class="num gpu-experts">' + cpu.experts + '</td>' +
      '<td class="gpu-load-cell">' + cpu.load + '</td><td></td><td></td><td class="pcie"></td><td class="pcie"></td></tr>' : "") ||
    '<tr><td colspan="8" class="muted">GPU telemetry unavailable</td></tr>';
  $("hardware-power").innerHTML = figure(hw.gpu_power, "W");

  // the narrow-container mini-cards mirror the same telemetry; the container query picks which one shows
  $("gpu-cards").innerHTML = gpus.map((g) => {
    const f = gpuFacts(g);
    return '<div class="gpu-card" style="--gpu-color: var(--st-gpu-' + ((g.index % 4) + 1) + ')">' +
      '<div class="gpu-card__head"><span class="gpu-name"><span class="gpu-dot"></span><span class="gpu-model">' + f.name + '</span></span>' +
      '<span class="gpu-card__nums"><span>' + figure(g.temp, "°C") + '</span><span>' + figure(g.power, "W") + '</span></span></div>' +
      '<div class="gpu-card__row"><span class="hw-label">VRAM</span><span class="gpu-card__val">' + f.memory + '</span></div>' +
      (experts ? '<div class="gpu-card__row"><span class="hw-label">Experts</span><span class="gpu-card__val">' + f.experts + '</span></div>' : "") +
      '<div class="gpu-card__row"><span class="gpu-card__muted">' + f.pcie + '</span>' +
      '<span class="gpu-card__nums"><span class="hw-label">Load</span> ' + f.load + '</span></div>' +
      '</div>';
  }).join("") + (cpuRow ? '<div class="gpu-card" style="--gpu-color: var(--st-warn)">' +
      '<div class="gpu-card__head" title="' + cpu.title + '"><span class="gpu-name"><span class="gpu-dot"></span><span class="gpu-model">' + cpu.name + '</span></span></div>' +
      '<div class="gpu-card__row"><span class="hw-label">RAM</span><span class="gpu-card__val">' + cpu.memory + '</span></div>' +
      '<div class="gpu-card__row"><span class="hw-label">Experts in RAM</span><span class="gpu-card__val">' + cpu.experts + '</span>' +
      '<span class="gpu-card__nums"><span class="hw-label">Load</span> ' + cpu.load + '</span></div></div>' : "") ||
    '<div class="gpu-card muted">GPU telemetry unavailable</div>';
  if (memOpen) memShow();   // the rows were drawn again: the card follows its (i), with the new figures
}

// Prefill's caption: the latest request that actually read something (1,024+ new tokens): a rate measured on a
// cached turn's few dozen tokens is mostly overhead, so those are skipped rather than shown
function lastLongRead(requests) {
  for (const r of requests || []) {
    const fresh = Math.max(0, (r.prompt_tokens || 0) - (r.reused || 0));
    if (fresh >= 1024 && r.prompt_ms > 0) return `Last read ${fmt(fresh * 1000 / r.prompt_ms)} (${fmt(fresh)} new)`;
  }
  return "No long reads yet";
}

// Lamina model names can carry a weight quantization suffix. File names and KV types
// do not establish the execution precision of the model's kernels.
// The quant takes its family (UD-, GSQ-RCO-) and any variant words after it (-abliterated), so the title keeps
// the model's own name: qwen4-35b-a3b-gsq-rco-iq3_xxs-abliterated is Qwen4-35B-A3B and GSQ-RCO-IQ3_XXS · abliterated.
// Separators may be '-' or ' ' (Qwen-FN IQ3_S) — the old pattern took only '-'/'_', so "Qwen-FN IQ3_S" and
// "qwen-FN-BF16" matched nothing and showed raw. Suffix grammar covers the standard gguf spellings:
// IQ3_S, Q4_K_M, Q4_0, Q8_0, MXFP4, BF16, with the family (UD-, GSQ-RCO-, QAT-) before it.
const MODEL_QUANT = /(?:[\s_-](?<pre>(?:UD|GSQ[-_ ]RCO|QAT)[\s_-])?)?(?<quant>I?Q[1-8](?:[\s_](?:K|KS)(?:[\s_](?:XL|XS|XXS|S|M|L))?|[\s_-](?:XL|XS|XXS|S|M|L|NL)|[\s_][0-9]+)|MXFP[0-9]+|NVFP[0-9]+|BF16|FP16|FP32)(?:[\s_-](?:BF16|FP16|FP32))?(?<tag>(?:[-_][a-z][a-z0-9]*)*)$/i;
// keep the acronyms (FN, UD, QAT) and upper-case the size figures (35b -> 35B), title-case the rest
function titleWord(w) {
  if (!w) return w;
  if (/[0-9]/.test(w) && w.length <= 4) return w.toUpperCase();
  if (w === w.toUpperCase() && /[A-Z]/.test(w) && w.length <= 4) return w;
  return w.charAt(0).toUpperCase() + w.slice(1);
}
function modelTitle(raw) {
  const name = String(raw || "");
  const quant = name.match(MODEL_QUANT);
  if (!quant) return {title: name, quant: ""};
  const head = name.slice(0, quant.index).replace(/[\s_-]+$/, "").trim();
  if (!head) return {title: name, quant: ""};   // the whole name is a quant (Q4_K_M): leave it in the title
  return {
    title: head.split(/([ .-])/).map(titleWord).join(""),
    quant: (quant.groups.pre ? quant.groups.pre.slice(0, -1).toUpperCase().replace(/_/g, "-") + "-" : "") +
      quant.groups.quant.toUpperCase().replace(/[\s_]/g, "_") +
      (quant.groups.tag ? " \u00b7 " + quant.groups.tag.slice(1).toLowerCase().replace(/[-_]/g, " ") : ""),
  };
}

function renderModelSummary(live, eng, last, totals, now, misses, requests) {
  const model = String(eng.model || health.model || "Model");
  // a routed server: the card's heading is the loaded model's title (violet) and its quant in the pill, and only
  // the quant pill is the model file's own last segment (a typed model_name can disagree with the file)
  const routed = !!health.routed;
  const loaded = routed ? (routedModels.find((m) => modelState(m) === "loaded") || null) : null;
  const parts = routed
    ? (loaded ? {title: modelTitle(loaded.name || loaded.id).title || "Model",
                 quant: modelTitle(loaded.file || "").quant || modelTitle(loaded.name || loaded.id).quant}
              : {title: "Model", quant: ""})
    : modelTitle(model);
  $("monitor-model").textContent = parts.title;
  $("monitor-model").classList.toggle("is-generic", routed && !loaded);
  $("monitor-quant").textContent = parts.quant;
  $("monitor-quant").hidden = !parts.quant;
  // context size and KV type: two facts, value in ink, label muted (they define how the model runs)
  $("monitor-model-info").innerHTML = [
    eng.max_context > 0 && '<span>Context <b class="num">' + esc(fmt(eng.max_context)) + '</b></span>',
    eng.kv && '<span>KV <b class="num">' + esc(eng.kv) + '</b></span>',
  ].filter(Boolean).join("");

  // the status bar stays visible: it reads as the model's thinking state while a request runs
  // and falls back to a calm idle line between requests (nothing hidden)
  const reading = live.state === "reading", generating = live.state === "generating";
  const active = reading || generating;
  const prog = $("state-progress");
  const used = reading ? live.prompt_read : live.generated;
  const limit = reading ? live.prompt_total : live.max_tokens;
  const pct = limit > 0 && Number.isFinite(used) ? Math.min(100, Math.max(0, 100 * used / limit)) : null;
  prog.dataset.tone = reading ? "info" : "";
  // reading a prompt has a real total: a filling bar. Writing has none worth drawing (its limit is max_tokens,
  // often the rest of the context, so the fill stayed a sliver): a segment that flows across instead, to say
  // the model is working. Idle hides the track.
  prog.dataset.mode = generating ? "flow" : "";
  if (reading && pct != null) prog.setAttribute("aria-valuenow", Math.round(pct));
  else prog.removeAttribute("aria-valuenow");
  $("state-bar").style.width = reading && pct != null ? pct + "%" : "";
  $("state-label").textContent = reading ? "Reading prompt" : generating ? (live.phase ? live.phase.charAt(0).toUpperCase() + live.phase.slice(1) : "Generating") : "Idle";
  $("state-detail").textContent = active
    ? (reading && pct != null ? fmt(used) + " / " + fmt(limit) + " tokens"
      : [withUnit(used ?? live.prompt_tokens, " tokens"), generating && withUnit(live.tok_s, " tok/s", 1)]
        .filter(Boolean).join(" · "))
    : live.state === "error" ? "Last request failed" : "Ready for the next request";

  const t = totals || {};
  const prompt = t.prompt_tokens, reused = t.reused;
  const read = prompt - reused;
  const rate = (tokens, ms) => ms > 0 && tokens > 0 ? tokens * 1000 / ms : null;
  const elapsed = Number.isFinite(t.since)
    ? Math.max(0, Math.floor((Number.isFinite(now) ? now : Date.now() / 1000) - t.since)) : null;
  const uptime = elapsed == null ? "" : elapsed < 60 ? elapsed + "s uptime"
    : [Math.floor(elapsed / 86400) && Math.floor(elapsed / 86400) + "d",
       Math.floor(elapsed / 3600) % 24 && Math.floor(elapsed / 3600) % 24 + "h",
       Math.floor(elapsed / 60) % 60 + "m"].filter(Boolean).join(" ") + " uptime";
  // the average leads (a cached prompt's few new tokens make the last prefill rate noise); the last or live
  // request's rate sits under it, its new-token count beside it so a low figure explains itself
  // "Now" only for the phase that is running (prefill while reading, decode while generating); the other shows
  // the last finished request's rate; a live rate that has not started yet (0) shows nothing
  const latest = (value, live, decimals) => !Number.isFinite(value) || (live && !(value > 0)) ? ""
    : (live ? "Now " : "Last ") + fmt(value, decimals);
  const stats = [
    ["Prefill · avg", withUnit(rate(read, t.prompt_ms), " tok/s"),
      reading ? latest(live.prefill_tok_s_mean, true, 0)
        : lastLongRead(requests),
      Number.isFinite(read) ? fmt(read) + " prompt tokens read" : ""],
    ["Decode · avg", withUnit(rate(t.output_tokens, t.decode_ms), " tok/s", 1),
      generating ? latest(live.tok_s, true, 1) : latest(last?.decode_tok_s, false, 1), withUnit(t.output_tokens, " output tokens")],
    ["Cache reuse", prompt > 0 ? withUnit(100 * reused / prompt, "%", 1) : "–",
      Number.isFinite(reused) && prompt > 0 ? kfmt(reused) + " of " + kfmt(prompt) + " tokens" : "", withUnit(reused, " tokens reused")],
    // its caption: what the model wrote, unless something needs attention (then the cache misses, in orange)
    ["Requests", fmt(t.requests), misses ? fmt(misses) + (misses === 1 ? " cache miss" : " cache misses")
      : Number.isFinite(t.output_tokens) ? kfmt(t.output_tokens) + " tokens generated" : "",
      Number.isFinite(t.since) ? "Since " + new Date(t.since * 1000).toLocaleString() : ""],
  ];
  monitorUptime = uptime.replace(/ uptime$/, "");
  // no sparklines: stretched to fill their box, small steady changes read as big swings (Dec 2026 review);
  // the color stays in the figures instead (prefill blue, decode green, reuse violet)
  $("req-totals").innerHTML = stats.map(([label, value, detail, title]) =>
    '<div class="req-total" title="' + esc(title) + '"><dt>' + esc(label) + '</dt><dd>' +
    // the figure in the mono face, its unit in the text face and smaller (the mono "tok/s" crowded the columns)
    esc(String(value).replace(/ [^ ]+$/, "")) + (/ [^ ]+$/.test(value) ? '<span class="req-unit">' + esc(String(value).match(/ ([^ ]+)$/)[1]) + '</span>' : "") +
    (detail ? '<small class="' + (/cache miss/.test(detail) ? "req-flag--warn" : "muted") + '">' + esc(detail) + '</small>' : '') + '</dd></div>').join("");
}

function renderMonitor(live, hw, st, eng, last, requests, totals, kept, now) {
  const minTokens = live.cache?.min_tokens;   // before the counts below use it
  cacheMin = Number.isFinite(minTokens) && minTokens > 0 ? minTokens : null;
  renderModelSummary(live, eng, last, totals, now, requests.filter(cacheMiss).length, requests);
  renderHardware(hw, st, live.experts, eng, live.cache);
  const ctx = eng.max_context || 0;
  function cacheGauge(id, used, total) {   // a tier bar: its fill's width
    const fraction = total > 0 ? Math.min(1, Math.max(0, used / total)) : 0;
    $(`${id}-fill`).style.width = `${(100 * fraction).toFixed(1)}%`;
  }
  const c = live.cache || {};
  $("cache-card").hidden = !live.cache && !ctx;
  if (live.cache || ctx) {
    const ram = c.parked_budget > 0, disk = c.disk_budget > 0 || c.spill_cap > 0;   // either disk tier
    const mode = ram && disk ? "Hybrid" : disk ? "NVMe-only" : ram ? "RAM only" : "Live only";
    $("cache-mode").innerHTML = `· ${mode}${ram && disk ? '<span class="cache-wide"> mode</span>' : ""}`;
    // while a request runs the engine's CACHE line (sent only between requests) lags: the live figures lead
    const working = live.state === "reading" || live.state === "generating";
    const running = live.state === "reading" ? (live.prompt_read || 0) : (live.prompt_tokens || 0) + (live.generated || 0);
    const active = working ? Math.max(running, live.state === "reading" ? 0 : c.live || 0) : c.live ?? 0;
    const capacity = c.sessions > 1 ? 0 : ctx;
    cacheGauge("ctx", active, capacity);
    // the VRAM tier pulses while the model works (reading the prompt or writing)
    document.querySelector('.cache-tier[data-tier="gpu"]').classList.toggle("is-busy",
      live.state === "reading" || live.state === "generating");
    // the figure that moves in ink and bold, the capacity muted after it (as the hardware card's figures)
    $("cache-active").innerHTML = `<b>${esc(kfmt(active))}</b>` + (capacity ? `<span class="u">/ ${esc(ctxfmt(capacity))}</span>` : "");
    $("cache-active").title = capacity ? `${fmt(active)} of ${fmt(capacity)} tokens` : `${fmt(active)} tokens`;
    $("cache-ram-tier").hidden = !ram;
    if (ram) {
      const ramIds = c.ram_ids || [];
      const ramChats = new Set(ramIds).size;
      const ramEntries = Math.max(0, c.parked - c.disk);
      cacheGauge("cache-ram", c.parked_bytes, c.parked_budget);
      $("cache-ram-label").innerHTML = `· <b>${fmt(ramChats)}</b> ${ramChats === 1 ? "chat" : "chats"}${ramIds.length < ramEntries ? " shown" : ""}`;
      $("cache-ram-used").innerHTML = `<b>${esc(gb(c.parked_bytes))}</b><span class="u">/ ${esc(gb(c.parked_budget, 0))} GiB</span>`;
    }
    $("cache-disk-tier").hidden = !disk;
    if (disk) {
      const spillCount = (c.spill_ids || []).length;
      const spillBytes = c.spill_bytes || 0;
      const spillCap = c.spill_cap || 0;
      const totalParked = c.disk + spillCount;
      const totalBytes = c.disk_bytes + spillBytes;
      cacheGauge("cache-disk", totalBytes, spillCap || c.disk_budget);
      $("cache-disk-label").innerHTML = `· <b>${fmt(totalParked)}</b> ${totalParked === 1 ? "chat" : "chats"}`;
      $("cache-disk-used").innerHTML = `<b>${esc(gb(totalBytes))}</b><span class="u">/ ${esc(gb(spillCap || c.disk_budget, 0))} GiB</span>`;
    }
    // Insert GPU first so it remains the primary tier whenever the conversation is live. While a request runs,
    // its conversation (live.conversation) is the one in VRAM, ahead of the next CACHE line saying so; the chat
    // that was there keeps only its other tiers.
    // When the engine holds context in VRAM but names no chat for it (its gpu_ids can be empty), the latest
    // request's conversation is the one there.
    const latestConv = !(c.gpu_ids || []).length && (c.live || 0) > 0 ? (requests[0]?.conversation || "") : "";
    const liveConv = working && live.conversation ? live.conversation : latestConv;
    const locations = new Map();
    if (liveConv) locations.set(liveConv, new Set(["GPU"]));
    // spill_ids: the persistent tier's on-disk snapshots, each its own pill with the disk icon
    for (const [tier, ids] of [["GPU", c.gpu_ids], ["RAM", c.ram_ids], ["Disk", c.disk_ids], ["Disk", c.spill_ids]]) {
      for (const id of ids || []) {
        if (liveConv && tier === "GPU" && !sameConv(id, liveConv)) continue;   // replaced by the running request
        const key = liveConv && sameConv(id, liveConv) ? liveConv : id;
        if (!locations.has(key)) locations.set(key, new Set());
        locations.get(key).add(tier);
      }
    }
    const omitted = (c.parked || 0) - ((c.ram_ids || []).length + (c.disk_ids || []).length);
    // each chat is listed once, under the fastest tier holding it (GPU, then RAM, then disk); the tooltip
    // names every tier it is on. Left alone while a chat is being renamed (the rebuild would take the input).
    if (!renaming) {
      const groups = {GPU: [], RAM: [], Disk: []};
      // when each saved chat was last used (the engine's spill_used: id -> unix seconds), shown as "4m" / "3d";
      // a chat with no saved copy yet has no age
      const usedAt = c.spill_used || {};
      const clock = Number.isFinite(now) ? now : Date.now() / 1000;
      const ago = (at) => {
        const s = Math.max(0, clock - at);
        return s < 60 ? "<1m" : s < 3600 ? `${Math.floor(s / 60)}m` : s < 86400 ? `${Math.floor(s / 3600)}h` : `${Math.floor(s / 86400)}d`;
      };
      const rows = [...locations].map(([id, tiers]) => ({id, tiers, tier: tiers.values().next().value, at: usedAt[id]}));
      rows.sort((a, b) => (b.at || 0) - (a.at || 0));   // newest first within each tier (the stale ones last)
      for (const {id, tiers, tier, at} of rows) {
        const title = c.titles?.[id];
        const label = title || id.slice(0, 8);
        const age = tier === "GPU" ? "" : Number.isFinite(at) ? ago(at) : "";   // the VRAM chat needs none: it is the live one
        const when = Number.isFinite(at) ? ` · last used ${new Date(at * 1000).toLocaleString()}` : "";
        groups[tier].push(`<li${evictArmed === id ? ' class="is-armed"' : ""} data-location="${tier.toLowerCase()}" data-conversation="${esc(id)}" title="${esc(label)} · ${esc(id)} · ${[...tiers].join(" · ")}${esc(when)} · double-click to rename">` +
          // the tier's icon; a chat listed under VRAM or RAM that also has a copy on disk gets a disk icon beside
          // it (the Disk count includes it); both sit in a fixed slot so the names stay aligned
          `<span class="cache-dots" aria-hidden="true">` +
          (tier === "Disk" ? TIER_ICON.disk : (tiers.has("Disk") ? TIER_ICON.disk : "") + TIER_ICON[tier.toLowerCase()]) + `</span>` +
          (title ? `<span class="cache-pill-title">${esc(title)}</span>` : `<code>${esc(label)}</code>`) +
          `<button class="cache-pill-rename-btn" data-rename="${esc(id)}" aria-label="Rename ${esc(label)}" title="Rename">` +
          `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/></svg></button>` +
          (evictArmed === id
            ? `<button class="cache-pill-evict is-armed" data-evict="${esc(id)}" data-label="${esc(label)}" aria-label="Confirm: evict ${esc(label)} for good">Confirm?</button>`
            : `<button class="cache-pill-evict" data-evict="${esc(id)}" data-label="${esc(label)}" aria-label="Evict ${esc(label)} from the cache">Evict</button>`) +
          (age ? `<span class="cache-age">${esc(age)}</span>` : "") +
          `</li>`);
      }
      if (omitted > 0) groups.Disk.push(`<li class="muted">${fmt(omitted)} more snapshots</li>`);
      // an empty tier: its icon greyed and "–", the UI's empty value (VRAM keeps its room, so nothing below moves)
      const none = (what, tier) => `<li class="cache-empty" data-tier="${tier}"><span class="cache-pill-title">${what}</span></li>`;
      $("cache-group-gpu").innerHTML = groups.GPU.join("") || none("No chat loaded", "gpu");
      $("cache-group-ram").innerHTML = groups.RAM.join("") || none("No chats in RAM", "ram");
      $("cache-group-disk").innerHTML = groups.Disk.join("") || none("No chats on disk", "disk");
    }
    $("cache-evictions").hidden = !(c.evictions > 0);
    $("cache-evictions").textContent = c.evictions > 0 ? `${fmt(c.evictions)} eviction${c.evictions === 1 ? "" : "s"}` : "";
  }

  // recent requests
  const body = $("req-body");
  if (!requests.length) {
    body.innerHTML = `<tr><td colspan="9" class="muted">No requests yet</td></tr>`;
  } else {
    // a finished request needs no badge: only the ones that ended otherwise say so, under the time
    const badge = {length: ["", "Max tokens"], cancel: ["req-flag--warn", "Stopped"],
                   disconnect: ["req-flag--warn", "Closed"], error: ["req-flag--error", "Error"]};
    body.innerHTML = requests.slice(0, reqShowAll ? requests.length : 12).map((r, i) => {
      const b = r.finish && r.finish !== "stop" ? badge[r.finish] || ["", r.finish] : null;
      const miss = cacheMiss(r, i, requests);   // a short chat under the minimum is no miss: no flag at all
      const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
      // #588: the VRAM share; the PCIe share (--pcie-frac) beside it when there is one
      const hit = r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
        (r.pcie_share ? ` <span class="muted" title="routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "");
      // Reused tokens are not prefetched again. Match the Monitor's existing Prefill metric.
      const fresh = r.prompt_tokens == null ? null : Math.max(0, r.prompt_tokens - (r.reused || 0));
      // a few hundred new tokens make a rate that is mostly overhead: shown as a dash, its time is in Duration
      const prefillRate = fresh >= 1024 && r.prompt_ms > 0 ? fresh / (r.prompt_ms / 1000) : null;
      const reusePct = r.prompt_tokens > 0 ? `${fmt(100 * (r.reused || 0) / r.prompt_tokens, 1)}%` : "–";
      // Duration: the prompt's time and the answer's, measured (prompt_ms; the rest of duration_s is the answer)
      const total = r.duration_s, promptS = r.prompt_ms > 0 ? r.prompt_ms / 1000 : 0;
      const genS = Number.isFinite(total) ? Math.max(0, total - promptS) : null;
      const conv = r.conversation ? ` data-conversation="${esc(r.conversation)}"` : "";
      const parts = genS != null ? `${fmt(promptS, 1)} s prefill · ${fmt(genS, 1)} s generation` : "";
      return `<tr${conv}${miss ? ' class="req-miss"' : ""}><td>${esc(t)}` +
        (miss ? `<div class="req-flag req-flag--warn">Cache miss</div>` : "") +
        (b ? `<div class="req-flag ${b[0]}">${esc(b[1])}</div>` : "") + `</td>
        <td class="num">${fmt(r.prompt_tokens)}</td><td class="num req-new">${fmt(fresh)}</td><td class="num">${reusePct}</td>
        <td class="num">${fmt(r.output_tokens)}</td><td class="num">${fmt(prefillRate)}</td><td class="num">${fmt(r.decode_tok_s, 1)}</td>
        <td class="num">${hit}</td>
        <td class="num" title="${parts}">${Number.isFinite(total) ? fmt(total, 1) + " s" : "–"}</td></tr>`;
    }).join("");
  }
  // hovering a request row marks its chat in the cache list; hovering a chat marks its requests (markHot)
  $("req-body").onmouseover = (e) => {
    const row = e.target.closest("tr[data-conversation]");
    const id = row ? row.dataset.conversation : "";
    if (id !== hotConv) { hotConv = id; markHot(); }
  };
  $("req-body").onmouseleave = () => { hotConv = ""; markHot(); };
  $("cache-hashes").onmouseover = (e) => {
    const li = e.target.closest("li[data-conversation]");
    const id = li ? li.dataset.conversation : "";
    if (id !== hotConv) { hotConv = id; markHot(); }
  };
  $("cache-hashes").onmouseleave = () => { hotConv = ""; markHot(); };
  markHot();
  const all = $("req-all");
  kept = kept == null ? requests.length : kept;
  all.hidden = kept <= 12;
  all.textContent = reqShowAll ? "Show fewer" : `Show all (${kept})`;
  $("req-wrap").classList.toggle("all", reqShowAll);
}

function facts(el, rows) {
  el.innerHTML = rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
    `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="Copy">${icon("copy")}</button>` : esc(v)}</dd>`).join("");
}
function renderAbout(eng, hw, st) {
  const kv = {int8: "8-bit", q4_0: "4-bit (Hadamard-rotated)", fp16: "16-bit"}[eng.kv] || eng.kv;
  facts($("facts-engine"), [
    ["Model", eng.model],
    ["Engine", eng.version ? `v${eng.version}` : "built from source"],
    ["Context", eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    ["KV cache", kv ? `${kv}${eng.kv_resident ? `, streamed: ${fmt(eng.kv_resident)} positions per layer in VRAM, the rest in RAM` : ", all in VRAM"}` : null],
    ["Experts in VRAM", eng.expert_slots ? `${fmt(eng.expert_slots)} (${gb((eng.expert_cache_mib || 0) * 1048576)} GB)` : null],
    ["Speculation", eng.spec ? `MTP drafts up to ${Math.max(0, (eng.mtp_max || eng.spec) - 1)} tokens${eng.lookup ? ", prompt lookup on" : ""}` : null],
    ["Images", eng.images ? "on" : "off"],
  ]);
  facts($("facts-hw"), [
    ["GPU", st.gpu_name ? `${st.gpu_name}${hw.gpu_mem_total ? `, ${gb(hw.gpu_mem_total, 0)} GB` : ""}` : (st.gpu_note || "not readable (NVML)")],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${st.threads} threads` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
  ]);
  const base = location.origin;
  facts($("facts-api"), [
    ["OpenAI base URL", `${base}/v1`, true],
    ["Anthropic base URL", base, true],
    ["Model name", eng.model, true],
  ]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) copyText(b.dataset.copy, b);
});
$("req-all").addEventListener("click", () => { reqShowAll = !reqShowAll; if (lastMetrics) render(lastMetrics); });
// Evict on a cache pill: the server's permanent deletion (POST /api/cache-delete) - RAM, disk and the chat's
// title record go, and the deletion list keeps it from being cached again; asked once in a toast first
// double-click a chat's name to rename it: the server's POST /api/prompt-title {hash, title}; a set name is
// kept ahead of a generated title. Enter or leaving the field saves, Escape cancels, an empty name clears it.
$("cache-hashes").addEventListener("dblclick", (e) => {
  const li = e.target.closest("li[data-conversation]");
  if (li && !e.target.closest("button")) startRename(li);
});
$("cache-hashes").addEventListener("click", (e) => {
  const b = e.target.closest("[data-rename]");
  if (b) startRename(b.closest("li[data-conversation]"));
});
function startRename(li) {
  if (!li || renaming) return;
  const id = li.dataset.conversation;
  const shown = li.querySelector(".cache-pill-title, code");
  if (!shown) return;
  renaming = id;
  const before = shown.classList.contains("cache-pill-title") ? shown.textContent : "";
  const input = document.createElement("input");
  input.className = "cache-pill-rename";
  input.value = before;
  input.placeholder = "Name this chat";
  input.setAttribute("aria-label", "Chat name");
  shown.replaceWith(input);
  input.focus();
  input.select();
  let done = false;
  const finish = async (save) => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    if (save && name !== before) {
      try {
        const r = await fetch("api/prompt-title", {method: "POST", headers: headers(true), body: JSON.stringify({hash: id, title: name})});
        if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j?.error?.message || (typeof j?.error === "string" ? j.error : "") || `HTTP ${r.status}`); }
        const titles = lastMetrics?.live?.cache?.titles;
        if (titles) { if (name) titles[id] = name; else delete titles[id]; }
      } catch (err) {
        toast("error", "Could not rename", err.message || String(err), 6000);
      }
    }
    renaming = "";
    if (lastMetrics) render(lastMetrics);
  };
  input.addEventListener("keydown", (k) => {
    if (k.key === "Enter") { k.preventDefault(); finish(true); }
    else if (k.key === "Escape") { k.preventDefault(); finish(false); }
  });
  input.addEventListener("blur", () => finish(true));
}
// Evict asks in place: the first click turns the button into "Confirm?" for 4 s, a second click evicts (the
// server's permanent deletion, POST /api/cache-delete: RAM, disk and the chat's title; it is not cached again).
// The armed id survives the once-a-second rebuild of the list.
let evictArmed = "", evictTimer = null;
function disarmEvict() { evictArmed = ""; clearTimeout(evictTimer); if (lastMetrics) render(lastMetrics); }
$("cache-hashes").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-evict]");
  if (!b) return;
  const id = b.dataset.evict, label = b.dataset.label;
  if (evictArmed !== id) {
    evictArmed = id;
    clearTimeout(evictTimer);
    evictTimer = setTimeout(disarmEvict, 4000);
    if (lastMetrics) render(lastMetrics);
    return;
  }
  disarmEvict();
  try {
    const r = await fetch("api/cache-delete", {method: "POST", headers: headers(true), body: JSON.stringify({hash: id})});
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j?.error?.message || (typeof j?.error === "string" ? j.error : "") || `HTTP ${r.status}`); }
  } catch (err) {
    toast("error", "Could not evict", `${label}: ${err.message || String(err)}`, 6000);
  }
});

// ------------------------------------------------------------------ MCP servers (GET /mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request,
// "lamina_mcp": true, which only this page sends); the Monitor lists the servers and what they offer.
let mcpInfo = {servers: [], tools: 0}, mcpRetry = null;
async function loadMcp() {
  try {
    const r = await fetch("mcp", {headers: headers()});
    if (!r.ok) return;
    mcpInfo = await r.json();
  } catch (e) { return; /* an older server: no MCP */ }
  renderMcp();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((mcpInfo.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
const MCP_STATE = {ready: ["st-badge--generating", "Connected"], starting: ["st-badge--reading", "Starting"],
                   failed: ["st-badge--error", "Failed"], stopped: ["st-badge--queued", "Stopped"], idle: ["", "Waiting"]};
function renderMcp() {
  const servers = mcpInfo.servers || [];
  $("mcp-card").hidden = !servers.length;
  $("mcp-row").hidden = !servers.length;
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  $("mcp-sum").textContent = servers.length ? `${fmt(mcpInfo.tools)} tools · ${ready.length} of ${servers.length} servers connected` : "";
  $("mcp-row-sub").textContent = mcpInfo.tools ? `${fmt(mcpInfo.tools)} tools from ${ready.map((s) => s.name).join(", ")}; the model calls them when it decides to`
                                               : "no server is connected yet (see the Monitor)";
  $("mcp-list").innerHTML = servers.map((s) => {
    const [cls, text] = MCP_STATE[s.status] || ["", s.status];
    const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
    return `<div class="mcp-server"><div class="mcp-server__head"><span class="st-badge ${cls}">${esc(text)}</span>` +
      `<strong>${esc(s.name)}</strong><span class="muted small">${esc(s.transport)} · ${fmt(s.tools.length)} tools${esc(info)}</span></div>` +
      (s.error ? `<div class="msg-error">${esc(s.error)}</div>` : "") +
      (s.tools.length ? `<div class="mcp-server__tools">${s.tools.map((t) => `<span class="chip" title="${esc(t.description || "")}">${esc(t.tool)}</span>`).join("")}</div>` : "") +
      `</div>`;
  }).join("");
}

// ------------------------------------------------------------------ Model settings (GET / POST /config, #564)
// A few documented keys, for every client: the values this session runs with.  Apply changes them for the session at
// once; a start-up setting (read when the server starts) waits for the next start, once Save configuration (shown when
// the session has a config file) has written it into the file, and is disabled in a session that cannot keep it.
// The server checks every value and keeps every other key of the file as it is.
let cfgKeys = [], cfgFile = null;
function startupTitle(k) {
  if (k.savable) return "read when the server starts: Save configuration keeps a change for the next start";
  if (cfgFile && k.engine_option)
    return "an engine option, read when the server starts: a config without \"args\" holds none, so the command line sets it";
  return "read when the server starts: in this session, the command line sets it";
}
async function loadConfig() {
  let r;
  try { r = await fetch("config", {headers: headers()}); } catch (e) { return; }
  if (!r.ok) { $("cfg-card").hidden = true; return; }       // an older server, or no key yet
  const c = await r.json();
  cfgKeys = c.keys || [];
  cfgFile = c.file || null;
  $("cfg-file").textContent = cfgFile || "no config file";
  $("cfg-note").textContent = c.note || "";
  $("cfg-save-row").hidden = !cfgFile;                      // without a config file, changes last for the session
  const tags = (k) => [k.command_line && ["set on the command line", "the command line gives it at every start", ""],
                       !k.live && ["at start-up", startupTitle(k), ""],
                       k.pending && ["changed: at the next start", "the server runs with the value it started with", " cfg-tag--warn"],
                       k.unsaved && ["unsaved", "not the value the config file gives: Save configuration writes it", " cfg-tag--warn"]]
    .filter(Boolean).map(([t, title, cls]) => `<span class="cfg-tag${cls}" title="${esc(title)}">${esc(t)}</span>`).join("");
  $("cfg-form").innerHTML = cfgKeys.map((k, i) => {
    const id = `cfg-${i}`, v = k.value, off = !k.live && !k.savable ? " disabled" : "";
    let input;
    if (k.kind === "bool" || k.kind === "enum") {
      const opts = k.kind === "bool" ? [["true", "on"], ["false", "off"]] : k.choices.map((x) => [x, x]);
      const cur = v == null ? "" : String(v);
      input = `<select class="st-input" id="${id}"${off}><option value=""${cur === "" ? " selected" : ""}>default</option>` +
        opts.map(([val, text]) => `<option value="${esc(val)}"${cur === val ? " selected" : ""}>${esc(text)}</option>`).join("") + `</select>`;
    } else {
      const text = v == null ? "" : Array.isArray(v) ? v.join(", ") : String(v);
      input = `<input class="st-input" id="${id}"${off} ${k.kind === "number" ? 'type="number" step="any" min="0"' : 'type="text"'} ` +
        `value="${esc(text)}" placeholder="default" autocomplete="off">`;
    }
    const t = tags(k);
    return `<label for="${id}" title="${esc(k.help)}">${esc(k.help)}<code>${esc(k.key)}</code>` +
      (t ? `<span class="cfg-tags">${t}</span>` : "") + `</label>${input}`;
  }).join("");
  $("cfg-card").hidden = false;
}
function configValue(k, el) {
  const s = el.value.trim();
  if (s === "") return null;
  if (k.kind === "bool") return s === "true";
  if (k.kind === "number") return Number(s);
  return s;                                         // enum, or names (the server splits them at commas)
}
function configChanges() {
  const set = {};
  cfgKeys.forEach((k, i) => {
    const v = configValue(k, $(`cfg-${i}`));
    const old = Array.isArray(k.value) ? k.value.join(", ") : k.value;
    if (JSON.stringify(v) !== JSON.stringify(old ?? null)) set[k.key] = v;
  });
  return set;
}
async function postConfig(body, failed) {
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    await loadConfig();
    return b;
  } catch (e) {
    $("cfg-msg").textContent = "";
    toast("error", failed, String(e.message || e), 6000);
    return null;
  }
}
$("cfg-reset").addEventListener("click", () => { $("cfg-msg").textContent = ""; loadConfig(); });
$("cfg-apply").addEventListener("click", async () => {
  const set = configChanges();
  if (!Object.keys(set).length) { $("cfg-msg").textContent = "Nothing changed."; return; }
  const b = await postConfig({set}, "Not applied");
  if (!b) return;
  if (!b.changed.length) { $("cfg-msg").textContent = "Nothing changed."; return; }
  const now = b.changed.filter((k) => !b.at_start.includes(k));
  $("cfg-msg").textContent = [now.length && `Applied for this session: ${now.join(", ")}.`,
    b.at_start.length && `For the next start, once saved: ${b.at_start.join(", ")}.`,
    cfgFile && "Save configuration keeps the changes in the config file."].filter(Boolean).join(" ");
});
$("cfg-save").addEventListener("click", async () => {
  const b = await postConfig({set: configChanges(), save: true}, "Not saved");
  if (!b) return;
  $("cfg-msg").textContent = (b.backup ? `Saved this session's settings to ${b.file} (the earlier file: ${b.backup}).`
                                       : `${b.file} already holds this session's settings.`) +
    (b.skipped.length ? ` Not ${b.skipped.join(", ")}: a config without "args" holds no engine option.` : "");
});

// ------------------------------------------------------------------ Markdown (escaped first, then formatted)
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s)
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code class="inline">${esc(codes[+i])}</code>`);
}
function codeBlock(lang, code) {
  return `<div class="st-code"><div class="st-code__head"><span>${esc(lang || "code")}</span>` +
    `<button class="st-btn st-btn--icon" data-code-copy aria-label="Copy code">${icon("copy")}</button></div>` +
    `<pre><code>${esc(code)}</code></pre></div>`;
}
function blocks(text) {
  const out = [], lines = text.split("\n");
  let para = [], list = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (!l.trim()) { flushPara(); flushList(); continue; }
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flushPara(); flushList(); out.push(`<${m[1].length <= 2 ? "h3" : "h4"}>${inline(m[2])}</${m[1].length <= 2 ? "h3" : "h4"}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushPara(); flushList(); out.push("<hr>"); continue; }
    if ((m = l.match(/^>\s?(.*)$/))) { flushPara(); flushList(); out.push(`<blockquote>${inline(m[1])}</blockquote>`); continue; }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let html = `<table><thead><tr>${cells(l).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) html += `<tr>${cells(lines[i++]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      i--;
      out.push(html + "</tbody></table>");
      continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/))) {
      flushPara();
      const tag = m[1] ? "ol" : "ul";
      if (!list || list.tag !== tag) { flushList(); list = {tag, items: []}; }
      list.items.push(m[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(l)) { list.items[list.items.length - 1] += " " + l.trim(); continue; }
    flushList();
    para.push(l);
  }
  flushPara(); flushList();
  return out.join("");
}
function markdown(text) {
  let html = "", rest = text;
  for (;;) {
    const m = rest.match(/(^|\n)```([^\n`]*)\n/);
    if (!m) { html += blocks(rest); break; }
    html += blocks(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
    const end = rest.match(/(^|\n)```[ \t]*(\n|$)/);
    if (!end) { html += codeBlock(m[2].trim(), rest); break; }         // still streaming
    html += codeBlock(m[2].trim(), rest.slice(0, end.index));
    rest = rest.slice(end.index + end[0].length);
  }
  return html;
}

// ------------------------------------------------------------------ Chat
// The sampling shown until the user changes it is the model card's thinking set. Untouched, the page sends NO sampling
// fields: the server picks the card's set for the request's thinking state (thinking 1.0 / 0.95 / 20, not thinking
// 0.7 / 0.8 / 20 with a presence penalty). Before 0.1.45 the page sent 0.6 itself; a stored 0.6 with the other two
// values untouched counts as "not set" too.
const DEFAULTS = {thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, max: "", seed: "", show: true, mcp: true};
const OLD_DEFAULT_TEMPERATURE = 0.6;
function samplingUntouched(s) {
  const t = +s.temperature;
  return (t === DEFAULTS.temperature || t === OLD_DEFAULT_TEMPERATURE) && +s.top_p === DEFAULTS.top_p && +s.top_k === DEFAULTS.top_k;
}
let settings = {...DEFAULTS, ...store.get("sampling", {})};
if (samplingUntouched(settings)) settings.temperature = DEFAULTS.temperature;
let messages = store.get("chat", []);
const newConversationId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
  byte => byte.toString(16).padStart(2, "0")).join("");
let conversationId = store.get("conversationId", "") || newConversationId();
store.set("conversationId", conversationId);
// {kind: image | video | file, name, and a picture's or video's file, its object URL (shown) and its upload ({id,
// url}: the server's reference, once sent), or its link (a remote http(s) URL: shown and sent as it is, the browser's
// cache its own), or a text file's text}
let attachments = [];
let busy = null;                      // {controller, msg}

function saveChat() {
  // a picture's or video's link is kept (it is sent and shown as before), and an upload's reference (sent as before:
  // the server reads its rows or the upload, or, where it has neither, puts the reference as text in its place); a
  // file's bytes are not
  store.set("chat", messages.map((m) => ({...m, images: (m.images || []).map((i) => ({name: i.name, kind: i.kind,
                                                                                          ...(i.link ? {link: i.link} : {}),
                                                                                          ...(i.upload ? {upload: i.upload} : {})})),
                                           files: (m.files || []).map((f) => ({name: f.name}))})));
}
function timeStr(t) { return new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}); }

function msgEl(m, i) {
  const el = document.createElement("div");
  el.className = `st-msg st-msg--${m.role}`;
  el.dataset.i = i;
  if (m.role === "user") {
    if (m.files && m.files.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const f of m.files) {
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon("attach", "st-icon st-icon--sm");
        c.append(f.name);
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.images && m.images.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const im of m.images) {
        const src = im.url || im.link;   // (a link: the browser loads it, from its cache where it has it)
        if (src && im.kind === "video") { const v = document.createElement("video"); v.src = src; v.controls = true; v.muted = true; v.title = im.name || "video"; wrap.appendChild(v); }
        else if (src) { const img = document.createElement("img"); img.src = src; img.alt = im.name || "image"; wrap.appendChild(img); }
        else { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = icon("image", "st-icon st-icon--sm"); c.append(im.name || im.kind || "image"); wrap.appendChild(c); }
      }
      el.appendChild(wrap);
    }
    const b = document.createElement("div");
    b.className = "st-bubble";
    b.textContent = m.text;
    el.appendChild(b);
    const meta = document.createElement("div");
    meta.className = "st-msg__meta";
    meta.textContent = `You · ${timeStr(m.time)}`;
    el.appendChild(meta);
  } else {
    el.innerHTML = `<details class="st-collapse think" hidden><summary>${icon("thinking", "st-icon st-icon--sm")}<span class="think-title"></span>` +
      `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body thinking"></div></details>` +
      `<div class="st-bubble"></div><div class="st-msg__meta"><span class="meta-text"></span>` +
      `<button class="st-btn st-btn--icon" data-msg-copy aria-label="Copy the answer" title="Copy">${icon("copy")}</button></div>`;
    updateAssistant(el, m, false);
  }
  return el;
}
// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and
// the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["st-badge--reading", "Writing"], running: ["st-badge--generating", "Running"], done: ["", "Done"],
                    error: ["st-badge--error", "Error"], skipped: ["st-badge--queued", "Not run"]};
// a tool result's picture or video (its content part, as the model read it) as a chip: its file's name, or its kind
// (an upload's), and a video's part
function mediaChip(p) {
  const video = p.type === "video_url", url = ((video ? p.video_url : p.image_url) || {}).url || "";
  let name = "";
  try { name = url.startsWith("lamina-media:") ? "" : decodeURIComponent(url.split(/[?#]/)[0].split("/").pop() || ""); } catch (e) {}
  const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const part = video && (p.video_start != null || p.video_end != null)
    ? ` ${clock(p.video_start || 0)}–${p.video_end != null ? clock(p.video_end) : "end"}` : "";
  return `<span class="chip">${icon("image", "st-icon st-icon--sm")}${esc((name || (video ? "video" : "picture")) + part)}</span>`;
}
function toolMedia(t) { return (t.content || []).filter((p) => p.type !== "text"); }
function toolHtml(t, k) {
  const [cls, label] = TOOL_STATE[t.state] || ["", t.state];
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  const media = toolMedia(t);
  const videos = media.filter((p) => p.type === "video_url").length, pictures = media.length - videos;
  const shown = [pictures && `${pictures} picture${pictures > 1 ? "s" : ""}`, videos && `${videos} video${videos > 1 ? "s" : ""}`]
    .filter(Boolean).join(", ");
  const preview = t.result != null ? t.result || shown : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool-call__label">Arguments</div><pre class="tool-call__pre">${esc(args || "(being written)")}</pre>`;
    if (t.result != null) {
      body += `<div class="tool-call__label">${t.ok ? "Result" : "Error"}${t.chars ? ` · ${fmt(t.chars)} characters` : ""}` +
              `${t.truncated ? ", cut for the model" : ""}</div><pre class="tool-call__pre">${esc(t.result)}</pre>`;
    }
    if (media.length) body += `<div class="tool-call__label">Shown to the model</div><div class="tool-call__media">${media.map(mediaChip).join("")}</div>`;
  }
  return `<details class="st-collapse tool-call" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${icon("tool", "st-icon st-icon--sm")}<span class="tool-call__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="muted small">${esc(t.server)}</span>` : "") +
    `<span class="tool-call__preview muted">${esc(preview.slice(0, 200))}</span>` +
    `<span class="st-badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="muted small">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body">${body}</div></details>`;
}
// the answer's text with the tool blocks where the model called them
function answerHtml(m) {
  if (!m.tools || !m.tools.length) return markdown(m.text || "");
  let html = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) html += markdown(m.text.slice(pos, at));
    pos = at;
    html += toolHtml(t, k);
  });
  return html + markdown(m.text.slice(pos));
}
// a tool event from the stream (the `lamina_mcp` field of a chunk)
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
  } else if (x.event === "result") {
    Object.assign(t, {result: x.text, content: x.content, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms,
                      state: x.skipped ? "skipped" : x.ok ? "done" : "error"});
  }
}
function updateAssistant(el, m, streaming) {
  const det = el.querySelector("details.think");
  if (m.reasoning) {
    det.hidden = false;
    const thinkingNow = streaming && !m.text;
    el.querySelector(".think-title").textContent = thinkingNow ? "Thinking…" :
      m.thinkSecs != null ? `Thought for ${fmt(m.thinkSecs, 1)} s` : "Thoughts";
    const body = el.querySelector(".thinking");
    if (det.open || thinkingNow) body.textContent = m.reasoning;
    else body.dataset.pending = "1";
    // open while it streams (if wanted), closed once the answer starts - unless the user toggled it themselves
    if (thinkingNow && settings.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
    if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
  }
  const bubble = el.querySelector(".st-bubble");
  if (m.error) {
    bubble.innerHTML = `<div class="msg-error"></div>`;
    bubble.firstChild.textContent = m.error;
  } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
    bubble.innerHTML = m.reasoning ? `<span class="muted cursor">Writing</span>` : `<span class="cursor"></span>`;
  } else {
    bubble.innerHTML = answerHtml(m);
    if (streaming) bubble.classList.add("cursor"); else bubble.classList.remove("cursor");
  }
  el.querySelector(".meta-text").textContent = m.meta || (streaming ? "" : m.stopped ? "Stopped" : "");
  el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;
}
function renderChat() {
  const chat = $("chat");
  chat.querySelectorAll(".st-msg").forEach((e) => e.remove());
  $("chat-empty").hidden = messages.length > 0;
  messages.forEach((m, i) => chat.appendChild(msgEl(m, i)));
  scrollDown(true);
}
function nearBottom() { const s = $("chat-scroll"); return s.scrollHeight - s.scrollTop - s.clientHeight < 120; }
function scrollDown(force) { const s = $("chat-scroll"); if (force || nearBottom()) s.scrollTop = s.scrollHeight; }

$("chat").addEventListener("click", (e) => {
  const cc = e.target.closest("[data-code-copy]");
  if (cc) { copyText(cc.closest(".st-code").querySelector("pre").textContent, cc); return; }
  const mc = e.target.closest("[data-msg-copy]");
  if (mc) { const i = +mc.closest(".st-msg").dataset.i; copyText(messages[i].text, mc); return; }
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const sum = e.target.closest(".tool-call > summary");
  if (sum) {
    e.preventDefault();
    const el = sum.closest(".st-msg"), m = messages[+el.dataset.i], t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    updateAssistant(el, m, !!busy && busy.msg === m);
  }
});
$("chat").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
  if (d._auto) { d._auto = false; return; }          // our own open/close, not the user's
  d.dataset.touched = "1";
  const body = d.querySelector(".thinking");
  if (d.open && body.dataset.pending) { body.textContent = messages[+d.closest(".st-msg").dataset.i].reasoning; delete body.dataset.pending; }
}, true);

function apiMessages() {
  const out = [];
  for (const m of messages) {
    if (m.role === "user") {
      // a link as it is (the server fetches it in the turn it is new, never again), an upload by its reference (a
      // chat restored from storage keeps it, not the file)
      const imgs = (m.images || []).filter((i) => i.link || i.upload);
      const text = userText(m);
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => (i.kind === "video" ? {type: "video_url", video_url: {url: i.link || i.upload.url}}
                                               : {type: "image_url", image_url: {url: i.link || i.upload.url}}))] : text});
    } else if (!(busy && busy.msg === m)) {            // the answer being asked for now is not history yet
      out.push(...assistantMessages(m));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and
// their results (as the model read them: a result's pictures and videos by the server's references), then the rest -
// so the next question can build on what the tools found.
function assistantMessages(m) {
  const ran = (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
  // #1392: a turn with no answer text (only reasoning, a stop before the first content token, or an error) still goes
  // back as an assistant turn, so the history keeps alternating and a reasoning model sees that it already answered.
  // The server leaves such a turn out of the prompt itself (frontend.cpp, #843); reasoning_content rides along.
  if (!ran.length) {
    const msg = {role: "assistant", content: m.text || ""};
    if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
    return [msg];
  }
  const out = [];
  let pos = 0;
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    const calls = ran.filter((t) => t.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    out.push({role: "assistant", content: m.text.slice(pos, at).trim(),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    for (const t of calls) out.push({role: "tool", tool_call_id: t.id, content: t.content || t.result});
    pos = at;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest});
  return out;
}

function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = on;
  $("composer-hint").textContent = on ? "" : "Shift+Enter: new line";
}

// an answer that is not 2xx as its error's message
async function failure(r) {
  if (r.status === 401) return "This server needs an API key: add it under About > Settings.";
  try { return (await r.json()).error.message || `HTTP ${r.status}`; } catch (e) { return `HTTP ${r.status}`; }
}
// The conversation's pictures and videos go to the server once (POST v1/media) and are named by its reference after
// that: the whole conversation is sent every turn. One it no longer has (restarted, or its room taken) is sent again.
async function uploadMedia(signal) {
  for (const m of messages) {
    for (const im of m.role === "user" ? m.images || [] : []) {
      if (!im.file) continue;   // (a link is not uploaded; nor is a restored chat's upload, its file not kept)
      if (im.upload) {
        const r = await fetch(`v1/media/${im.upload.id}`, {headers: headers(), signal});
        if (r.ok) continue;
        if (r.status !== 404) throw new Error(await failure(r));
      }
      const r = await fetch("v1/media", {method: "POST", body: im.file, signal,
                                         headers: {...headers(), "Content-Type": im.file.type || "application/octet-stream"}});
      if (!r.ok) throw new Error(await failure(r));
      const j = await r.json();
      im.upload = {id: j.id, url: j.url};
    }
  }
}

async function send() {
  const text = $("input").value.trim();
  if ((!text && !attachments.length) || busy) return;
  messages.push({role: "user", text, images: attachments.filter((a) => a.kind !== "file"),
                 files: attachments.filter((a) => a.kind === "file"), time: Date.now()});
  attachments = [];
  renderAttachments();
  $("input").value = "";
  autosize();
  const m = {role: "assistant", text: "", reasoning: "", time: Date.now()};
  messages.push(m);
  renderChat();
  const el = $("chat").lastElementChild;
  const controller = new AbortController();
  busy = {controller, msg: m};
  setBusy(true);

  let firstAt = null, thinkStart = null, usage = null, frame = 0;
  const paint = () => { frame = 0; updateAssistant(el, m, true); scrollDown(); };
  try {
    await uploadMedia(controller.signal);
    const body = {model: health.model, messages: apiMessages(), stream: true,
                  reasoning_effort: settings.thinking, lamina_conversation_id: conversationId};
    if (!(settings.temperature > 0)) {
      body.temperature = 0;
    } else if (!samplingUntouched(settings)) {
      Object.assign(body, {temperature: +settings.temperature, top_p: +settings.top_p, top_k: +settings.top_k});
    }
    if (settings.seed) body.seed = +settings.seed;
    if (settings.max) body.max_tokens = +settings.max;
    if (settings.mcp !== false && mcpInfo.tools > 0) body.lamina_mcp = true;   // this server may run MCP tools for it
    const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body),
                                                   signal: controller.signal});
    if (!r.ok) throw new Error(await failure(r));
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // ": keep-alive" comments while a long prompt is read
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        if (j.error) throw new Error(j.error.message || "the engine reported an error");
        if (j.usage) usage = j.usage;
        if (j.lamina_mcp) onTool(m, j.lamina_mcp);
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) thinkStart = performance.now();
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += "\n\n";
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += "\n\n";
          m.text += d.content;
        }
        if (!frame) frame = requestAnimationFrame(paint);
      }
    }
  } catch (e) {
    if (e.name === "AbortError") m.stopped = true;
    else { m.error = e.message || String(e); toast("error", "The request failed", m.error, 6000); }
  }
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  const n = usage ? usage.completion_tokens : null;
  if (n && firstAt) {
    const secs = (performance.now() - firstAt) / 1000;
    m.meta = `${fmt(n)} tokens${secs > 0.25 ? ` · ${fmt(n / secs, 1)} tok/s` : ""}${m.stopped ? " · stopped" : ""}`;
  } else if (m.stopped) {
    m.meta = "Stopped";
  }
  for (const t of m.tools || []) if (t.state === "writing" || t.state === "running") { t.state = "skipped"; t.ms = null; }
  const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error").length;
  if (ran) m.meta = `${m.meta ? `${m.meta} · ` : ""}${ran} tool call${ran > 1 ? "s" : ""}`;
  if (m.limit) m.meta = `${m.meta || ""} · stopped at the limit of ${m.limit} tool rounds (mcp.max_rounds)`;
  busy = null;
  setBusy(false);
  if (frame) cancelAnimationFrame(frame);
  updateAssistant(el, m, false);
  saveChat();
  scrollDown();
}

$("composer").onsubmit = (e) => { e.preventDefault(); send(); };
$("stop-btn").onclick = () => { if (busy) busy.controller.abort(); };
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
function autosize() { const t = $("input"); t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, innerHeight * 0.4)}px`; }
$("input").addEventListener("input", autosize);

$("new-btn").onclick = () => {
  if (busy) { toast("warn", "Still writing", "Stop the answer first."); return; }
  if (!messages.length) return;
  const backup = messages;
  const backupId = conversationId;
  messages = [];
  conversationId = newConversationId();
  store.set("conversationId", conversationId);
  saveChat();
  renderChat();
  toast("info", "New chat", "The last one was cleared.", 6000, {label: "Undo", run: () => {
    // a new chat begun (an answer may be streaming into it) is not thrown away for the old one
    if (messages.length) { toast("warn", "Not undone", "The new chat has begun; the last one stays cleared."); return; }
    messages = backup;
    conversationId = backupId;
    store.set("conversationId", conversationId);
    saveChat(); renderChat();
  }});
};
$("export-btn").onclick = () => {
  if (!messages.length) { toast("info", "Nothing to save yet"); return; }
  const tools = (m) => (m.tools || []).filter((t) => t.result != null).map((t) =>
    `<details><summary>Tool ${t.server ? `${t.server} / ` : ""}${t.tool || t.name}${t.ok ? "" : " (error)"}</summary>\n\n` +
    `\`\`\`json\n${JSON.stringify(t.arguments || {}, null, 2)}\n\`\`\`\n\n\`\`\`\n${t.result}\n\`\`\`\n\n</details>\n\n`).join("");
  const md = messages.map((m) => m.role === "user" ? `## You\n\n${m.text}\n` :
    `## ${health.model}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${m.text || m.error || ""}\n`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], {type: "text/markdown"}));
  a.download = `lamina-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// pictures, videos and text files: the attach button, dropping them on the chat, or pasting a picture (issue #30)
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("video/")) {
      if (!health.videos) { toast("warn", "Videos are off", "This model was set up without videos (or ffmpeg is missing)."); continue; }
      // (its upload is a request of its own: the server's request limit, 256 MiB, holds 250 MB)
      if (f.size > 250e6) { toast("warn", "Video too large", `${f.name} is over 250 MB.`); continue; }
      attachments.push({kind: "video", name: f.name || "video", file: f, url: URL.createObjectURL(f)});
      renderAttachments();
      continue;
    }
    if (f.type.startsWith("image/")) {
      if (!health.images) { toast("warn", "Pictures are off", "This model was set up for text only."); continue; }
      if (f.size > 20e6) { toast("warn", "Picture too large", `${f.name} is over 20 MB.`); continue; }
      attachments.push({kind: "image", name: f.name || "pasted image", file: f, url: URL.createObjectURL(f)});
      renderAttachments();
      continue;
    }
    if (!isTextFile(f)) { toast("warn", "Not a text file", `${f.name}: attach text files (code, notes, logs, data)${health.videos ? ", pictures or videos" : health.images ? " or pictures" : ""}.`); continue; }
    if (f.size > MAX_TEXT_FILE) { toast("warn", "File too large", `${f.name} is over 512 KB.`); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      if (text.includes("\u0000")) { toast("warn", "Not a text file", `${f.name} looks like a binary file.`); return; }
      attachments.push({kind: "file", name: f.name, text});
      renderAttachments();
    };
    r.readAsText(f);
  }
}
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function renderAttachments() {
  const box = $("attachments");
  box.hidden = !attachments.length;
  box.innerHTML = "";
  attachments.forEach((a, i) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = icon(a.kind === "file" ? "attach" : "image", "st-icon st-icon--sm");
    c.append(a.name);
    const x = document.createElement("button");
    x.type = "button"; x.className = "st-btn st-btn--icon"; x.setAttribute("aria-label", "Remove");
    x.innerHTML = icon("trash");
    x.onclick = () => { if (a.file) URL.revokeObjectURL(a.url); attachments.splice(i, 1); renderAttachments(); };
    c.appendChild(x);
    box.appendChild(c);
  });
}
$("attach-btn").onclick = () => $("file").click();
// a link to a picture or a video (dropped from another page, or pasted): attached as it is, its kind by the URL's
// extension (or the dropped element), none for another link
const IMAGE_EXT = /\.(png|jpe?g|gif|webp|bmp|avif|heic|heif|tiff?)$/i;
const VIDEO_EXT = /\.(mp4|m4v|mkv|webm|mov|avi|mpe?g|ts|m2ts|3gp|ogv|wmv|flv)$/i;
function linkKind(url, html = "") {
  let path = "";
  try { const u = new URL(url); if (!/^https?:$/.test(u.protocol)) return null; path = u.pathname; } catch (e) { return null; }
  if (VIDEO_EXT.test(path) || /^\s*<video/i.test(html)) return health.videos ? "video" : null;
  if (IMAGE_EXT.test(path) || /<img\b/i.test(html)) return health.images ? "image" : null;
  return null;
}
function addLink(url, kind) {
  const name = decodeURIComponent(new URL(url).pathname.split("/").pop() || "") || (kind === "video" ? "video" : "picture");
  const a = {kind, name, link: url, url};
  attachments.push(a);
  renderAttachments();
  return a;
}
// drop files on the chat or the message box
for (const id of ["chat", "composer"]) {
  const el = $(id);
  el.addEventListener("dragover", (e) => {
    const types = [...(e.dataTransfer || {}).types || []];
    if (!types.includes("Files") && !types.includes("text/uri-list")) return;
    e.preventDefault();
    $("composer").classList.add("dragging");
  });
  el.addEventListener("dragleave", () => $("composer").classList.remove("dragging"));
  el.addEventListener("drop", (e) => {
    $("composer").classList.remove("dragging");
    if (!e.dataTransfer) return;
    if (!e.dataTransfer.files.length) {   // a link or a picture dragged from another page
      const url = (e.dataTransfer.getData("text/uri-list") || "").split(/\r?\n/).find((l) => l && !l.startsWith("#"));
      const kind = url && linkKind(url, e.dataTransfer.getData("text/html"));
      if (!kind) return;
      e.preventDefault();
      addLink(url, kind);
      $("input").focus();
      return;
    }
    e.preventDefault();
    addFiles(e.dataTransfer.files);
    $("input").focus();
  });
}
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
$("input").addEventListener("paste", (e) => {
  if (!health.images) return;
  const files = [...(e.clipboardData || {}).files || []].filter((f) => f.type.startsWith("image/"));
  if (files.length) { e.preventDefault(); addFiles(files); return; }
  // a pasted link to a picture or a video alone: attached as one, "Paste as text" undoing it
  const text = ((e.clipboardData && e.clipboardData.getData("text")) || "").trim();
  const kind = /^https?:\/\/\S+$/i.test(text) && linkKind(text);
  if (!kind) return;
  e.preventDefault();
  const a = addLink(text, kind);
  toast("info", kind === "video" ? "Video link attached" : "Picture link attached", a.name, 6000, {label: "Paste as text", run: () => {
    const i = attachments.indexOf(a);
    if (i >= 0) { attachments.splice(i, 1); renderAttachments(); }
    const t = $("input");
    t.setRangeText(text, t.selectionStart, t.selectionEnd, "end");
    autosize();
  }});
});

// ------------------------------------------------------------------ the sampling drawer
function openDrawer(open) {
  $("drawer").dataset.open = String(open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  if (open) { loadDrawer(); loadShared(); loadMcp(); }
}
function loadDrawer(s = settings) {
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === s.thinking));
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-max").value = s.max; $("s-seed").value = s.seed;
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  $("s-mcp").setAttribute("aria-checked", String(s.mcp !== false));
  $("s-share").setAttribute("aria-checked", String(sharedOn));
  outputs();
}
// "Use for other apps too": the server keeps these settings as every client's defaults (GET/POST /settings)
let sharedOn = false;
async function loadShared() {
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) sharedOn = !!(await r.json()).shared;
  } catch (e) { /* an older server: the switch just stays off */ }
  $("s-share").setAttribute("aria-checked", String(sharedOn));
}
function sharedDefaults(s) {
  const d = {reasoning_effort: s.thinking};
  if (!(+s.temperature > 0)) d.temperature = 0;
  else if (!samplingUntouched(s)) Object.assign(d, {temperature: +s.temperature, top_p: +s.top_p, top_k: +s.top_k});
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  return d;
}
async function saveShared(on, s) {
  const r = await fetch("settings", {method: "POST", headers: headers(true),
                                      body: JSON.stringify({defaults: on ? sharedDefaults(s) : null})});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  sharedOn = !!(await r.json()).shared;
}
function outputs() {
  const t = +$("s-temp").value;
  $("o-temp").textContent = t === 0 ? "0 · greedy" : t.toFixed(2);
  $("o-topp").textContent = (+$("s-topp").value).toFixed(2);
  $("o-topk").textContent = $("s-topk").value;
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  $("o-thinking").textContent = sel ? {none: "answers right away", low: "short", medium: "medium", high: "thorough (default)"}[sel.dataset.v] : "";
  for (const id of ["s-topp", "s-topk"]) $(id).disabled = t === 0;
}
for (const b of $("s-thinking").children) b.onclick = () => { for (const x of $("s-thinking").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
for (const id of ["s-temp", "s-topp", "s-topk"]) $(id).oninput = outputs;
$("s-show").onclick = () => $("s-show").setAttribute("aria-checked", String($("s-show").getAttribute("aria-checked") !== "true"));
$("s-mcp").onclick = () => $("s-mcp").setAttribute("aria-checked", String($("s-mcp").getAttribute("aria-checked") !== "true"));
$("s-share").onclick = () => $("s-share").setAttribute("aria-checked", String($("s-share").getAttribute("aria-checked") !== "true"));
$("s-reset").onclick = () => loadDrawer(DEFAULTS);
$("s-apply").onclick = async () => {
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  settings = {thinking: sel ? sel.dataset.v : "high", temperature: +$("s-temp").value, top_p: +$("s-topp").value,
              top_k: +$("s-topk").value, max: $("s-max").value.trim(), seed: $("s-seed").value.trim(),
              show: $("s-show").getAttribute("aria-checked") === "true",
              mcp: $("s-mcp").getAttribute("aria-checked") === "true"};
  store.set("sampling", settings);
  const share = $("s-share").getAttribute("aria-checked") === "true";
  openDrawer(false);
  if (share || sharedOn) {
    try {
      await saveShared(share, settings);
      toast("success", "Sampling saved", share ? "Other apps (omp, API clients) use these settings from their next request."
                                               : "Other apps use their own settings again.");
    } catch (e) {
      toast("error", "Saved here, but not for other apps", e.message, 6000);
    }
    return;
  }
  toast("success", "Sampling saved", settings.temperature === 0 ? "Greedy: the same question gives the same answer." : "");
};
$("sampling-btn").onclick = () => openDrawer(true);
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("drawer").dataset.open === "true") openDrawer(false); });

// ------------------------------------------------------------------ start
setBusy(false);
renderChat();
// /?q=... puts a question in the input (a shortcut), never sends it: any page can open this address, and a sent
// question would run with this server's MCP tools and the saved chat
const startQuestion = new URLSearchParams(location.search).get("q");
if (startQuestion) history.replaceState(null, "", location.pathname + location.hash);
loadHealth().then(loadMcp).then(() => { if (startQuestion) { $("input").value = startQuestion; autosize(); $("input").focus(); } });
showTab(location.hash.slice(1) || "chat");
poll();

// the Hardware panel's mini-cards take over below a 700px-wide container (the same threshold the CSS
// container query uses to hide the table). matchMedia would track the window, but the panel lives in a
// grid column, so a ResizeObserver on the card itself is the faithful signal; the hidden attribute
// outranks class rules, so JS flips both
// The CSS container query is the single source of truth for when the table hides; JS only mirrors its
// state so the mini-cards appear in the same frame (the hidden attribute outranks class rules, so the
// class toggle carries the display). A ResizeObserver on the card re-checks after every layout change.
const hwCard = $("hardware-title").closest(".hardware");
const hwTableWrap = document.querySelector(".gpu-table-wrap");
function syncHwCards() {
  const narrow = getComputedStyle(hwTableWrap).display === "none";
  $("gpu-cards").hidden = !narrow;
  $("gpu-cards").classList.toggle("on", narrow);
}
new ResizeObserver(syncHwCards).observe(hwCard);
syncHwCards();

// ------------------------------------------------------------------ images (POST /v1/images/generations)
$("img-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const body = {prompt, size: $("img-size").value, response_format: "b64_json"};
  if ($("img-seed").value !== "") body.seed = Number($("img-seed").value);
  $("img-go").disabled = true;
  const t0 = performance.now();
  $("img-hint").textContent = "Generating\u2026 (a minute or more on a small GPU)";
  try {
    const r = await fetch("v1/images/generations", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    for (const d of j.data) {
      const fig = document.createElement("figure");
      const img = document.createElement("img");
      img.src = "data:image/png;base64," + d.b64_json;
      img.alt = prompt;
      const cap = document.createElement("figcaption");
      cap.textContent = `${j.size}, seed ${d.seed}, ${((performance.now() - t0) / 1000).toFixed(0)} s: ${prompt}`;
      fig.append(img, cap);
      $("img-results").prepend(fig);
    }
    $("img-hint").textContent = "Done. Right-click an image to save it.";
  } catch (e) {
    $("img-hint").textContent = "";
    toast("error", "No image", String(e.message || e), 8000);
  } finally {
    $("img-go").disabled = false;
  }
};
