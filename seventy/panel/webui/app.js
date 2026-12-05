"use strict";

const TOKEN_KEY = "seventy-token";
(() => {
  const q = new URLSearchParams(location.search);
  if (q.get("token")) {
    sessionStorage.setItem(TOKEN_KEY, q.get("token"));
    history.replaceState(null, "", location.pathname);
  }
})();

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("aria-") && typeof v === "boolean") { n.setAttribute(k, String(v)); continue; }
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}

function svg(tag, attrs = {}) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}

async function api(path, opts = {}) {
  const r = await fetch(path, {
    method: opts.method || (opts.body ? "POST" : "GET"),
    headers: { "Content-Type": "application/json", "X-Seventy-Token": sessionStorage.getItem(TOKEN_KEY) || "" },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); msg = j.detail || j.error || msg; } catch (_) { }
    throw new Error(msg);
  }
  const type = r.headers.get("content-type") || "";
  return type.includes("json") ? r.json() : r.text();
}

const fmt = {
  num(v, d = 0) {
    if (v === null || v === undefined || Number.isNaN(v)) return "–";
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(1) + "B";
    if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 1 : 2) + "M";
    if (a >= 1e4) return (v / 1e3).toFixed(1) + "K";
    return v.toLocaleString(undefined, { maximumFractionDigits: d });
  },
  int(v) { return v === null || v === undefined ? "–" : Math.round(v).toLocaleString(); },
  gib(b) { return b === null || b === undefined ? "–" : b > 0 && b < 2 ** 30 ? Math.round(b / 2 ** 20) + " MiB" : (b / 2 ** 30).toFixed(b >= 10 * 2 ** 30 ? 0 : 1) + " GiB"; },
  pct(v) { return v === null || v === undefined ? "–" : (100 * v).toFixed(v >= 0.995 ? 0 : 1) + "%"; },
  secs(v) {
    if (v === null || v === undefined) return "–";
    if (v < 1) return Math.round(v * 1000) + " ms";
    if (v < 60) return v.toFixed(v < 10 ? 2 : 1) + " s";
    return (v / 60).toFixed(1) + " min";
  },
  dur(s) {
    if (!s && s !== 0) return "–";
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    return h ? `${h} h ${m} min` : m ? `${m} min` : `${Math.round(s)} s`;
  },
  time(t, long) {
    const d = new Date(t * 1000);
    const hm = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    return long ? d.toLocaleDateString([], { weekday: "short" }) + " " + hm : hm;
  },
};

/* ---------- theme ---------- */
(() => {
  const saved = localStorage.getItem("seventy-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("theme").addEventListener("click", () => {
    const dark = getComputedStyle(document.body).colorScheme.includes("dark");
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("seventy-theme", next);
    redrawCharts();
  });
})();

/* ---------- views ---------- */
let view = "dashboard";
function show(name) {
  view = name;
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-selected", b.dataset.view === name);
  for (const s of document.querySelectorAll(".view")) s.hidden = s.id !== "view-" + name;
  if (name === "start") loadStart();
  if (name === "models") loadModels();
  if (name === "log") loadLog();
  if (name === "reports") loadReports();
  if (name === "settings") loadSettings();
  if (name === "dashboard") refreshDashboard(true);
}
for (const b of document.querySelectorAll(".tabs button")) b.addEventListener("click", () => show(b.dataset.view));

/* ---------- state ---------- */
let state = null;
const STAGES = [
  ["process", "Start the engine process"], ["workers", "Start the tensor-parallel workers"], ["weights", "Load the weights"],
  ["drafter", "Load the drafter"], ["cache", "Allocate the KV cache"], ["graphs", "Capture CUDA graphs"],
  ["server", "Start the API server"], ["ready", "Ready"],
];
const STATE_LOOK = {
  cold: ["■", "Stopped"], starting: ["◌", "Starting"], ready: ["●", "Serving"], stopping: ["◌", "Stopping"], crashed: ["✕", "Crashed"],
};

async function refreshState() {
  try { state = await api("/api/state"); } catch (e) { setChip("crashed", "Panel unreachable"); return; }
  const st = state.status;
  const [ico, label] = STATE_LOOK[st.state] || ["?", st.state];
  setChip(st.state, label, ico);
  $("instance").textContent = state.instance_name ? "· " + state.instance_name : "";
  const s = st.settings;
  $("endpoint").textContent = s && st.state !== "cold" ? `http://${s.host === "0.0.0.0" ? location.hostname : s.host}:${s.port}/v1` : "";
  $("btn-stop").hidden = !["starting", "ready"].includes(st.state);
  $("btn-restart").hidden = !["ready", "crashed", "cold"].includes(st.state) || !(s || state.last_good);
  const banner = $("banner");
  if (st.state === "crashed") {
    banner.hidden = false;
    banner.className = "banner";
    banner.replaceChildren(el("strong", {}, "The engine stopped: "), st.detail || "",
      st.last_report ? el("span", {}, " · ", el("a", { href: "#", onclick: (e) => { e.preventDefault(); show("reports"); openReport(st.last_report); } }, "error report")) : "");
  } else if (st.state === "cold" && view === "dashboard") {
    banner.hidden = false;
    banner.className = "banner info";
    banner.replaceChildren("No engine is running. ", el("a", { href: "#", onclick: (e) => { e.preventDefault(); show("start"); } }, "Start one"),
      state.last_good ? el("span", {}, " or ", el("a", { href: "#", onclick: (e) => { e.preventDefault(); restart(); } }, "start the last good settings")) : "", ".");
  } else banner.hidden = true;
  renderStarting(st);
}

function setChip(kind, label, ico = "✕") {
  const c = $("state");
  c.className = "chip " + kind;
  c.querySelector(".icon").textContent = ico;
  c.querySelector(".label").textContent = label;
}

async function renderStarting(st) {
  const box = $("starting");
  if (st.state !== "starting") { box.hidden = true; return; }
  box.hidden = false;
  const s = st.settings || {};
  const skip = new Set();
  if (!s.draft_model) skip.add("drafter");
  if ((s.gpus || []).length < 2) skip.add("workers");
  if (s.cuda_graphs === false) skip.add("graphs");
  const order = STAGES.filter(([k]) => !skip.has(k));
  const at = order.findIndex(([k]) => k === st.stage);
  $("stages").replaceChildren(...order.map(([k, label], i) => {
    const cls = i < at ? "done" : i === at ? "now" : "";
    return el("li", { class: cls }, el("span", { class: "ico" }, i < at ? "✓" : i === at ? "◌" : "·"), label,
      i === at && st.detail ? el("span", { class: "muted" }, " — " + st.detail) : "");
  }));
  try {
    const text = await api("/api/log?lines=40");
    const pre = $("start-log");
    pre.textContent = text;
    pre.scrollTop = pre.scrollHeight;
  } catch (_) { }
}

$("btn-stop").addEventListener("click", async () => {
  if (!confirm("Stop the engine? Requests in progress end.")) return;
  await api("/api/stop", { method: "POST" }).catch((e) => alert(e.message));
  refreshState();
});
$("btn-cancel").addEventListener("click", async () => { await api("/api/stop", { method: "POST" }).catch(() => { }); refreshState(); });
$("btn-restart").addEventListener("click", () => restart());
async function restart() {
  try { await api("/api/restart", { method: "POST" }); show("dashboard"); } catch (e) { alert(e.message); }
  refreshState();
}

/* ---------- charts ---------- */
const COLORS = ["--series-1", "--series-2", "--series-3", "--series-4", "--series-5", "--series-6", "--series-7", "--series-8"];
const css = (v) => getComputedStyle(document.body).getPropertyValue(v).trim();

function niceTicks(max, count = 4) {
  if (!(max > 0)) max = 1;
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag;
  const top = Math.ceil(max / step) * step;
  const out = [];
  for (let v = 0; v <= top + step / 2; v += step) out.push(+v.toFixed(10));
  return out;
}

class LineChart {
  constructor(host, cfg) {
    this.cfg = cfg;
    this.card = el("div", { class: "chart" });
    this.title = el("h3", {}, cfg.title);
    this.sub = el("div", { class: "sub" }, cfg.sub || "");
    this.legend = el("div", { class: "legend" });
    this.svg = svg("svg", { width: "100%", height: cfg.height || 190, tabindex: 0, role: "img", "aria-label": cfg.title });
    this.table = el("div", { class: "table-wrap" });
    this.card.append(this.title, this.sub, this.legend, this.svg, this.table);
    host.append(this.card);
    this.hover = null;
    this.svg.addEventListener("pointermove", (e) => this.onMove(e));
    this.svg.addEventListener("pointerleave", () => { this.hover = null; this.drawHover(); });
    this.svg.addEventListener("focus", () => { if (this.hover === null && this.times.length) { this.hover = this.times.length - 1; this.drawHover(); } });
    this.svg.addEventListener("blur", () => { this.hover = null; this.drawHover(); });
    this.svg.addEventListener("keydown", (e) => {
      if (!this.times.length) return;
      if (e.key === "ArrowLeft") this.hover = Math.max(0, (this.hover ?? this.times.length) - 1);
      else if (e.key === "ArrowRight") this.hover = Math.min(this.times.length - 1, (this.hover ?? -1) + 1);
      else return;
      e.preventDefault();
      this.drawHover();
    });
    this.times = [];
  }

  update(times, series, range) {
    this.times = times;
    this.series = series;
    this.range = range;
    this.draw();
  }

  draw() {
    const { cfg, svg: s } = this;
    const W = Math.max(280, s.clientWidth || 440), H = cfg.height || 190;
    const m = { l: 50, r: this.series.length > 1 ? 112 : 70, t: 10, b: 22 };
    this.dims = { W, H, m };
    s.setAttribute("viewBox", `0 0 ${W} ${H}`);
    s.replaceChildren();
    const multi = this.series.length > 1;
    this.legend.replaceChildren(...(multi ? this.series.map((ser) =>
      el("span", {}, el("span", { class: "key", style: `background:var(${ser.color})` }), ser.name)) : []));
    const has = this.series.some((ser) => ser.values.some((v) => v !== null && v !== undefined));
    const now = Date.now() / 1000;
    const x0 = now - this.range, x1 = now;
    this.x = (t) => m.l + ((t - x0) / (x1 - x0)) * (W - m.l - m.r);
    let ymax = cfg.yMax ?? 0;
    if (cfg.yMax === undefined) for (const ser of this.series) for (const v of ser.values) if (v > ymax) ymax = v;
    const ticks = niceTicks(ymax || cfg.yFloor || 1);
    const top = ticks[ticks.length - 1];
    this.top = top;
    this.y = (v) => H - m.b - (v / top) * (H - m.t - m.b);
    for (const tv of ticks) {
      const yy = this.y(tv);
      s.append(svg("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy, stroke: tv === 0 ? css("--axis") : css("--grid"), "stroke-width": 1, "shape-rendering": "crispEdges" }));
      const t = svg("text", { x: m.l - 6, y: yy + 3.5, "text-anchor": "end" });
      t.textContent = cfg.tick ? cfg.tick(tv) : fmt.num(tv, 2);
      s.append(t);
    }
    const long = this.range > 86400;
    const nx = Math.max(2, Math.min(6, Math.floor((W - m.l - m.r) / 90)));
    for (let i = 0; i <= nx; i++) {
      const t = x0 + ((x1 - x0) * i) / nx;
      const lbl = svg("text", { x: this.x(t), y: H - 6, "text-anchor": i === 0 ? "start" : i === nx ? "end" : "middle" });
      lbl.textContent = fmt.time(t, long);
      s.append(lbl);
    }
    if (!has) {
      const t = svg("text", { x: (m.l + W - m.r) / 2, y: (m.t + H - m.b) / 2, "text-anchor": "middle" });
      t.textContent = cfg.empty || "No data in this range";
      s.append(t);
      this.renderTable();
      return;
    }
    const ends = [];
    this.series.forEach((ser) => {
      const color = css(ser.color);
      let d = "", area = "", open = false, firstX = 0, lastX = 0, last = null;
      ser.values.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(v)) {
          if (open && !multi) area += `L${lastX},${this.y(0)}L${firstX},${this.y(0)}Z`;
          open = false;
          return;
        }
        const px = this.x(this.times[i]), py = this.y(Math.min(v, top));
        if (!open) { d += `M${px},${py}`; if (!multi) area += `M${px},${this.y(0)}L${px},${py}`; firstX = px; open = true; }
        else { d += `L${px},${py}`; if (!multi) area += `L${px},${py}`; }
        lastX = px;
        last = [px, py, v];
      });
      if (open && !multi) area += `L${lastX},${this.y(0)}L${firstX},${this.y(0)}Z`;
      if (!multi && area) s.append(svg("path", { d: area, fill: color, "fill-opacity": 0.1, stroke: "none" }));
      s.append(svg("path", { d, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      if (last) ends.push({ ser, color, x: last[0], y: last[1], v: last[2] });
    });
    ends.sort((a, b) => a.y - b.y);
    let prevY = -1e9;
    for (const e of ends) {
      s.append(svg("circle", { cx: e.x, cy: e.y, r: 4, fill: e.color, stroke: css("--surface-1"), "stroke-width": 2 }));
      if (e.y - prevY < 13) continue;
      prevY = e.y;
      const t = svg("text", { x: e.x + 8, y: e.y + 4, class: "end-label" });
      t.textContent = (multi ? e.ser.name + " " : "") + (cfg.fmt || fmt.num)(e.v);
      s.append(t);
    }
    this.hoverLayer = svg("g");
    s.append(this.hoverLayer);
    this.drawHover();
    this.renderTable();
  }

  onMove(e) {
    if (!this.times.length || !this.dims) return;
    const r = this.svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * this.dims.W;
    let best = 0, bd = Infinity;
    this.times.forEach((t, i) => { const d = Math.abs(this.x(t) - px); if (d < bd) { bd = d; best = i; } });
    this.hover = best;
    this.pointer = [e.clientX, e.clientY];
    this.drawHover();
  }

  drawHover() {
    const tip = $("tooltip");
    if (!this.hoverLayer) return;
    this.hoverLayer.replaceChildren();
    if (this.hover === null || this.hover >= this.times.length) { if (tip.owner === this) tip.hidden = true; return; }
    const i = this.hover, { H, m } = this.dims, x = this.x(this.times[i]);
    this.hoverLayer.append(svg("line", { x1: x, x2: x, y1: m.t, y2: H - m.b, stroke: css("--axis"), "stroke-width": 1 }));
    const rows = [];
    for (const ser of this.series) {
      const v = ser.values[i];
      if (v !== null && v !== undefined) this.hoverLayer.append(svg("circle", { cx: x, cy: this.y(Math.min(v, this.top)), r: 4, fill: css(ser.color), stroke: css("--surface-1"), "stroke-width": 2 }));
      rows.push(el("div", { class: "tt-row" }, el("span", { class: "key", style: `background:var(${ser.color})` }),
        el("strong", {}, v === null || v === undefined ? "–" : (this.cfg.fmt || fmt.num)(v)), el("span", { class: "name" }, ser.name)));
    }
    tip.replaceChildren(el("div", { class: "tt-time" }, new Date(this.times[i] * 1000).toLocaleString()), ...rows);
    tip.hidden = false;
    tip.owner = this;
    const r = this.svg.getBoundingClientRect();
    const cx = r.left + (x / this.dims.W) * r.width;
    const w = tip.offsetWidth || 160;
    tip.style.left = (cx + 14 + w > innerWidth ? cx - w - 14 : cx + 14) + "px";
    tip.style.top = (r.top + 10) + "px";
  }

  renderTable() {
    if (!$("show-tables").checked || !this.times.length) { this.table.replaceChildren(); return; }
    const head = el("tr", {}, el("th", {}, "Time"), ...this.series.map((s) => el("th", {}, s.name + (this.cfg.unit ? ` (${this.cfg.unit})` : ""))));
    const body = [];
    for (let i = this.times.length - 1; i >= 0; i--) {
      body.push(el("tr", {}, el("td", {}, new Date(this.times[i] * 1000).toLocaleTimeString()),
        ...this.series.map((s) => el("td", {}, s.values[i] === null || s.values[i] === undefined ? "–" : (this.cfg.fmt || fmt.num)(s.values[i])))));
    }
    this.table.replaceChildren(el("table", { class: "data" }, el("thead", {}, head), el("tbody", {}, ...body)));
  }
}

const RANGES = [["5 min", 300], ["15 min", 900], ["1 h", 3600], ["6 h", 21600], ["24 h", 86400], ["7 days", 604800]];
let range = +(localStorage.getItem("seventy-range") || 900);
$("ranges").replaceChildren(...RANGES.map(([label, secs]) => el("button", {
  "aria-pressed": secs === range, onclick: () => {
    range = secs; localStorage.setItem("seventy-range", secs);
    for (const b of $("ranges").children) b.setAttribute("aria-pressed", b.textContent.replace("✓ ", "") === label);
    refreshDashboard(true);
  },
}, label)));
$("show-tables").addEventListener("change", () => redrawCharts());

const charts = {};
let hist = [];
const eng = (k) => hist.map((h) => (h.engine ? h.engine[k] ?? null : null));
const gpuSeries = (k, scale = 1) => {
  const n = Math.max(0, ...hist.map((h) => (h.gpus || []).length));
  return Array.from({ length: n }, (_, g) => ({
    name: "GPU " + g, color: COLORS[g % 8],
    values: hist.map((h) => (h.gpus && h.gpus[g] && h.gpus[g][k] !== null && h.gpus[g][k] !== undefined ? h.gpus[g][k] * scale : null)),
  }));
};
const CHARTS = [
  ["gen", { title: "Generated tokens per second", sub: "all streams together", unit: "tok/s" },
    () => [{ name: "Generated", color: COLORS[0], values: eng("gen_tps") }]],
  ["prompt", { title: "Prompt tokens per second", sub: "prompt tokens computed (prefix-cache hits excluded)", unit: "tok/s" },
    () => [{ name: "Prompt", color: COLORS[0], values: eng("prompt_tps") }]],
  ["ttft", { title: "Time to first token", sub: "median (p50) and 95th percentile (p95) of the requests in each interval", unit: "s", fmt: fmt.secs, tick: fmt.secs },
    () => [{ name: "p50", color: COLORS[0], values: eng("ttft_p50") }, { name: "p95", color: COLORS[1], values: eng("ttft_p95") }]],
  ["reqs", { title: "Requests", sub: "in the running batch and waiting for a slot", fmt: fmt.int },
    () => [{ name: "Running", color: COLORS[0], values: eng("running") }, { name: "Waiting", color: COLORS[1], values: eng("waiting") }]],
  ["kv", { title: "KV cache in use", sub: "share of the KV cache blocks", yMax: 1, fmt: fmt.pct, tick: (v) => Math.round(v * 100) + "%" },
    () => [{ name: "KV cache", color: COLORS[0], values: eng("kv_usage") }]],
  ["spec", { title: "Tokens per verify step", sub: "accepted drafts plus the target's own token", fmt: (v) => v.toFixed(2) },
    () => [{ name: "Tokens per step", color: COLORS[0], values: eng("tokens_per_step") }]],
  ["cache", { title: "Prompt tokens from the prefix cache", sub: "share of prompt tokens not computed again", yMax: 1, fmt: fmt.pct, tick: (v) => Math.round(v * 100) + "%" },
    () => [{ name: "Reused", color: COLORS[0], values: eng("cache_hit") }]],
  ["gutil", { title: "GPU utilization", yMax: 100, fmt: (v) => Math.round(v) + "%", tick: (v) => v + "%" }, () => gpuSeries("util")],
  ["gpow", { title: "GPU power", fmt: (v) => Math.round(v) + " W", tick: (v) => v + " W" }, () => gpuSeries("power")],
  ["gmem", { title: "GPU memory used", fmt: (v) => v.toFixed(1) + " GiB", tick: (v) => +v.toFixed(2) + " GiB" }, () => gpuSeries("memory_used", 1 / 2 ** 30)],
  ["gtemp", { title: "GPU temperature", fmt: (v) => Math.round(v) + " °C", tick: (v) => v + " °C" }, () => gpuSeries("temperature")],
  ["cpu", { title: "Host CPU", yMax: 100, fmt: (v) => Math.round(v) + "%", tick: (v) => v + "%" },
    () => [{ name: "CPU", color: COLORS[0], values: hist.map((h) => h.cpu ?? null) }]],
];

function redrawCharts() {
  const times = hist.map((h) => h.t);
  for (const [key, cfg, fn] of CHARTS) {
    if (!charts[key]) charts[key] = new LineChart($("charts"), cfg);
    charts[key].update(times, fn(), range);
  }
  renderTiles();
}

let lastHistory = 0;
async function refreshDashboard(force) {
  if (view !== "dashboard") return;
  const now = Date.now();
  if (!force && range > 3600 && now - lastHistory < 30000) return;
  lastHistory = now;
  for (const c of Object.values(charts)) c.card.classList.add("loading");
  try { hist = await api(`/api/history?seconds=${range}&points=${range <= 900 ? 450 : 600}`); } catch (_) { }
  for (const c of Object.values(charts)) c.card.classList.remove("loading");
  redrawCharts();
}

function renderTiles() {
  const last = hist.length ? hist[hist.length - 1] : null;
  const e = last && last.engine;
  const gpus = (last && last.gpus) || [];
  const power = gpus.reduce((a, g) => a + (g.power || 0), 0);
  const info = state && state.engine;
  const restarts = state && state.status.restarts ? state.status.restarts.length : 0;
  const drafter = state && state.status.settings ? state.status.settings.draft_model : null;
  const tiles = [
    ["Tokens per second", e ? fmt.num(e.gen_tps, 1) : "–", e ? `generated · prompt ${fmt.num(e.prompt_tps, 0)}` : "no engine"],
    ["Requests running", e ? fmt.int(e.running) : "–", e ? `${fmt.int(e.waiting)} waiting` : ""],
    ["Time to first token", e && e.ttft_p50 !== null && e.ttft_p50 !== undefined ? fmt.secs(e.ttft_p50) : "–", e && e.ttft_p95 ? `p95 ${fmt.secs(e.ttft_p95)}` : "p50, last interval"],
    ["KV cache in use", e ? fmt.pct(e.kv_usage) : "–", info ? `${fmt.num(info.kv_tokens)} tokens per GPU` : ""],
    ["Tokens per step", e && e.tokens_per_step ? e.tokens_per_step.toFixed(2) : "–", info && info.draft ? (drafter === "mtp" ? "MTP verify" : "DFlash2 verify") : "no drafter"],
    ["Prefix cache reuse", e && e.cache_hit !== null && e.cache_hit !== undefined ? fmt.pct(e.cache_hit) : "–", "of prompt tokens"],
    ["GPU power", gpus.length ? Math.round(power) + " W" : "–", gpus.length ? `${gpus.length} GPUs` : ""],
    ["Uptime", state && state.status.ready_at ? fmt.dur(Date.now() / 1000 - state.status.ready_at) : "–",
      restarts ? `${restarts} automatic restart${restarts === 1 ? "" : "s"}` : ""],
  ];
  $("tiles").replaceChildren(...tiles.map(([l, v, s]) => el("div", { class: "tile" }, el("div", { class: "t-label" }, l), el("div", { class: "t-value" }, v), el("div", { class: "t-sub" }, s))));
}
addEventListener("resize", () => { clearTimeout(window._rz); window._rz = setTimeout(redrawCharts, 150); });

/* ---------- start ---------- */
let inv = null, modelList = [], planTimer = null, adapters = [];
const field = {
  model: "f-model", draft_model: "f-draft", mtp_tokens: "f-mtp", max_model_len: "f-maxlen", max_num_seqs: "f-seqs", gpu_memory_utilization: "f-util",
  prefill_budget: "f-prefill", kv_cache_dtype: "f-kv", max_images_per_request: "f-images", max_videos_per_request: "f-videos",
  max_image_pixels: "f-pixels", served_model_name: "f-name", host: "f-host", port: "f-port", api_key: "f-key",
  yarn_factor: "f-yarn", activation_reserve: "f-reserve", max_tokens_default: "f-maxtok",
  expert_profile: "f-profile", mtp_experts: "f-mtpx",
};

/* The plan's activation reserve (shown while the reserve is automatic) and the checked expert profile. */
let planReserve = null, profileOk = null;

/* ---------- sliders: every option with a range is a slider with its value in a small box beside it ---------- */
const sliders = {};
function slider(id, o) {
  const num = $(id);
  const range = el("input", { type: "range", min: o.min, max: o.max, step: o.step || 1, "aria-label": o.label });
  const wrap = el("span", { class: "slider" });
  const pill = o.autoText ? el("span", { class: "slider-auto" }, o.autoText) : null;
  num.replaceWith(wrap);
  wrap.append(range, num);
  if (pill) wrap.append(pill);
  num.classList.add("slider-num");
  const s = { range, o };
  s.sync = () => {
    const auto = num.value === "" && o.autoValue ? o.autoValue() : null;
    if (o.autoValue) num.placeholder = auto ?? "";
    const v = num.value === "" ? (auto ?? (o.empty === "max" ? range.max : range.min)) : num.value;
    range.value = v;
    range.disabled = num.disabled;
    wrap.classList.toggle("auto", !!pill && num.value === "");
  };
  range.addEventListener("input", () => {
    const atEmpty = (o.empty === "max" && +range.value >= +range.max) || (o.empty === "min" && +range.value <= +range.min);
    num.value = atEmpty ? "" : range.value;
    num.dispatchEvent(new Event("input", { bubbles: true }));
  });
  num.addEventListener("input", s.sync);
  num.addEventListener("change", s.sync);
  sliders[id] = s;
  s.sync();
}
function syncSliders() { for (const s of Object.values(sliders)) s.sync(); }
slider("f-mtp", { min: 1, max: 7, label: "MTP draft tokens per step" });
slider("f-yarn", { min: 1, max: 8, step: 0.25, empty: "min", autoText: "Off", label: "YaRN factor" });
slider("f-maxlen", { min: 4096, max: 262144, step: 4096, label: "Maximum context per request" });
slider("f-seqs", { min: 1, max: 64, label: "Concurrent streams" });
slider("f-util", { min: 0.5, max: 1, step: 0.01, label: "GPU memory budget" });
slider("f-offload", { min: 0, max: 95, step: 5, label: "Experts in host memory" });
slider("f-prefill", { min: 512, max: 32768, step: 512, label: "Prompt tokens per step" });
slider("f-reserve", { min: 0.25, max: 16, step: 0.25, empty: "min", label: "Activation reserve",
  autoValue: () => (planReserve ? Math.min(16, Math.max(0.25, planReserve / 2 ** 30)).toFixed(2) : null) });
slider("f-images", { min: 0, max: 64, label: "Images per request" });
slider("f-videos", { min: 0, max: 16, label: "Videos per request" });
slider("f-pixels", { min: 262144, max: 16777216, step: 262144, empty: "max", autoText: "Model limit", label: "Largest image" });
slider("f-maxtok", { min: 0, max: 65536, step: 256, empty: "min", autoText: "No limit", label: "Default reply limit" });
slider("f-entries", { min: 1, max: 8, label: "Saved prompts per stream" });
slider("f-hostcache", { min: 0, max: 128, empty: "min", autoText: "Off", label: "Prefix cache in host memory" });

async function loadStart() {
  try {
    [inv, modelList] = await Promise.all([api("/api/inventory"), api("/api/models")]);
    adapters = (await api("/api/recommended").catch(() => [])).filter((r) => r.adapter);
  } catch (e) { $("machine").textContent = e.message; return; }
  renderMachine();
  const targets = modelList.filter((m) => m.kind === "target");
  $("f-model").replaceChildren(...(targets.length ? targets : [{ path: "", name: "No models found (see Models)", ok: false }]).map((m) =>
    el("option", { value: m.path, disabled: !m.ok || !m.path }, `${m.name}${m.size ? " (" + fmt.gib(m.size) + ")" : ""}${m.ok ? "" : " — cannot serve"}`)));
  $("f-gpus").replaceChildren(...inv.gpus.map((g) => el("label", {},
    el("input", { type: "checkbox", value: g.id, checked: true, onchange: schedulePlan }),
    el("span", { class: "gname" }, `GPU ${g.id}`), el("span", {}, `${g.name} · ${fmt.gib(g.memory_total)}`),
    el("span", { class: "muted" }, `NVLink to ${Object.keys(g.links).length} GPU(s)`))));
  const s = (state && (state.last_settings || state.last_good)) || {};
  if (s.model && targets.some((m) => m.path === s.model)) $("f-model").value = s.model;
  else { const ok = targets.find((m) => m.ok); if (ok) $("f-model").value = ok.path; }
  renderDrafters("draft_model" in s ? s.draft_model || "" : undefined);
  if (s.gpus) for (const c of $("f-gpus").querySelectorAll("input")) c.checked = s.gpus.includes(+c.value);
  for (const [k, id] of Object.entries(field)) if (k in s && s[k] !== null && k !== "model" && k !== "draft_model" && k !== "api_key") $(id).value = s[k];
  if ("thinking" in s) $("f-think").value = s.thinking ? "1" : "0";
  if (s.loop_passes) $("f-loop").value = String(s.loop_passes);
  $("f-preserve").checked = s.preserve_thinking !== false;
  if ("cuda_graphs" in s) $("f-graphs").checked = s.cuda_graphs;
  if ("gguf_int8" in s) $("f-int8").checked = !!s.gguf_int8;
  if ("dense_q8" in s) $("f-q8").checked = !!s.dense_q8;
  if (s.ngram_table) $("f-ngram").value = s.ngram_table;
  mtpByHand = !!s.mtp_tokens;
  mtpDefault();
  if ("prefix_cache" in s) $("f-prefix").checked = s.prefix_cache;
  prefixState();
  if ("vision" in s) wantVision = s.vision !== false;
  if ("expert_offload" in s) $("f-offload").value = Math.round((s.expert_offload || 0) * 100);
  if (!s.yarn_factor || s.yarn_factor <= 1) $("f-yarn").value = "";
  $("f-entries").value = s.cache_entries ? Math.min(8, Math.max(1, Math.round(s.cache_entries / (s.max_num_seqs || 8)))) : 3;
  hostCacheState(s.host_cache_gib);
  keyState();
  if ($("f-profile").value.trim()) checkProfile();
  nameByHand = !!s.served_model_name && s.served_model_name !== defaultName();
  if (!nameByHand) $("f-name").value = defaultName();
  yarnState();
  const ctk = { ...(s.chat_template_kwargs || {}) };
  if ("preserve_thinking" in ctk) {
    if (!("preserve_thinking" in s)) $("f-preserve").checked = ctk.preserve_thinking === true;
    delete ctk.preserve_thinking;
  }
  $("f-ctk").value = Object.keys(ctk).length ? JSON.stringify(ctk) : "";
  modelNote();
  if (!targets.length) $("model-note").replaceChildren("No model on this machine yet: open ",
    el("a", { href: "#", onclick: (e) => { e.preventDefault(); show("models"); } }, "Models"), " and download a recommended model.");
  syncSliders();
  schedulePlan();
}

function renderMachine() {
  if (inv.error) { $("machine").replaceChildren(el("div", { class: "error" }, inv.error)); return; }
  const dl = el("dl", { class: "machine-grid" },
    el("dt", {}, "GPUs"), el("dd", {}, inv.gpus.length ? `${inv.gpus.length} × ${inv.gpus[0].name}` : "none found"),
    el("dt", {}, "Driver"), el("dd", {}, inv.driver),
    el("dt", {}, "CPU"), el("dd", {}, `${inv.cpu} (${inv.cpu_threads} threads)`),
    el("dt", {}, "RAM"), el("dd", {}, `${fmt.gib(inv.ram_available)} free of ${fmt.gib(inv.ram_total)}`),
    el("dt", {}, "Disk"), el("dd", {}, `${fmt.gib(inv.disk_free)} free at `, el("span", { class: "mono" }, inv.disk_path)));
  const ids = inv.gpus.map((g) => g.id);
  const links = ids.length > 1 ? el("table", { class: "links" },
    el("tr", {}, el("th", {}, "NVLink"), ...ids.map((i) => el("th", {}, "GPU " + i))),
    ...inv.gpus.map((g) => el("tr", {}, el("th", {}, "GPU " + g.id), ...ids.map((j) => el("td", {}, j === g.id ? "–" : String(g.links[j] || 0)))))) : "";
  $("machine").replaceChildren(dl, links, ids.length > 1 ? el("div", { class: "note" }, "Links between each pair of GPUs.") : "");
}

function modelNote() {
  const m = modelList.find((x) => x.path === $("f-model").value);
  const n = $("model-note");
  if (!m) { n.textContent = ""; return; }
  const d = m.details || {};
  n.textContent = m.ok ? `${d.architecture || ""} · ${d.layers} layers · weights ${d.weights} · ${d.vision ? "images and video" : "text only"} · up to ${fmt.int(d.max_context)} tokens of context`
    : "Cannot serve: " + (m.reasons || []).join("; ");
  contextRange();
  visionState();
}

function contextRange() {
  const m = currentModel(), d = (m && m.details) || {};
  if (!d.max_context) return;
  const yarn = Math.max(1, +$("f-yarn").value || 1), top = Math.round(d.max_context * yarn), r = sliders["f-maxlen"].range;
  const wasTop = !$("f-maxlen").value || +$("f-maxlen").value >= +r.max;
  r.max = top;
  if (wasTop || +$("f-maxlen").value > top) $("f-maxlen").value = top;
  sliders["f-maxlen"].sync();
  yarnState();
}
function yarnState() {
  const f = +$("f-yarn").value || 1, m = currentModel(), d = (m && m.details) || {}, p = $("yarn-state");
  p.classList.toggle("on", f > 1);
  p.textContent = f > 1 ? `On · ${Math.round((d.max_context || 262144) * f / 1024)}K tokens` : "Off";
}
function keyState() {
  const on = !!$("f-key").value, p = $("key-state");
  p.classList.toggle("on", on);
  p.textContent = on ? "Set: programs must send this key" : "None: any program that reaches the port can call the API";
}
$("f-key").addEventListener("input", keyState);
$("f-yarn").addEventListener("input", () => { contextRange(); yarnState(); });

let wantVision = true;
function currentModel() { return modelList.find((x) => x.path === $("f-model").value); }
function modelHasVision() { const m = currentModel(); return !!(m && m.details && m.details.vision); }
function modelCanOffload() { const m = currentModel(); return !!(m && m.details && m.details.offload); }
let nameByHand = false;
/* The model name in the API when none is set: the name part of the model ID, else the folder name (seventy.hub). */
function defaultName() { const m = currentModel(); return m ? m.name.split("/").pop() : ""; }

/* The loop adapter (Models page) that fits the model: its layers, hidden size, experts and hyper-connection
   streams; installed or not. */
function modelAdapter() {
  const m = currentModel(), d = (m && m.details) || {};
  return adapters.find((a) => a.fits && a.fits.layers === d.layers && a.fits.hidden === d.hidden
    && (a.fits.experts === undefined || a.fits.experts === (d.experts || 0))
    && (a.fits.streams || 1) === (d.streams || 1));
}
function loopState() {
  const a = modelAdapter(), ok = !!(a && a.installed);
  $("f-loop").disabled = !ok;
  $("f-loop-box").classList.toggle("disabled", !ok);
  if (!ok) $("f-loop").value = "1";
  for (const o of $("f-loop").options) {
    const v = +o.value;
    o.textContent = v === 1 ? "Off: the model as it is" : `${v} passes${a && a.passes === v ? " (the adapter's default)" : ""}`;
    o.disabled = !!(a && a.max_passes && v > a.max_passes);
  }
  if ($("f-loop").selectedOptions[0] && $("f-loop").selectedOptions[0].disabled) $("f-loop").value = String(a.passes || 1);
  const n = $("loop-note");
  const m = currentModel();
  const other = ok && a.base && m && !`${m.name} ${m.path}`.toLowerCase().includes(a.base.toLowerCase());
  n.replaceChildren(ok ? `Adapter: ${a.repo}.${other ? ` It was trained for ${a.base}; with this model the results can differ.` : ""}`
    : a ? "" : "No loop adapter for this model.");
  if (a && !ok) n.append("Download the loop adapter on ", el("a", { href: "#", onclick: (e) => { e.preventDefault(); show("models"); } }, "Models"), " to use it.");
}
$("f-loop").addEventListener("change", schedulePlan);

function modelIsGguf() { const m = currentModel(); return !!(m && m.details && m.details.weights === "gguf"); }
function ggufMoe() { const m = currentModel(); return modelIsGguf() && !!(m.details && m.details.moe); }
let mtpByHand = false;
function mtpDefault() {
  const m = currentModel(), d = (m && m.details) || {};
  if (!mtpByHand && d.mtp_tokens) { $("f-mtp").value = d.mtp_tokens; syncSliders(); }
}

function visionState() {
  loopState();
  const gguf = modelIsGguf();
  $("f-int8").disabled = !gguf;
  $("f-int8-box").classList.toggle("disabled", !gguf);
  $("f-q8").disabled = gguf;
  $("f-q8-box").classList.toggle("disabled", gguf);
  const cur = currentModel(), table = !!(cur && cur.details && (cur.details.streams || 1) > 1);
  $("f-ngram").disabled = !table;
  $("f-ngram-box").classList.toggle("disabled", !table);
  $("f-mtpx-box").hidden = $("f-draft").value !== "mtp" || !ggufMoe();
  const off = modelCanOffload();
  $("f-offload").disabled = !off;
  $("f-offload-box").classList.toggle("disabled", !off);
  $("f-profile").disabled = !off;
  $("btn-profile").disabled = !off;
  $("f-profile-box").classList.toggle("disabled", !off);
  const has = modelHasVision(), box = $("f-vision");
  box.disabled = !has;
  box.checked = has && wantVision;
  box.closest("label").classList.toggle("disabled", !has);
  for (const id of ["f-images", "f-videos", "f-pixels"]) {
    $(id).disabled = !box.checked;
    $(id).closest("label").classList.toggle("disabled", !box.checked);
  }
  syncSliders();
}
$("f-vision").addEventListener("change", () => { wantVision = $("f-vision").checked; visionState(); schedulePlan(); });

function renderDrafters(want) {
  const m = modelList.find((x) => x.path === $("f-model").value);
  const mtp = !!(m && m.details && m.details.mtp);
  const target = (m && m.details) || {};
  const fitsTarget = (d) => d.ok &&
    (!d.details || d.details.exp == null || d.details.exp === (target.streams || 1) > 1) &&
    (!d.details || !d.details.hidden || d.details.hidden === target.hidden) &&
    (!d.details || !d.details.target_layers || !target.layers || Math.max(...d.details.target_layers) < target.layers);
  const drafters = modelList.filter((x) => x.kind === "drafter");
  $("f-draft").replaceChildren(el("option", { value: "" }, "None"),
    el("option", { value: "mtp", disabled: !mtp }, mtp ? "MTP layer of the model (no download)" : "MTP layer of the model (this model has none)"),
    ...drafters.map((d) => el("option", { value: d.path, disabled: !fitsTarget(d) },
      `DFlash2: ${d.name} (${fmt.gib(d.size)})` + (d.ok && !fitsTarget(d) ? " — for another model" : ""))));
  const name = (m && m.name) || "";
  const pairs = (d) => !d.details || !d.details.default_with || d.details.default_with.some((r) =>
    r === name || (!name.includes("/") && r.split("/").pop() === name));
  const valid = want === "" || (want === "mtp" && mtp) || drafters.some((d) => fitsTarget(d) && d.path === want);
  const first = drafters.find((d) => fitsTarget(d) && pairs(d)) || (mtp ? { path: "mtp" } : drafters.find(fitsTarget));
  $("f-draft").value = valid ? want : (first || { path: "" }).path;
  draftNote();
}

function draftNote() {
  const v = $("f-draft").value;
  $("f-mtp-box").hidden = v !== "mtp";
  $("f-mtpx-box").hidden = v !== "mtp" || !ggufMoe();
  const m = modelList.find((x) => x.path === $("f-model").value);
  const both = !(m && m.details && (m.details.streams || 1) > 1) ? " On 4 GPUs, MTP and DFlash2 are about equally fast." : "";
  const d = modelList.find((x) => x.kind === "drafter" && x.path === v);
  const note = d && d.details && d.details.note ? " " + d.details.note : "";
  $("draft-note").textContent = v === "mtp"
    ? "The MTP layer of the model drafts the tokens. You do not download a drafter." + both
    : v ? "The DFlash2 drafter drafts the tokens." + note + both
      : "Without a drafter, each step makes one token for each stream.";
}

function settingsFromForm() {
  const num = (id) => ($(id).value === "" ? null : +$(id).value);
  return {
    model: $("f-model").value, draft_model: $("f-draft").value || null, mtp_tokens: num("f-mtp") || null,
    mtp_experts: ggufMoe() && $("f-draft").value === "mtp" ? $("f-mtpx").value : "model",
    gguf_int8: modelIsGguf() && $("f-int8").checked,
    dense_q8: !modelIsGguf() && $("f-q8").checked,
    ngram_table: $("f-ngram").value,
    gpus: [...$("f-gpus").querySelectorAll("input:checked")].map((c) => +c.value),
    max_model_len: num("f-maxlen"), max_num_seqs: num("f-seqs") || 8, gpu_memory_utilization: Math.min(1, num("f-util") || 1),
    prefill_budget: num("f-prefill") || 8192, kv_cache_dtype: $("f-kv").value, thinking: $("f-think").value === "1",
    preserve_thinking: $("f-preserve").checked,
    max_images_per_request: num("f-images") ?? 20, max_videos_per_request: num("f-videos") ?? 1, max_image_pixels: num("f-pixels"),
    served_model_name: $("f-name").value || null, host: $("f-host").value, port: num("f-port") || 8000,
    api_key: $("f-key").value || null, cuda_graphs: $("f-graphs").checked, prefix_cache: $("f-prefix").checked,
    vision: modelHasVision() ? $("f-vision").checked : true,
    expert_offload: modelCanOffload() ? Math.min(95, Math.max(0, num("f-offload") || 0)) / 100 : 0,
    expert_profile: modelCanOffload() && profileChecked() ? profileOk.path : null,
    yarn_factor: num("f-yarn") > 1 ? num("f-yarn") : null, activation_reserve: num("f-reserve"),
    cache_entries: entriesSetting(), host_cache_gib: num("f-hostcache") || 0, max_tokens_default: num("f-maxtok") || null,
    chat_template_kwargs: templateKwargs(),
    loop_adapter: +$("f-loop").value > 1 && modelAdapter() ? modelAdapter().path : null,
    loop_passes: +$("f-loop").value > 1 && modelAdapter() ? +$("f-loop").value : 1,
  };
}

/* The prefix cache in host memory: the slider reaches the machine's RAM; a start without a saved value takes a
   quarter of the free RAM, as the engine does by default; 0 shows as Off at the left end. */
function hostCacheState(saved) {
  const total = Math.max(1, Math.floor((inv && inv.ram_total || 0) / 2 ** 30));
  sliders["f-hostcache"].range.max = total;
  const gib = saved ?? Math.floor((inv && inv.ram_available || 0) / 2 ** 30 / 4);
  $("f-hostcache").value = gib > 0 ? Math.min(total, gib) : "";
  sliders["f-hostcache"].sync();
}

/* The prefix cache keeps 3 earlier prompts per stream by default (cache_entries 0); another count per stream is
   sent as the total besides the running streams. */
function entriesSetting() {
  const per = Math.min(8, Math.max(1, +$("f-entries").value || 3));
  return per === 3 ? 0 : per * (+$("f-seqs").value || 8);
}

/* The expert profile file: only a path that the panel checked for this model is used (a file that is not a profile
   would stop the engine at start); any other path leaves the built-in profile. */
function profileChecked() {
  return !!profileOk && profileOk.input === $("f-profile").value.trim() && profileOk.model === $("f-model").value;
}
function profileNote(text, kind) {
  const n = $("profile-note");
  n.className = "field-note" + (kind ? " " + kind : "");
  n.textContent = text;
}
async function checkProfile() {
  const input = $("f-profile").value.trim();
  if (!input) { profileOk = null; profileNote("The model's built-in profile."); schedulePlan(); return; }
  profileNote("Checking…");
  try {
    const r = await api("/api/expert_profile", { body: { path: input, model: $("f-model").value } });
    if (input !== $("f-profile").value.trim()) return;
    profileOk = r.ok ? { input, model: $("f-model").value, path: r.path } : null;
    profileNote((r.ok ? "✓ " : "✕ ") + r.message[0].toUpperCase() + r.message.slice(1) +
      (r.ok ? "." : ". The built-in profile is used."), r.ok ? "ok" : "bad");
  } catch (e) { profileOk = null; profileNote("✕ " + e.message, "bad"); }
  schedulePlan();
}
$("btn-profile").addEventListener("click", checkProfile);
$("f-profile").addEventListener("input", () => {
  profileOk = null;
  profileNote($("f-profile").value.trim() ? "Not checked yet: select Check. The built-in profile is used until then."
    : "The model's built-in profile.");
});

function templateKwargs() {
  const t = $("f-ctk").value.trim();
  $("f-ctk").classList.remove("invalid");
  if (!t) return null;
  try {
    const v = JSON.parse(t);
    if (v && typeof v === "object" && !Array.isArray(v)) return v;
  } catch (e) { /* shown below */ }
  $("f-ctk").classList.add("invalid");
  return null;
}

function schedulePlan() { clearTimeout(planTimer); planTimer = setTimeout(runPlan, 250); }

/* ---------- option help: one popout for the "?" buttons of the Start page ---------- */
const TIPS = {
  maxlen: ["Maximum context per request",
    "The longest one conversation can get: the prompt and the reply together, in tokens (a token is about three quarters of a word). A longer prompt is refused, and a reply stops when it reaches this length.",
    "It does not reserve memory: all requests share one KV cache. Keep the model's limit unless you want to stop very long requests."],
  seqs: ["Concurrent streams",
    "How many requests the engine works on at the same time. Other requests wait in a queue. More streams give more tokens per second in total, but each one gets a little slower.",
    "Each stream keeps a state in GPU memory, so more streams leave a smaller KV cache. Use 1 or 2 for one person, 8 for several users or agents."],
  util: ["GPU memory budget",
    "The part of each GPU's memory that seventy may use: 1.00 is all of it. When the engine starts, it measures the memory that its largest steps need (a full prompt step, the largest image, the CUDA graphs) and keeps exactly that free, so 1.00 is safe.",
    "Lower it only if another program must use these GPUs while seventy runs."],
  prefill: ["Prompt tokens per step",
    "How much of a new prompt the engine reads in one step. Larger values read long prompts faster.",
    "The engine keeps memory free for one step of this size, so smaller values leave a bigger KV cache, and the replies of the other streams keep flowing more smoothly while a long prompt loads. The default suits most uses."],
  ngram: ["N-gram table (Qwen4)",
    "Qwen4 models look up rows of a large n-gram table (11 to 21 GB) for every token. The GPUs never hold it. Copy in host memory reads the table once when the model loads and keeps it in pinned memory: the fastest, but it needs that much free memory. Read from the file as used reads only the rows that requests need; the system keeps them in its cache while memory is free. Stream from the file reads the rows for each step and keeps almost nothing in memory: the slowest, for machines with little memory; a fast NVMe disk helps. Automatic copies the table when it takes at most half of the free memory, else reads it from the file as used."],
  kv: ["KV cache format",
    "The KV cache is the model's memory of each conversation. INT8 stores it in half the memory of FP16, so it holds about twice as many tokens (longer contexts or more streams), with a very small effect on the answers.",
    "Choose FP16 only if you need the exact values and have memory to spare."],
  think: ["Thinking by default",
    "When it is on, the model writes out its reasoning before the answer. This gives better answers to hard questions, but uses more tokens and time.",
    "Each request can still turn it on or off (chat_template_kwargs: enable_thinking)."],
  loop: ["Loop passes (recurrent depth)",
    "With a loop adapter (Models page), the model runs its middle layers more than once for each token, with small trained layers between the passes. On the 30 problems of AIME 2025 with replies of up to 16,384 tokens, Qwen3.8-27B solved 26 with 3 passes (1 pass: 15), Qwen3.8 Flash-Next 24 with 2 passes (19), and Qwen3.6-35B-A3B 13 with 3 passes (4), with 22 to 38 % fewer tokens. On easy tasks there is no gain. Each token takes longer: with 3 passes 0.43 to 0.68 of the speed, with 2 passes 0.63 to 0.86. Each extra pass keeps its own KV cache and state, so the KV cache holds fewer tokens (with 3 passes 35 to 60 % of them). The plan shows the number.",
    "Off gives the model as it is. The adapter's own number of passes is marked: 3 for Qwen3.8-27B and Qwen3.6-35B-A3B, 2 for Qwen3.8 Flash-Next. Loop adapters work with the NVFP4, BF16 and GGUF checkpoints of their model."],
  preserve: ["Keep the thinking of earlier turns",
    "When it is on, the prompt keeps the model's reasoning from the earlier replies of a conversation (the chat template option preserve_thinking). Each request then starts with the same text as the request before it, so the prefix cache reads that text instead of computing it again, and the model sees how it reasoned before. Agents get faster turns and steadier answers as the conversation grows.",
    "The client must send the reasoning back with each earlier reply (reasoning_content), as agent frameworks do. When it is off, the earlier thinking is dropped at each new user message: prompts are shorter, but the engine reads the replies since the previous user message again. Qwen3.6 templates drop it by default, Qwen3.8 templates keep it. A request can still set preserve_thinking in its chat_template_kwargs."],
  vision: null,
  offload: null,
  mtp: ["MTP draft tokens per step",
    "How many tokens the model's MTP layer guesses ahead in each step. The model then checks all the guesses in one step and keeps the ones it agrees with, so a step can make several tokens.",
    "More guesses help when the text is predictable (code, quoted text) and cost a little time when they are rejected. The default, 4, suits most uses."],
  mtpexperts: ["MTP drafter's experts",
    "The MTP layer of a GGUF mixture-of-experts model has its own experts. 2-bit stores them in about a quarter of the memory of 8 bits: Flash-Next's MTP layer then takes 0.7 GB of GPU memory instead of 1.7 GB, which leaves more room for the model's own experts and the KV cache.",
    "The answers do not change: the model checks every guess. With 2-bit experts a few more guesses can be rejected. On one GPU, 2-bit is usually faster overall."],
  q8: ["Dense weights in 8-bit blocks",
    "The projections that a checkpoint keeps in BF16 or FP16 (attention, Gated DeltaNet, shared experts) become Q8_0 blocks when the model loads: one 16-bit scale per 32 values, as in a GGUF Q8_0 file. They take half the GPU memory, which goes to the KV cache, and decoding reads half the bytes.",
    "Turn it on when the model barely fits, or for faster decoding of one or a few streams. The answers are slightly different (as with a GGUF Q8_0 file). It does nothing for GGUF models and for weights that are already 4-bit."],
  int8: ["GGUF products with 8-bit activations",
    "By default seventy multiplies GGUF weights with the exact activations (FP16, sums in FP32). With this on, the activations are rounded to 8 bits first, as llama.cpp does: faster on some shapes, with slightly different answers.",
    "Leave it off unless you have measured that it is faster for your model and you accept answers that are not exact."],
  yarn: ["Longer context with YaRN",
    "YaRN stretches the model's position encoding so that it reads contexts longer than it was trained on: the factor multiplies the model's own limit (2: 262,144 to 524,288 tokens). At the left end of the slider it is off.",
    "Use it only when you need contexts beyond the model's limit: the model's answers at short contexts can change a little, and a longer context needs a bigger KV cache. A model whose configuration already has YaRN does not need it."],
  reserve: ["Activation reserve",
    "The GPU memory the engine keeps free for its working data: the largest prompt step, the largest image and the CUDA graphs. By default the engine measures it when it starts, which is the safe choice.",
    "Set it by hand only to test: less than the measured value gives a bigger KV cache, but a long prompt or a large image can then run out of memory and stop the engine. The plan warns when the value is below its estimate."],
  maxtok: ["Default reply limit",
    "The most tokens of a reply when a request does not give max_tokens. No limit (the left end of the slider): a reply can go on until the context is full.",
    "Set a limit if your apps do not send max_tokens and you want to stop replies that run on, for example 8192."],
  entries: ["Prefix cache entries",
    "How many earlier prompts (with their replies) the prefix cache keeps for each stream, besides the prompts that run now. A new request that starts with one of them reads it from the cache instead of computing it again.",
    "Each entry takes one state slot of GPU memory (as a stream does). More entries help when many different long prompts come back often; fewer leave a bigger KV cache."],
  hostcache: ["Prefix cache in host memory",
    "Prompts that the prefix cache must take off the GPUs (when the KV cache is full, or when there are more conversations than saved prompts) move to the computer's RAM instead of being dropped, and so does a stream that has to wait for memory. When the conversation comes back, the GPU copies its prompt back in a fraction of a second instead of reading it again, which takes minutes for long prompts.",
    "It starts at a quarter of the RAM that is free. The engine locks this RAM while it runs, so other programs cannot use it."],
  ctk: ["More chat template options",
    "Options for the model's chat template in every request, as a JSON object, when the model's template reads them. For example {\"reasoning_effort\": \"medium\"}: Qwen3.8 templates take xhigh (their default), medium or low. Thinking by default and the thinking of earlier turns are set above.",
    "A request's own chat_template_kwargs take the place of these. Leave the box clear if you are not sure."],
  profile: ["Expert profile file",
    "With experts in host memory, the experts that the model uses most stay on the GPU. The profile file says which ones those are: by default, the profile built into seventy for the model.",
    "Give the path of a profile file to use your own counts: the engine adds the counts of each run to the file when it stops, so the profile learns from your own prompts."],
  images: ["Images per request",
    "The most images that one request can contain. Each image adds hundreds to thousands of prompt tokens.",
    "0 refuses requests with images."],
  videos: ["Videos per request",
    "The most videos that one request can contain. A video is many frames, so it uses many tokens.",
    "0 refuses requests with videos."],
  pixels: ["Largest image",
    "Larger images are made smaller to this number of pixels before the model sees them (1,000,000 pixels is about 1000 × 1000). Fewer pixels give fewer tokens and faster answers, but less detail.",
    "The engine keeps memory free to read the largest image: about 0.06 GiB per million pixels on one GPU (about 1 GiB at the model limit of 16.8 million). A smaller limit, for example 4,000,000, gives that memory to the KV cache when the largest image needs more than a prompt step. Empty uses the model's own limit."],
  name: ["Served model name",
    "The name that programs put in the \"model\" field of their API requests. It starts as the name of the selected model; change it if your programs ask for another name.",
    "Set a short name if your apps expect one, for example qwen3.8-27b."],
  graphs: ["CUDA graphs",
    "The engine records the GPU work of a decoding step once and then replays it, which removes most of the CPU work for each token. Decoding is much faster with it.",
    "Turn it off only to look for a problem: the engine then starts a little sooner, but decodes much more slowly."],
  prefix: ["Prefix cache",
    "Keeps the start of recent prompts, for example a system prompt, the earlier turns of a chat or an agent's list of tools. The next request that starts the same way skips reading that part again, so its reply starts much sooner.",
    "It keeps 3 more states for each stream in GPU memory. Turn it off for a bigger KV cache if every prompt is different."],
};

function offloadTip() {
  const m = currentModel(), d = (m && m.details) || {};
  if (!d.offload) return ["Experts in host memory", d.moe
    ? "This model's experts cannot stay in host memory yet (only NVFP4 experts can), so this option does nothing."
    : "Only mixture-of-experts models have experts. This model is dense, so this option does nothing."];
  return ["Experts in host memory",
    "A mixture-of-experts model uses only a few of its experts for each token. This keeps that share of each GPU's experts in the computer's RAM instead of GPU memory: the least used ones, by the model's expert profile. The GPU memory it frees goes to the KV cache, or lets the model run on GPUs that are too small for it (for example Flash-Next on 16 GB cards).",
    "When a token needs an expert that is in RAM, the GPU copies it first, so decoding gets slower as the share grows (Flash-Next on 4 GPUs with MTP: about 131 tok/s at 0 %, 120 at 10 %, 95 at 25 %). Use the smallest share that fits."];
}

function visionTip() {
  const m = currentModel(), d = (m && m.details) || {};
  if (m && !d.vision) return ["Vision tower", "This model has no vision tower: it reads text only, so this option does nothing."];
  const n = Math.max(1, $("f-gpus").querySelectorAll("input:checked").length);
  const size = d.vision_bytes ? ` For this model it is about ${fmt.gib(d.vision_bytes)}${n > 1 ? `, ${fmt.gib(d.vision_bytes / n)} on each of the ${n} GPUs` : ""}.` : "";
  return ["Vision tower",
    "The part of the model that reads images and videos. Turn it off to run the model as text only: the memory of its weights goes to the KV cache instead." + size,
    "This helps most on a single GPU, where every gigabyte counts. Requests with images or videos are then refused."];
}

const tipPop = el("div", { class: "tip-pop", id: "tip-pop", role: "tooltip", hidden: true });
document.body.append(tipPop);
let tipFor = null, tipPinned = false, tipTimer = null;

function showTip(btn, pin) {
  clearTimeout(tipTimer);
  const t = btn.dataset.tip === "vision" ? visionTip() : btn.dataset.tip === "offload" ? offloadTip() : TIPS[btn.dataset.tip];
  if (!t) return;
  if (tipFor && tipFor !== btn) tipFor.setAttribute("aria-expanded", "false");
  tipPop.replaceChildren(el("b", {}, t[0]), ...t.slice(1).map((p, i) => el("p", { class: i === t.length - 2 && t.length > 2 ? "tip-when" : "" }, p)));
  tipPop.hidden = false;
  tipFor = btn;
  tipPinned = !!pin;
  btn.setAttribute("aria-expanded", "true");
  btn.setAttribute("aria-describedby", "tip-pop");
  placeTip();
}

function placeTip() {
  if (!tipFor || tipPop.hidden) return;
  const r = tipFor.getBoundingClientRect(), w = tipPop.offsetWidth, h = tipPop.offsetHeight;
  let top = r.bottom + 8;
  if (top + h > innerHeight - 8 && r.top - h - 8 > 8) top = r.top - h - 8;
  tipPop.style.top = `${Math.max(8, top)}px`;
  tipPop.style.left = `${Math.min(Math.max(8, r.left - 12), innerWidth - w - 8)}px`;
}

function hideTip(now) {
  clearTimeout(tipTimer);
  const go = () => {
    if (tipFor) { tipFor.setAttribute("aria-expanded", "false"); tipFor.removeAttribute("aria-describedby"); }
    tipPop.hidden = true;
    tipFor = null;
    tipPinned = false;
  };
  if (now) go(); else tipTimer = setTimeout(go, 150);
}

for (const btn of document.querySelectorAll("button.tip")) {
  btn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (tipFor === btn && tipPinned) hideTip(true); else showTip(btn, true);
  });
  btn.addEventListener("mouseenter", () => { if (!tipPinned) { clearTimeout(tipTimer); tipTimer = setTimeout(() => showTip(btn, false), 120); } });
  btn.addEventListener("mouseleave", () => { if (!tipPinned) hideTip(false); });
  btn.addEventListener("focus", () => { if (!tipPinned) showTip(btn, false); });
  btn.addEventListener("blur", () => { if (!tipPinned) hideTip(false); });
}
tipPop.addEventListener("mouseenter", () => clearTimeout(tipTimer));
tipPop.addEventListener("mouseleave", () => { if (!tipPinned) hideTip(false); });
document.addEventListener("click", (e) => { if (tipFor && !tipPop.contains(e.target)) hideTip(true); });
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && tipFor) { const b = tipFor; hideTip(true); b.focus(); }
});
addEventListener("scroll", placeTip, true);
addEventListener("resize", placeTip);
for (const id of Object.values(field).concat(["f-think", "f-preserve", "f-graphs", "f-prefix", "f-offload", "f-ctk", "f-entries", "f-hostcache"])) $(id).addEventListener("input", schedulePlan);
$("f-model").addEventListener("change", () => {
  $("f-maxlen").value = "";
  if (!nameByHand) $("f-name").value = defaultName();
  if ($("f-profile").value.trim()) checkProfile();
  planReserve = null;
  modelNote(); mtpDefault(); renderDrafters($("f-draft").value); schedulePlan();
});
$("f-name").addEventListener("input", () => { nameByHand = $("f-name").value !== defaultName(); });
$("f-mtp").addEventListener("input", () => { mtpByHand = true; });
$("f-int8").addEventListener("change", schedulePlan);
$("f-q8").addEventListener("change", schedulePlan);
$("f-ngram").addEventListener("change", schedulePlan);
$("f-mtpx").addEventListener("change", schedulePlan);
$("f-graphs").addEventListener("change", schedulePlan);
/* The prefix cache's own options are off while the prefix cache is. */
function prefixState() {
  for (const id of ["f-entries", "f-hostcache"]) {
    $(id).disabled = !$("f-prefix").checked;
    $(id).closest("label").classList.toggle("disabled", !$("f-prefix").checked);
    if (sliders[id]) sliders[id].sync();
  }
}
$("f-prefix").addEventListener("change", () => { prefixState(); syncSliders(); schedulePlan(); });
$("f-draft").addEventListener("change", draftNote);
$("btn-key").addEventListener("click", async () => { const r = await api("/api/api_key", { method: "POST" }); $("f-key").value = r.api_key; $("f-key").type = "text"; keyState(); });
$("btn-showkey").addEventListener("click", () => { $("f-key").type = $("f-key").type === "password" ? "text" : "password"; });

let planSeq = 0, planRetry = null;
async function runPlan() {
  const s = settingsFromForm();
  const box = $("plan");
  if (!s.model) { box.replaceChildren(el("div", { class: "note" }, "Choose a model.")); return; }
  const seq = ++planSeq;
  let p;
  try { p = await api("/api/plan", { body: s }); } catch (e) { if (seq === planSeq) box.replaceChildren(el("div", { class: "error" }, e.message)); return; }
  if (seq !== planSeq) return;
  clearTimeout(planRetry);
  if ($("f-reserve").value === "" && p.reserve) { planReserve = p.reserve; sliders["f-reserve"].sync(); }
  if (p.probe === "running") planRetry = setTimeout(() => { if (seq === planSeq) runPlan(); }, 3000);
  const issues = el("ul", { class: "warn-list" },
    ...p.errors.map((t) => el("li", { class: "e" }, el("span", { class: "ico" }, "✕"), el("span", {}, t))),
    ...p.warnings.map((t) => el("li", { class: "w" }, el("span", { class: "ico" }, "▲"), el("span", {}, t))));
  $("btn-start").disabled = !!p.errors.length || !(state && ["cold", "crashed"].includes(state.status.state));
  if (p.errors.length || !p.gpu_bytes) { box.replaceChildren(issues); return; }
  const parts = [
    [p.weights_source === "estimate" ? "Weights (estimate)" : "Weights", p.weights, "--series-1", false], ["CUDA and buffers", p.overhead, "--series-2", false],
    [p.reserve_measured ? "Activation reserve (measured)" : "Activation reserve (estimate)", p.reserve, "--series-3", false], ["Request state", p.state, "--series-4", true],
    ["KV cache", p.kv, "--series-5", false], ["Outside the budget", p.gpu_bytes - p.budget, "--neutral", "neutral"],
  ].filter(([, v]) => v > 0);
  const total = p.gpu_bytes;
  const bar = el("div", { class: "segbar", role: "img", "aria-label": "GPU memory: " + parts.map(([n, v]) => `${n} ${fmt.gib(v)}`).join(", ") });
  for (const [name, v, color, ink] of parts) {
    const share = v / total;
    const label = fmt.gib(v);
    const part = el("div", { class: "part" + (ink === true ? " dark-ink" : ""), style: `flex:${share} 1 0;background:var(${color})${ink === "neutral" ? ";color:var(--text-primary)" : ""}`, title: `${name}: ${label} (${Math.round(share * 100)}%)` });
    if (share * 360 > label.length * 7 + 12) part.textContent = label;
    part.addEventListener("pointermove", (e) => {
      const tip = $("tooltip");
      tip.replaceChildren(el("div", { class: "tt-row" }, el("strong", {}, label), el("span", { class: "name" }, `${name} · ${Math.round(share * 100)}%`)));
      tip.hidden = false; tip.owner = part;
      tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px";
    });
    part.addEventListener("pointerleave", () => { $("tooltip").hidden = true; });
    bar.append(part);
  }
  const legend = el("div", { class: "legend" }, ...parts.map(([n, , c]) => el("span", {}, el("span", { class: "box", style: `background:var(${c})` }), n)));
  box.replaceChildren(
    el("div", { class: "plan-kv" }, fmt.int(p.kv_tokens), el("span", { class: "muted", style: "font-size:14px;font-weight:400" }, " KV cache tokens")),
    el("div", { class: "note" }, `${p.tp} GPU(s) · up to ${fmt.int(p.max_model_len)} tokens per request · ` +
      (p.measured ? "measured on an earlier start" : p.weights_source === "probe" ? "weights measured by a probe of the model on one GPU"
        : p.probe === "running" ? "measuring the weights on one GPU (a few seconds to a minute)…"
        : p.probe && p.probe.startsWith("failed") ? `weights estimated from the checkpoint sizes (the probe ${p.probe})` : "weights estimated from the checkpoint sizes") +
      (p.graphs ? ` · CUDA graphs use ${fmt.gib(p.graphs)} of the activation reserve` : "") +
      (p.reserve_measured ? "" : " · the engine measures the activation reserve when it starts")),
    el("div", { class: "muted", style: "font-size:13px" }, `Memory of one GPU (${fmt.gib(total)})`), bar, legend,
    (p.host_table || p.host_experts || p.host_cache) ? el("div", { class: "note" },
      `Host RAM: ${fmt.gib(p.host_table + p.host_experts + (p.host_cache || 0))}` +
      [p.host_table ? `n-gram tables ${fmt.gib(p.host_table)}` : "", p.host_experts ? `experts ${fmt.gib(p.host_experts)}` : "",
       p.host_cache ? `prefix cache up to ${fmt.gib(p.host_cache)}` : ""].filter(Boolean).map((t, i) => (i ? ", " : " (") + t).join("") + ")" +
      (p.ram_available ? ` of ${fmt.gib(p.ram_available)} free` : "")) : "",
    issues);
}

$("btn-start").addEventListener("click", async () => {
  $("start-error").textContent = "";
  $("btn-start").disabled = true;
  try {
    await api("/api/start", { body: settingsFromForm() });
    show("dashboard");
    refreshState();
  } catch (e) { $("start-error").textContent = e.message; $("btn-start").disabled = false; }
});

/* ---------- models ---------- */
async function loadModels() {
  renderRecommended();
  const [list, prefs] = await Promise.all([api("/api/models"), api("/api/prefs")]);
  $("m-endpoint").textContent = prefs.hf_endpoint || "https://huggingface.co (or HF_ENDPOINT)";
  $("models-table").replaceChildren(list.length ? el("table", { class: "list" },
    el("tr", {}, el("th", {}, "Model"), el("th", {}, "Kind"), el("th", {}, "Size"), el("th", {}, "Status"), el("th", {}, "Folder")),
    ...list.map((m) => el("tr", {}, el("td", {}, m.name), el("td", {}, m.kind), el("td", { class: "num" }, fmt.gib(m.size)),
      el("td", {}, m.ok ? el("span", { class: "badge ok" }, el("span", { class: "ico" }, "✓"), "ready") : el("span", { class: "badge bad" }, el("span", { class: "ico" }, "✕"), (m.reasons || []).join("; "))),
      el("td", { class: "mono" }, m.path)))) : el("div", { class: "note" }, "No checkpoints found in the Hugging Face cache or the added folders."));
  renderDownloads();
}

let recRunning = false;
async function renderRecommended() {
  const [rec, downs] = await Promise.all([api("/api/recommended"), api("/api/downloads").catch(() => [])]);
  const running = (r) => downs.find((d) => d.repo === r.repo && (!r.variant || (d.gguf && d.gguf.variant === r.variant)) && ["queued", "running"].includes(d.state));
  const failed = (r) => downs.find((d) => d.repo === r.repo && d.state === "failed");
  recRunning = rec.some((r) => !r.installed && running(r));
  const status = (r) => {
    if (r.installed) return r.ok ? el("span", { class: "badge ok" }, el("span", { class: "ico" }, "✓"), "installed, ready to use")
      : el("span", { class: "badge bad" }, el("span", { class: "ico" }, "✕"), "installed, cannot serve (see below)");
    const d = running(r);
    if (d) return el("div", {}, el("span", { class: "muted" }, `downloading: ${fmt.gib(d.done)} of ${d.total ? fmt.gib(d.total) : "?"}`),
      d.total ? el("div", { class: "meter" }, el("div", { style: `width:${Math.min(100, (100 * d.done) / d.total)}%` })) : "");
    const f = failed(r);
    return el("div", {}, el("button", { class: "primary", onclick: (e) => getRecommended(r, e.target) }, "Download"),
      f ? el("div", { class: "error" }, f.error || "the last download failed") : "");
  };
  const row = (r) => el("tr", {},
    el("td", {}, el("strong", {}, r.flavor), el("div", { class: "muted" }, r.kind)),
    el("td", {}, el("span", { class: "mono" }, r.repo + (r.variant ? ` (${r.variant})` : "")), el("div", { class: "muted" }, r.about)),
    el("td", { class: "num" }, fmt.gib(r.size)), el("td", {}, r.needs), el("td", {}, status(r)));
  const head = (t) => el("tr", {}, el("th", {}, t), el("th", {}, "Repository"), el("th", {}, "Download"), el("th", {}, "GPUs"), el("th", {}, ""));
  $("recommended").replaceChildren(el("table", { class: "list" }, head("Model"), ...rec.filter((r) => !r.drafter && !r.adapter).map(row)),
    el("table", { class: "list", style: "margin-top:12px" }, head("Drafter"), ...rec.filter((r) => r.drafter).map(row)),
    el("table", { class: "list", style: "margin-top:12px" }, head("Loop adapter"), ...rec.filter((r) => r.adapter).map(row)));
}

async function getRecommended(r, btn) {
  btn.disabled = true;
  btn.textContent = "Starting…";
  try {
    await api("/api/downloads", { body: { repo: r.repo, ...(r.variant ? { variant: r.variant, mtp: true } : {}), ...(r.adapter ? { adapter: true } : {}) } });
  } catch (e) {
    btn.disabled = false;
    btn.textContent = "Download";
    btn.after(el("div", { class: "error" }, e.message));
    return;
  }
  renderRecommended();
  renderDownloads();
}

$("btn-adddir").addEventListener("click", async () => {
  const dir = $("m-dir").value.trim();
  if (!dir) return;
  const prefs = await api("/api/prefs");
  await api("/api/prefs", { body: { model_dirs: [...new Set([...(prefs.model_dirs || []), dir])] } });
  $("m-dir").value = "";
  loadModels();
});
let ggufCheck = null;
function ggufChooser(m) {
  const d = m.details, ok = d.variants.filter((v) => !v.reasons.length);
  const label = (v) => {
    if (v.reasons.length) return `${v.name} — ${fmt.gib(v.size)} download — cannot serve: ${v.reasons.join("; ")}`;
    const fit = !v.fits ? "" : v.fits.length ? ` · fits on ${v.fits.join(", ")} GPUs` : " · needs experts in host memory on this machine";
    return `${v.name} — ${fmt.gib(v.size)} download · ${fmt.gib(v.gpu_bytes)} on the GPUs, ${fmt.gib(v.host_bytes)} in RAM${fit}${v.mtp ? " · MTP layer included" : ""}`;
  };
  const sel = el("select", { id: "m-variant" }, ...d.variants.map((v) => el("option", { value: v.name, disabled: !!v.reasons.length }, label(v))));
  const best = ok.find((v) => v.fits && v.fits.length) || ok[0];
  if (best) sel.value = best.name;
  const mtpBox = d.mtp_file ? el("label", { class: "check" }, el("input", { type: "checkbox", id: "m-mtp", checked: true }),
    ` Also download the MTP layer for faster decoding (${d.mtp_file.repo}: ${d.mtp_file.file})`) : "";
  return [el("span", { class: "badge ok" }, el("span", { class: "ico" }, "✓"), "compatible"), " ",
    `GGUF files of ${d.architecture || "the model"} · configuration and tokenizer from ${d.base_model} · ${d.vision ? `images and video (vision projector ${d.mmproj_file.file})` : "text only (the repository has no vision projector file)"}`,
    el("label", {}, "Variant (quantization)", sel), mtpBox,
    el("div", { class: "note" }, `Download gets the chosen variant, the base model's configuration and tokenizer files${d.vision ? ", the vision projector file" : ""} and the MTP file, and makes a model folder for them.`)];
}
function checkLine(m) {
  const d = m.details || {};
  ggufCheck = m.kind === "gguf" && m.ok ? m : null;
  if (!m.ok) return [el("span", { class: "badge bad" }, el("span", { class: "ico" }, "✕"), "cannot serve"), " ", (m.reasons || []).join("; ")];
  if (m.kind === "gguf") return ggufChooser(m);
  const facts = m.kind === "drafter" ? [`DFlash2 drafter, block ${d.block_size}`, fmt.gib(m.size)]
    : [`${d.architecture}`, `weights ${d.weights}`, fmt.gib(m.size), d.vision ? "images and video" : "text only",
      d.fits === null || d.fits === undefined ? "" : d.fits.length ? `fits on ${d.fits.join(", ")} of this machine's GPUs`
        : "does not fit on this machine's GPUs", d.mtp === true ? "MTP layer" : d.mtp === false ? "no MTP layer" : ""];
  return [el("span", { class: "badge ok" }, el("span", { class: "ico" }, "✓"), "compatible"), " ", facts.filter(Boolean).join(" · ")];
}
async function startDownload(force) {
  const repo = $("m-repo").value.trim();
  const box = $("m-check");
  if (!repo) return;
  box.hidden = false;
  box.replaceChildren(force ? "Starting the download…" : "Checking the repository…");
  try {
    const extra = ggufCheck && ggufCheck.name === repo && $("m-variant")
      ? { variant: $("m-variant").value, mtp: !!($("m-mtp") && $("m-mtp").checked) } : {};
    await api("/api/downloads", { body: { repo, force, ...extra } });
    ggufCheck = null;
    $("m-repo").value = "";
    box.hidden = true;
    renderDownloads();
  } catch (e) {
    box.replaceChildren(el("span", { class: "error" }, e.message), " ",
      el("button", { class: "ghost", onclick: () => startDownload(true) }, "Download anyway"));
  }
}
$("btn-download").addEventListener("click", () => startDownload(false));
$("btn-check").addEventListener("click", async () => {
  const repo = $("m-repo").value.trim();
  const box = $("m-check");
  if (!repo) return;
  box.hidden = false;
  box.replaceChildren("Checking the repository…");
  try { box.replaceChildren(...checkLine(await api("/api/models/check-remote", { body: { repo } }))); }
  catch (e) { box.replaceChildren(el("span", { class: "error" }, e.message)); }
});
async function renderDownloads() {
  const list = await api("/api/downloads").catch(() => []);
  $("downloads").replaceChildren(...list.map((d) => el("div", { class: "card", style: "padding:10px;margin:8px 0 0" },
    el("div", { class: "row between" }, el("strong", {}, d.repo + (d.gguf ? ` (${d.gguf.variant})` : "")), el("span", { class: "muted" }, d.state === "failed" ? "failed" : `${fmt.gib(d.done)} of ${d.total ? fmt.gib(d.total) : "?"}`)),
    d.total ? el("div", { class: "meter" }, el("div", { style: `width:${Math.min(100, (100 * d.done) / d.total)}%` })) : "",
    d.error ? el("div", { class: "error" }, d.error) : "")));
}

/* ---------- log, reports, settings ---------- */
async function loadLog() {
  const text = await api("/api/log?lines=1000").catch((e) => e.message);
  const pre = $("log");
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  pre.textContent = text || "No engine log yet.";
  if ($("log-follow").checked && atEnd) pre.scrollTop = pre.scrollHeight;
}
async function loadReports() {
  const list = await api("/api/reports").catch(() => []);
  $("reports").replaceChildren(list.length ? el("table", { class: "list" },
    el("tr", {}, el("th", {}, "Time"), el("th", {}, "Reason"), el("th", {}, "Stage")),
    ...list.map((r) => el("tr", {}, el("td", {}, el("a", { href: "#", onclick: (e) => { e.preventDefault(); openReport(r.name); } }, new Date(r.time * 1000).toLocaleString())),
      el("td", {}, r.reason || ""), el("td", {}, r.stage || "")))) : el("div", { class: "note" }, "No error reports."));
}
async function openReport(name) {
  const r = await api("/api/reports/" + encodeURIComponent(name));
  $("report-card").hidden = false;
  $("report-title").textContent = r.reason || name;
  $("report-meta").textContent = `${new Date(r.time * 1000).toLocaleString()} · run ${r.run} · stage ${r.stage || "?"} · exit code ${r.exit_code ?? "?"}`;
  $("report-log").textContent = r.log_tail || "";
}
async function loadSettings() {
  const p = await api("/api/prefs");
  $("s-name").value = p.instance_name || "";
  $("s-endpoint").value = p.hf_endpoint || "";
  $("s-autostart").checked = !!p.autostart;
  $("s-restart").checked = !!p.auto_restart;
  $("about").textContent = `seventy ${state ? state.version : ""} · control panel${!state ? "" : !state.network ? " · this machine only" : state.token_required ? " · open to the network (UI token required)" : " · open to the network"}`;
}
$("btn-save").addEventListener("click", async () => {
  await api("/api/prefs", { body: { instance_name: $("s-name").value, hf_endpoint: $("s-endpoint").value.trim(), autostart: $("s-autostart").checked, auto_restart: $("s-restart").checked } });
  $("s-saved").textContent = "Saved.";
  setTimeout(() => ($("s-saved").textContent = ""), 2000);
  refreshState();
});

/* ---------- loops ---------- */
async function tick() {
  await refreshState();
  if (view === "dashboard") refreshDashboard(false);
  if (view === "log" && $("log-follow").checked) loadLog();
  if (view === "models") {
    renderDownloads();
    if (recRunning) renderRecommended().then(() => { if (!recRunning) loadModels(); });
  }
}
tick();
setInterval(tick, 2000);
