"use strict";
// GCP collimator front end: a canvas image viewer + point/image lists.
// Image coordinates use the COLMAP convention: pixel i spans [i, i+1), so the
// canvas mapping screen = image * scale + offset is exact, with no 0.5 shift.

const $ = (id) => document.getElementById(id);
const encPath = (name) => name.split("/").map(encodeURIComponent).join("/");
const byLabel = (a, b) => a.localeCompare(b, undefined, { numeric: true });
const RESIDUAL_WARN_PX = 3;
const CHECK_COLOR = "#c586ff"; // check points: held out of any adjustment

const S = {
  images: [], byName: {}, points: [], summary: { control: {}, check: {} }, oriented: false,
  label: null, detail: null, image: null, openToken: 0, sources: {},
};
const V = { canvas: $("view"), img: null, scale: 1, tx: 0, ty: 0, drag: null, cursor: null };
V.ctx = V.canvas.getContext("2d");

// ---------------------------------------------------------------- server API
async function api(method, url, body) {
  const r = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  return parseResponse(r);
}

async function parseResponse(r) {
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.url}: ${r.status}`);
  return data;
}
const pointUrl = (label) => "/api/points/" + encodeURIComponent(label);
const obsUrl = (label, name) => pointUrl(label) + "/observations/" + encPath(name);
const msg = (text) => { $("st-msg").textContent = text; };

async function refreshPoints() {
  const st = await api("GET", "/api/state");
  S.points = st.points;
  S.summary = st.summary;
  renderPoints();
}

// ------------------------------------------------------------------- images
const cache = new Map();
function loadImage(name) {
  if (!cache.has(name)) {
    cache.set(name, new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("cannot load " + name));
      img.src = "/api/images/" + encPath(name);
    }));
    while (cache.size > 6) cache.delete(cache.keys().next().value);
  }
  return cache.get(name);
}

// ------------------------------------------------------------------- viewer
const viewSize = () => { const r = V.canvas.getBoundingClientRect(); return [r.width, r.height]; };
const toImage = (sx, sy) => [(sx - V.tx) / V.scale, (sy - V.ty) / V.scale];
const toScreen = (ix, iy) => [ix * V.scale + V.tx, iy * V.scale + V.ty];

function resize() {
  const dpr = window.devicePixelRatio || 1;
  const [w, h] = viewSize();
  V.canvas.width = Math.round(w * dpr);
  V.canvas.height = Math.round(h * dpr);
  draw();
}

function fit() {
  if (!V.img) return;
  const [w, h] = viewSize();
  const W = V.img.naturalWidth, H = V.img.naturalHeight;
  V.scale = Math.min(w / W, h / H);
  V.tx = (w - W * V.scale) / 2;
  V.ty = (h - H * V.scale) / 2;
  draw();
}

function centerOn(x, y, scale = V.scale) {
  const [w, h] = viewSize();
  V.scale = scale;
  V.tx = w / 2 - x * scale;
  V.ty = h / 2 - y * scale;
  draw();
}

function zoomAt(sx, sy, factor) {
  const s = Math.min(Math.max(V.scale * factor, 0.01), 64);
  const [ix, iy] = toImage(sx, sy);
  V.scale = s;
  V.tx = sx - ix * s;
  V.ty = sy - iy * s;
  draw();
}

function draw() {
  const ctx = V.ctx, dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, V.canvas.width, V.canvas.height);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (V.img) {
    // Draw only the visible whole-pixel source rectangle: fast at high zoom
    // and keeps pixel edges aligned with the image coordinate grid.
    const [w, h] = viewSize();
    const W = V.img.naturalWidth, H = V.img.naturalHeight;
    const x0 = Math.max(0, Math.floor(-V.tx / V.scale));
    const y0 = Math.max(0, Math.floor(-V.ty / V.scale));
    const x1 = Math.min(W, Math.ceil((w - V.tx) / V.scale));
    const y1 = Math.min(H, Math.ceil((h - V.ty) / V.scale));
    if (x1 > x0 && y1 > y0) {
      ctx.imageSmoothingEnabled = V.scale < 2;
      const [dx, dy] = toScreen(x0, y0);
      ctx.drawImage(V.img, x0, y0, x1 - x0, y1 - y0, dx, dy, (x1 - x0) * V.scale, (y1 - y0) * V.scale);
    }
    drawOverlay(ctx);
  } else {
    const [w, h] = viewSize();
    ctx.fillStyle = "#777";
    ctx.font = "16px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(S.images.length ? "Select an image" : "Import images to start: Import → Images…", w / 2, h / 2);
    ctx.textAlign = "start";
  }
  updateStatus();
}

function stroke(ctx, path, color, width) {
  // Dark halo under the colour so markers stay visible on any background.
  ctx.save();
  ctx.lineWidth = width + 2; ctx.strokeStyle = "rgba(0,0,0,.7)"; path(); ctx.stroke();
  ctx.lineWidth = width; ctx.strokeStyle = color; path(); ctx.stroke();
  ctx.restore();
}

function cross(ctx, x, y, arm, gap, color, width) {
  stroke(ctx, () => {
    ctx.beginPath();
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      ctx.moveTo(x + dx * gap, y + dy * gap);
      ctx.lineTo(x + dx * arm, y + dy * arm);
    }
  }, color, width);
}

function label(ctx, text, x, y, color) {
  ctx.save();
  ctx.font = "12px system-ui, sans-serif";
  ctx.lineWidth = 3; ctx.strokeStyle = "rgba(0,0,0,.8)";
  ctx.strokeText(text, x + 9, y - 9);
  ctx.fillStyle = color; ctx.fillText(text, x + 9, y - 9);
  ctx.restore();
}

function drawOverlay(ctx) {
  const name = S.image;
  for (const p of S.points) {
    const o = p.observations[name];
    if (p.label === S.label || !o) continue;
    const [sx, sy] = toScreen(o.x, o.y);
    const color = p.check ? CHECK_COLOR : "#bbb";
    cross(ctx, sx, sy, 7, 2, color, 1);
    label(ctx, p.label, sx, sy, color);
  }
  const st = S.detail && S.detail.status[name];
  if (!st) return;
  if (st.epipolar) {
    for (const line of st.epipolar) {
      stroke(ctx, () => {
        ctx.beginPath();
        ctx.setLineDash([6, 4]);
        line.forEach(([x, y], i) => {
          const [sx, sy] = toScreen(x, y);
          if (i) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
        });
      }, "#3cc8e6", 1.5);
    }
  }
  if (st.predicted) {
    const [sx, sy] = toScreen(...st.predicted);
    stroke(ctx, () => { ctx.beginPath(); ctx.arc(sx, sy, 12, 0, 2 * Math.PI); }, "#f0a030", 2);
    label(ctx, `${S.label} ? (${st.source})`, sx, sy, "#f0a030");
  }
  if (st.measured) {
    const [sx, sy] = toScreen(...st.measured);
    const bad = st.residual_px != null && st.residual_px > RESIDUAL_WARN_PX;
    const check = S.detail.check;
    const color = bad ? "#ff5a5a" : check ? CHECK_COLOR : "#4ec94e";
    cross(ctx, sx, sy, 16, 4, color, 1.5);
    const res = st.residual_px != null ? ` (${st.residual_px.toFixed(2)} px)` : "";
    label(ctx, S.label + (check ? " [check]" : "") + res, sx, sy, color);
  }
}

function updateStatus() {
  $("st-image").textContent = S.image || "no image";
  $("st-zoom").textContent = V.img ? `zoom ${(V.scale * 100).toFixed(0)}%` : "";
  if (V.cursor && V.img) {
    const [x, y] = toImage(...V.cursor);
    $("st-cursor").textContent = `x ${x.toFixed(2)}  y ${y.toFixed(2)}`;
  }
}

// -------------------------------------------------------------------- lists
function statusOf(name) {
  return (S.detail && S.detail.status[name]) || {};
}

function hasAnyInfo() {
  return S.detail && Object.values(S.detail.status).some(
    (s) => s.measured || s.predicted || (s.epipolar && s.epipolar.length));
}

// Images listed for the active point (also the N/P navigation order).
function navList() {
  const filter = S.oriented && $("only-visible").checked && hasAnyInfo();
  return S.images.filter((im) => {
    if (!filter || !im.oriented) return true;
    const st = statusOf(im.name);
    return st.measured || st.predicted || (st.epipolar && st.epipolar.length);
  }).map((im) => im.name);
}

const fmt = (v, digits) => (v == null || Number.isNaN(v) ? "" : v.toFixed(digits));
const S_SORT = { key: "label", dir: 1 };

// Sort value of a point for a table column; null sorts last.
function sortValue(p, key) {
  switch (key) {
    case "check": return p.check ? 1 : 0;
    case "n": return Object.keys(p.observations).length;
    case "reproj": return p.stats.reproj_px;
    case "world": return p.stats.world_m;
    default: return p.label;
  }
}

// Points in table order (also the J/K navigation order), after the filter.
function sortedPoints() {
  const { key, dir } = S_SORT;
  const show = $("point-filter").value;
  const visible = S.points.filter((p) => show === "all" || p.check === (show === "check"));
  return visible.sort((a, b) => {
    const va = sortValue(a, key), vb = sortValue(b, key);
    if (va == null || vb == null) return (va == null) - (vb == null) || byLabel(a.label, b.label);
    const c = key === "label" ? byLabel(va, vb) : va - vb;
    return (c || byLabel(a.label, b.label)) * dir;
  });
}

function cell(row, text, cls = "") {
  const td = document.createElement("td");
  td.textContent = text;
  if (cls) td.className = cls;
  row.append(td);
  return td;
}

// Control and check statistics: the check row is the independent accuracy.
function renderSummary() {
  const box = $("summary");
  box.hidden = !S.points.length;
  const body = box.tBodies[0];
  body.replaceChildren();
  for (const role of ["control", "check"]) {
    const g = S.summary[role];
    const tr = document.createElement("tr");
    if (role === "check") tr.className = "check-row";
    cell(tr, role, "name");
    cell(tr, g.n_points || "", "num");
    cell(tr, fmt(g.reproj_px, 2), "num").title = `${g.n_reproj} points with a reprojection error`;
    cell(tr, fmt(g.world_rms_m, 3), "num").title = `${g.n_world} points with a world error`;
    cell(tr, fmt(g.world_max_m, 3), "num");
    body.append(tr);
  }
}

$("point-filter").onchange = () => renderPoints();

function renderPoints() {
  for (const th of $("points").querySelectorAll("th[data-key]")) {
    th.textContent = th.textContent.replace(/ [▲▼]$/, "");
    if (th.dataset.key === S_SORT.key) th.textContent += S_SORT.dir > 0 ? " ▲" : " ▼";
  }
  const nCheck = S.points.filter((p) => p.check).length;
  $("point-counts").textContent = S.points.length
    ? `${S.points.length - nCheck} control, ${nCheck} check` : "";
  renderSummary();
  const body = $("points").tBodies[0];
  body.replaceChildren();
  for (const p of sortedPoints()) {
    const tr = document.createElement("tr");
    tr.className = p.label === S.label ? "active" : "";
    const n = Object.keys(p.observations).length;
    cell(tr, p.label, "name").title = p.label + (p.world ? "" : " (no world coordinates)");
    const chk = cell(tr, "", "chk");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = p.check;
    box.title = `${p.label} is a ${p.check ? "check" : "control"} point`;
    box.onclick = (e) => e.stopPropagation();
    box.onchange = () => {
      box.blur(); // keep the keyboard shortcuts working
      setCheck(p.label, box.checked).catch((err) => msg(err.message));
    };
    chk.append(box);
    cell(tr, n || "", "num " + (n ? "measured" : "muted"));
    const bad = p.stats.reproj_px != null && p.stats.reproj_px > RESIDUAL_WARN_PX;
    cell(tr, fmt(p.stats.reproj_px, 2), "num " + (bad ? "bad" : ""));
    cell(tr, fmt(p.stats.world_m, 3), "num");
    const del = cell(tr, "×", "del");
    del.title = `delete point ${p.label}`;
    del.onclick = (e) => { e.stopPropagation(); deletePoint(p.label).catch((err) => msg(err.message)); };
    tr.onclick = () => selectPoint(p.label);
    body.append(tr);
  }
}

for (const th of $("points").querySelectorAll("th[data-key]")) {
  th.onclick = () => {
    const key = th.dataset.key;
    S_SORT.dir = S_SORT.key === key ? -S_SORT.dir : 1;
    S_SORT.key = key;
    renderPoints();
  };
}

function renderImages() {
  $("active-label").textContent = S.label ? `for ${S.label}` : "";
  const body = $("images").tBodies[0];
  body.replaceChildren();
  for (const name of navList()) {
    const st = statusOf(name);
    const tr = document.createElement("tr");
    tr.className = name === S.image ? "active" : "";
    let state = "", cls = "";
    if (st.measured) {
      state = "✔ measured"; cls = "measured";
    } else if (st.predicted) {
      state = "◎ " + st.source; cls = "predicted";
    } else if (st.epipolar && st.epipolar.length) {
      state = "⋯ line"; cls = "epipolar";
    } else if (!S.byName[name].oriented && S.oriented) {
      tr.classList.add("dim"); state = "not oriented";
    }
    cell(tr, name, "name").title = name;
    cell(tr, state, cls);
    const bad = st.residual_px != null && st.residual_px > RESIDUAL_WARN_PX;
    cell(tr, fmt(st.residual_px, 2), "num " + (bad ? "bad" : ""));
    tr.onclick = () => openImage(name);
    body.append(tr);
  }
}

// ------------------------------------------------------------------ actions
// Where the active point is (or is expected) in an image.
function targetIn(name) {
  const st = statusOf(name);
  if (st.measured) return st.measured;
  if (st.predicted) return st.predicted;
  if (st.epipolar && st.epipolar.length) {
    const line = st.epipolar.reduce((a, b) => (b.length > a.length ? b : a));
    return line[Math.floor(line.length / 2)];
  }
  return null;
}

async function openImage(name, keepZoom = true) {
  const token = ++S.openToken;
  const prev = S.image ? S.byName[S.image] : null;
  const prevScale = V.scale, hadImage = !!V.img;
  const [vw, vh] = viewSize();
  const prevCentre = toImage(vw / 2, vh / 2);
  msg("loading " + name + " …");
  let img;
  try { img = await loadImage(name); } catch (e) { msg(e.message); return; }
  if (token !== S.openToken) return; // a later request won
  S.image = name;
  V.img = img;
  const im = S.byName[name];
  msg(img.naturalWidth !== im.width || img.naturalHeight !== im.height
    ? "WARNING: displayed size differs from file size (EXIF rotation?) - coordinates unreliable" : "");
  const target = targetIn(name);
  if (keepZoom && hadImage) {
    let scale = prevScale;
    // Same ground footprint on screen: object size in pixels scales with f.
    if ($("match-scale").checked && prev && prev.focal && im.focal) scale *= prev.focal / im.focal;
    // Expected target location if known, else the same pixel position.
    const [cx, cy] = target || prevCentre;
    centerOn(cx, cy, scale);
  } else {
    fit();
  }
  renderImages();
  const list = navList(), i = list.indexOf(name);
  if (i >= 0 && list.length > 1) loadImage(list[(i + 1) % list.length]); // preload next
}

async function selectPoint(label) {
  S.label = label;
  S.detail = await api("GET", pointUrl(label));
  renderPoints();
  renderImages();
  const target = S.image && targetIn(S.image);
  if (target) centerOn(target[0], target[1]); else draw();
  if (!S.image && S.images.length) openImage(navList()[0] || S.images[0].name, false);
}

async function setObservation(x, y) {
  if (!S.label) { msg("select or add a point first"); return; }
  if (!S.image) return;
  S.detail = await api("PUT", obsUrl(S.label, S.image), { x, y });
  await refreshPoints();
  renderImages();
  draw();
  msg(`${S.label} @ ${x.toFixed(2)}, ${y.toFixed(2)} saved`);
}

async function setCheck(label, check) {
  await api("PATCH", pointUrl(label), { check });
  await refreshPoints();
  if (S.label === label) S.detail = await api("GET", pointUrl(label));
  draw();
  msg(`${label} is now a ${check ? "check" : "control"} point`);
}

async function deletePoint(label) {
  const point = S.points.find((p) => p.label === label);
  if (!point) return;
  const n = Object.keys(point.observations).length;
  const what = n ? `its ${n} measurement${n > 1 ? "s" : ""}${point.world ? " and its world coordinates" : ""}`
    : point.world ? "its world coordinates" : "nothing else";
  if (!confirm(`Delete point ${label}?\n\nThis removes ${what}. It cannot be undone ` +
    "(the .json.bak holds the state at the start of the session).")) return;
  const order = sortedPoints().map((p) => p.label);
  const next = order[order.indexOf(label) + 1] || order[order.indexOf(label) - 1];
  await api("DELETE", pointUrl(label));
  if (S.label === label) { S.label = null; S.detail = null; }
  await refreshPoints();
  if (next) await selectPoint(next); else { renderImages(); draw(); }
  msg(`point ${label} deleted`);
}

async function deleteObservation() {
  if (!S.label || !S.image || !statusOf(S.image).measured) return;
  S.detail = await api("DELETE", obsUrl(S.label, S.image));
  await refreshPoints();
  renderImages();
  draw();
  msg(`${S.label} removed from ${S.image}`);
}

function step(list, current, delta) {
  if (!list.length) return null;
  const i = list.indexOf(current);
  return list[(i + delta + list.length) % list.length];
}

// ------------------------------------------------------------------- events
V.canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = V.canvas.getBoundingClientRect();
  const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
  zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-dy * 0.0015));
}, { passive: false });

V.canvas.addEventListener("mousedown", (e) => {
  if (e.button !== 0 && e.button !== 1) return;
  V.drag = { x: e.clientX, y: e.clientY, tx: V.tx, ty: V.ty, moved: e.button === 1 };
});

window.addEventListener("mousemove", (e) => {
  const r = V.canvas.getBoundingClientRect();
  V.cursor = [e.clientX - r.left, e.clientY - r.top];
  if (V.drag) {
    const dx = e.clientX - V.drag.x, dy = e.clientY - V.drag.y;
    if (Math.hypot(dx, dy) > 3) { V.drag.moved = true; V.canvas.classList.add("panning"); }
    if (V.drag.moved) { V.tx = V.drag.tx + dx; V.ty = V.drag.ty + dy; draw(); return; }
  }
  updateStatus();
});

window.addEventListener("mouseup", (e) => {
  const drag = V.drag;
  V.drag = null;
  V.canvas.classList.remove("panning");
  if (!drag || drag.moved || e.target !== V.canvas || !V.img) return;
  const r = V.canvas.getBoundingClientRect();
  const [x, y] = toImage(e.clientX - r.left, e.clientY - r.top);
  if (x < 0 || y < 0 || x >= V.img.naturalWidth || y >= V.img.naturalHeight) return;
  setObservation(x, y).catch((err) => msg(err.message));
});

V.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  const labels = sortedPoints().map((p) => p.label);
  const st = statusOf(S.image);
  const run = (p) => p && p.catch && p.catch((err) => msg(err.message));
  switch (e.key) {
    case "n": case "N": case "PageDown": run(openImage(step(navList(), S.image, +1))); break;
    case "p": case "P": case "PageUp": run(openImage(step(navList(), S.image, -1))); break;
    case "j": case "J": { const l = step(labels, S.label, +1); if (l) run(selectPoint(l)); break; }
    case "k": case "K": { const l = step(labels, S.label, -1); if (l) run(selectPoint(l)); break; }
    case "t": case "T": {
      const p = S.points.find((q) => q.label === S.label);
      if (p) run(setCheck(p.label, !p.check));
      break;
    }
    case " ": if (st.predicted) run(setObservation(...st.predicted)); break;
    case "Delete": case "Backspace":
      if (e.shiftKey) { if (S.label) run(deletePoint(S.label)); } else run(deleteObservation());
      break;
    case "f": case "F": fit(); break;
    case "1": {
      const [w, h] = viewSize();
      const inside = V.cursor && V.cursor[0] >= 0 && V.cursor[1] >= 0 && V.cursor[0] < w && V.cursor[1] < h;
      const c = inside ? V.cursor : [w / 2, h / 2];
      zoomAt(c[0], c[1], 1 / V.scale);
      break;
    }
    case "c": case "C": { const t = S.image && targetIn(S.image); if (t) centerOn(t[0], t[1]); break; }
    case "ArrowLeft": case "ArrowRight": case "ArrowUp": case "ArrowDown": {
      if (!st.measured) return;
      const d = e.shiftKey ? 1 : 0.1;
      const [x, y] = st.measured;
      const dx = { ArrowLeft: -d, ArrowRight: d }[e.key] || 0;
      const dy = { ArrowUp: -d, ArrowDown: d }[e.key] || 0;
      run(setObservation(x + dx, y + dy));
      break;
    }
    default: return;
  }
  e.preventDefault();
});

$("add-point").addEventListener("submit", async (e) => {
  e.preventDefault();
  const label = $("new-label").value.trim();
  if (!label) return;
  await api("POST", "/api/points", { label });
  $("new-label").value = "";
  await refreshPoints();
  await selectPoint(label);
});

$("only-visible").addEventListener("change", renderImages);
new ResizeObserver(resize).observe(V.canvas);

// ------------------------------------------------------------------- import
const shortPath = (p) => (p ? p.split("/").slice(-3).join("/") : "-");

function renderSources(src) {
  $("sources").innerHTML = "";
  const lines = [
    ["images", src.image_dir],
    ["orientation", src.reconstruction && src.reconstruction + (src.georeferenced ? " (georeferenced)" : "")],
  ];
  for (const [key, value] of lines) {
    const div = document.createElement("div");
    div.textContent = `${key}: ${value ? shortPath(value) : "none"}`;
    div.title = value || "";
    $("sources").append(div);
  }
}

// Reload everything from the server, keeping the current point / image if
// they still exist.
async function reloadState() {
  const st = await api("GET", "/api/state");
  S.images = st.images;
  S.byName = Object.fromEntries(st.images.map((im) => [im.name, im]));
  S.points = st.points;
  S.summary = st.summary;
  S.crs = st.crs;
  $("crs").value = st.crs || "";
  renderExportNote();
  S.oriented = st.oriented;
  S.sources = st.sources;
  S.native = st.native_dialog;
  S.projectPath = st.project_path;
  $("project-path").textContent = st.project_path;
  $("project-name").textContent = shortPath(st.project_path);
  $("project-name").title = st.project_path;
  $("filter-row").hidden = $("scale-row").hidden = !S.oriented;
  renderSources(st.sources);
  if (S.image && !S.byName[S.image]) { S.image = null; V.img = null; }
  const labels = sortedPoints().map((p) => p.label);
  if (S.label && !S.points.some((p) => p.label === S.label)) { S.label = null; S.detail = null; }
  renderPoints();
  const label = S.label || labels[0];
  if (label) await selectPoint(label);
  else renderImages();
  if (!S.image && S.images.length) await openImage(navList()[0] || S.images[0].name, false);
  draw();
}

const FOLDER_HELP = {
  project: `<p>Open a collimation project (<code>.json</code>) on the machine running
    the server. It restores everything at once: image folder, reconstruction,
    georeferenced flag, points with world and image coordinates.</p>
    <p>The opened file becomes the working file: every edit is saved to it, and a
    <code>.json.bak</code> copy of its current state is made first. The current
    project is already saved, nothing is lost by switching. Folders that moved
    can be re-pointed afterwards with <i>Images…</i> / <i>Reconstruction…</i>.</p>
    <p>To <i>merge</i> another project into this one instead, use
    <i>Markers…</i>.</p>`,
  images: `<p>Folder with the images, on the machine running the server (JPEG, PNG or
    WebP; subfolders included). Images are read in place, never copied.</p>
    <p>Image names are the paths relative to this folder: they must match the names
    used by the reconstruction (COLMAP <code>image_path</code>) and by the image
    coordinates files. Measurements already in the project stay attached to their
    image names.</p>`,
  reconstruction: `<p>COLMAP sparse model folder (<code>cameras</code>,
    <code>images</code>, <code>points3D</code> as <code>.bin</code> or
    <code>.txt</code>), e.g. <code>sparse/0</code>. Images are matched by name.</p>
    <p>Enables predictions of the expected position in other images, measurement
    residuals, epipolar lines and the visibility filter. Requires pycolmap.</p>
    <p>Tick <i>georeferenced</i> only if the model is in the same reference frame as
    the world coordinates: they are then projected into the images before any
    measurement.</p>`,
};

const F = { kind: null, path: null };

async function browse(path) {
  $("fd-error").textContent = "";
  try {
    const query = new URLSearchParams();
    if (path) query.set("path", path);
    if (F.kind === "project") query.set("json", "1");
    const d = await api("GET", "/api/fs?" + query);
    F.path = d.path;
    $("fd-path").value = d.path;
    renderCrumbs(d.path);
    const ul = $("fd-dirs");
    ul.replaceChildren();
    const entries = (d.parent ? [["..", d.parent, "up"]] : [])
      .concat(d.dirs.map((n) => [n, d.path.replace(/\/$/, "") + "/" + n, ""]));
    for (const [name, target, cls] of entries) {
      const li = document.createElement("li");
      li.className = cls;
      li.textContent = name;
      li.onclick = () => browse(target);
      ul.append(li);
    }
    for (const name of d.files || []) {
      const li = document.createElement("li");
      li.className = "file";
      li.textContent = name;
      const file = d.path.replace(/\/$/, "") + "/" + name;
      li.onclick = () => {
        ul.querySelectorAll(".selected").forEach((el) => el.classList.remove("selected"));
        li.classList.add("selected");
        $("fd-path").value = file;
      };
      li.ondblclick = () => applyFolder(file);
      ul.append(li);
    }
    if (F.kind === "project") {
      const n = (d.files || []).length;
      $("fd-info").textContent = n ? `${n} .json files: select one (double-click opens it)` : "no .json files in this folder";
      $("fd-info").className = "small " + (n ? "measured" : "muted");
      return;
    }
    const hints = [];
    if (d.n_images) hints.push(`${d.n_images} images in this folder`);
    if (d.is_colmap) hints.push("COLMAP model found");
    $("fd-info").textContent = hints.join(" · ") || "no images or COLMAP model directly in this folder";
    $("fd-info").className = "small " + ((F.kind === "images" ? d.n_images : d.is_colmap) ? "measured" : "muted");
  } catch (e) {
    $("fd-error").textContent = e.message;
  }
}

function renderCrumbs(path) {
  const box = $("fd-crumbs");
  box.replaceChildren();
  const parts = path.split("/").filter(Boolean);
  const add = (text, target) => {
    const a = document.createElement("a");
    a.textContent = text;
    a.onclick = () => browse(target);
    box.append(a);
  };
  add("/", "/");
  parts.forEach((part, i) => {
    if (i) { const sep = document.createElement("span"); sep.textContent = "/"; box.append(sep); }
    add(part, "/" + parts.slice(0, i + 1).join("/"));
  });
}

async function renderPlaces() {
  const d = await api("GET", "/api/places");
  const box = $("fd-places");
  box.replaceChildren();
  for (const p of d.places) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = p.name;
    b.title = p.path;
    b.onclick = () => browse(p.path);
    box.append(b);
  }
  $("fd-native").hidden = !d.native;
}

const DIALOG_TITLES = {
  images: "Select the image folder",
  reconstruction: "Select the COLMAP sparse model folder",
  project: "Open collimation project",
};

async function nativeBrowse() {
  $("fd-native").disabled = true;
  $("fd-native").textContent = "waiting for the system dialog …";
  try {
    const mode = F.kind === "project" ? "project" : "folder";
    const r = await api("POST", "/api/native-dialog", { mode, start: F.path, title: DIALOG_TITLES[F.kind] });
    if (r.path && F.kind === "project") await applyFolder(r.path); // a chosen file opens at once
    else if (r.path) await browse(r.path);
  } catch (e) {
    $("fd-error").textContent = e.message;
  } finally {
    $("fd-native").disabled = false;
    $("fd-native").textContent = "Browse… (system dialog)";
  }
}

function openFolderDialog(kind) {
  F.kind = kind;
  $("fd-title").textContent = { images: "Import images", reconstruction: "Import reconstruction", project: "Open project" }[kind];
  $("fd-ok").textContent = kind === "project" ? "Open" : "Use this folder";
  $("fd-help").innerHTML = FOLDER_HELP[kind];
  $("fd-clear").hidden = !(kind === "reconstruction" && S.sources.reconstruction);
  $("fd-options").innerHTML = kind === "reconstruction"
    ? `<label class="option"><input type="checkbox" id="fd-georef" ${S.sources.georeferenced ? "checked" : ""}>
       georeferenced: world coordinates are in the model frame</label>` : "";
  $("dlg-folder").showModal();
  renderPlaces().catch((e) => { $("fd-error").textContent = e.message; });
  const projectDir = S.projectPath ? S.projectPath.replace(/\/[^/]*$/, "") : "";
  const current = { images: S.sources.image_dir, reconstruction: S.sources.reconstruction, project: projectDir }[kind];
  browse(current || S.sources.image_dir || "");
}

async function applyFolder(path) {
  $("fd-error").textContent = "";
  try {
    let text;
    if (F.kind === "project") {
      const r = await api("POST", "/api/project/open", { path });
      resetView();
      text = `project opened: ${r.n_images} images, ${r.n_points} points`;
      if (r.warnings.length) {
        text += " - " + r.warnings.join("; ");
        alert("Project opened with warnings:\n\n" + r.warnings.join("\n") +
          "\n\nRe-point the inputs with Images… / Reconstruction….");
      }
    } else if (F.kind === "images") {
      const r = await api("POST", "/api/sources/images", { path });
      resetView();
      text = `${r.n_images} images loaded`;
    } else {
      const georeferenced = $("fd-georef") ? $("fd-georef").checked : false;
      const r = await api("POST", "/api/sources/reconstruction", { path, georeferenced });
      text = path ? `${r.n_oriented} of ${r.n_images} images oriented` : "orientation removed";
    }
    $("dlg-folder").close();
    await reloadState();
    msg(text);
  } catch (e) {
    $("fd-error").textContent = e.message;
  }
}

// Forget the displayed image and cached pixels: names may now refer to
// other files.
function resetView() {
  cache.clear();
  S.image = null;
  S.label = null;
  S.detail = null;
  V.img = null;
}

$("btn-open").onclick = () => openFolderDialog("project");
$("btn-images").onclick = () => openFolderDialog("images");
$("btn-reconstruction").onclick = () => openFolderDialog("reconstruction");
$("fd-go").onsubmit = (e) => {
  e.preventDefault();
  const value = $("fd-path").value.trim();
  if (F.kind === "project" && value.toLowerCase().endsWith(".json")) applyFolder(value);
  else browse(value);
};
$("fd-ok").onclick = () => applyFolder($("fd-path").value);
$("fd-clear").onclick = () => applyFolder(null);
$("fd-native").onclick = nativeBrowse;
$("fd-cancel").onclick = () => $("dlg-folder").close();

$("btn-markers").onclick = () => { $("mk-result").textContent = ""; $("dlg-markers").showModal(); };
$("mk-close").onclick = () => $("dlg-markers").close();
$("mk-form").onsubmit = async (e) => {
  e.preventDefault();
  const result = $("mk-result");
  result.className = "small";
  result.textContent = "importing …";
  try {
    const r = await parseResponse(await fetch("/api/import/markers", { method: "POST", body: new FormData(e.target) }));
    const parts = [`${r.world} world coordinates`, `${r.imported} image coordinates imported`];
    if (r.kept) parts.push(`${r.kept} kept (already in the project)`);
    let text = parts.join(", ") + ".";
    if (r.unmatched.length) text += ` No image found for: ${r.unmatched.join(", ")}.`;
    if (r.warnings.length) text += " " + r.warnings.join(" ");
    result.textContent = text;
    result.className = "small " + (r.unmatched.length || r.warnings.length ? "predicted" : "measured");
    e.target.reset();
    await reloadState();
  } catch (err) {
    result.textContent = err.message;
    result.className = "small bad";
  }
};

// ------------------------------------------------------------------- export
// With a desktop on the server side, ask where to save with the system dialog
// and let the server write the file; otherwise fall back to a browser download.
let lastExportDir = null;
let FORMATS = [];

async function loadFormats() {
  FORMATS = await api("GET", "/api/formats");
  const fill = (id, key) => {
    const select = $(id);
    select.replaceChildren();
    for (const f of FORMATS.filter((f) => f[key])) {
      const option = document.createElement("option");
      option.value = f.name;
      option.textContent = f.name;
      option.title = f.description;
      select.append(option);
    }
  };
  fill("export-format", "can_export");
  fill("import-format", "can_import");
  renderExportNote();
}

function renderExportNote() {
  const f = FORMATS.find((x) => x.name === $("export-format").value);
  let text = f ? f.description : "";
  if (f && f.name === "metashape-xml" && !S.crs) {
    text += ". No CRS set: Metashape will reset the chunk CRS to Local on import";
  }
  $("export-note").textContent = text;
}
$("export-format").onchange = renderExportNote;

$("crs").onchange = async () => {
  try {
    S.crs = (await api("PUT", "/api/crs", { crs: $("crs").value })).crs;
    $("crs").value = S.crs || "";
    renderExportNote();
    msg(S.crs ? "CRS set" : "CRS cleared");
  } catch (e) {
    msg(e.message);
  }
};

$("btn-export").onclick = async () => {
  const format = $("export-format").value;
  if (!format) return;
  if (!S.native) { window.location.href = "/api/export?format=" + encodeURIComponent(format); return; }
  $("btn-export").disabled = true;
  msg("choose where to save …");
  try {
    const r = await api("POST", "/api/export/save", { format, start: lastExportDir });
    if (r.path) {
      lastExportDir = r.folder;
      msg("exported to " + r.path + (r.warnings.length ? " - " + r.warnings.join(" ") : ""));
    } else msg("export cancelled");
  } catch (e) {
    msg(e.message);
  } finally {
    $("btn-export").disabled = false;
  }
};

// --------------------------------------------------------------------- init
loadFormats().then(reloadState).catch((e) => msg(e.message));
