"use strict";
// GCP collimator front end: a canvas image viewer + point/image lists.
// Image coordinates use the COLMAP convention: pixel i spans [i, i+1), so the
// canvas mapping screen = image * scale + offset is exact, with no 0.5 shift.

const $ = (id) => document.getElementById(id);
const encPath = (name) => name.split("/").map(encodeURIComponent).join("/");
const byLabel = (a, b) => a.localeCompare(b, undefined, { numeric: true });
const RESIDUAL_WARN_PX = 3;
const CHECK_COLOR = "#c586ff"; // check points: held out of any adjustment
const SERIES_COLORS = ["#4fa3ff", "#ffa94d", "#69db7c", "#f783ac", "#b197fc", "#ffd43b", "#38d9a9", "#ff8787"];

const S = {
  images: [], byName: {}, points: [], summary: { control: {}, check: {} }, oriented: false,
  label: null, detail: null, sources: {}, series: {},
  sel: new Set(), anchor: null, // points selected in the table (several at once) / start of a Shift range
  imgSel: new Set(), imgAnchor: null, // images selected in the Images table: they fill the windows in order
  revSel: new Set(), revAnchor: null, // pending matches selected in the Review list
  focus: null, // table last clicked ("points" / "images"): Canc acts on its selection
  view: "points", // side panel shown
  revSort: { key: "name", dir: 1 }, // Review list order: name (image, or point by epoch), score or ratio
  epochSort: { key: "name", dir: 1 }, // Epochs table: name, markers, pending or drift
  scope: null, // series the Series tab works on ("" : oriented images, no series); null: not chosen yet
  scopeData: null, scopeToken: 0, // /api/series/<scope>: images, points and pending matches of it
  lastFollowed: null, // active image the scope last followed
};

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
  if (!r.ok) {
    // 405: the route exists for other methods only, i.e. the server is older than this page
    const hint = r.status === 405 ? " - the server is probably older than this page: restart gcp-collimator" : "";
    throw new Error((data.error || `${r.url}: ${r.status}`) + hint);
  }
  return data;
}
const pointUrl = (label) => "/api/points/" + encodeURIComponent(label);
const obsUrl = (label, name) => pointUrl(label) + "/observations/" + encPath(name);
const STATUS_TIMEOUT_MS = { info: 3500, ok: 4500, warn: 7000, error: 0 };
let statusTimer = null;
let statusSerial = 0;

function msg(text, { level = "info", persist = null, timeoutMs = null } = {}) {
  const box = $("st-msg");
  const content = text == null ? "" : String(text);
  const serial = ++statusSerial;
  if (statusTimer) {
    clearTimeout(statusTimer);
    statusTimer = null;
  }
  box.textContent = content;
  box.className = "";
  if (!content) return;
  if (level === "info" && /^WARNING:/i.test(content)) level = "warn";
  box.classList.add(`status-${level}`);
  const sticky = persist == null ? (level === "warn" || level === "error") : !!persist;
  const delay = timeoutMs == null ? (sticky ? 0 : (STATUS_TIMEOUT_MS[level] || STATUS_TIMEOUT_MS.info)) : timeoutMs;
  if (delay > 0) {
    statusTimer = setTimeout(() => {
      if (serial === statusSerial) msg("");
    }, delay);
  }
}

function msgError(error, prefix = "") {
  const detail = error && error.message ? error.message : String(error);
  msg(prefix ? `${prefix}: ${detail}` : detail, { level: "error", persist: true });
}

function imagePathLabel(name) {
  if (!name) return { short: "no image", full: "no image" };
  const image = S.byName[name] || {};
  const full = image.path || image.relpath || image.file || image.name || name;
  const parts = full.split("/").filter(Boolean);
  const short = parts.length > 2 ? parts.slice(-2).join("/") : full;
  return { short, full };
}

async function withBusy(control, busyText, work) {
  const element = typeof control === "string" ? $(control) : control;
  if (!element) return work();
  if (element.dataset.busy === "1") return null;
  const previousDisabled = element.disabled;
  const previousText = element.textContent;
  element.dataset.busy = "1";
  element.disabled = true;
  element.classList.add("busy");
  element.setAttribute("aria-busy", "true");
  if (busyText) element.textContent = busyText;
  try {
    return await work();
  } finally {
    if (busyText && element.textContent === busyText) element.textContent = previousText;
    element.disabled = previousDisabled;
    element.classList.remove("busy");
    element.removeAttribute("aria-busy");
    delete element.dataset.busy;
  }
}

async function refreshPoints() {
  const st = await api("GET", "/api/state");
  S.points = st.points;
  S.summary = st.summary;
  S.series = st.series || {}; // the pending counts of the series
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
    while (cache.size > 16) cache.delete(cache.keys().next().value);
  }
  return cache.get(name);
}

// ------------------------------------------------------------------- viewer
// One Pane per window: its own canvas, image, zoom and pan. The selected point
// (S.label, S.detail) is shared; every pane draws it for its own image.
const MAX_PANES = 4;
const PANES = [];
const W = { layout: 1, active: 0, link: "point", hover: null, follow: false, seriesView: "keep" }; // seriesView: keep | point // link: point | mouse (experimental) | off
// A measured marker moves only after being picked (click on it, or key M), then
// a click places it. `W.pick` = { pane, label, name } of the marker being moved.
W.pick = null;
const HIT_PX = 12; // a click this close (screen px) to a marker is "on" it
const activePane = () => PANES[W.active];
const visiblePanes = () => PANES.slice(0, W.layout);

// ------------------------------------------------ viewing: tone and rotation
// Both change only how the images are drawn. Measurements, predictions and exports
// stay in the original image frame: the mapping between image and screen is the only
// place that knows about the rotation.
const TONE = { brightness: 0, contrast: 0, gamma: 1, stretch: false }; // -0.5..0.5, -1..1, 0.5..2.5
const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

// Hidden SVG holding one tone filter per window (canvas filters can reference them).
function toneDefs() {
  let svg = document.getElementById("tone-defs");
  if (!svg) {
    svg = svgEl("svg", { id: "tone-defs", width: 0, height: 0, style: "position:absolute" });
    document.body.append(svg);
  }
  return svg;
}

// A linear map (stretch, contrast, brightness) then a gamma, computed in sRGB values.
function makeToneFilter(index) {
  const filter = svgEl("filter", { id: `tone-${index}`, "color-interpolation-filters": "sRGB" });
  const lin = svgEl("feComponentTransfer");
  const gam = svgEl("feComponentTransfer");
  for (const ch of ["R", "G", "B"]) {
    lin.append(svgEl(`feFunc${ch}`, { type: "linear", slope: 1, intercept: 0 }));
    gam.append(svgEl(`feFunc${ch}`, { type: "gamma", amplitude: 1, exponent: 1, offset: 0 }));
  }
  filter.append(lin, gam);
  toneDefs().append(filter);
  return { lin, gam };
}

function toneOn() {
  return TONE.stretch || TONE.brightness !== 0 || TONE.contrast !== 0 || TONE.gamma !== 1;
}

// Black and white points of an image: the 0.5 % and 99.5 % percentiles of its
// luminance, from a small copy. Cached per image element.
const STRETCH = new WeakMap();
function stretchOf(img) {
  if (STRETCH.has(img)) return STRETCH.get(img);
  const k = Math.min(1, 512 / Math.max(img.naturalWidth, img.naturalHeight));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(img.naturalWidth * k));
  c.height = Math.max(1, Math.round(img.naturalHeight * k));
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, c.width, c.height);
  const px = ctx.getImageData(0, 0, c.width, c.height).data;
  const hist = new Uint32Array(256);
  for (let i = 0; i < px.length; i += 4) hist[(px[i] * 299 + px[i + 1] * 587 + px[i + 2] * 114) / 1000 | 0]++;
  const n = c.width * c.height;
  const pct = (p) => {
    let acc = 0;
    for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= p * n) return v / 255; }
    return 1;
  };
  const lo = pct(0.005), hi = pct(0.995);
  const range = hi - lo < 0.02 ? { lo: 0, hi: 1 } : { lo, hi };
  STRETCH.set(img, range);
  return range;
}

// Quarter turns clockwise: image point (x, y) -> display point a*x + c*y + ox, b*x + d*y + oy,
// for an image of W x H. Returned as [a, b, c, d, ox, oy].
function turnMatrix(rot, W, H) {
  return [[1, 0, 0, 1, 0, 0], [0, 1, -1, 0, H, 0], [-1, 0, 0, -1, W, H], [0, -1, 1, 0, 0, W]][rot];
}

class Pane {
  constructor(index) {
    this.index = index;
    this.name = null; this.img = null;
    this.overlay = null; this.overlayScale = 1; // difference view: canvas drawn instead of the image
    this.compare = false; // difference view on (D)
    this.swapFrom = null; // swapped with the master (S): the image to go back to
    this.scale = 1; this.tx = 0; this.ty = 0;
    this.drag = null; this.cursor = null; this.token = 0;
    this.fitted = true; // still showing the whole image: follows the window size
    this.lastSize = null;
    this.rot = 0; // quarter turns clockwise (display only)
    const tone = makeToneFilter(index);
    this.toneLin = tone.lin; this.toneGam = tone.gam; this.toneKey = "";
    this.root = document.createElement("div");
    this.root.className = "pane";
    this.head = document.createElement("div");
    this.head.className = "pane-head";
    this.nameTag = document.createElement("span");
    this.nameTag.className = "pane-name";
    this.chip = document.createElement("span");
    this.chip.className = "chip";
    this.chip.hidden = true;
    this.head.append(this.chip, this.nameTag);
    this.canvas = document.createElement("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.root.append(this.head, this.canvas);
    $("panes").append(this.root);

    this.head.onclick = () => setActive(this.index);

    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      setActive(this.index);
      const r = this.canvas.getBoundingClientRect();
      const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
      this.zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-dy * 0.0015));
      linkZoom(this, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });
    this.canvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 && e.button !== 1) return;
      setActive(this.index);
      let marker = null; // grabbed the picked marker: dragging moves it instead of panning
      const pk = W.pick;
      if (e.button === 0 && pk && pk.pane === this && pk.name === this.name && pk.label === S.label) {
        const measured = placeOf(this.name);
        if (measured) {
          const r = this.canvas.getBoundingClientRect();
          const [mx, my] = this.toScreen(...measured);
          const sx = e.clientX - r.left, sy = e.clientY - r.top;
          if (Math.hypot(mx - sx, my - sy) <= HIT_PX) marker = { dx: mx - sx, dy: my - sy };
        }
      }
      this.drag = { x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty, moved: e.button === 1, marker };
    });
    this.canvas.addEventListener("contextmenu", (e) => { e.preventDefault(); clearPick(); });
    new ResizeObserver(() => this.resize()).observe(this.canvas);
  }

  size() { const r = this.canvas.getBoundingClientRect(); return [r.width, r.height]; }
  // Image size as shown: quarter turns swap width and height.
  shown() {
    const W = this.img ? this.img.naturalWidth : 0, H = this.img ? this.img.naturalHeight : 0;
    return this.rot % 2 ? [H, W] : [W, H];
  }
  turn() {
    const W = this.img ? this.img.naturalWidth : 0, H = this.img ? this.img.naturalHeight : 0;
    return turnMatrix(this.rot, W, H);
  }
  // Image point -> unscaled display point (the image as shown, turned).
  toDisplay(ix, iy) {
    if (!this.rot) return [ix, iy];
    const [a, b, c, d, ox, oy] = this.turn();
    return [a * ix + c * iy + ox, b * ix + d * iy + oy];
  }
  fromDisplay(rx, ry) {
    if (!this.rot) return [rx, ry];
    const [a, b, c, d, ox, oy] = this.turn();
    const vx = rx - ox, vy = ry - oy;
    return [a * vx + b * vy, c * vx + d * vy]; // the transpose: the turn is orthogonal
  }
  toImage(sx, sy) { return this.fromDisplay((sx - this.tx) / this.scale, (sy - this.ty) / this.scale); }
  toScreen(ix, iy) {
    const [rx, ry] = this.toDisplay(ix, iy);
    return [rx * this.scale + this.tx, ry * this.scale + this.ty];
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const [w, h] = this.size();
    if (!w || !h) return; // hidden
    if (this.lastSize && !this.fitted) {
      // keep the image point at the centre of the window
      this.tx += (w - this.lastSize[0]) / 2;
      this.ty += (h - this.lastSize[1]) / 2;
    }
    this.lastSize = [w, h];
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    if (this.fitted && this.img) this.fit(); else this.render();
  }

  fit() {
    if (!this.img) return;
    const [w, h] = this.size();
    this.fitted = true;
    const [dw, dh] = this.shown();
    this.scale = Math.min(w / dw, h / dh);
    this.tx = (w - dw * this.scale) / 2;
    this.ty = (h - dh * this.scale) / 2;
    this.render();
  }

  centerOn(x, y, scale = this.scale) {
    const [w, h] = this.size();
    this.fitted = false;
    this.scale = scale;
    const [rx, ry] = this.toDisplay(x, y);
    this.tx = w / 2 - rx * scale;
    this.ty = h / 2 - ry * scale;
    this.render();
  }

  zoomAt(sx, sy, factor) {
    this.fitted = false;
    const s = Math.min(Math.max(this.scale * factor, 0.01), 64);
    const rx = (sx - this.tx) / this.scale, ry = (sy - this.ty) / this.scale;
    this.scale = s;
    this.tx = sx - rx * s;
    this.ty = sy - ry * s;
    this.render();
  }

  // Turn the window by `delta` quarter turns, keeping the centre of the view on the same point.
  rotate(delta) {
    const [w, h] = this.size();
    const [cx, cy] = this.toImage(w / 2, h / 2);
    this.rot = (this.rot + delta + 4) % 4;
    if (this.fitted) this.fit(); else this.centerOn(cx, cy);
  }

  // Tone of this window: the filter is the same for all the images, the stretch is per image.
  updateTone() {
    const s = TONE.stretch && this.img ? stretchOf(this.img) : { lo: 0, hi: 1 };
    const k = 1 / (s.hi - s.lo), t = -s.lo * k;
    const c = 1 + TONE.contrast;
    const slope = c * k, intercept = c * t + 0.5 - 0.5 * c + TONE.brightness;
    const key = [slope, intercept, TONE.gamma].join();
    if (key === this.toneKey) return;
    this.toneKey = key;
    for (const f of this.toneLin.children) { f.setAttribute("slope", slope); f.setAttribute("intercept", intercept); }
    for (const f of this.toneGam.children) f.setAttribute("exponent", 1 / TONE.gamma);
  }

  updateHead() {
    const label = imagePathLabel(this.name);
    this.nameTag.title = label.full;
    const mode = this.overlay ? " · difference with master" : this.swapFrom ? " · master (S: back)" : "";
    if (this.nameTag.textContent !== label.short + mode) this.nameTag.textContent = label.short + mode;
    const key = this.name && S.byName[this.name] ? S.byName[this.name].series : null;
    const color = key && seriesColor(key);
    this.chip.hidden = !color;
    if (color) {
      if (this.chip.textContent !== key) this.chip.textContent = key;
      this.chip.style.background = color;
    }
  }

  // The visible part of the image, through the view transform (turns included).
  // Only this layer gets the tone filter: the overlays keep their colours.
  drawPicture(ctx, dpr, w, h) {
    const iw = this.img.naturalWidth, ih = this.img.naturalHeight;
    const corners = [[0, 0], [w, 0], [0, h], [w, h]].map(([sx, sy]) => this.toImage(sx, sy));
    const x0 = Math.max(0, Math.floor(Math.min(...corners.map((p) => p[0]))));
    const y0 = Math.max(0, Math.floor(Math.min(...corners.map((p) => p[1]))));
    const x1 = Math.min(iw, Math.ceil(Math.max(...corners.map((p) => p[0]))));
    const y1 = Math.min(ih, Math.ceil(Math.max(...corners.map((p) => p[1]))));
    if (x1 <= x0 || y1 <= y0) return;
    const [a, b, c, d, ox, oy] = this.turn();
    const s = this.scale;
    ctx.setTransform(dpr * s * a, dpr * s * b, dpr * s * c, dpr * s * d,
      dpr * (s * ox + this.tx), dpr * (s * oy + this.ty));
    ctx.imageSmoothingEnabled = s < 2;
    if (toneOn() && !this.overlay) {
      this.updateTone();
      ctx.filter = `url(#tone-${this.index})`;
    }
    const f = this.overlay ? this.overlayScale : 1; // the overlay may be smaller than the image
    const src = this.overlay || this.img;
    ctx.drawImage(src, x0 * f, y0 * f, (x1 - x0) * f, (y1 - y0) * f, x0, y0, x1 - x0, y1 - y0);
    ctx.filter = "none";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  render() {
    const ctx = this.ctx, dpr = window.devicePixelRatio || 1;
    const [w, h] = this.size();
    if (!w || !h) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.img) {
      this.drawPicture(ctx, dpr, w, h);
      drawOverlay(this, ctx);
    } else {
      ctx.fillStyle = "#777";
      ctx.font = "16px system-ui, sans-serif";
      ctx.textAlign = "center";
      const hint = S.images.length ? "Select an image" : "";
      ctx.fillText(this.index === 0 || S.images.length ? hint : "", w / 2, h / 2);
      ctx.textAlign = "start";
    }
    this.updateHead();
    if (this === activePane()) updateStatus();
  }
}

// Redraw every visible window (after the point or its measurements changed).
function draw() {
  for (const pane of visiblePanes()) pane.render();
  updateStatus();
}

// "link zoom": after `from` was zoomed, give the other windows the same ground
// scale (scaled by the focal-length ratio when "keep ground scale" is on).
//   mouse: around the cursor (sx, sy) of `from`, followed in the other windows
//          as the same offset from the selected point (in ground scale): the
//          anchor keeps its place on screen. Without the selected point in
//          both windows, around the same on-screen position instead.
//   point: centred on the selected point in the window's own image: its
//          measurement, else its prediction, else the middle of its epipolar line.
// Without an anchor a window is zoomed about its centre.
function linkZoom(from, sx = null, sy = null) {
  if (W.link === "off" || !from.img) return;
  const match = $("match-scale").checked;
  const f0 = S.byName[from.name] && S.byName[from.name].focal;
  const mouse = W.link === "mouse" && sx !== null;
  const p = mouse ? from.toImage(sx, sy) : null;
  const tFrom = mouse && S.label ? targetIn(from.name) : null;
  const [fw, fh] = from.size();
  let how = "";
  for (const pane of visiblePanes()) {
    if (pane === from || !pane.img) continue;
    const f1 = S.byName[pane.name] && S.byName[pane.name].focal;
    const k = match && f0 && f1 ? f0 / f1 : 1; // image scale of this window relative to `from`
    const scale = from.scale * k;
    const [w, h] = pane.size();
    if (mouse) {
      const tTo = tFrom && targetIn(pane.name);
      if (tTo) {
        const anchor = [tTo[0] + (p[0] - tFrom[0]) / k, tTo[1] + (p[1] - tFrom[1]) / k];
        const [ax, ay] = pane.toScreen(...anchor);
        if (ax >= 0 && ay >= 0 && ax < w && ay < h) pane.zoomAt(ax, ay, scale / pane.scale);
        else pane.centerOn(anchor[0], anchor[1], scale);
        how = "same offset from the selected point";
      } else {
        pane.zoomAt(sx * w / fw, sy * h / fh, scale / pane.scale);
        how = "same position on screen (no selected point here)";
      }
      continue;
    }
    const target = S.label && targetIn(pane.name);
    if (target) pane.centerOn(target[0], target[1], scale);
    else pane.zoomAt(w / 2, h / 2, scale / pane.scale);
  }
  $("link-info").textContent = how ? "anchor: " + how : "";
}

// Label of the marker of `pane`'s image nearest to the screen point, within
// HIT_PX; the active point wins when it is in range. Null if none.
function markerAt(pane, sx, sy) {
  let best = null;
  for (const p of S.points) {
    const o = p.observations[pane.name];
    if (!o) continue;
    const [mx, my] = pane.toScreen(o.x, o.y);
    const d = Math.hypot(mx - sx, my - sy);
    if (d > HIT_PX) continue;
    const rank = p.label === S.label ? d - 1000 : d;
    if (!best || rank < best.rank) best = { label: p.label, rank };
  }
  return best && best.label;
}

function startPick(pane) {
  W.pick = { pane, label: S.label, name: pane.name };
  pane.render();
  msg(`${S.label} picked: drag the marker to move it, click elsewhere to release it`);
}

function clearPick(silent = false) {
  if (!W.pick) return;
  const pane = W.pick.pane;
  W.pick = null;
  pane.render();
  if (!silent) msg("");
}

// A stray click on a measured point's image: flash its marker, do not move it.
function flashMarker(pane) {
  pane.flash = true;
  pane.render();
  setTimeout(() => { pane.flash = false; pane.render(); }, 500);
}

// A click (not a drag) at screen (sx, sy) = image (x, y) of `pane`:
//  - on another point's marker: that point becomes the active one;
//  - the active point is not measured here: place it;
//  - measured here: a click on its marker picks it (then drag it to move it, click
//    elsewhere to release it); any other click does nothing, so a stray click
//    cannot move a marker.
function handleClick(pane, sx, sy, x, y) {
  const name = pane.name;
  const measured = S.label ? !!statusOf(name).measured : false;
  const held = S.label ? placeOf(name) : null; // the measurement, or the match waiting for review
  const onHeld = !!held && Math.hypot(...pane.toScreen(...held).map((v, i) => v - [sx, sy][i])) <= HIT_PX;
  if (W.pick && (W.pick.pane !== pane || W.pick.label !== S.label || W.pick.name !== name || !held)) clearPick(true);
  const hit = markerAt(pane, sx, sy);
  if (W.pick) {
    if (hit === W.pick.label || onHeld) return null; // on the picked marker: stays picked
    clearPick(true);                       // anywhere else: release it, nothing moves
    if (hit && hit !== S.label) return selectPoint(hit);
    msg(`${S.label} released`);
    return null;
  }
  if (hit && hit !== S.label) return selectPoint(hit);
  if (!S.label) { msg("select or add a point first"); return null; }
  if (!measured && onHeld) { startPick(pane); return null; } // a match to review: pick it to correct it
  if (!measured) return setObservation(name, x, y);
  if (hit === S.label) { startPick(pane); return null; }
  flashMarker(pane);
  msg(`${S.label} is already measured here: click its marker (or press M) to pick it, then drag it`);
  return null;
}

function setActive(i) {
  W.active = i;
  PANES.forEach((p) => p.root.classList.toggle("active", p.index === i && W.layout > 1));
  renderImages();
  updateStatus();
}

// Windows start with the images where the active point is measured, then the
// following images of the list.
async function fillPanes() {
  const shown = new Set(visiblePanes().map((p) => p.name));
  const measured = S.detail ? Object.keys(S.detail.status).filter((n) => S.detail.status[n].measured) : [];
  const pool = [...measured, ...navList()].filter((n) => !shown.has(n));
  for (const pane of visiblePanes()) {
    if (pane.name || !pool.length) continue;
    const name = pool.shift();
    await openImage(name, false, pane);
  }
}

function setLayout(n, fill = true) {
  W.layout = Math.min(Math.max(n, 1), MAX_PANES);
  localStorage.setItem("layout", W.layout);
  $("panes").dataset.layout = W.layout;
  PANES.forEach((p) => { p.root.hidden = p.index >= W.layout; });
  for (const b of document.querySelectorAll("button.layout")) {
    b.classList.toggle("on", Number(b.dataset.n) === W.layout);
    b.setAttribute("aria-pressed", String(Number(b.dataset.n) === W.layout));
  }
  if (W.active >= W.layout) W.active = 0;
  if (W.pick && W.pick.pane.index >= W.layout) clearPick(true);
  setActive(W.active);
  if (fill) fillPanes().catch((e) => msgError(e));
}

for (let i = 0; i < MAX_PANES; i++) PANES.push(new Pane(i));
for (const b of document.querySelectorAll("button.layout")) {
  b.onclick = () => { b.blur(); setLayout(Number(b.dataset.n)); };
}
$("series-view").onchange = (e) => {
  W.seriesView = e.target.value;
  localStorage.setItem("seriesview", W.seriesView);
  e.target.blur();
};
{
  const saved = localStorage.getItem("seriesview");
  if (["keep", "point"].includes(saved)) W.seriesView = saved;
  $("series-view").value = W.seriesView;
}

// Linked zoom is set from the toolbar or Settings → Viewer; both show the same value.
// "point" (around the selected marker) also centres the windows on the marker when a
// marker or an image is selected. It is remembered per project type: on for blocks, off for series.
const linkKey = () => "linkmode3." + (S.seriesMode ? "series" : "block");
function setLinkMode(mode) {
  W.link = mode;
  try { localStorage.setItem(linkKey(), mode); } catch (err) { /* ignore */ }
  $("link-mode").value = mode;
  $("toolbar-link").value = mode;
}
function loadLinkMode() {
  const saved = localStorage.getItem(linkKey());
  setLinkMode(["point", "mouse", "off"].includes(saved) ? saved : S.seriesMode ? "off" : "point");
}
$("link-mode").onchange = (e) => { setLinkMode(e.target.value); e.target.blur(); };
$("toolbar-link").onchange = (e) => { setLinkMode(e.target.value); e.target.blur(); };
loadLinkMode();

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

function drawOverlay(pane, ctx) {
  const name = pane.name;
  for (const p of S.points) {
    const o = p.observations[name];
    if (p.label === S.label || !o) continue;
    const [sx, sy] = pane.toScreen(o.x, o.y);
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
          const [sx, sy] = pane.toScreen(x, y);
          if (i) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
        });
      }, "#3cc8e6", 1.5);
    }
  }
  const pending = S.detail && S.detail.matches && S.detail.matches[name];
  if (pending && pending.status === "pending") {
    const pickedPending = W.pick && W.pick.pane === pane && W.pick.name === name && W.pick.label === S.label;
    const [px, py] = pane.toScreen(...(pickedPending && pane.dragPos ? pane.dragPos : [pending.x, pending.y]));
    stroke(ctx, () => { ctx.beginPath(); ctx.setLineDash([3, 3]); ctx.arc(px, py, 9, 0, 2 * Math.PI); }, "#ffd84d", 1.5);
    if (pickedPending) stroke(ctx, () => { ctx.beginPath(); ctx.setLineDash([5, 4]); ctx.arc(px, py, 26, 0, 2 * Math.PI); }, "#ffd84d", 2);
    label(ctx, `${S.label}? ratio ${fmt(pending.peak_ratio, 2)} · score ${fmt(pending.score, 2)}`, px, py, "#ffd84d");
  }
  const waiting = pending && pending.status === "pending"; // the pending ring replaces the prediction
  if (st.predicted && !waiting) {
    const [sx, sy] = pane.toScreen(...st.predicted);
    stroke(ctx, () => { ctx.beginPath(); ctx.arc(sx, sy, 12, 0, 2 * Math.PI); }, "#f0a030", 2);
    label(ctx, `${S.label} ? (${st.source})`, sx, sy, "#f0a030");
  }
  if (st.measured) {
    const [sx, sy] = pane.toScreen(...(pane.dragPos || st.measured));
    const bad = st.residual_px != null && st.residual_px > RESIDUAL_WARN_PX;
    const check = S.detail.check;
    const color = bad ? "#ff5a5a" : check ? CHECK_COLOR : "#4ec94e";
    cross(ctx, sx, sy, 16, 4, color, 1.5);
    const res = st.residual_px != null ? ` (${st.residual_px.toFixed(2)} px)` : "";
    label(ctx, S.label + (check ? " [check]" : "") + res, sx, sy, color);
    const picked = W.pick && W.pick.pane === pane && W.pick.name === name && W.pick.label === S.label;
    if (picked) {
      stroke(ctx, () => { ctx.beginPath(); ctx.setLineDash([5, 4]); ctx.arc(sx, sy, 26, 0, 2 * Math.PI); }, "#ffd84d", 2);
    }
    if (pane.flash) stroke(ctx, () => { ctx.beginPath(); ctx.arc(sx, sy, 22, 0, 2 * Math.PI); }, "#f0a030", 3);
  }
}

function updateStatus() {
  const pane = activePane();
  if (!pane) return;
  $("st-zoom").textContent = pane.img ? `zoom ${(pane.scale * 100).toFixed(0)}%` : "";
  const h = W.hover;
  if (h && h.cursor && h.img) {
    const [x, y] = h.toImage(...h.cursor);
    $("st-cursor").textContent = `x ${x.toFixed(2)}  y ${y.toFixed(2)}`;
  } else {
    $("st-cursor").textContent = "";
  }
  const canNavigate = !!pane.name && navList().length > 1;
  $("btn-prev-image").disabled = !canNavigate;
  $("btn-next-image").disabled = !canNavigate;
  updateHintChip(pane);
}

// One line over the windows: the state of the active point in the active window
// and what to do next.
function updateHintChip(pane) {
  const chip = $("hint-chip");
  let text = "";
  if (S.images.length && pane.name) {
    if (!S.points.length) text = "Press <kbd>+</kbd> to add a point (or type a label in the Points panel)";
    else if (!S.label) text = "Select a point in the Points panel";
    else {
      const st = statusOf(pane.name);
      const match = pendingOf()[pane.name];
      const k = (key) => `<kbd>${key}</kbd>`;
      const name = `<b>${escapeHtml(S.label)}</b>`;
      if (W.pick && W.pick.pane === pane) text = `${name} picked: drag it to move · ${k("Esc")} release`;
      else if (match && match.status === "pending") text = `${name} match to review: ${k("Y")} accept · ${k("X")} reject · click its ring or ${k("M")} to correct it (arrows nudge)`;
      else if (st.measured) text = `${name} measured · click its marker or ${k("M")} to move · ${k("Del")} delete · ${k("J")} next point`;
      else if (st.predicted && st.source === "depth") text = `${name} rough guess from one measurement · click the point on the cyan line`;
      else if (st.predicted) text = `${name} predicted (${escapeHtml(st.source || "")}) · ${k("Space")} accept or click the point`;
      else if (st.epipolar && st.epipolar.length) text = `${name} lies on the cyan line · click it to measure`;
      else text = `${name} · click the point to measure it · ${k("N")} next image`;
    }
  }
  chip.hidden = !text;
  chip.innerHTML = text;
}
const escapeHtml = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// -------------------------------------------------------------------- lists
// Filter of the Images and Epochs tables by the state of the active point (like Filter Photos by
// Markers): measured (manual or accepted), match waiting for review, match rejected, not measured.
const MARKER_FILTERS = [
  ["all", "all images"], ["measured", "point measured"], ["pending", "match waiting for review"],
  ["rejected", "match rejected"], ["none", "point not measured"],
];
function markerState(name) {
  const m = pendingOf()[name];
  return { measured: !!statusOf(name).measured, pending: !!(m && m.status === "pending"), rejected: !!(m && m.status === "rejected") };
}
function passesMarkerFilter(name) {
  const f = S.markerFilter;
  if (!f || f === "all" || !S.label || !S.detail) return true;
  const s = markerState(name);
  return f === "measured" ? s.measured : f === "pending" ? s.pending : f === "rejected" ? s.rejected : !s.measured;
}
function renderMarkerFilters() {
  const names = S.images.map((im) => im.name);
  const counts = { all: names.length, measured: 0, pending: 0, rejected: 0, none: 0 };
  if (S.label && S.detail) for (const n of names) {
    const s = markerState(n);
    counts.measured += s.measured; counts.pending += s.pending; counts.rejected += s.rejected; counts.none += !s.measured;
  }
  for (const sel of document.querySelectorAll(".marker-filter")) {
    sel.replaceChildren(...MARKER_FILTERS.map(([v, t]) => new Option(v === "all" || !S.label ? t : `${t} (${counts[v]})`, v)));
    sel.value = S.markerFilter || "all";
    sel.disabled = !S.label;
    sel.title = S.label ? `the state of ${S.label} in each image` : "select a point first";
  }
}
document.addEventListener("change", (e) => {
  if (!e.target.classList || !e.target.classList.contains("marker-filter")) return;
  S.markerFilter = e.target.value;
  renderImages(); // also redraws the Epochs table
});

function statusOf(name) {
  return (S.detail && S.detail.status[name]) || {};
}

// Where the active point sits in an image that the user can move: its measurement, else the match
// waiting for review (moving that one corrects the match). Null if neither.
function placeOf(name) {
  const st = statusOf(name);
  if (st.measured) return st.measured;
  const m = pendingOf()[name];
  return m && m.status === "pending" ? [m.x, m.y] : null;
}

// After an edit the series data (pending matches, the Epochs table) is read again, so a match that
// was corrected or deleted leaves the review list in both review modes.
async function refreshScope() {
  if (S.scope && S.view === "matching") await loadScope();
  else renderReview();
}

function hasAnyInfo() {
  return S.detail && Object.values(S.detail.status).some(
    (s) => s.measured || s.predicted || (s.epipolar && s.epipolar.length));
}

const IMG_SORT = { key: "name", dir: 1 };

// Rank of an image's state, in the order of the State column (0 first).
function stateRank(name) {
  const st = statusOf(name);
  const pending = pendingOf()[name];
  if (st.measured) return 0;
  if (pending && pending.status === "pending") return 1;
  if (st.predicted) return 2;
  if (st.epipolar && st.epipolar.length) return 3;
  return 4;
}

// Number of points measured in this image (control and check).
function markersIn(name) {
  return S.points.filter((p) => p.observations && name in p.observations).length;
}

// Coregistration of an image to its series master: the master (M), a transform (✓), none (–).
function coregOf(name) {
  const key = S.byName[name] && S.byName[name].series;
  if (!S.seriesMode || !key) return null;
  const s = S.series[key];
  if (s && (s.master === name || (!s.master && s.reference === name))) return { master: true };
  const c = (S.coreg || {})[name];
  if (!c) return { none: true };
  const status = S.transformation && S.transformation.status && S.transformation.status[key];
  return c.source === "features" && status && status.state === "stale" ? { ...c, stale: true } : c;
}
const coregRank = (name) => { const c = coregOf(name); return !c ? 3 : c.master ? 0 : c.none ? 2 : 1; };

function imageSortValue(name, key) {
  switch (key) {
    case "state": return stateRank(name);
    case "markers": return markersIn(name);
    case "coreg": return coregRank(name);
    case "resid": return statusOf(name).residual_px ?? null;
    default: return name;
  }
}

// Images listed for the active point, in table order (also the N/P navigation order).
function navList() {
  const filter = S.oriented && $("only-visible").checked && hasAnyInfo();
  const only = navSeries();
  const names = S.images.filter((im) => {
    if (only && im.series !== only) return false;
    if (!passesMarkerFilter(im.name)) return false;
    if (!filter || !im.oriented) return true;
    const st = statusOf(im.name);
    return st.measured || st.predicted || (st.epipolar && st.epipolar.length);
  }).map((im) => im.name);
  const { key, dir } = IMG_SORT;
  return names.sort((a, b) => {
    const va = imageSortValue(a, key), vb = imageSortValue(b, key);
    // no residual sorts last, whatever the direction
    if (va == null || vb == null) return (va == null) - (vb == null) || byLabel(a, b);
    const c = typeof va === "string" ? byLabel(va, vb) : va - vb;
    return (c || byLabel(a, b)) * dir;
  });
}

const fmt = (v, digits) => (v == null || Number.isNaN(v) ? "" : v.toFixed(digits));
const S_SORT = { key: "label", dir: 1 };

// Sort value of a point for a table column; null sorts last.
function sortValue(p, key) {
  switch (key) {
    case "check": return p.check ? 1 : 0;
    case "n": return Object.keys(p.observations).length;
    case "pending": return p.pending;
    case "reproj": return p.stats.reproj_px;
    case "max": return p.stats.max_px;
    case "angle": return p.stats.angle_deg;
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

// Colour of a point: red for a large residual, amber for a small intersection angle.
function flagClass(s) {
  if (s.max_px != null && s.max_px > RESIDUAL_WARN_PX) return "bad";
  return s.low_angle ? "warn" : "";
}

function pointFlags(s) {
  const out = [];
  if (s.low_angle) out.push(`intersection angle ${fmt(s.angle_deg, 1)}° (below 10°: depth poorly constrained)`);
  if (s.max_px != null && s.max_px > RESIDUAL_WARN_PX) out.push(`largest residual ${fmt(s.max_px, 2)} px`);
  return out;
}

// Sort arrow on the active column header of a table.
function markSortHeader(table, sort) {
  for (const th of table.querySelectorAll("th[data-key]")) {
    const label = th.querySelector(".th-label");
    if (!label) continue; // columns not set up yet (the table is drawn before setupColumns runs)
    label.textContent = label.textContent.replace(/ [▲▼]$/, "");
    if (th.dataset.key === sort.key) label.textContent += sort.dir > 0 ? " ▲" : " ▼";
  }
}

// ----------------------------------------------------------- column widths
// Drag the right edge of a heading to resize its column; double-click resets the table.
// The widths are kept per browser, like the side panel's.
function setupColumns(table) {
  for (const th of table.tHead.rows[0].cells) {
    const label = document.createElement("span");
    label.className = "th-label";
    label.append(...th.childNodes);
    const grip = document.createElement("span");
    grip.className = "col-grip";
    grip.title = "drag to resize the column (double-click: reset all columns of this table)";
    grip.addEventListener("click", (e) => e.stopPropagation()); // not a sort click
    grip.addEventListener("pointerdown", (e) => startColumnDrag(e, table, th));
    grip.addEventListener("dblclick", () => resetColumns(table));
    th.append(label, grip);
  }
  try {
    const saved = JSON.parse(localStorage.getItem(columnKey(table)) || "null");
    if (Array.isArray(saved) && saved.length === table.tHead.rows[0].cells.length) {
      freezeColumns(table);
      [...table.tHead.rows[0].cells].forEach((th, i) => { if (saved[i]) th.style.width = saved[i]; });
      fitColumns(table);
    }
  } catch (err) { /* unreadable storage: keep the automatic widths */ }
}

function columnKey(table) {
  return `gcp-collimator.columns2.${table.id}`; // v2: the Points columns were reordered
}

// Fixed layout: each column keeps the width it has now, the table keeps their sum.
function freezeColumns(table) {
  if (table.style.tableLayout === "fixed") return;
  for (const th of table.tHead.rows[0].cells) th.style.width = `${th.getBoundingClientRect().width}px`;
  table.style.tableLayout = "fixed";
  fitColumns(table);
}

function fitColumns(table) {
  const total = [...table.tHead.rows[0].cells].filter((th) => getComputedStyle(th).display !== "none").reduce(
    (n, th) => n + (parseFloat(th.style.width) || th.getBoundingClientRect().width), 0);
  table.style.width = `${Math.ceil(total)}px`;
}

function startColumnDrag(e, table, th) {
  e.preventDefault();
  e.stopPropagation();
  const grip = e.currentTarget;
  const startX = e.clientX, startW = th.getBoundingClientRect().width;
  freezeColumns(table);
  grip.setPointerCapture(e.pointerId);
  grip.classList.add("dragging");
  const move = (ev) => {
    th.style.width = `${Math.max(40, startW + ev.clientX - startX)}px`;
    fitColumns(table);
  };
  const up = () => {
    grip.removeEventListener("pointermove", move);
    grip.removeEventListener("pointerup", up);
    grip.classList.remove("dragging");
    try {
      localStorage.setItem(columnKey(table), JSON.stringify([...table.tHead.rows[0].cells].map((c) => c.style.width)));
    } catch (err) { /* storage unavailable */ }
  };
  grip.addEventListener("pointermove", move);
  grip.addEventListener("pointerup", up);
}

function resetColumns(table) {
  for (const th of table.tHead.rows[0].cells) th.style.width = "";
  table.style.tableLayout = "";
  table.style.width = "";
  try { localStorage.removeItem(columnKey(table)); } catch (err) { /* ignore */ }
}

// Click on a column header: sort by it, click again to reverse.
function onSortClick(table, sort, redraw) {
  for (const th of table.querySelectorAll("th[data-key]")) {
    th.onclick = () => {
      sort.dir = sort.key === th.dataset.key ? -sort.dir : 1;
      sort.key = th.dataset.key;
      redraw();
    };
  }
}

// "N" for a table's total, "N · k selected" when rows are selected; the same in every table heading.
function countText(total, selected) {
  return selected ? `${total} · ${selected} selected` : `${total}`;
}

function renderPoints() {
  markSortHeader($("points"), S_SORT);
  const nCheck = S.points.filter((p) => p.check).length;
  for (const label of [...S.sel]) if (!S.points.some((p) => p.label === label)) S.sel.delete(label);
  $("point-counts").textContent = S.points.length
    ? `${S.points.length - nCheck} control, ${nCheck} check` + (S.sel.size ? ` · ${S.sel.size} selected` : "") : "";
  // only the columns that mean something with the current data
  const t = $("points");
  t.classList.toggle("no-pending", !S.matching && !S.points.some((p) => p.pending));
  t.classList.toggle("no-orient", !S.oriented);
  t.classList.toggle("no-world", !(S.sources && S.sources.georeferenced));
  $("images").classList.toggle("no-orient", !S.oriented);
  $("new-label").placeholder = `new point label (empty: ${nextLabel()}, or key +)`;
  const del = $("btn-delete-sel");
  del.hidden = S.sel.size < 1;
  del.textContent = S.sel.size > 1 ? `Delete ${S.sel.size} selected…` : "Delete point…";
  del.className = S.sel.size > 1 ? "danger" : "secondary";
  renderSummary();
  const body = $("points").tBodies[0];
  body.replaceChildren();
  for (const p of sortedPoints()) {
    const tr = document.createElement("tr");
    tr.className = (p.label === S.label ? "active " : "") + (S.sel.has(p.label) ? "sel" : "");
    const n = Object.keys(p.observations).length;
    const flags = pointFlags(p.stats);
    cell(tr, p.label, "name " + flagClass(p.stats)).title =
      p.label + (p.world ? "" : " (no world coordinates)") + (flags.length ? `\n${flags.join("\n")}` : "");
    const chk = cell(tr, "", "chk");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = p.check;
    box.title = `${p.label} is a ${p.check ? "check" : "control"} point`;
    box.onclick = (e) => e.stopPropagation();
    box.onchange = () => {
      box.blur(); // keep the keyboard shortcuts working
      setCheck(p.label, box.checked).catch((err) => msgError(err));
    };
    chk.append(box);
    const bad = p.stats.reproj_px != null && p.stats.reproj_px > RESIDUAL_WARN_PX;
    cell(tr, fmt(p.stats.reproj_px, 2), "num statcol " + (bad ? "bad" : ""));
    const worst = p.stats.max_px != null && p.stats.max_px > RESIDUAL_WARN_PX;
    cell(tr, fmt(p.stats.max_px, 2), "num statcol " + (worst ? "bad" : ""));
    const thin = p.stats.low_angle;
    cell(tr, fmt(p.stats.angle_deg, 1), "num statcol " + (thin ? "warn" : "")).title =
      thin ? "below 10°: the depth of this point is poorly constrained" : "";
    for (const v of p.world || [null, null, null]) {
      const c = cell(tr, v == null ? "–" : fmt(v, 3), "num wxyz " + (v == null ? "muted" : ""));
      c.title = p.world ? "double-click to edit X Y Z" : "double-click to set X Y Z";
      c.ondblclick = (e) => { e.stopPropagation(); editWorld(p).catch((err) => msgError(err)); };
    }
    cell(tr, fmt(p.stats.world_m, 3), "num statcol worldcol");
    cell(tr, n || "", "num " + (n ? "measured" : "muted"));
    cell(tr, p.pending || "", "num pendcol " + (p.pending ? "pending" : "muted"));
    tr.onclick = (e) => clickPoint(e, p.label).catch((err) => msgError(err));
    body.append(tr);
  }
  renderScopePoints();
  if (S.view === "matching") renderScopeEpochs(); // the point columns follow the selection
  renderWorkflowHints();
}

setupColumns($("points"));
onSortClick($("points"), S_SORT, renderPoints);

function renderImages() {
  $("active-label").textContent = S.label ? `for ${S.label}` : "";
  const rm = $("btn-remove-images");
  rm.hidden = !S.imgSel.size;
  rm.textContent = `Remove ${S.imgSel.size} from project…`;
  followScope();
  updateMasterButton();
  renderScopeEpochs();
  if (reviewMode() === "epoch") renderReview(); // the epoch is the active image
  renderMarkerFilters();
  markSortHeader($("images"), IMG_SORT);
  const body = $("images").tBodies[0];
  body.replaceChildren();
  const shown = new Set(visiblePanes().map((p) => p.name));
  const listed = navList();
  const shownCount = listed.length === S.images.length ? `${S.images.length}` : `${listed.length} of ${S.images.length}`;
  $("images-count").textContent = countText(shownCount, S.imgSel.size);
  for (const name of listed) {
    const st = statusOf(name);
    const tr = document.createElement("tr");
    tr.className = (name === activePane().name ? "active" : shown.has(name) ? "shown" : "") + (S.imgSel.has(name) ? " sel" : "");
    let state = "", cls = "";
    const pending = S.detail && S.detail.matches && S.detail.matches[name];
    if (st.measured) {
      state = "✔ measured"; cls = "measured";
    } else if (pending && pending.status === "pending") {
      state = `◌ pending ${fmt(pending.peak_ratio, 2)}`; cls = "pending";
    } else if (st.predicted) {
      state = "◎ " + st.source; cls = "predicted";
    } else if (st.epipolar && st.epipolar.length) {
      state = "⋯ line"; cls = "epipolar";
    } else if (!S.byName[name].oriented && S.oriented) {
      tr.classList.add("dim"); state = "not oriented";
    }
    // the table shows the bare image name; the full path (folder included) is the tooltip
    const nameCell = cell(tr, name.split("/").pop().replace(/\.[^.]+$/, ""), "name");
    nameCell.title = name;
    const chip = seriesChip(S.byName[name].series);
    if (chip) nameCell.prepend(chip);
    cell(tr, state, cls);
    const markers = markersIn(name);
    cell(tr, markers, "num " + (markers ? "" : "muted"));
    if (S.seriesMode) {
      const co = coregOf(name);
      const flag = cell(tr, !co ? "" : co.master ? "M" : co.none ? "–" : co.stale ? "✓?" : co.warnings && co.warnings.length ? "✓!" : "✓", co && co.none ? "muted" : "");
      if (co && !co.master && !co.none) flag.title = `${co.kind} (${co.source}), ${co.n_inliers} of ${co.n} points agree, rms ${fmt(co.rms_px, 2)} px` + (co.warnings.length ? `\nwarnings: ${co.warnings.join(", ")}` : "") + (co.stale ? "\nestimated with other settings, mask or master: estimate again (Settings, Coregistration)" : "");
      else if (co && co.none) flag.title = "no coregistration transform for this image: points are not predicted here";
      else if (co) flag.title = "master of the series";
    }
    const bad = st.residual_px != null && st.residual_px > RESIDUAL_WARN_PX;
    cell(tr, fmt(st.residual_px, 2), "num " + (bad ? "bad" : ""));
    tr.onclick = (e) => clickImage(e, name).catch((err) => msgError(err));
    body.append(tr);
  }
  renderWorkflowHints();
}

setupColumns($("images"));
onSortClick($("images"), IMG_SORT, renderImages);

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

async function openImage(name, keepZoom = true, pane = activePane(), fromSelection = false) {
  if (!name) return;
  if (!fromSelection) S.imgSel = new Set(); // N / P, the ‹ › buttons...: the selection no longer describes the windows
  const token = ++pane.token;
  if (W.pick && W.pick.pane === pane) clearPick(true);
  const prev = pane.name ? S.byName[pane.name] : null;
  const prevScale = pane.scale, hadImage = !!pane.img;
  const [vw, vh] = pane.size();
  const prevCentre = pane.toImage(vw / 2, vh / 2);
  msg("loading " + name + " …");
  let img;
  try { img = await loadImage(name); } catch (e) { msgError(e); return; }
  if (token !== pane.token) return; // a later request won
  pane.name = name;
  pane.img = img;
  pane.overlay = null;
  pane.swapFrom = null;
  const im = S.byName[name];
  msg(img.naturalWidth !== im.width || img.naturalHeight !== im.height
    ? "WARNING: displayed size differs from file size (EXIF rotation?) - coordinates unreliable" : "");
  const target = targetIn(name);
  if (keepZoom && hadImage) {
    let scale = prevScale;
    // Same ground footprint on screen: object size in pixels scales with f.
    if ($("match-scale").checked && prev && prev.focal && im.focal) scale *= prev.focal / im.focal;
    // Series tab (kept by default): the same place in the image, to compare the epochs.
    // Otherwise the expected target location if known, else the same pixel position.
    const keepPlace = S.view === "matching" && W.seriesView === "keep";
    const centreOnMarker = W.link === "point" && !keepPlace;
    const [cx, cy] = centreOnMarker && target ? target : prevCentre;
    pane.centerOn(cx, cy, scale);
  } else {
    pane.fit();
  }
  renderImages();
  if (pane.compare) refreshDifference(pane).catch((err) => msgError(err));
  const list = navList(), i = list.indexOf(name);
  if (i >= 0 && list.length > 1) loadImage(list[(i + 1) % list.length]); // preload next
}

// Click in the Images table: a plain click opens the image in the active
// window; Ctrl/Cmd+click adds or removes an image, Shift+click selects the range
// from the last click. Two or more selected images fill the windows in table
// order (the layout grows to fit, up to 4). The image shown in the active window
// counts as selected when a Ctrl/Shift selection starts.
async function clickImage(e, name) {
  S.focus = "images";
  const order = navList();
  const multi = e.shiftKey || e.ctrlKey || e.metaKey;
  if (!multi) {
    // a plain click opens the image and selects it, as a point row is selected
    S.imgAnchor = name;
    await openImage(name);
    S.imgSel = new Set([name]);
    renderImages();
    return;
  }
  const current = activePane().name;
  if (!S.imgSel.size && current) S.imgSel.add(current);
  if (e.shiftKey) {
    if (!S.imgAnchor || !order.includes(S.imgAnchor)) S.imgAnchor = current && order.includes(current) ? current : name;
    const a = order.indexOf(S.imgAnchor), b = order.indexOf(name);
    S.imgSel = new Set(order.slice(Math.min(a, b), Math.max(a, b) + 1));
  } else {
    if (S.imgSel.has(name)) S.imgSel.delete(name); else S.imgSel.add(name);
    S.imgAnchor = name;
  }
  await showSelectedImages();
}

async function showSelectedImages() {
  const names = navList().filter((n) => S.imgSel.has(n)); // table order
  if (!names.length) { renderImages(); return; }
  if (names.length > W.layout) setLayout(Math.min(names.length, MAX_PANES), false);
  const shownNames = names.slice(0, W.layout);
  for (let i = 0; i < shownNames.length; i++) {
    if (PANES[i].name !== shownNames[i]) await openImage(shownNames[i], false, PANES[i], true); // fit: a clean overview
  }
  if (names.length > W.layout) msg(`${names.length} images selected, ${W.layout} windows: the first ${W.layout} are shown`);
  else msg(`${names.length} image${names.length > 1 ? "s" : ""} shown in the windows, in table order`);
  renderImages();
}

// "Follow point": the windows show the images that see the selected point. The
// images are ranked measured, pending match, predicted, epipolar line (table
// order inside each rank); the first W.layout of them are shown. A window that
// already shows one of them keeps it, so only the others change. Images without
// any information about the point are never chosen.
async function showPointImages() {
  const ranked = navList()
    .map((name, i) => ({ name, i, rank: stateRank(name) }))
    .filter((e) => e.rank < 4)
    .sort((a, b) => a.rank - b.rank || a.i - b.i)
    .slice(0, W.layout)
    .map((e) => e.name);
  if (!ranked.length) return;
  const panes = visiblePanes();
  const keep = new Set(panes.map((p) => p.name).filter((n) => ranked.includes(n)));
  const todo = ranked.filter((n) => !keep.has(n));
  const free = panes.filter((p) => !ranked.includes(p.name));
  for (let i = 0; i < Math.min(todo.length, free.length); i++) {
    await openImage(todo[i], true, free[i], true);
  }
}

function setFollow(on) {
  W.follow = on;
  try { localStorage.setItem("follow", on ? "1" : "0"); } catch (e) { /* ignore */ }
  $("btn-follow").setAttribute("aria-pressed", String(on));
  msg(on ? "following the point: the windows show the images that see it" : "follow off: the windows keep their images");
  if (on && S.label) showPointImages().then(() => selectPoint(S.label, true)).catch((e) => msgError(e));
}

async function selectPoint(label, keepSelection = false) {
  clearPick(true);
  const changed = label !== S.label;
  if (changed) { S.revSel = new Set(); S.revAnchor = null; }
  S.label = label;
  if (!keepSelection) { S.sel = new Set([label]); S.anchor = label; }
  S.detail = await api("GET", pointUrl(label));
  if (W.follow && changed) await showPointImages();
  renderPoints();
  renderImages();
  renderReview();
  for (const pane of visiblePanes()) {
    const target = pane.name && targetIn(pane.name);
    // centre on the marker only with linked zoom "around the selected marker"
    if (target && W.link === "point") pane.centerOn(target[0], target[1]); else pane.render();
  }
  const pane = activePane();
  if (!pane.name && S.images.length) await openImage(navList()[0] || S.images[0].name, false, pane);
}

async function setObservation(name, x, y) {
  if (!S.label) { msg("select or add a point first"); return; }
  if (!name) return;
  S.detail = await api("PUT", obsUrl(S.label, name), { x, y });
  await refreshPoints();
  renderImages();
  await refreshScope(); // the measurement may have replaced a pending match of this image
  draw();
  msg(`${S.label} @ ${x.toFixed(2)}, ${y.toFixed(2)} saved`);
}

// Sets the world coordinates of a point from one text "X Y Z" (commas or spaces); empty clears them.
async function editWorld(p) {
  const text = window.prompt(`World coordinates of ${p.label}: X Y Z (empty: none)`, p.world ? p.world.join(" ") : "");
  if (text === null) return;
  const parts = text.trim() ? text.trim().split(/[\s,;]+/).map(Number) : null;
  if (parts && (parts.length !== 3 || parts.some((v) => !Number.isFinite(v)))) {
    msg("World coordinates: three numbers, X Y Z", { level: "warn" });
    return;
  }
  await api("PATCH", pointUrl(p.label), { world: parts });
  await refreshPoints();
  if (S.label === p.label) S.detail = await api("GET", pointUrl(p.label));
  msg(`${p.label}: world coordinates ${parts ? "set" : "cleared"}`, { level: "ok" });
}

async function setCheck(label, check) {
  await api("PATCH", pointUrl(label), { check });
  await refreshPoints();
  if (S.label === label) S.detail = await api("GET", pointUrl(label));
  draw();
  msg(`${label} is now a ${check ? "check" : "control"} point`);
}

// Click in the Points table: select one point; Ctrl/Cmd+click adds or removes
// one from the selection; Shift+click selects the range from the last click.
async function clickPoint(e, label) {
  S.focus = "points";
  const order = sortedPoints().map((p) => p.label);
  if (e.shiftKey && S.anchor && order.includes(S.anchor)) {
    const a = order.indexOf(S.anchor), b = order.indexOf(label);
    S.sel = new Set(order.slice(Math.min(a, b), Math.max(a, b) + 1));
    await selectPoint(label, true);
  } else if (e.ctrlKey || e.metaKey) {
    if (label === S.label && S.sel.size === 1) { deselectPoint(); return; } // Ctrl+click the only selected point
    if (S.sel.has(label)) { S.sel.delete(label); renderPoints(); return; }
    S.sel.add(label);
    S.anchor = label;
    await selectPoint(label, true);
  } else {
    await selectPoint(label);
  }
}

// Ctrl+A in the Images table: select every image in table order (as Ctrl+click does).
async function selectAllImages() {
  S.imgSel = new Set(navList());
  S.imgAnchor = navList()[0] || null;
  await showSelectedImages();
}

// Ctrl+A in the Review list: every entry of the list (the shown order), not the points.
function selectAllReview() {
  const keys = reviewEntries().map((e) => e.key);
  S.revSel = new Set(keys);
  S.revAnchor = keys[0] || null;
  renderReview();
  msg(`${keys.length} match${keys.length === 1 ? "" : "es"} selected`);
}

function selectAllShown() {
  S.focus = "points";
  S.sel = new Set(sortedPoints().map((p) => p.label));
  S.anchor = S.label;
  renderPoints();
  msg(`${S.sel.size} points selected`);
}

// Escape: with several points selected, keeps the active one; with only the active point, deselects it.
function clearSelection() {
  if (S.sel.size > 1) {
    S.sel = new Set(S.label ? [S.label] : []);
    renderPoints();
    return;
  }
  deselectPoint();
}

// No active point and no selection (the Points and Series tables, and the viewer show none).
function deselectPoint() {
  clearPick(true);
  S.label = null;
  S.detail = null;
  S.sel = new Set();
  S.anchor = null;
  S.revSel = new Set();
  S.revAnchor = null;
  renderPoints();
  renderImages();
  renderReview();
  for (const pane of visiblePanes()) pane.render();
  msg("no point selected: click a point to select it");
}

// Canc in the Images table: take the selected images out of the project (the files stay).
async function removeSelectedImages() {
  const names = S.images.map((im) => im.name).filter((n) => S.imgSel.has(n));
  if (!names.length) return;
  const measured = S.points.reduce((n, p) => n + names.filter((m) => m in p.observations).length, 0);
  const shown = names.map((n) => n.split("/").pop());
  const list = shown.length > 6 ? shown.slice(0, 6).join(", ") + `, … (${shown.length - 6} more)` : shown.join(", ");
  if (!confirm(`Remove ${names.length} image${names.length === 1 ? "" : "s"} from the project?\n\n${list}\n\n` +
    `The files stay on disk. Their ${measured} measurement${measured === 1 ? "" : "s"} and matches are removed too. ` +
    "It cannot be undone (the .json.bak holds the state at the start of the session).")) return;
  let r;
  try {
    r = await api("POST", "/api/images/remove", { names });
  } catch (err) {
    msgError(err);
    alert(`The images were NOT removed.\n\n${err.message}`);
    return;
  }
  S.imgSel = new Set(); S.imgAnchor = null; S.focus = null;
  await reloadState();
  msg(`${r.removed} image${r.removed === 1 ? "" : "s"} removed from the project`, { level: "ok" });
}

// A click outside the two tables gives Canc back to the viewer (delete the measurement).
window.addEventListener("mousedown", (e) => {
  if (!e.target.closest?.("#images, #points, #review-list, #scope-epochs")) S.focus = null;
});

async function deleteSelected() {
  const labels = [...S.sel].filter((l) => S.points.some((p) => p.label === l));
  if (labels.length === 1) { await deletePoint(labels[0]); return; }
  if (!labels.length) return;
  const chosen = S.points.filter((p) => labels.includes(p.label));
  const nObs = chosen.reduce((n, p) => n + Object.keys(p.observations).length, 0);
  const names = labels.length > 6 ? labels.slice(0, 6).join(", ") + `, … (${labels.length - 6} more)` : labels.join(", ");
  if (!confirm(`Delete ${labels.length} points?\n\n${names}\n\nThis removes their ${nObs} measurement${nObs === 1 ? "" : "s"} ` +
    "and world coordinates. It cannot be undone (the .json.bak holds the state at the start of the session).")) return;
  const order = sortedPoints().map((p) => p.label);
  const last = Math.max(...labels.map((l) => order.indexOf(l)));
  const next = order.slice(last + 1).find((l) => !labels.includes(l)) || [...order].reverse().find((l) => !labels.includes(l));
  let r;
  try {
    r = await api("POST", "/api/points/delete", { labels });
  } catch (err) {
    // a failed delete must not go unnoticed: nothing was deleted
    msgError(err);
    alert(`The points were NOT deleted.\n\n${err.message}`);
    return;
  }
  S.sel = new Set();
  if (labels.includes(S.label)) { S.label = null; S.detail = null; }
  await refreshPoints();
  if (next) await selectPoint(next); else { renderImages(); draw(); }
  msg(`${r.removed} points deleted`);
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
  const name = activePane().name;
  if (!S.label || !name || !statusOf(name).measured) return;
  S.detail = await api("DELETE", obsUrl(S.label, name));
  await refreshPoints();
  renderImages();
  await refreshScope();
  draw();
  msg(`${S.label} removed from ${name}`);
}

function step(list, current, delta) {
  if (!list.length) return null;
  const i = list.indexOf(current);
  return list[(i + delta + list.length) % list.length];
}

function navigateActiveImage(delta) {
  const pane = activePane();
  if (!pane) return;
  const next = step(navList(), pane.name, delta);
  if (!next) return;
  openImage(next, true, pane).catch((err) => msgError(err));
}

function zoomActive(factor) {
  const pane = activePane();
  if (!pane || !pane.img) return;
  const [w, h] = pane.size();
  const sx = w / 2;
  const sy = h / 2;
  pane.zoomAt(sx, sy, factor);
  linkZoom(pane, sx, sy);
}

function fitActive() {
  const pane = activePane();
  if (!pane || !pane.img) return;
  pane.fit();
  linkZoom(pane);
}

function zoom100Active() {
  const pane = activePane();
  if (!pane || !pane.img) return;
  const [w, h] = pane.size();
  const sx = w / 2;
  const sy = h / 2;
  pane.zoomAt(sx, sy, 1 / pane.scale);
  linkZoom(pane, sx, sy);
}

// ------------------------------------------------------------------- events
window.addEventListener("mousemove", (e) => {
  const pane = PANES.find((p) => p.canvas === e.target);
  const dragging = PANES.find((p) => p.drag);
  if (pane) {
    const r = pane.canvas.getBoundingClientRect();
    pane.cursor = [e.clientX - r.left, e.clientY - r.top];
    W.hover = pane;
    if (!dragging) {
      const over = markerAt(pane, ...pane.cursor);
      const picked = W.pick && W.pick.pane === pane && over === W.pick.label;
      pane.canvas.style.cursor = picked ? "move" : over ? "pointer" : "";
    }
  }
  if (dragging) {
    const d = dragging.drag;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (Math.hypot(dx, dy) > 3) { d.moved = true; if (!d.marker) dragging.canvas.classList.add("panning"); }
    if (d.moved && d.marker) {
      const r = dragging.canvas.getBoundingClientRect();
      dragging.dragPos = dragging.toImage(e.clientX - r.left + d.marker.dx, e.clientY - r.top + d.marker.dy);
      dragging.canvas.style.cursor = "grabbing";
      dragging.render();
      return;
    }
    if (d.moved) { dragging.fitted = false; dragging.tx = d.tx + dx; dragging.ty = d.ty + dy; dragging.render(); return; }
  }
  updateStatus();
});

window.addEventListener("mouseup", (e) => {
  const pane = PANES.find((p) => p.drag);
  if (!pane) return;
  const drag = pane.drag;
  pane.drag = null;
  pane.canvas.classList.remove("panning");
  if (drag.marker && drag.moved) { // drop the picked marker where it was dragged to
    const [x, y] = pane.dragPos || [-1, -1];
    pane.dragPos = null;
    pane.canvas.style.cursor = "";
    const inside = x >= 0 && y >= 0 && pane.img && x < pane.img.naturalWidth && y < pane.img.naturalHeight;
    if (!inside) { pane.render(); msg("dropped outside the image: not moved"); return; }
    setObservation(pane.name, x, y).then(() => {
      if (W.pick) msg(`${S.label} moved, still picked: drag it again, or click elsewhere to release it`);
    }).catch((err) => msgError(err));
    return;
  }
  if (drag.moved || e.target !== pane.canvas || !pane.img) return;
  const r = pane.canvas.getBoundingClientRect();
  const sx = e.clientX - r.left, sy = e.clientY - r.top;
  const [x, y] = pane.toImage(sx, sy);
  if (x < 0 || y < 0 || x >= pane.img.naturalWidth || y >= pane.img.naturalHeight) return;
  Promise.resolve(handleClick(pane, sx, sy, x, y)).catch((err) => msgError(err));
});

// ------------------------------------------------------------- help dialog
const SHORTCUTS = [
  ["Points and measurements", [
    [["click"], "place the active point (when not yet measured in this image); on a measured marker: pick it"],
    [["drag"], "with a picked marker: move it (drop to save); otherwise pan"],
    [["M"], "pick / release the active point's marker in this window"],
    [["Esc", "right-click"], "release the picked marker, cancel a drag, clear the selection; with one point selected, deselect it (no active point)"],
    [["Space"], "accept the prediction as the measurement"],
    [["arrows"], "nudge the measurement 0.1 px (Shift: 1 px)"],
    [["Del"], "delete the measurement in this image (in a table: the selected points / images, after asking)"],
    [["Shift", "Del"], "delete the selected points, or the active one (asks first)"],
    [["V"], "follow the point: the windows show the images that see the selected point"],
    [["T"], "toggle the active point between control and check"],
    [["J", "K"], "next / previous point (follows the filter)"],
    [["+", "Insert"], "add a new point, numbered after the highest label of the active point's series (gcp.026 → gcp.027)"],
  ]],
  ["Images and windows", [
    [["N", "P"], "next / previous image in the active window (also PgDn / PgUp)"],
    [["Tab", "Shift+Tab"], "next / previous window (when no button or field has the focus)"],
    [["L"], "cycle the number of windows (1 to 4)"],
    [["B"], "show the master of the active image's series in the other window, to compare with the active image"],
    [["D"], "difference with the master in the active window: red brighter than the master, blue darker (aligned with the transform of the image to the master)"],
    [["S"], "swap the active window between its image and the master (again: back)"],
    [["wheel"], "zoom"],
    [["F"], "fit the image"],
    [["1"], "zoom 1:1"],
    [["C"], "centre on the active point"],
    [[",", "."], "rotate the active image (display only)"],
    [["A"], "auto tone (display only)"],
  ]],
  ["Tables", [
    [["Ctrl+click", "Shift+click"], "select several points (toggle one / a range); in the Images table, open the selected images in the windows, in table order"],
    [["Ctrl+A"], "select all the points shown (or all images, in the Images table)"],
  ]],
  ["Matching", [
    [["R"], "find the active point in the current image by template matching"],
    [["Y", "X"], "accept / reject the pending match, then show the next image to review"],
    [["]", "["], "next / previous image with a pending match (no decision)"],
  ]],
  ["Help", [[["?"], "open / close this help"]]],
];

function renderShortcuts(filter) {
  const q = (filter || "").trim().toLowerCase();
  const box = $("help-keys");
  box.textContent = "";
  for (const [title, rows] of SHORTCUTS) {
    const shown = rows.filter(([keys, text]) => !q || (keys.join(" ") + " " + text + " " + title).toLowerCase().includes(q));
    if (!shown.length) continue;
    const h = document.createElement("h5");
    h.textContent = title;
    const table = document.createElement("table");
    table.className = "shortcuts";
    for (const [keys, text] of shown) {
      const tr = table.insertRow();
      const k = tr.insertCell();
      keys.forEach((key, i) => {
        if (i) k.append(" ");
        const kbd = document.createElement("kbd");
        kbd.textContent = key;
        k.append(kbd);
      });
      tr.insertCell().textContent = text;
    }
    box.append(h, table);
  }
  if (!box.firstChild) box.textContent = "No shortcut matches.";
}

// Tabs of a dialog with a side list (help, settings): [data-tab] buttons, [data-panel] sections.
function dialogTab(dlg, name) {
  for (const b of dlg.querySelectorAll("[data-tab]")) b.setAttribute("aria-selected", String(b.dataset.tab === name));
  for (const sec of dlg.querySelectorAll("[data-panel]")) sec.hidden = sec.dataset.panel !== name;
  dlg.querySelector(".help-body").scrollTop = 0;
}

function helpTab(name) {
  dialogTab($("dlg-help"), name);
  if (name === "keys") $("help-search").focus();
}

function showHelp(tab) {
  const dlg = $("dlg-help");
  if (!dlg.open) dlg.showModal();
  if (tab) helpTab(tab);
}

renderShortcuts("");
for (const b of document.querySelectorAll("#dlg-help [data-tab]")) b.onclick = () => helpTab(b.dataset.tab);
$("help-search").oninput = (e) => renderShortcuts(e.target.value);
$("help-close").onclick = () => $("dlg-help").close();
$("dlg-help").addEventListener("click", (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); }); // backdrop
$("btn-help").onclick = (e) => { e.currentTarget.blur(); showHelp("start"); };

// ---------------------------------------------------------------- settings dialog
function showSettings(tab) {
  syncToneUi();
  const dlg = $("dlg-settings");
  if (!dlg.open) dlg.showModal();
  if (tab) dialogTab(dlg, tab);
}
for (const b of document.querySelectorAll("#dlg-settings [data-tab]")) b.onclick = () => dialogTab($("dlg-settings"), b.dataset.tab);
$("settings-close").onclick = () => $("dlg-settings").close();
$("dlg-settings").addEventListener("click", (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); });
$("btn-settings").onclick = (e) => { e.currentTarget.blur(); showSettings(); };
$("btn-match-settings").onclick = (e) => { e.currentTarget.blur(); showSettings("matching"); };

window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  // Keep native keyboard use of focused controls: Space activates a button, Tab moves the focus.
  if (["BUTTON", "SUMMARY", "A"].includes(e.target.tagName) && (e.key === " " || e.key === "Tab")) return;
  const openDialog = document.querySelector("dialog[open]");
  if (e.key === "?" && (!openDialog || openDialog === $("dlg-help"))) {
    if (openDialog) openDialog.close(); else showHelp("keys");
    e.preventDefault();
    return;
  }
  if (openDialog) return; // dialogs are modal: the viewer shortcuts stay off
  const labels = sortedPoints().map((p) => p.label);
  const pane = activePane();
  const st = statusOf(pane.name);
  const run = (p) => p && p.catch && p.catch((err) => msgError(err));
  switch (e.key) {
    case "n": case "N": case "PageDown":
      if (S.focus === "epochs") run(epochStep(+1));
      else if (reviewHasSelection()) run(reviewStep(+1));
      else run(openImage(step(navList(), pane.name, +1)));
      break;
    case "p": case "P": case "PageUp":
      if (S.focus === "epochs") run(epochStep(-1));
      else if (reviewHasSelection()) run(reviewStep(-1));
      else run(openImage(step(navList(), pane.name, -1)));
      break;
    case "j": case "J": { const l = step(labels, S.label, +1); if (l) run(selectPoint(l)); break; }
    case "k": case "K": { const l = step(labels, S.label, -1); if (l) run(selectPoint(l)); break; }
    case "v": case "V": setFollow(!W.follow); break;
    case "t": case "T": {
      const p = S.points.find((q) => q.label === S.label);
      if (p) run(setCheck(p.label, !p.check));
      break;
    }
    case " ": if (st.predicted) run(setObservation(pane.name, ...st.predicted)); break;
    case "Delete": case "Backspace":
      if (e.key === "Delete" && (S.focus === "images" || S.focus === "epochs") && S.imgSel.size) { run(removeSelectedImages()); break; }
      if (e.key === "Delete" && S.focus === "points" && S.sel.size) { run(deleteSelected()); break; }
      if (e.shiftKey || (e.key === "Delete" && S.sel.size > 1)) {
        if (S.sel.size) run(deleteSelected()); else if (S.label) run(deletePoint(S.label));
      } else run(deleteObservation());
      break;
    case "a": case "A":
      if (!(e.ctrlKey || e.metaKey)) { toggleAutoTone(); break; }
      if (S.focus === "images") run(selectAllImages());
      else if (S.focus === "review") selectAllReview();
      else if (S.focus === "epochs") run(selectAllEpochs());
      else selectAllShown();
      break;
    case ",": rotateActive(-1); break;
    case ".": rotateActive(+1); break;
    case "Escape":
      if (document.querySelector("dialog[open]")) return;
      if (PANES.some((p) => p.drag && p.drag.marker)) { // cancel a drag in progress
        for (const p of PANES) if (p.drag && p.drag.marker) { p.drag = null; p.dragPos = null; p.canvas.style.cursor = ""; p.render(); }
        msg("move cancelled");
      } else if (W.pick) clearPick(); else clearSelection();
      break;
    case "m": case "M":
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (W.pick && W.pick.pane === pane) { clearPick(); break; }
      if (!S.label || !placeOf(pane.name)) { msg("M picks the marker of the active point in this window: it is not measured here, and has no match to review"); break; }
      startPick(pane);
      break;
    case "Tab": setActive((W.active + (e.shiftKey ? -1 : 1) + W.layout) % W.layout); break;
    case "l": case "L": setLayout(W.layout % MAX_PANES + 1); break;
    case "b": case "B": run(showMasterBeside()); break;
    case "d": case "D": run(toggleDifference()); break;
    case "s": case "S": run(toggleSwap()); break;
    case "f": case "F": pane.fit(); break;
    case "1": {
      const p = W.hover && W.hover.cursor && W.hover.root.offsetParent ? W.hover : pane;
      const [w, h] = p.size();
      const inside = p.cursor && p.cursor[0] >= 0 && p.cursor[1] >= 0 && p.cursor[0] < w && p.cursor[1] < h;
      const c = inside ? p.cursor : [w / 2, h / 2];
      p.zoomAt(c[0], c[1], 1 / p.scale);
      linkZoom(p, c[0], c[1]);
      break;
    }
    case "c": case "C": { const t = pane.name && targetIn(pane.name); if (t) pane.centerOn(t[0], t[1]); break; }
    case "r": case "R": run(matchActive()); break;
    case "+": case "Insert": run(addPoint(nextLabel())); break;
    case "]": run(jumpPending(+1)); break;
    case "[": run(jumpPending(-1)); break;
    case "y": case "Y": run(reviewActive("accepted")); break;
    case "x": case "X": run(reviewActive("rejected")); break;
    case "ArrowLeft": case "ArrowRight": case "ArrowUp": case "ArrowDown": {
      const here = placeOf(pane.name);
      if (!here) return;
      const d = e.shiftKey ? 1 : 0.1;
      const [x, y] = here;
      const dx = { ArrowLeft: -d, ArrowRight: d }[e.key] || 0;
      const dy = { ArrowUp: -d, ArrowDown: d }[e.key] || 0;
      run(setObservation(pane.name, x + dx, y + dy));
      break;
    }
    default: return;
  }
  e.preventDefault();
});

$("btn-remove-projections").onclick = (e) => {
  e.currentTarget.blur();
  const names = sortedEpochs().map((im) => im.name).filter((n) => S.imgSel.has(n));
  removeProjections(actionPoints(), names, `in the ${names.length} selected epoch${names.length === 1 ? "" : "s"}`).catch((err) => msgError(err));
};
$("btn-remove-all-projections").onclick = (e) => {
  e.currentTarget.blur();
  const images = S.scopeData ? S.scopeData.images.map((im) => im.name) : [];
  removeProjections(actionPoints(), images, `in all ${images.length} images of series ${S.scope}`).catch((err) => msgError(err));
};
$("btn-epochs-unmeasured").onclick = () => selectEpochsWithoutMarkers();
$("btn-remove-epochs").onclick = (e) => { e.currentTarget.blur(); removeSelectedImages().catch((err) => msgError(err)); };
$("btn-remove-images").onclick = (e) => { e.currentTarget.blur(); removeSelectedImages().catch((err) => msgError(err)); };
$("btn-delete-sel").onclick = (e) => { e.currentTarget.blur(); deleteSelected().catch((err) => msgError(err)); };
$("btn-prev-image").onclick = (e) => { e.currentTarget.blur(); navigateActiveImage(-1); };
$("btn-next-image").onclick = (e) => { e.currentTarget.blur(); navigateActiveImage(+1); };
$("btn-zoom-in").onclick = (e) => { e.currentTarget.blur(); zoomActive(1.25); };
$("btn-zoom-out").onclick = (e) => { e.currentTarget.blur(); zoomActive(1 / 1.25); };
$("btn-zoom-100").onclick = (e) => { e.currentTarget.blur(); zoom100Active(); };
$("btn-zoom-fit").onclick = (e) => { e.currentTarget.blur(); fitActive(); };
// ------------------------------------------------------------ tone and turns (UI)
function syncToneUi() {
  $("tone-brightness").value = Math.round(TONE.brightness * 200);
  $("tone-contrast").value = Math.round(TONE.contrast * 100);
  $("tone-gamma").value = Math.round(TONE.gamma * 100);
  $("tone-stretch").checked = TONE.stretch;
  $("tone-brightness-v").textContent = `${Math.round(TONE.brightness * 200)}`;
  $("tone-contrast-v").textContent = `${Math.round(TONE.contrast * 100)}`;
  $("tone-gamma-v").textContent = TONE.gamma.toFixed(2);
  $("btn-auto-tone").setAttribute("aria-pressed", String(TONE.stretch));
  $("btn-auto-tone").classList.toggle("on", TONE.stretch);
}

function changeTone(change) {
  Object.assign(TONE, change);
  syncToneUi();
  draw();
}

function toggleAutoTone() {
  changeTone({ stretch: !TONE.stretch });
  msg(`histogram stretch ${TONE.stretch ? "on" : "off"} (display only)`);
}

function rotateActive(delta) {
  const pane = activePane();
  if (!pane || !pane.img) return;
  pane.rotate(delta);
  updateStatus();
}

$("btn-follow").onclick = (e) => { e.currentTarget.blur(); setFollow(!W.follow); };
try { if (localStorage.getItem("follow") === "1") { W.follow = true; $("btn-follow").setAttribute("aria-pressed", "true"); } } catch (e) { /* ignore */ }
$("btn-auto-tone").onclick = (e) => { e.currentTarget.blur(); toggleAutoTone(); };
$("btn-tone").onclick = (e) => { e.currentTarget.blur(); showSettings("display"); };
$("btn-rot-ccw").onclick = (e) => { e.currentTarget.blur(); rotateActive(-1); };
$("btn-rot-cw").onclick = (e) => { e.currentTarget.blur(); rotateActive(+1); };
$("tone-brightness").oninput = (e) => changeTone({ brightness: Number(e.target.value) / 200 });
$("tone-contrast").oninput = (e) => changeTone({ contrast: Number(e.target.value) / 100 });
$("tone-gamma").oninput = (e) => changeTone({ gamma: Number(e.target.value) / 100 });
$("tone-stretch").onchange = (e) => changeTone({ stretch: e.target.checked });
$("tone-reset").onclick = () => changeTone({ brightness: 0, contrast: 0, gamma: 1, stretch: false });
syncToneUi();



// Next label in the numbering of the active point: highest number + 1 (gcp.026 -> gcp.027, zero
// padding kept), else of the last numbered point; P1 when no label ends in a number.
function nextLabel() {
  const labels = S.points.map((p) => p.label);
  const numbered = (l) => /^(.*?)(\d+)$/.exec(l || "");
  const base = numbered(S.label) || numbered([...labels].reverse().find((l) => numbered(l)));
  const prefix = base ? base[1] : "P";
  const width = base ? base[2].length : 1;
  let n = 0;
  for (const l of labels) {
    const m = numbered(l);
    if (m && m[1] === prefix) n = Math.max(n, Number(m[2]));
  }
  let label;
  do { n += 1; label = prefix + String(n).padStart(width, "0"); } while (labels.includes(label));
  return label;
}

async function addPoint(label) {
  await api("POST", "/api/points", { label });
  await refreshPoints();
  await selectPoint(label);
  msg(`point ${label} added: click it in the images`, { level: "ok" });
}

$("add-point").addEventListener("submit", async (e) => {
  e.preventDefault();
  const label = $("new-label").value.trim() || nextLabel();
  $("new-label").value = "";
  await addPoint(label).catch((err) => msgError(err));
});

$("only-visible").addEventListener("change", renderImages);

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

function renderWorkflowHints() {
  const hasImages = S.images.length > 0;
  const hasReconstruction = !!S.sources.reconstruction;
  const hasPoints = S.points.length > 0;
  const hasSeries = scopes().length > 0;
  const pendingTotal = S.points.reduce((n, p) => n + (p.pending || 0), 0);
  const measuredTotal = S.points.reduce((n, p) => n + Object.keys(p.observations || {}).length, 0);

  $("import-hint").textContent = !hasImages
    ? "Next: Load images…"
    : !hasReconstruction
      ? "Optional: Load reconstruction… for predictions and epipolar lines."
      : "Optional: Import markers… merges points from files or another project.";

  $("points-hint").textContent = !hasPoints
    ? "No points yet: press + (or Add above), or Project ▾ → Import markers…"
    : S.label ? "" : "Next: select a point to start measuring in images.";

  $("images-hint").textContent = !hasImages
    ? "No images: Project ▾ → Load images…"
    : hasPoints && S.label && !hasReconstruction
      ? "Project ▾ → Load reconstruction… shows where the point should be."
      : "";

  $("series-hint").textContent = !S.seriesMode
    ? ""
    : hasSeries
      ? "Flow: set the master, select points, then Track selected points…"
      : "No series folders detected (expected names like p2/…).";

  $("review-hint").textContent = pendingTotal ? "" : "No pending matches: press R in an image, or run a series matching.";

  $("export-hint").textContent = !hasPoints
    ? "Add or import points before exporting."
    : !measuredTotal
      ? "Measure points (or accept matches) before exporting image observations."
      : "";
}

// Reload everything from the server, keeping the current point / image if
// they still exist.
async function reloadState() {
  const st = await api("GET", "/api/state");
  S.images = st.images;
  S.byName = Object.fromEntries(st.images.map((im) => [im.name, im]));
  S.points = st.points;
  S.summary = st.summary;
  S.series = st.series || {};
  S.seriesMode = st.series_mode;
  loadLinkMode(); // the default depends on the project type
  $("match-model").value = st.drift_model || "auto";
  $("match-robust").value = st.drift_robust || "exhaustive";
  S.transformation = st.transformation || null;
  S.quality = st.quality || null;
  S.excluded = st.excluded || 0;
  $("btn-move-excluded").disabled = !S.excluded;
  $("excluded-count").textContent = S.excluded ? `${S.excluded} removed image${S.excluded === 1 ? "" : "s"} listed` : "no removed images";
  renderQualityBar();
  S.coreg = st.coregistration || {};
  $("th-coreg").hidden = !S.seriesMode;
  const nT = S.transformation ? S.transformation.n_transforms : 0;
  $("tf-warp").disabled = !nT;
  $("tf-warp-note").textContent = nT ? `${nT} transform${nT === 1 ? "" : "s"} available` : "no transforms yet: estimate them above, or set the source to Markers";
  renderTransformation();
  $("project-type").value = st.series_mode_set == null ? "auto" : st.series_mode_set ? "series" : "block";
  S.crs = st.crs;
  $("crs").value = st.crs || "";
  renderExportButtons();
  S.oriented = st.oriented;
  renderMatchApplicability();
  S.sources = st.sources;
  S.native = st.native_dialog;
  S.projectPath = st.project_path;
  S.matching = !!st.matching;
  $("project-path").textContent = st.project_path;
  renderProjectBar();
  // the CRS names the world coordinates: shown when there are some, with or without a reconstruction
  $("project-crs-row").hidden = !(st.sources.georeferenced || st.points.some((p) => p.world));
  $("filter-row").hidden = $("scale-row").hidden = !S.oriented;
  renderSources(st.sources);
  renderWorkflowHints();
  for (const pane of PANES) if (pane.name && !S.byName[pane.name]) { pane.name = null; pane.img = null; }
  const labels = sortedPoints().map((p) => p.label);
  if (S.label && !S.points.some((p) => p.label === S.label)) { S.label = null; S.detail = null; }
  renderPoints();
  renderSeries();
  // the series data (images, scores, transforms) may have changed: images removed, quality assessed
  if (S.scope && S.view === "matching") await loadScope();
  $("welcome").hidden = S.images.length > 0;
  rememberProject();
  if (!S.images.length) renderRecent();
  const label = S.label || labels[0];
  if (label) await selectPoint(label, S.sel.has(label)); // a reload keeps a multiple selection
  else { renderImages(); renderReview(); }
  if (!activePane().name && S.images.length) await openImage(navList()[0] || S.images[0].name, false);
  await fillPanes();
  draw();
}

const FOLDER_HELP = {
  moveexcluded: `<p>Choose the folder the files of the <b>removed images</b> are moved to (by hand or by quality;
    not the image folder or a folder in it). Their sub-folders are kept, a file that is already there is left
    alone, and the originals leave the image folder. The images then also leave the list of removed ones: move
    the files back into the image folder and they are in the project again.</p>`,
  warp: `<p>Choose the folder the warped images are written to (not the image folder). Each image is
    warped onto the master of its series with its coregistration transform, so the apparent
    displacement is gone and the images can be compared pixel by pixel; it keeps its sub-folder and
    format, has the size of the master, and is black where the image does not reach. The master is
    copied as it is, and an image with no transform is skipped. With <i>Debug figures</i> on (Settings,
    Coregistration), a figure of the warped image over the master, with the four corners marked,
    is written to <code>_debug/</code> for every N-th image.</p>`,
  export: `<p>Copy the images of this project (the ones not removed from it) to a folder,
    keeping their sub-folders. The originals are not changed. With the option below, a
    project file with the markers of these images is written there too: a new project
    without the removed images.</p>`,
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
  return withBusy("fd-native", "Waiting…", async () => {
    try {
      const mode = F.kind === "project" ? "project" : "folder";
      const r = await api("POST", "/api/native-dialog", { mode, start: F.path, title: DIALOG_TITLES[F.kind] });
      if (r.path && F.kind === "project") await applyFolder(r.path); // a chosen file opens at once
      else if (r.path) await browse(r.path);
    } catch (e) {
      $("fd-error").textContent = e.message;
      msgError(e, "System file dialog failed");
    }
  });
}

function openFolderDialog(kind) {
  F.kind = kind;
  $("fd-title").textContent = { images: "Import images", reconstruction: "Import reconstruction", project: "Open project", export: "Copy images to", warp: "Export warped images to", moveexcluded: "Move removed images to" }[kind];
  $("fd-ok").textContent = { project: "Open", export: "Copy here", warp: "Export here", moveexcluded: "Move here" }[kind] || "Use this folder";
  $("fd-help").innerHTML = FOLDER_HELP[kind];
  $("fd-clear").hidden = !(kind === "reconstruction" && S.sources.reconstruction);
  $("fd-options").innerHTML = kind === "reconstruction"
    ? `<label class="option"><input type="checkbox" id="fd-georef" ${S.sources.georeferenced ? "checked" : ""}>
       georeferenced: world coordinates are in the model frame</label>`
    : kind === "export"
      ? `<label class="option"><input type="checkbox" id="fd-export-project" checked>
       also write a project file with the markers of these images</label>` : "";
  $("dlg-folder").showModal();
  renderPlaces().catch((e) => { $("fd-error").textContent = e.message; });
  const projectDir = S.projectPath ? S.projectPath.replace(/\/[^/]*$/, "") : "";
  const current = { images: S.sources.image_dir, reconstruction: S.sources.reconstruction, project: projectDir, export: "", warp: projectDir, moveexcluded: projectDir }[kind];
  browse(current || S.sources.image_dir || "");
}

async function applyFolder(path) {
  $("fd-error").textContent = "";
  try {
    let text;
    let level = "ok";
    if (F.kind === "project") {
      const r = await api("POST", "/api/project/open", { path });
      resetView();
      text = `project opened: ${r.n_images} images, ${r.n_points} points`;
      if (r.warnings.length) {
        level = "warn";
        text += " - " + r.warnings.join("; ");
        alert("Project opened with warnings:\n\n" + r.warnings.join("\n") +
          "\n\nRe-point the inputs with Images… / Reconstruction….");
      }
    } else if (F.kind === "images") {
      const r = await api("POST", "/api/sources/images", { path });
      resetView();
      text = `${r.n_images} images loaded`;
    } else if (F.kind === "moveexcluded") {
      if (!path) throw new Error("choose a folder");
      const n = S.excluded || 0;
      if (!confirm(`Move the files of the ${n} removed image${n === 1 ? "" : "s"} to ${path}?\n\nSub-folders are kept; a file that is already there is left alone. The images leave the image folder.`)) return;
      const r = await api("POST", "/api/images/move-excluded", { path });
      text = `${r.moved} file${r.moved === 1 ? "" : "s"} moved to ${r.path}` + (r.already_there.length ? `; ${r.already_there.length} already there, left alone` : "") + (r.not_found ? `; ${r.not_found} not in the image folder` : "");
      if (r.already_there.length) level = "warn";
    } else if (F.kind === "warp") {
      if (!path) throw new Error("choose a folder");
      if (!confirm(`Write the warped images to ${path}?\n\nOne file per image with a transform; existing files of the same name are overwritten. The originals are not changed.`)) return;
      $("dlg-folder").close();
      warpImages(path); // a long job: its progress is in Settings, Coregistration
      return;
    } else if (F.kind === "export") {
      const withProject = $("fd-export-project").checked;
      if (!confirm(`Copy ${S.images.length} images to ${path}?` +
        (withProject ? "\n\nA project file with the markers of these images is written there too." : "") +
        "\n\nThe originals are not changed. Images already in the folder are left alone.")) return;
      const r = await api("POST", "/api/images/export", { path, project: withProject });
      text = `${r.copied} image${r.copied === 1 ? "" : "s"} copied` + (r.skipped ? `, ${r.skipped} already there` : "") +
        (r.project ? `; project written: ${r.project}` : "");
    } else {
      const georeferenced = $("fd-georef") ? $("fd-georef").checked : false;
      const r = await api("POST", "/api/sources/reconstruction", { path, georeferenced });
      text = path ? `${r.n_oriented} of ${r.n_images} images oriented` : "orientation removed";
    }
    $("dlg-folder").close();
    await reloadState();
    msg(text, { level, persist: level === "warn" });
  } catch (e) {
    $("fd-error").textContent = e.message;
    msgError(e, "Import failed");
  }
}

// Forget the displayed image and cached pixels: names may now refer to
// other files.
function resetView() {
  cache.clear();
  S.label = null;
  S.detail = null;
  W.pick = null;
  S.imgSel = new Set(); S.imgAnchor = null;
  for (const pane of PANES) { pane.name = null; pane.img = null; }
}

$("btn-open").onclick = () => openFolderDialog("project");
$("btn-images").onclick = () => openFolderDialog("images");
$("btn-report").onclick = (e) => {
  e.currentTarget.blur();
  const a = document.createElement("a");
  a.href = "/api/report.csv";
  a.click();
};
$("btn-copy-images").onclick = () => openFolderDialog("export");
$("btn-move-excluded").onclick = () => openFolderDialog("moveexcluded");
$("btn-reconstruction").onclick = () => openFolderDialog("reconstruction");
$("fd-go").onsubmit = (e) => {
  e.preventDefault();
  const value = $("fd-path").value.trim();
  if (F.kind === "project" && value.toLowerCase().endsWith(".json")) applyFolder(value);
  else browse(value);
};
$("fd-ok").onclick = () => withBusy("fd-ok", F.kind === "project" ? "Opening…" : "Importing…", () => applyFolder($("fd-path").value));
$("fd-clear").onclick = () => withBusy("fd-clear", "Removing…", () => applyFolder(null));
$("fd-native").onclick = nativeBrowse;
$("fd-cancel").onclick = () => $("dlg-folder").close();

$("btn-markers").onclick = () => { $("mk-result").textContent = ""; $("dlg-markers").showModal(); };
$("mk-close").onclick = () => $("dlg-markers").close();
$("mk-form").onsubmit = async (e) => {
  e.preventDefault();
  const result = $("mk-result");
  try {
    await withBusy(e.target.querySelector("button[type='submit']"), "Importing…", async () => {
      // a world file replaces the coordinates of the markers that have some: ask first
      const world = e.target.querySelector("input[name='world']").files[0];
      if (world) {
        const fd = new FormData();
        fd.append("world", world);
        fd.append("preview", "true");
        const diff = await parseResponse(await fetch("/api/import/markers", { method: "POST", body: fd }));
        const names = Object.keys(diff.changed || {});
        if (names.length) {
          const shown = names.slice(0, 8).map((lb) => `${lb}: ${diff.changed[lb].old.map((v) => v.toFixed(3)).join(" ")} → ${diff.changed[lb].new.map((v) => v.toFixed(3)).join(" ")}`);
          const more = names.length > 8 ? `\n… and ${names.length - 8} more` : "";
          if (!window.confirm(`Replace the world coordinates of ${names.length} marker${names.length === 1 ? "" : "s"} already in the project?\n\n${shown.join("\n")}${more}\n\n` +
            `${diff.new.length} marker${diff.new.length === 1 ? "" : "s"} get coordinates for the first time. Continue?`)) {
            result.className = "small";
            result.textContent = "Import cancelled: nothing changed.";
            return;
          }
        }
      }
      result.className = "small";
      result.textContent = "Importing markers…";
      const r = await parseResponse(await fetch("/api/import/markers", { method: "POST", body: new FormData(e.target) }));
      // one sentence per line; green: all used, orange: something left out, red: nothing usable
      result.replaceChildren(...r.summary.map((line) => {
        const div = document.createElement("div");
        div.textContent = line;
        if (r.unmatched.length && /not loaded|skipped/.test(line)) div.title = "images not loaded:\n" + r.unmatched.join("\n");
        return div;
      }));
      result.className = "small " + { ok: "measured", note: "predicted", problem: "bad" }[r.level];
      e.target.reset();
      await reloadState();
      const level = r.level === "problem" ? "warn" : "ok";
      msg("Markers import completed", { level, persist: level === "warn" });
    });
  } catch (err) {
    result.textContent = err.message;
    result.className = "small bad";
    msgError(err, "Markers import failed");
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
      option.textContent = f.software && f.label ? `${f.software}: ${f.label}` : f.name;
      option.title = f.description;
      select.append(option);
    }
  };
  fill("import-format", "can_import");
  renderExportButtons();
}

// Values of the format options (sort, columns, ...), kept across redraws: "format.option" -> value.
const exportChoices = {};
const exportColumnOrder = {}; // "format.option" -> every column in its row order (ticked or not)
const optionKey = (f, o) => `${f.name}.${o.name}`;

// An ordered selection (the columns of a CSV): a row per column with a checkbox, what it
// holds and arrows to move it; the value is the ticked ones in row order.
function columnPicker(o, key) {
  const names = o.choices.map(([v]) => v);
  const defaults = o.default.split(",").filter(Boolean);
  const info = Object.fromEntries(o.choices);
  const ticked = new Set((exportChoices[key] ?? o.default).split(",").filter(Boolean));
  let order = exportColumnOrder[key] || [...defaults, ...names.filter((n) => !defaults.includes(n))];
  const box = document.createElement("div");
  box.className = "export-columns";
  const save = () => {
    exportColumnOrder[key] = order;
    exportChoices[key] = order.filter((n) => ticked.has(n)).join(",");
  };
  const draw = () => {
    box.replaceChildren();
    order.forEach((name, i) => {
      const row = document.createElement("div");
      row.className = "export-column";
      const label = document.createElement("label");
      const check = document.createElement("input");
      check.type = "checkbox";
      check.checked = ticked.has(name);
      check.onchange = () => {
        if (!check.checked && ticked.size === 1) { check.checked = true; return; } // keep one column
        if (check.checked) ticked.add(name); else ticked.delete(name);
        save();
        draw();
      };
      const code = document.createElement("code");
      code.textContent = name;
      const what = document.createElement("span");
      what.className = "muted";
      what.textContent = info[name] || "";
      what.title = info[name] || "";
      label.append(check, code, what);
      const move = (delta, text) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "secondary export-move";
        b.textContent = text;
        b.title = delta < 0 ? "move up" : "move down";
        b.disabled = i + delta < 0 || i + delta >= order.length;
        b.onclick = () => { [order[i], order[i + delta]] = [order[i + delta], order[i]]; save(); draw(); };
        return b;
      };
      row.append(label, move(-1, "↑"), move(1, "↓"));
      row.classList.toggle("off", !ticked.has(name));
      box.append(row);
    });
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "secondary";
    reset.textContent = "pycolmap_ba layout";
    reset.title = `Back to ${o.default}`;
    reset.onclick = () => {
      ticked.clear();
      defaults.forEach((n) => ticked.add(n));
      order = [...defaults, ...names.filter((n) => !defaults.includes(n))];
      save();
      draw();
    };
    box.append(reset);
  };
  save();
  draw();
  return box;
}

// Settings button of the Markers and coordinates box: the options and "one file per series".
$("btn-export-settings").onclick = (e) => {
  const open = $("export-settings").hidden;
  $("export-settings").hidden = !open;
  e.currentTarget.setAttribute("aria-expanded", String(open));
  e.currentTarget.blur();
};

// The choices of the formats that have some, in the settings panel: radio buttons for a choice
// between values, a text field for free text (e.g. the columns).
function renderExportOptions() {
  const host = $("export-options");
  host.replaceChildren();
  for (const f of FORMATS.filter((x) => x.can_export && (x.options || []).length)) {
    const group = document.createElement("div");
    group.className = "export-option-group";
    const title = document.createElement("p");
    title.className = "export-group-title small";
    title.textContent = `${f.software}: ${f.label || f.name}`;
    group.append(title);
    for (const o of f.options) {
      const key = optionKey(f, o);
      const value = exportChoices[key] ?? o.default;
      if (o.kind === "columns") {
        const head = document.createElement("p");
        head.className = "small export-option-title";
        head.textContent = o.label + ":";
        group.append(head);
        if (o.help) {
          const help = document.createElement("p");
          help.className = "muted small export-help";
          help.textContent = o.help;
          group.append(help);
        }
        group.append(columnPicker(o, key));
        continue;
      }
      const row = document.createElement("div");
      row.className = "export-options small";
      const name = document.createElement("span");
      name.textContent = o.label + ":";
      row.append(name);
      if (o.kind === "text") {
        const input = document.createElement("input");
        input.type = "text";
        input.className = "export-text";
        input.value = value;
        input.spellcheck = false;
        input.setAttribute("aria-label", o.label);
        input.dataset.option = key;
        input.oninput = () => { exportChoices[key] = input.value; };
        row.append(input);
        if (o.help) {
          const help = document.createElement("span");
          help.className = "muted export-help";
          help.textContent = o.help;
          row.append(help);
        }
      } else {
        for (const [v, text] of o.choices) {
          const label = document.createElement("label");
          label.className = "option";
          const radio = document.createElement("input");
          radio.type = "radio";
          radio.name = `opt-${key}`;
          radio.value = v;
          radio.checked = v === value;
          radio.dataset.option = key;
          radio.onchange = () => { exportChoices[key] = v; };
          label.append(radio, " " + text);
          row.append(label);
        }
      }
      group.append(row);
    }
    host.append(group);
  }
}

// One block per software that reads the files (the "software" of each format): a title and
// one button per format. The file name is in each tooltip; a format that needs the CRS
// warns under its block when the project has none.
function renderExportButtons() {
  renderExportOptions();
  const stem = (S.projectPath || "project").split("/").pop().replace(/\.json$/i, "");
  const exportable = FORMATS.filter((f) => f.can_export);
  const host = $("export-blocks");
  host.replaceChildren();
  for (const software of [...new Set(exportable.map((f) => f.software))]) {
    const members = exportable.filter((f) => f.software === software);
    const block = document.createElement("div");
    block.className = "export-group";
    const title = document.createElement("p");
    title.className = "export-group-title small";
    title.textContent = software;
    block.append(title);
    for (const f of members) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "export-btn";
      b.dataset.format = f.name;
      b.textContent = f.label || f.name;
      b.title = `${f.description}. File: ${f.filename.replace("{stem}", stem)}`;
      const chosen = () => Object.fromEntries((f.options || []).map((o) => [o.name, exportChoices[optionKey(f, o)] ?? o.default]));
      b.onclick = () => exportMarkers(f.name, b, chosen()).catch((err) => msgError(err, "Export failed"));
      block.append(b);
    }
    if (!S.crs && members.some((f) => f.needs_crs)) {
      const warning = document.createElement("p");
      warning.className = "small bad";
      warning.textContent = `No CRS set: ${software} resets the chunk to Local on import. Set it in Settings → Project.`;
      block.append(warning);
    }
    host.append(block);
  }
}

$("crs").onchange = async () => {
  try {
    S.crs = (await api("PUT", "/api/crs", { crs: $("crs").value })).crs;
    $("crs").value = S.crs || "";
    renderExportButtons();
    msg(S.crs ? "Project CRS updated" : "Project CRS cleared", { level: "ok" });
  } catch (e) {
    msgError(e);
  }
};

// "One file per series": only for series projects; grayed out otherwise.
function renderExportScope() {
  const series = seriesKeys().length > 0 && S.seriesMode;
  $("export-split").disabled = !series;
  $("export-split-row").classList.toggle("muted", !series);
  if (!series) $("export-split").checked = false;
}

// Each export button writes its format; the checkbox splits the file per series.
async function exportMarkers(format, button, options = {}) {
  const scope = $("export-split").checked && !$("export-split").disabled ? "each" : "";
  if (!S.native) {
    msg("Starting browser download…", { level: "info" });
    const base = `/api/export?format=${encodeURIComponent(format)}` +
      Object.entries(options).map(([k, v]) => `&${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join("");
    // one file per series: one download for each series, one after the other
    const urls = scope === "each"
      ? seriesKeys().map((k) => `${base}&series=${encodeURIComponent(k)}`)
      : [base + (scope ? `&series=${encodeURIComponent(scope)}` : "")];
    urls.forEach((url, i) => setTimeout(() => { window.location.href = url; }, i * 800));
    return;
  }
  await withBusy(button, "Exporting…", async () => {
    msg("Choose where to save the exported file…", { level: "info" });
    const r = await api("POST", "/api/export/save", { format, start: lastExportDir, series: scope || null, options });
    if (r.path) {
      lastExportDir = r.folder;
      const shown = r.files ? `${r.files.length} files: ${r.files.join(", ")}` : r.path;
      const text = "exported to " + shown + (r.warnings.length ? " - " + r.warnings.join(" ") : "");
      msg(text, { level: r.warnings.length ? "warn" : "ok", persist: !!r.warnings.length });
    } else {
      msg("Export cancelled", { level: "warn" });
    }
  });
}

// ------------------------------------------------------- rail, panels, project menu
const VIEW_KEY = "gcp-collimator.view";

function showView(name) {
  if (name === "matching" && !S.matching) name = "points";
  S.view = name;
  for (const v of document.querySelectorAll("#sidebar .view")) v.hidden = v.dataset.view !== name;
  for (const b of document.querySelectorAll("#rail [data-view]")) b.setAttribute("aria-pressed", String(b.dataset.view === name));
  try { localStorage.setItem(VIEW_KEY, name); } catch (err) { /* ignore */ }
  if (name === "matching") renderSeries(); // loads the scope
  if (S.images.length) renderImages(); // N / P follow the scope while the Series tab is open
}
for (const b of document.querySelectorAll("#rail [data-view]")) b.onclick = () => { b.blur(); showView(b.dataset.view); };

function renderProjectBar() {
  const path = S.projectPath || "";
  $("project-name").textContent = path ? path.split("/").pop().replace(/\.json$/i, "") : "no project";
  $("project-name").title = path;
  const src = S.sources || {};
  $("project-sub").textContent = [
    `${S.images.length} image${S.images.length === 1 ? "" : "s"}`,
    src.reconstruction ? (src.georeferenced ? "oriented, georeferenced" : "oriented") : "no orientation",
  ].join(" · ");
  $("rail-matching").hidden = !S.matching;
  $("settings-tab-matching").hidden = !S.matching;
  if (!S.matching && $("rail-matching").getAttribute("aria-pressed") === "true") showView("points");
}

function toggleProjectMenu(open) {
  const menu = $("project-menu");
  const show = open ?? menu.hidden;
  menu.hidden = !show;
  $("btn-project-menu").setAttribute("aria-expanded", String(show));
}
$("btn-project-menu").onclick = (e) => { e.stopPropagation(); e.currentTarget.blur(); toggleProjectMenu(); };
$("project-menu").addEventListener("click", (e) => { if (e.target.closest("button")) toggleProjectMenu(false); });
document.addEventListener("click", (e) => {
  if (!$("project-menu").hidden && !e.target.closest("#project-menu")) toggleProjectMenu(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("project-menu").hidden) { toggleProjectMenu(false); e.stopPropagation(); }
}, true);
$("wl-open").onclick = () => openFolderDialog("project");

// Recent projects of this browser, newest first, for the start screen.
const RECENT_KEY = "gcp-collimator.recent";
const RECENT_MAX = 6;
function recentProjects() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]"); } catch (err) { return []; }
}
function rememberProject() {
  if (!S.projectPath || !S.images.length) return; // an empty session is not worth listing
  const list = [S.projectPath, ...recentProjects().filter((p) => p !== S.projectPath)].slice(0, RECENT_MAX);
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); } catch (err) { /* ignore */ }
}
function renderRecent() {
  const list = recentProjects().filter((p) => p !== S.projectPath);
  const ul = $("wl-recent");
  ul.replaceChildren();
  $("wl-recent-box").hidden = !list.length;
  for (const path of list) {
    const li = document.createElement("li");
    const open = document.createElement("button");
    open.type = "button";
    open.className = "recent-open";
    const name = document.createElement("b");
    name.textContent = path.split("/").pop().replace(/\.json$/i, "");
    const where = document.createElement("span");
    where.textContent = path;
    open.append(name, where);
    open.title = `open ${path}`;
    open.onclick = () => { F.kind = "project"; withBusy(open, null, () => applyFolder(path)).catch((err) => msgError(err)); };
    const forget = document.createElement("button");
    forget.type = "button";
    forget.className = "recent-forget";
    forget.textContent = "×";
    forget.title = "remove from this list (the file is not touched)";
    forget.onclick = () => {
      try { localStorage.setItem(RECENT_KEY, JSON.stringify(recentProjects().filter((p) => p !== path))); } catch (err) { /* ignore */ }
      renderRecent();
    };
    li.append(open, forget);
    ul.append(li);
  }
}
$("wl-images").onclick = () => openFolderDialog("images");

{
  let saved = "points";
  try { saved = localStorage.getItem(VIEW_KEY) || "points"; } catch (err) { /* ignore */ }
  showView(saved === "matching" ? "points" : saved); // matching: once the state says it is available
}

// --------------------------------------------------------------------- init
setLayout(Number(localStorage.getItem("layout")) || 1);
loadFormats().then(reloadState).catch((e) => msgError(e));

// ------------------------------------------------------------------- series
// Series = first folder of an image name (p2/…): one camera at several epochs.
function seriesOf(name) {
  return (S.byName[name] && S.byName[name].series) || null;
}
function pendingOf() {
  return (S.detail && S.detail.matches) || {};
}

// Colour of a series, from its place among the sorted keys (nothing is stored).
function seriesKeys() { return Object.keys(S.series).sort(byLabel); }
function seriesColor(key) {
  const i = seriesKeys().indexOf(key);
  return i < 0 ? null : SERIES_COLORS[i % SERIES_COLORS.length];
}
function seriesChip(key) {
  const color = key && seriesColor(key);
  if (!color) return null;
  const chip = document.createElement("span");
  chip.className = "chip";
  chip.textContent = key;
  chip.style.background = color;
  chip.title = `series ${key}`;
  return chip;
}

// Series the Series tab can work on: none in a block project.
function scopes() { return S.seriesMode ? seriesKeys() : []; }

// The series that limits the images of N / P and of the Images table, or null.
function navSeries() {
  if (S.view === "matching" && S.scope) return S.scope;
  const f = $("series-filter").value;
  return f && f !== "all" ? f : null;
}
function inScope(name) { return !S.scope || seriesOf(name) === S.scope; }

// The scope follows the active image into another series (not out of "oriented images").
function followScope() {
  const name = activePane().name;
  if (!name || name === S.lastFollowed) return;
  S.lastFollowed = name;
  const key = seriesOf(name);
  if (S.scope && key && key !== S.scope && scopes().includes(key)) {
    S.scope = key;
    renderSeries();
  }
}

function fillSelect(select, options, value) {
  select.replaceChildren(...options.map(([v, text]) => {
    const o = document.createElement("option");
    o.value = v; o.textContent = text;
    return o;
  }));
  select.value = options.some(([v]) => v === value) ? value : options[0][0];
}

function renderSeries() {
  renderExportScope();
  const keys = scopes();
  const block = S.oriented || !keys.length; // "oriented images": no series to restrict to
  if (S.scope == null || (S.scope && !keys.includes(S.scope)) || (S.scope === "" && !block)) {
    const own = seriesOf(activePane().name);
    S.scope = own && keys.includes(own) ? own : keys[0] || "";
  }
  const label = keys.length ? "Series" : "Match";
  $("rail-matching").querySelector("span").textContent = label;
  $("series-title").textContent = label;
  $("series-section").hidden = !keys.length;
  $("series-note").textContent = keys.length ? `${keys.length} series` : "";
  const options = keys.map((k) => [k, `${k} · ${S.series[k].n} images` + (S.series[k].pending ? ` · ${S.series[k].pending} pending` : "")]);
  if (block && keys.length) options.push(["", "Oriented images (block)"]);
  if (options.length) fillSelect($("scope-select"), options, S.scope);
  // the Images table filter (Points tab)
  $("series-filter-row").hidden = !seriesKeys().length;
  fillSelect($("series-filter"), [["all", "all"], ...seriesKeys().map((k) => [k, k])], $("series-filter").value);
  const scoped = !!S.scope;
  for (const id of ["master-row", "master-help", "btn-match-series", "btn-match-all", "scope-points-section", "scope-epochs-section"]) $(id).hidden = !scoped;
  document.querySelector('#review-mode-row input[value="epoch"]').disabled = !scoped;
  if (!scoped) document.querySelector('#review-mode-row input[value="point"]').checked = true;
  updateMasterButton();
  if (scoped && S.view === "matching") loadScope().catch((err) => msgError(err));
  else { S.scopeData = null; renderScope(); }
  renderWorkflowHints();
}

async function loadScope() {
  const token = ++S.scopeToken;
  const data = await api("GET", "/api/series/" + encodeURIComponent(S.scope));
  if (token !== S.scopeToken) return; // a later request won
  S.scopeData = data;
  renderScope();
}

function renderScope() {
  const d = S.scopeData;
  $("scope-master").textContent = d && d.master ? shortPath(d.master) : "not set (the earliest measured image is used)";
  renderScopePoints();
  renderScopeEpochs();
  renderQualityBar();
  renderReview();
}

function renderScopePoints() {
  const body = $("scope-points").tBodies[0];
  body.replaceChildren();
  const d = S.scopeData;
  $("scope-points-count").textContent = d && d.key === S.scope
    ? countText(d.points.length, d.points.filter((p) => S.sel.has(p.label)).length) : "";
  const labels = actionPoints();
  const ra = $("btn-remove-all-projections");
  ra.hidden = !labels.length || !d || d.key !== S.scope;
  ra.textContent = `Remove all projections of ${labels.length === 1 ? labels[0] : labels.length + " points"}…`;
  ra.title = "Remove the measurements and matches of the selected points in every image of this series";
  if (!d || d.key !== S.scope) return;
  for (const p of [...d.points].sort((a, b) => byLabel(a.label, b.label))) {
    const tr = document.createElement("tr");
    tr.className = (p.label === S.label ? "active " : "") + (S.sel.has(p.label) ? "sel " : "") + (p.reference ? "" : "dim");
    cell(tr, p.label, "name");
    cell(tr, p.reference ? shortPath(p.reference) : "none", p.reference ? "" : "muted").title = p.reference || "not measured in this series: cannot be matched here";
    cell(tr, p.measured || "", "num " + (p.measured ? "measured" : "muted"));
    cell(tr, p.pending || "", "num " + (p.pending ? "pending" : "muted"));
    cell(tr, p.rejected || "", "num muted");
    tr.onclick = (e) => clickPoint(e, p.label).catch((err) => msgError(err));
    body.append(tr);
  }
}

// Displacement [px] of the image centre that the transform undoes: the transform is the 3x3 matrix
// image -> master, so this is inv(H)(c) - c, the same sign as the marker displacements (image -
// master); null without a transform. For a translation it is the shift of every pixel.
function driftShift(im) {
  if (!im.drift) return null;
  const m = inverse3(im.drift.matrix), size = S.byName[im.name], cx = size.width / 2, cy = size.height / 2;
  const w = m[6] * cx + m[7] * cy + m[8];
  const dx = (m[0] * cx + m[1] * cy + m[2]) / w - cx, dy = (m[3] * cx + m[4] * cy + m[5]) / w - cy;
  return { dx, dy };
}

// Displacement of all the markers from the reference image to `name` [px]: the mean (components
// and length of the vector) and the spread of the individual displacements around it (RMS, null
// with one marker). Null if no marker is measured in both images. Cached per drawing.
let statsCache = new Map();
function markerStats(name) {
  if (statsCache.has(name)) return statsCache.get(name);
  const d = S.scopeData;
  let result = null;
  if (d && d.reference && name !== d.reference) {
    const v = [];
    for (const p of S.points) {
      const a = p.observations[d.reference], b = p.observations[name];
      if (a && b) v.push([b.x - a.x, b.y - a.y]);
    }
    if (v.length) {
      const mx = v.reduce((s, [x]) => s + x, 0) / v.length;
      const my = v.reduce((s, [, y]) => s + y, 0) / v.length;
      const spread = v.length > 1 ? Math.sqrt(v.reduce((s, [x, y]) => s + (x - mx) ** 2 + (y - my) ** 2, 0) / v.length) : null;
      result = { dx: mx, dy: my, shift: Math.hypot(mx, my), spread, n: v.length };
    }
  }
  statsCache.set(name, result);
  return result;
}

// How far the selected points moved from the reference image to `name` [px]: the mean over the
// selected points measured in both; null without any.
function pointShift(name) {
  const d = S.scopeData;
  const labels = actionPoints();
  if (!d || !d.reference || !labels.length) return null;
  let sx = 0, sy = 0, n = 0;
  for (const p of S.points) {
    if (!labels.includes(p.label)) continue;
    const a = p.observations[d.reference], b = p.observations[name];
    if (a && b) { sx += b.x - a.x; sy += b.y - a.y; n++; }
  }
  return n ? { dx: sx / n, dy: sy / n } : null;
}

function epochValue(im, key) {
  if (key === "pdx" || key === "pdy") { const s = pointShift(im.name); return s ? s[key.slice(1)] : null; }
  if (key === "quality") return im.quality ? im.quality.score : null;
  if (key === "markers") return im.measured;
  if (key === "pending") return im.pending;
  if (key === "score") return im.score;
  if (key === "ratio") return im.ratio;
  if (key === "model") return im.drift ? im.drift.kind : null;
  if (key === "pts") return im.drift ? im.drift.n_inliers : null;
  if (key === "rms") return im.drift ? im.drift.rms_px : null;
  if (key === "loo") return im.drift ? im.drift.loo_rms_px : null;
  if (key === "fdx" || key === "fdy") { const s = driftShift(im); return s ? s[key.slice(1)] : null; }
  if (key === "mdx" || key === "mdy" || key === "mshift" || key === "mspread") {
    const s = markerStats(im.name);
    return s ? s[{ mdx: "dx", mdy: "dy", mshift: "shift", mspread: "spread" }[key]] : null;
  }
  return im.name;
}

// Epochs of the scope's series in the order of the table.
function sortedEpochs() {
  statsCache = new Map(); // the markers may have changed since the last time
  const d = S.scopeData;
  if (!d || d.key !== S.scope) return [];
  const { key, dir } = S.epochSort;
  // no value sorts last, whatever the direction
  return [...d.images].filter((im) => passesMarkerFilter(im.name)).sort((a, b) => {
    const va = epochValue(a, key), vb = epochValue(b, key);
    if (va == null || vb == null) return (va == null) - (vb == null) || byLabel(a.name, b.name);
    const c = typeof va === "string" ? byLabel(va, vb) : va - vb;
    return (c || byLabel(a.name, b.name)) * dir;
  });
}

// PageUp / PageDown in the Epochs table: the next / previous epoch in its order.
function epochStep(delta) {
  const names = sortedEpochs().map((im) => im.name);
  if (!names.length) return Promise.resolve();
  const i = names.indexOf(activePane().name);
  const next = names[(((i < 0 ? (delta > 0 ? -1 : 0) : i) + delta) % names.length + names.length) % names.length];
  return openImage(next);
}

function renderScopeEpochs() {
  const body = $("scope-epochs").tBodies[0];
  body.replaceChildren();
  markSortHeader($("scope-epochs"), S.epochSort);
  const d = S.scopeData;
  if (!d || d.key !== S.scope) { $("scope-epochs-count").textContent = ""; return; }
  const current = activePane().name;
  const chosen = new Set(S.imgSel); // Ctrl+A in this table: the epochs fill the windows
  const rows = sortedEpochs();
  $("scope-epochs-count").textContent = countText(rows.length === d.images.length ? `${rows.length}` : `${rows.length} of ${d.images.length}`, d.images.filter((im) => chosen.has(im.name)).length);
  for (const im of rows) {
    if (!S.byName[im.name]) continue; // removed since the series data was loaded
    const tr = document.createElement("tr");
    tr.className = (im.name === current ? "active " : "") + (chosen.has(im.name) ? "sel" : "");
    const mark = im.name === d.master ? " (M)" : !d.master && im.name === d.reference ? " (ref)" : "";
    const name = im.name.split("/").pop().replace(/\.[^.]+$/, "") + mark;
    cell(tr, name, "name").title = im.name;
    const q = im.quality;
    const qBad = q && S.quality && q.score < S.quality.reject_below;
    cell(tr, q ? fmt(q.score, 1) : "", "num " + (qBad ? "bad" : q ? "" : "muted")).title = q
      ? `${q.reason} (the lowest components: ${Object.entries(q.components).sort((a, b) => a[1] - b[1]).slice(0, 2).map(([k, v]) => `${k} ${fmt(v, 1)}`).join(", ")})`
      : "not assessed: run Assess quality";
    cell(tr, im.measured || "", "num " + (im.measured ? "" : "muted"));
    cell(tr, im.pending || "", "num " + (im.pending ? "pending" : "muted"));
    cell(tr, fmt(im.score, 2), "num").title = "lowest match score in this image";
    cell(tr, fmt(im.ratio, 2), "num").title = "lowest peak ratio in this image";
    // how far the selected point(s) moved, then the drift of the whole image
    const moved = pointShift(im.name);
    const signedPt = (v) => (v == null ? "" : (v >= 0 ? "+" : "") + fmt(v, 1));
    cell(tr, moved ? signedPt(moved.dx) : "", "num").title = "displacement of the selected point(s) from the reference image";
    cell(tr, moved ? signedPt(moved.dy) : "", "num");
    // all the markers: mean displacement, its length, and the spread around the mean
    const all = markerStats(im.name);
    cell(tr, all ? signedPt(all.dx) : "", "num").title = all ? `${all.n} marker${all.n === 1 ? "" : "s"}` : "";
    cell(tr, all ? signedPt(all.dy) : "", "num");
    cell(tr, all ? fmt(all.shift, 1) : "", "num");
    cell(tr, all && all.spread != null ? fmt(all.spread, 1) : "", "num");
    // the model of the motion of the whole image
    const dr = im.drift;
    const fit = driftShift(im);
    const marks = dr ? dr.warnings.map((w) => ({ minimal: "minimal: no marker to spare, the fit cannot be checked", outlier_by_prior: "by prior: equal fits, the one that moves the image least was taken" })[w] || w) : [];
    cell(tr, dr ? dr.kind + (marks.length ? " !" : "") : "", "small muted").title = dr ? (marks.join("\n") || `${dr.kind}, image -> master, ${dr.robust || "robust fit unknown"}`) : "";
    cell(tr, fit ? signedPt(fit.dx) : "", "num");
    cell(tr, fit ? signedPt(fit.dy) : "", "num");
    cell(tr, dr ? `${dr.n_inliers}/${dr.n}` : "", "num muted");
    cell(tr, dr ? fmt(dr.rms_px, 2) : "", "num muted");
    cell(tr, dr && dr.loo_rms_px != null ? fmt(dr.loo_rms_px, 2) : "", "num muted");
    tr.onclick = (e) => clickEpoch(e, im.name).catch((err) => msgError(err));
    body.append(tr);
  }
  updateEpochActions();
}

// Shows the remove button for the selected epochs (of this series).
function updateEpochActions() {
  const names = sortedEpochs().map((im) => im.name).filter((n) => S.imgSel.has(n));
  const rm = $("btn-remove-epochs");
  rm.hidden = !names.length;
  rm.textContent = `Remove ${names.length} from project…`;
  // the selected points, removed from the selected epochs
  const labels = actionPoints();
  const rp = $("btn-remove-projections");
  rp.hidden = !names.length || !labels.length;
  rp.textContent = `Remove ${labels.length === 1 ? labels[0] : labels.length + " points"} from ${names.length} epoch${names.length === 1 ? "" : "s"}…`;
  rp.title = "Remove the measurements and matches of the selected points in the selected epochs";
}

// The points the actions of the Series tab apply to: the selected ones, else the active one.
function actionPoints() {
  return S.sel.size ? [...S.sel] : S.label ? [S.label] : [];
}

// Removes the projections (measurements and matches) of points in images, after asking.
async function removeProjections(labels, images, where) {
  const inImages = new Set(images);
  const found = S.points
    .filter((p) => labels.includes(p.label))
    .map((p) => [p.label, Object.keys(p.observations || {}).filter((n) => inImages.has(n)).length]);
  const total = found.reduce((n, [, c]) => n + c, 0);
  const list = found.map(([l, c]) => `${l}: ${c}`).join(", ");
  if (!window.confirm(
    `Remove ${total} projection${total === 1 ? "" : "s"} (${list}) ${where}?\n\n` +
      "Their matches in those images go too. The points and their world coordinates stay. " +
      "It cannot be undone (the .json.bak holds the state at the start of the session).",
  )) return;
  const r = await api("POST", "/api/projections/remove", { labels, images });
  S.imgSel = new Set();
  S.imgAnchor = null;
  await reloadState();
  msg(`${r.measurements} measurement${r.measurements === 1 ? "" : "s"} and ${r.matches} match${r.matches === 1 ? "" : "es"} removed`, { level: "ok" });
}

// Epochs table: a plain click opens the epoch and selects it; Ctrl / Shift+click select several.
async function clickEpoch(e, name) {
  S.focus = "epochs";
  const order = sortedEpochs().map((im) => im.name);
  if (e.shiftKey && S.imgAnchor && order.includes(S.imgAnchor)) {
    const a = order.indexOf(S.imgAnchor), b = order.indexOf(name);
    S.imgSel = new Set(order.slice(Math.min(a, b), Math.max(a, b) + 1));
  } else if (e.ctrlKey || e.metaKey) {
    if (!S.imgSel.size && activePane().name) S.imgSel.add(activePane().name);
    if (S.imgSel.has(name)) S.imgSel.delete(name); else S.imgSel.add(name);
    S.imgAnchor = name;
    renderScopeEpochs();
    return;
  } else {
    S.imgAnchor = name;
    await openImage(name); // opening an image clears the selection: select after it
    S.imgSel = new Set([name]);
    renderScopeEpochs();
    return;
  }
  renderScopeEpochs();
}

// Select the epochs of this series where no point is measured.
function selectEpochsWithoutMarkers() {
  const d = S.scopeData;
  if (!d || d.key !== S.scope) return;
  const names = d.images.filter((im) => !im.measured).map((im) => im.name);
  S.focus = "epochs";
  S.imgSel = new Set(names);
  S.imgAnchor = names[0] || null;
  renderScopeEpochs();
  msg(`${names.length} epoch${names.length === 1 ? "" : "s"} without markers selected`, { level: "ok" });
}

// Ctrl+A in the Epochs table: every epoch of the series fills the windows, in table order.
async function selectAllEpochs() {
  const names = S.scopeData && S.scopeData.key === S.scope ? S.scopeData.images.map((im) => im.name) : [];
  S.imgSel = new Set(names);
  S.imgAnchor = names[0] || null;
  await showSelectedImages();
  renderScopeEpochs();
}

setupColumns($("scope-epochs"));
onSortClick($("scope-epochs"), S.epochSort, renderScopeEpochs);

function updateMasterButton() {
  const name = activePane().name;
  const key = seriesOf(name);
  const button = $("btn-master");
  button.disabled = !key || key !== S.scope;
  button.textContent = key && S.series[key] && S.series[key].master === name ? "Clear master" : "Set current image as master";
  $("btn-show-master").disabled = !(S.scope && S.series[S.scope] && S.series[S.scope].master);
}

// Shows the master of the series in the active window (keeps its zoom, as N / P do).
function showMaster() {
  const master = S.scope && S.series[S.scope] ? S.series[S.scope].master : null;
  if (!master) { msg(`${S.scope || "this series"}: no master set (Set current image as master)`, { level: "warn" }); return Promise.resolve(); }
  return openImage(master, true, activePane());
}

async function toggleMaster() {
  const name = activePane().name;
  const key = seriesOf(name);
  if (!key || key !== S.scope) { msg("The active image is not in this series", { level: "warn" }); return; }
  if (S.series[key].master === name) {
    await api("POST", "/api/series/master", { series: key, clear: true });
    msg(`${key}: master cleared`, { level: "ok" });
  } else {
    await api("POST", "/api/series/master", { image: name });
    msg(`${key}: master is now ${name}`, { level: "ok" });
  }
  await reloadState();
}

// Choosing a series shows it: opens its master (or first image) unless an image of it is active.
function setScope(key) {
  S.scope = key;
  S.revSel = new Set();
  renderSeries();
  if (!key || seriesOf(activePane().name) === key) return;
  const first = S.images.find((im) => im.series === key);
  const target = S.series[key].master || (first && first.name);
  if (target) openImage(target).catch((err) => msgError(err));
}

// Matching options that apply to only one kind of project: block mode needs oriented images,
// the template bank is for series. The others are grayed out, with the reason.
function renderMatchApplicability() {
  for (const row of document.querySelectorAll("#dlg-settings [data-applies]")) {
    const kind = row.dataset.applies;
    const applies = kind === "block" ? !!S.oriented : !!S.seriesMode;
    row.classList.toggle("na", !applies);
    for (const input of row.querySelectorAll("input, select")) input.disabled = !applies;
    let note = row.querySelector(".setting-na");
    if (!note) {
      note = document.createElement("p");
      note.className = "muted small setting-na";
      row.querySelector(".settings-group-title").after(note);
    }
    note.hidden = applies;
    note.textContent = kind === "block"
      ? "Not used here: no reconstruction is loaded, so there are no oriented images (block mode)."
      : "Not used here: this is not a series project.";
  }
  $("settings-tab-transformation").hidden = !S.seriesMode;
  // the checks that compare a match with the transformation and the history of the points are
  // for series: in a block project the orientation does the geometry
  for (const c of ["geometry", "temporal"]) {
    $("chk-" + c).disabled = !S.seriesMode;
    if (!S.seriesMode) $("chk-" + c).checked = false;
    $("chk-" + c + "-row").classList.toggle("muted", !S.seriesMode);
  }
  showThresholds();
}

// Options of the matching section, as the body of /api/match.
function matchOptions() {
  const num = (id, fallback) => { const v = parseFloat($(id).value); return Number.isFinite(v) ? v : fallback; };
  return {
    preset: $("match-preset").value,
    warp: $("match-warp").value,
    band_px: num("match-band", 4),
    bank: Math.max(0, Math.round(num("match-bank", 0))),
    masks_dir: $("match-masks").value.trim() || null,
    max_back_px: Math.max(0, num("match-back", 0)),
  };
}

// Shows "done / total" and the Cancel button while a matching runs.
function trackMatch() {
  const box = $("match-run"), label = $("match-progress");
  box.hidden = false;
  label.textContent = "starting…";
  const timer = setInterval(async () => {
    try {
      const p = await api("GET", "/api/match/progress");
      if (p.running && p.total > 1) label.textContent = `${p.done} / ${p.total} point-image pairs`;
    } catch { /* the request itself reports errors */ }
  }, 500);
  return () => { clearInterval(timer); box.hidden = true; $("btn-match-cancel").disabled = false; };
}

$("btn-match-cancel").onclick = async (e) => {
  e.currentTarget.disabled = true;
  $("match-progress").textContent = "stopping after the current point…";
  await api("POST", "/api/match/cancel").catch((err) => msgError(err));
};

// Runs a matching request with the panel's options; the report goes to the
// status line, the new matches and measurements to the lists and the images.
async function runMatch(body, what) {
  const { max_back_px: maxBack, ...options } = matchOptions();
  const full = { ...options, ...body, policy: { ...body.policy, max_back_px: maxBack } };
  msg(`${what}…`, { level: "info", timeoutMs: 0 });
  const stop = trackMatch();
  try {
    const report = await api("POST", "/api/match", full);
    await reloadState();
    msg(report.summary.join(" · "), { level: report.cancelled ? "warn" : "ok" });
    return report;
  } finally {
    stop();
  }
}

// R: the active point in the current image; in its series when there is one.
async function matchActive() {
  const pane = activePane();
  if (!S.label) { msg("select a point first"); return; }
  const key = seriesOf(pane.name);
  // series only in a series project; a block project with sub-folders stays block
  const mode = S.seriesMode && key && S.series[key].n > 1 ? "series" : "block";
  await runMatch(
    // an explicit request: rejected matches are proposed again
    { mode, labels: [S.label], images: [pane.name], policy: { mode: "manual" }, existing: "rejected" },
    `matching ${S.label} in ${shortPath(pane.name)}`,
  );
}

// The model fitted to the motion between the images (saved in the project); the server fits the
// stored drifts again with it, and the Epochs table follows.
$("match-model").onchange = async (e) => {
  e.target.blur();
  try {
    await api("POST", "/api/project/drift-model", { model: e.target.value });
    await reloadState();
    msg(`Coregistration model: ${e.target.value}; the transforms were fitted again`, { level: "ok" });
  } catch (err) {
    msgError(err);
    await reloadState(); // show what the project has
  }
};

// How the fit resists wrong markers (saved in the project); the transforms are fitted again.
$("match-robust").onchange = async (e) => {
  e.target.blur();
  try {
    await api("POST", "/api/project/drift-robust", { robust: e.target.value });
    await reloadState();
    msg(`Robust fit: ${e.target.value}; the transforms were fitted again`, { level: "ok" });
  } catch (err) {
    msgError(err);
    await reloadState();
  }
};

// ---------------------------------------------------------------- Image quality
// Assess the images of the active series and remove the poor ones; the score is shown in Epochs.
function renderQualityBar() {
  const q = S.quality;
  if (!q || $("quality-status").dataset.running === "1") return;
  if (document.activeElement !== $("quality-below")) $("quality-below").value = q.reject_below;
  // the numbers are for the series in the table: that is what Remove below threshold acts on
  const d = S.scopeData && S.scopeData.key === S.scope ? S.scopeData : null;
  const scored = d ? d.images.filter((im) => im.quality) : null;
  const n = scored ? scored.length : q.scored;
  const low = scored ? scored.filter((im) => im.quality.score < q.reject_below).length : q.candidates;
  $("quality-status").textContent = n
    ? `${n} image${n === 1 ? "" : "s"} scored${d ? " in " + d.key : ""} · ${low} below ${q.reject_below}`
    : q.measured ? "too few images in a series to score them" : "not assessed yet";
  $("btn-quality-reject").disabled = !low;
}

$("quality-below").onchange = async (e) => {
  const value = parseFloat(e.target.value);
  if (!Number.isFinite(value)) return renderQualityBar();
  try {
    S.quality = await api("PUT", "/api/quality/settings", { reject_below: value });
    await refreshScope();
  } catch (err) { msgError(err); }
  renderQualityBar();
};

$("btn-quality").onclick = async () => {
  const status = $("quality-status");
  const series = S.scope || null;
  const reject = $("quality-auto").checked;
  if (reject && !confirm(`Assess the images${series ? " of " + series : ""} and remove those scored below ${S.quality.reject_below} from the project?\n\nThe files stay on disk; their measurements and matches are removed.`)) return;
  $("btn-quality").disabled = true;
  status.dataset.running = "1";
  status.textContent = "starting…";
  const timer = setInterval(async () => {
    try {
      const p = await api("GET", "/api/transform/progress");
      if (p.running && p.total) status.textContent = `${p.done} of ${p.total} images`;
    } catch { /* busy */ }
  }, 700);
  try {
    const r = await api("POST", "/api/quality/run", { series, reject });
    const failed = Object.keys(r.failed || {}).length;
    msg(`Quality assessed for ${r.computed} image${r.computed === 1 ? "" : "s"}` + (failed ? `, ${failed} unreadable` : "") +
      (reject ? `; ${r.rejected.length} removed from the project` : ""), { level: failed ? "warn" : "ok" });
  } catch (err) {
    msgError(err);
  } finally {
    clearInterval(timer);
    status.dataset.running = "0";
    $("btn-quality").disabled = false;
    S.imgSel = new Set(); S.imgAnchor = null;
    await reloadState();
  }
};

$("btn-quality-reject").onclick = async () => {
  const series = S.scope || null;
  let r;
  try { r = await api("POST", "/api/quality/reject", { series, apply: false }); } catch (err) { return msgError(err); }
  if (!r.images.length) { msg(`No image${series ? " of " + series : ""} is scored below ${r.below}`, { level: "info" }); return; }
  const list = r.images.slice(0, 8).map((i) => `${i.score}  ${i.reason}  ${i.name.split("/").pop()}`).join("\n");
  if (!confirm(`Remove ${r.images.length} image${r.images.length === 1 ? "" : "s"} scored below ${r.below}${series ? " from " + series : ""}?\n\n${list}${r.images.length > 8 ? `\n… and ${r.images.length - 8} more` : ""}\n\n` +
    "The files stay on disk. Their measurements and matches are removed. It cannot be undone (the .json.bak holds the state at the start of the session). Look at the worst ones first.")) return;
  try {
    const done = await api("POST", "/api/quality/reject", { series, apply: true });
    S.imgSel = new Set(); S.imgAnchor = null; S.focus = null;
    await reloadState();
    msg(`${done.images.length} image${done.images.length === 1 ? "" : "s"} removed (quality below ${done.below})`, { level: "ok" });
  } catch (err) { msgError(err); }
};

// ---------------------------------------------------------------- Settings: Transformation
// The source of the image -> master transforms, the image-feature estimation (a job with progress)
// and the stable-area masks. Everything is saved in the project.
const TF_FIELDS = {
  method: ["tf-method", "value"], work_width: ["tf-width", "number"], max_features: ["tf-maxfeat", "number"],
  ratio: ["tf-ratio", "number"], max_shift_px: ["tf-maxshift", "number"], clahe: ["tf-clahe", "checked"], model: ["tf-model", "value"],
  robust: ["tf-robust", "value"], tolerance_px: ["tf-tol", "number"], min_inliers: ["tf-mininl", "number"],
  min_coverage: ["tf-mincov", "number"], debug_every: ["tf-debug", "number"],
};

function renderTransformation() {
  const tf = S.transformation;
  if (!tf) return;
  $("tf-source").value = tf.source;
  for (const [key, [id, kind]] of Object.entries(TF_FIELDS)) {
    const el = $(id);
    if (kind === "checked") el.checked = !!tf.features[key];
    else el.value = tf.features[key];
  }
  $("tf-group-features").hidden = tf.source !== "features";
  const sel = $("tf-clear-series");
  const keys = Object.keys(tf.masks || {});
  if (sel.dataset.keys !== keys.join(",")) {
    sel.replaceChildren(new Option("all series", ""), ...keys.map((k) => new Option(k, k)));
    sel.dataset.keys = keys.join(",");
  }
  $("tf-clear").disabled = !tf.n_transforms;
  $("tf-group-markers").hidden = tf.source !== "markers";
  const box = $("tf-masks");
  if (!box.dataset.keys || box.dataset.keys !== Object.keys(tf.masks).join(",") || !box.contains(document.activeElement)) {
    box.replaceChildren();
    box.dataset.keys = Object.keys(tf.masks).join(",");
    for (const [key, path] of Object.entries(tf.masks)) {
      const row = document.createElement("label");
      row.className = "option tf-mask";
      const tag = document.createElement("b");
      tag.textContent = key;
      const input = document.createElement("input");
      input.type = "text";
      input.value = path || "";
      input.placeholder = "no mask: the whole image is used";
      input.style.flex = "1";
      input.onchange = () => setMask(key, input.value.trim());
      row.append(tag, " ", input);
      box.append(row);
    }
  }
  renderTransformStatus();
}

// Per series: are the image-feature transforms estimated, and with the settings, mask and master
// now in use? Otherwise the user must estimate again.
const TF_STATE = {
  none: ["not estimated", "muted"],
  current: ["estimated, up to date", "good"],
  stale: ["settings, mask or master changed since: estimate again", "warn"],
};

function renderTransformStates() {
  const tf = S.transformation;
  const box = $("tf-states");
  box.replaceChildren();
  if (!tf || tf.source !== "features") return;
  let stale = false;
  for (const [key, st] of Object.entries(tf.status || {})) {
    const [text, cls] = TF_STATE[st.state];
    stale ||= st.state === "stale";
    const line = document.createElement("div");
    const tag = document.createElement("b");
    tag.textContent = key;
    const what = document.createElement("span");
    what.className = cls;
    what.textContent = (st.state === "current" ? "● " : st.state === "stale" ? "▲ " : "○ ") + text;
    const more = document.createElement("span");
    more.className = "muted small";
    more.textContent = st.state === "none" ? "" : ` · ${st.estimated} image${st.estimated === 1 ? "" : "s"} with a transform` + (st.missing ? `, ${st.missing} without (too few matches, or added since)` : "");
    line.append(tag, " ", what, more);
    box.append(line);
  }
  const anyStale = Object.values(tf.status || {}).some((s) => s.state === "stale");
  $("tf-estimate").textContent = anyStale ? "Re-estimate now" : "Estimate now";
  $("tf-estimate").classList.toggle("secondary", !anyStale && Object.values(tf.status || {}).every((s) => s.state === "current"));
}

function renderTransformStatus() {
  const tf = S.transformation;
  renderTransformStates();
  if (!tf || $("tf-cancel").dataset.running === "1") return;
  const stored = tf.stored || {};
  const parts = [];
  const mine = stored.features || 0;
  parts.push(mine ? `${mine} image-feature transform${mine === 1 ? "" : "s"} stored` : "no image-feature transforms stored");
  const run = tf.last_run;
  if (run) {
    const failed = Object.keys(run.failed || {}).length;
    parts.push(`last run: ${run.estimated} estimated, ${failed} without${run.cancelled ? ", cancelled" : ""}, ${run.cached} from the cache`);
  }
  $("tf-status").textContent = parts.join(" · ");
  $("tf-status").title = run && run.failed ? Object.entries(run.failed).slice(0, 25).map(([n, why]) => `${n}: ${why}`).join("\n") : "";
}

async function saveTransformation(body) {
  try {
    S.transformation = await api("PUT", "/api/project/transformation", body);
    await reloadState();
  } catch (err) {
    msgError(err);
    await reloadState();
  }
}

$("tf-source").onchange = async (e) => {
  e.target.blur();
  const tf = S.transformation;
  const other = Object.entries(tf.stored || {}).filter(([src]) => src !== e.target.value).reduce((n, [, c]) => n + c, 0);
  if (other && !confirm(`Changing the source drops the ${other} stored transform${other === 1 ? "" : "s"} of the other source. Continue?`)) {
    e.target.value = tf.source;
    return;
  }
  await saveTransformation({ source: e.target.value });
  msg(`Transformation source: ${e.target.value}`, { level: "ok" });
};

for (const [key, [id, kind]] of Object.entries(TF_FIELDS)) {
  $(id).onchange = (e) => {
    if (kind !== "checked" && kind !== "value" && !Number.isFinite(parseFloat(e.target.value))) return renderTransformation();
    const value = kind === "checked" ? e.target.checked : kind === "number" ? parseFloat(e.target.value) : e.target.value;
    return saveTransformation({ features: { [key]: value } });
  };
}

async function setMask(key, path) {
  try {
    S.transformation = await api("PUT", `/api/series/${encodeURIComponent(key)}/mask`, { path: path || null });
    msg(path ? `Mask of ${key}: ${path.split("/").pop()}` : `Mask of ${key} removed`, { level: "ok" });
  } catch (err) {
    msgError(err);
  }
  await reloadState();
}

// A long job of the Coregistration tab (estimation, warping): progress in the status line, Cancel.
let tfTimer = null;
async function runTransformJob(url, body, doneText) {
  const cancel = $("tf-cancel");
  for (const id of ["tf-estimate", "tf-warp"]) $(id).disabled = true;
  cancel.hidden = false;
  cancel.dataset.running = "1";
  $("tf-status").textContent = "starting…";
  tfTimer = setInterval(async () => {
    try {
      const p = await api("GET", "/api/transform/progress");
      if (p.running && p.total) $("tf-status").textContent = `${p.done} of ${p.total} images (${Math.round((100 * p.done) / p.total)} %)`;
    } catch { /* the server is busy: try again */ }
  }, 800);
  try {
    const run = await api("POST", url, body);
    const [text, level] = doneText(run);
    msg(text, { level, persist: level === "warn" });
  } catch (err) {
    msgError(err);
  } finally {
    clearInterval(tfTimer);
    cancel.hidden = true;
    cancel.dataset.running = "0";
    for (const id of ["tf-estimate", "tf-warp"]) $(id).disabled = false;
    await reloadState();
  }
}

$("tf-estimate").onclick = () => runTransformJob("/api/transform/estimate", {}, (run) => {
  const failed = Object.keys(run.failed || {}).length;
  return [`Image-feature transforms: ${run.estimated} estimated, ${failed} without${run.cancelled ? " (cancelled)" : ""}`, failed ? "warn" : "ok"];
});
$("tf-warp").onclick = () => openFolderDialog("warp");
$("tf-clear").onclick = async () => {
  const key = $("tf-clear-series").value;
  const n = (S.transformation && S.transformation.n_transforms) || 0;
  if (!confirm(`Remove the estimated transforms of ${key || "all series"}?\n\nThe measurements are not touched; the transforms can be estimated again (Estimate now).`)) return;
  try {
    const r = await api("POST", "/api/transform/clear", { series: key || null });
    msg(`${r.cleared} transform${r.cleared === 1 ? "" : "s"} cleared (${key || "all series"})`, { level: "ok" });
  } catch (err) {
    msgError(err);
  }
  await reloadState();
};
const warpImages = (path) => runTransformJob("/api/transform/warp", { path }, (run) => {
  const skipped = Object.keys(run.skipped || {}).length;
  return [`${run.written} warped image${run.written === 1 ? "" : "s"} written to ${run.path}` + (skipped ? `, ${skipped} skipped (no transform)` : "") +
    (run.figures ? `, ${run.figures} debug figure${run.figures === 1 ? "" : "s"} in _debug/` : "") + (run.cancelled ? " (cancelled)" : ""), skipped ? "warn" : "ok"];
});
$("tf-cancel").onclick = () => api("POST", "/api/transform/cancel", {}).catch(msgError);

// What the run does with the matches already there, for the confirmation question.
function existingText() {
  const matches = {
    keep: "Images that already have a match, accepted or rejected, are skipped.",
    rejected: "Rejected matches are searched again; accepted ones are kept.",
    all: "Every match already found, accepted, pending or rejected, is replaced by a new one.",
  }[$("match-existing").value];
  const measured = $("match-measurements").checked
    ? "Measurements (by hand or imported) are searched again too: one is replaced only if the new match is accepted, otherwise the new match waits for review and the measurement stays."
    : "Images where the point is measured by hand or imported are skipped.";
  return ` ${matches} ${measured}`;
}

// Matches points in every image of the scope's series: `all` takes every point measured there.
// The acceptance policy of a run: the mode and, for the advanced one, the checks, how they
// combine and their thresholds.
function policyBody() {
  const mode = $("match-policy").value;
  if (mode !== "advanced") return { mode };
  const num = (id, fallback) => ($(id).value === "" || !Number.isFinite(Number($(id).value)) ? fallback : Number($(id).value));
  const checks = ["quality", "geometry", "temporal"].filter((c) => $("chk-" + c).checked && !$("chk-" + c).disabled);
  const body = {
    mode,
    checks: checks.length ? checks : ["quality"],
    combine: $("adv-combine").value,
    min_peak_ratio: num("thr-peak-ratio", 1.3),
    min_score: num("thr-score", 0),
    max_consensus_px: num("thr-consensus-px", 3),
    geo_accept_px: num("geo-accept-px", 1),
    geo_min_peak_ratio: num("geo-min-peak-ratio", 1.1),
    geo_min_markers: Math.max(3, Math.round(num("geo-min-markers", 4))),
    temporal_px: num("thr-temporal-px", 1),
    temporal_neighbours: Math.max(1, Math.round(num("thr-temporal-n", 3))),
  };
  return body;
}

// The geometric checks compare a point with the others: warn when the run has too few of them,
// or no transformation to compare with.
function geometryWarning(n) {
  if ($("match-policy").value !== "advanced") return "";
  const body = policyBody();
  if (!body.checks.includes("geometry") && !body.checks.includes("temporal")) return "";
  const tf = S.transformation;
  if (tf && tf.source === "off") return " The transformation source is Nothing, so the geometry and temporal checks are not used: matches are accepted on quality only (see Settings, Coregistration).";
  if (tf && tf.source === "features" && Object.values(tf.status || {}).some((s) => s.state === "stale")) return " The image-feature transforms were estimated with other settings, mask or master (Settings, Coregistration, Re-estimate now): tracking uses them as they are.";
  if (tf && tf.source === "features" && !(tf.stored.features > 0)) return " No image-feature transforms are estimated yet (Settings, Coregistration, Estimate now): the geometry and temporal checks are not used and matches are accepted on quality only.";
  if (!body.checks.includes("geometry")) return "";
  return n >= body.geo_min_markers ? "" : ` The geometry check needs at least ${body.geo_min_markers} markers per image and this run tracks ${n}` +
    " (plus any already measured in the image): where it cannot check, it is skipped.";
}

// The advanced settings are shown only for the advanced policy, and each threshold only when its
// check is on. They sit below the other settings so that nothing above them moves.
function showThresholds() {
  const advanced = $("match-policy").value === "advanced";
  $("policy-thresholds").hidden = !advanced;
  const on = (c) => $("chk-" + c).checked && !$("chk-" + c).disabled;
  $("thr-quality").hidden = !on("quality");
  $("thr-geometry").hidden = !on("geometry");
  $("thr-temporal-box").hidden = !on("temporal");
  $("thr-geo-common").hidden = !(on("geometry") || on("temporal"));
  $("thr-rescue").hidden = !((on("geometry") || on("temporal")) && $("adv-combine").value === "rescue");
}
for (const id of ["match-policy", "chk-quality", "chk-geometry", "chk-temporal", "adv-combine"]) $(id).onchange = showThresholds;
showThresholds();

async function matchScope(all) {
  const key = S.scope;
  if (!key) return;
  let labels;
  if (all) {
    labels = (S.scopeData && S.scopeData.key === key ? S.scopeData.points : []).filter((p) => p.reference).map((p) => p.label);
  } else {
    labels = S.sel.size ? [...S.sel] : S.label ? [S.label] : [];
  }
  if (!labels.length) { msg(all ? `No point is measured in series ${key}` : "Select a point first", { level: "warn" }); return; }
  const images = S.images.filter((im) => im.series === key).map((im) => im.name);
  const ok = window.confirm(
    `Track ${labels.length} point${labels.length > 1 ? "s" : ""} in the ${images.length} images of series ${key}?` +
      existingText() + geometryWarning(labels.length) +
      " This can take a while on a long series.",
  );
  if (!ok) return;
  await runMatch(
    { mode: "series", labels, images, policy: policyBody(), existing: $("match-existing").value, measurements: $("match-measurements").checked },
    `matching ${labels.length} point(s) in series ${key}`,
  );
}

async function reviewMatches(label, names, status) {
  await api("POST", "/api/match/review", { label, images: names, status });
  await reloadState();
}

// Several points at once, e.g. the matches of one epoch: items are {label, image}.
async function reviewItems(items, status) {
  await api("POST", "/api/match/review", { items, status });
  await reloadState();
}

function reviewMatch(label, name, status) {
  return reviewMatches(label, [name], status);
}

// "point": the pending matches of the active point; "epoch": those of all points in the active image.
function reviewMode() {
  return document.querySelector("#review-mode-row input:checked").value === "epoch" && S.scope ? "epoch" : "point";
}

// Pending matches of the active image in the scope's series: {label, image, score, ...}.
function epochEntries() {
  const d = S.scopeData;
  if (!d || d.key !== S.scope) return [];
  const name = activePane().name;
  return d.pending.filter((m) => m.image === name).sort((a, b) => byLabel(a.label, b.label));
}

function doneText(n, status) { return `${n} match${n === 1 ? "" : "es"} ${status}`; }

// Accept or reject the entries selected in the Review list.
async function reviewSelected(status) {
  const keys = [...S.revSel];
  if (!keys.length) return;
  if (reviewMode() === "epoch") {
    const image = activePane().name;
    await reviewItems(keys.map((label) => ({ label, image })), status);
  } else {
    await reviewMatches(S.label, keys, status);
  }
  S.revSel = new Set();
  S.revAnchor = null;
  msg(doneText(keys.length, status), { level: "ok" });
}

// Review list click: plain selects one entry and shows it; Ctrl toggles; Shift selects a range.
// An entry is an image name (by point) or a point label (by epoch).
async function clickReview(e, key) {
  S.focus = "review";
  const epoch = reviewMode() === "epoch";
  const order = reviewEntries().map((e) => e.key);
  if (e.shiftKey && S.revAnchor && order.includes(S.revAnchor)) {
    const a = order.indexOf(S.revAnchor), b = order.indexOf(key);
    S.revSel = new Set(order.slice(Math.min(a, b), Math.max(a, b) + 1));
    renderReview();
    return;
  }
  if (e.ctrlKey || e.metaKey) {
    if (S.revSel.has(key)) S.revSel.delete(key); else S.revSel.add(key);
    S.revAnchor = key;
    renderReview();
    return;
  }
  S.revSel = new Set([key]);
  S.revAnchor = key;
  renderReview();
  if (epoch) await selectPoint(key); else await openImage(key);
}

// Next image (after `name`, wrapping round) with a pending match: of the active point
// (by point) or of any point of the scope's series (by epoch).
function pendingNeighbour(name, delta) {
  const epoch = reviewMode() === "epoch";
  const list = epoch ? S.scopeData.images.map((im) => im.name) : navList();
  const has = epoch
    ? (n) => S.scopeData.pending.some((m) => m.image === n)
    : (n) => { const m = pendingOf()[n]; return m && m.status === "pending" && inScope(n); };
  const i = list.indexOf(name);
  for (let k = 1; k < list.length; k++) {
    const n = list[(((i + delta * k) % list.length) + list.length) % list.length];
    if (has(n)) return n;
  }
  return null;
}

// ------------------------------------------------------- master comparison
// The series master of the image shown in `pane`, or null (not in a series, or none set).
function masterOf(name) {
  const key = seriesOf(name);
  const master = key && S.series[key] ? S.series[key].master : null;
  return master && master !== name ? master : null;
}

// 3x3 inverse (row-major), for mapping target pixels back to the master.
function inverse3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
    B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
    C / det, -(a * h - b * g) / det, (a * e - b * d) / det];
}

// Luminance of an image at scale f, as a flat array.
function lumaOf(img, f) {
  const c = document.createElement("canvas");
  c.width = Math.round(img.naturalWidth * f);
  c.height = Math.round(img.naturalHeight * f);
  const x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(img, 0, 0, c.width, c.height);
  const px = x.getImageData(0, 0, c.width, c.height).data;
  const L = new Float32Array(c.width * c.height);
  for (let i = 0, k = 0; i < L.length; i++, k += 4) L[i] = 0.299 * px[k] + 0.587 * px[k + 1] + 0.114 * px[k + 2];
  let mean = 0;
  for (const v of L) mean += v;
  mean /= L.length;
  let variance = 0;
  for (const v of L) variance += (v - mean) ** 2;
  const std = Math.sqrt(variance / L.length) || 1;
  return { w: c.width, h: c.height, scale: f, L, mean, std };
}

// Difference of `target` from `master`, aligned with the transform (image -> master, full resolution):
// grey where the two look alike, red where the target is brighter than the master, blue where
// darker, in units of each image's own spread (so a change of light does not show as a change).
async function differenceCanvas(target, master, matrix) {
  const MAX_PX = 2000; // computed at this size at most: the overlay is scaled up in the window
  const [ti, mi] = await Promise.all([loadImage(target), loadImage(master)]);
  const scale = (img) => Math.min(1, MAX_PX / Math.max(img.naturalWidth, img.naturalHeight));
  const t = lumaOf(ti, scale(ti)), m = lumaOf(mi, scale(mi));
  const toMaster = matrix || [1, 0, 0, 0, 1, 0, 0, 0, 1]; // the stored transform, image -> master
  const [a, b, c, d, e, f, g, h, i] = toMaster;
  const out = document.createElement("canvas");
  out.width = t.w;
  out.height = t.h;
  const ctx = out.getContext("2d");
  const data = ctx.createImageData(t.w, t.h);
  const px = data.data;
  for (let y = 0; y < t.h; y++) {
    for (let x = 0; x < t.w; x++) {
      const k = y * t.w + x;
      const base = t.L[k];
      // target pixel (full resolution) -> master pixel (full resolution) -> master at its scale
      const X = (x + 0.5) / t.scale, Y = (y + 0.5) / t.scale;
      const den = g * X + h * Y + i;
      const mx = Math.floor(((a * X + b * Y + c) / den) * m.scale);
      const my = Math.floor(((d * X + e * Y + f) / den) * m.scale);
      let r = base, gr = base, bl = base;
      if (mx < 0 || my < 0 || mx >= m.w || my >= m.h) {
        r = gr = bl = base * 0.35; // no master there: dimmed
      } else {
        const dz = (base - t.mean) / t.std - (m.L[my * m.w + mx] - m.mean) / m.std;
        if (Math.abs(dz) > 0.75) {
          const alpha = Math.min(0.9, 0.3 + (Math.abs(dz) - 0.75) / 1.5);
          const [cr, cg, cb] = dz > 0 ? [255, 40, 40] : [60, 120, 255];
          r = base * (1 - alpha) + cr * alpha;
          gr = base * (1 - alpha) + cg * alpha;
          bl = base * (1 - alpha) + cb * alpha;
        }
      }
      const o = k * 4;
      px[o] = r; px[o + 1] = gr; px[o + 2] = bl; px[o + 3] = 255;
    }
  }
  ctx.putImageData(data, 0, 0);
  return { canvas: out, scale: t.scale };
}

// Recomputes the difference of the window's image with its master (the drift from the series).
async function refreshDifference(pane) {
  const name = pane.name;
  const master = masterOf(name);
  if (!master) {
    pane.overlay = null;
    pane.render();
    msg("no master to compare with: set one (Set current image as master)", { level: "warn" });
    return;
  }
  const key = seriesOf(name);
  const detail = await api("GET", "/api/series/" + encodeURIComponent(key));
  const row = detail.images.find((im) => im.name === name);
  const drift = row && row.drift ? row.drift.matrix : null;
  const result = await differenceCanvas(name, master, drift);
  if (!pane.compare || pane.name !== name) return; // turned off, or another image since
  pane.overlay = result.canvas;
  pane.overlayScale = result.scale;
  pane.render();
  if (!drift) msg("no transform fitted for this image: the difference is not aligned", { level: "warn" });
}

// D: the difference with the master, in the active window.
function toggleDifference() {
  const pane = activePane();
  pane.compare = !pane.compare;
  if (!pane.compare) { pane.overlay = null; pane.updateHead(); pane.render(); msg("difference off"); return Promise.resolve(); }
  pane.updateHead();
  return refreshDifference(pane).then(() => msg("image coregistered onto the master: red brighter, blue darker (D: back)", { level: "ok" }));
}

// S: the active window shows the master instead of its image; S again goes back.
function toggleSwap() {
  const pane = activePane();
  if (pane.swapFrom) {
    const back = pane.swapFrom;
    pane.swapFrom = null;
    return openImage(back, true, pane);
  }
  const master = masterOf(pane.name);
  if (!master) { msg("no master to show: set one (Set current image as master)", { level: "warn" }); return Promise.resolve(); }
  const from = pane.name;
  return openImage(master, true, pane).then(() => { pane.swapFrom = from; pane.updateHead(); });
}

// B: the series master in another window, beside the active image (which keeps its window).
function showMasterBeside() {
  const pane = activePane();
  const key = seriesOf(pane.name);
  if (!key) { msg("The active image is not in a series folder (e.g. p2/…)", { level: "warn" }); return Promise.resolve(); }
  const master = S.series[key].master;
  if (!master) { msg(`${key}: set a master first (Set current image as master)`, { level: "warn" }); return Promise.resolve(); }
  if (master === pane.name) { msg("The active image is the master of its series", { level: "warn" }); return Promise.resolve(); }
  if (W.layout < 2) setLayout(2, false);
  const other = PANES[pane.index === 0 ? 1 : 0];
  return openImage(master, false, other).then(() => {
    setActive(pane.index);
    msg(`master ${shortPath(master)} shown beside the active image`, { level: "ok" });
  });
}

// PageUp / PageDown while a review entry is selected: move through the Review list, not the images.
function reviewHasSelection() {
  return S.view === "matching" && S.revSel.size > 0;
}

// Selects the entry after (delta +1) or before the last one clicked in the Review list, and shows it.
function reviewStep(delta) {
  const keys = reviewEntries().map((e) => e.key);
  if (!keys.length) return Promise.resolve();
  const i = keys.indexOf(S.revAnchor);
  const next = keys[(((i < 0 ? (delta > 0 ? -1 : 0) : i) + delta) % keys.length + keys.length) % keys.length];
  return clickReview({}, next);
}

// ] and [: go to the next / previous image with a pending match, without deciding.
function jumpPending(delta) {
  const pane = activePane();
  const epoch = reviewMode() === "epoch";
  if ((!S.label && !epoch) || !pane) return Promise.resolve();
  const next = pendingNeighbour(pane.name, delta);
  if (!next) { msg(epoch ? "No other pending match in this series" : `No other pending match of ${S.label}`, { level: "warn" }); return Promise.resolve(); }
  return openImage(next, true, pane);
}

// Y / X: decide the match of the active point in this image, then (option "go to the
// next one") show the next image still waiting for review.
function reviewActive(status) {
  const pane = activePane();
  const m = pendingOf()[pane.name];
  if (S.revSel.size > 1 || (reviewMode() === "epoch" && S.revSel.size)) return reviewSelected(status);
  if (!S.label || !m || m.status !== "pending") {
    msg("No pending match of the active point in this image", { level: "warn" });
    return Promise.resolve();
  }
  const done = `${S.label} in ${shortPath(pane.name)}: ${status}`;
  return reviewMatch(S.label, pane.name, status).then(async () => {
    const left = pendingEntries().length;
    const next = $("review-advance").checked && reviewMode() === "point" ? pendingNeighbour(pane.name, +1) : null;
    if (next) await openImage(next, true, pane);
    msg(`${done}${left ? ` · ${left} left to review` : " · review of this point finished"}`, { level: "ok" });
  });
}

// All of the active point (by point) or all points of the active image (by epoch).
async function reviewAll(status) {
  if (reviewMode() === "epoch") {
    const items = epochEntries().map((m) => ({ label: m.label, image: m.image }));
    if (items.length) await reviewItems(items, status);
    msg(doneText(items.length, status), { level: "ok" });
    return;
  }
  const names = pendingEntries().map(([n]) => n);
  if (names.length) await reviewMatches(S.label, names, status);
  msg(doneText(names.length, status), { level: "ok" });
}

// Entries of the Review list in its sort order: {key, m, label, image}; key is the image
// (by point) or the point label (by epoch), what a click selects.
function reviewEntries() {
  const epoch = reviewMode() === "epoch";
  const entries = epoch
    ? epochEntries().map((m) => ({ key: m.label, m, label: m.label, image: m.image }))
    : pendingEntries().map(([name, m]) => ({ key: name, m, label: S.label, image: name }));
  const { key, dir } = S.revSort;
  const value = (e) => (key === "score" ? e.m.score : key === "ratio" ? e.m.peak_ratio : null);
  return entries.sort((a, b) => {
    const va = value(a), vb = value(b);
    // no value sorts last, whatever the direction
    if (va == null || vb == null || Number.isNaN(va) || Number.isNaN(vb)) {
      const missing = (va == null || Number.isNaN(va)) - (vb == null || Number.isNaN(vb));
      return missing || byLabel(a.key, b.key);
    }
    return (va - vb || byLabel(a.key, b.key)) * dir;
  });
}

// Pending matches of the active point (in the scope's series), in name order.
function pendingEntries() {
  return Object.entries(pendingOf())
    .filter(([n, m]) => m.status === "pending" && inScope(n))
    .sort(([a], [b]) => byLabel(a, b));
}

function reviewRow(key, m, tooltip) {
  const li = document.createElement("li");
  const text = document.createElement("span");
  text.className = "name";
  text.textContent = key;
  text.title = (m.reason ? `${m.reason}\n` : "") + tooltip;
  const info = document.createElement("span");
  info.className = "tag small";
  info.textContent = `ratio ${fmt(m.peak_ratio, 2)} · score ${fmt(m.score, 2)}`;
  const decide = (label, image, status) => (e) => {
    e.stopPropagation();
    (label === S.label ? reviewMatch(label, image, status) : reviewItems([{ label, image }], status)).catch((err) => msgError(err));
  };
  const ok = document.createElement("button");
  ok.textContent = "✓";
  ok.title = "accept (Y)";
  const no = document.createElement("button");
  no.textContent = "✗";
  no.className = "danger";
  no.title = "reject (X)";
  li.append(text, info, ok, no);
  li.classList.toggle("sel", S.revSel.has(key));
  li.onclick = (e) => clickReview(e, key).catch((err) => msgError(err));
  if (m.reason) li.classList.add("bad");
  return { li, text, ok, no, decide };
}

function renderReview() {
  const list = $("review-list");
  list.replaceChildren();
  const epoch = reviewMode() === "epoch";
  const entries = reviewEntries();
  S.revSel = new Set([...S.revSel].filter((k) => entries.some((e) => e.key === k)));
  $("btn-accept-sel").disabled = $("btn-reject-sel").disabled = !S.revSel.size;
  $("btn-accept-sel").textContent = `Accept ${S.revSel.size || ""} selected`.replace("  ", " ");
  $("btn-reject-sel").textContent = `Reject ${S.revSel.size || ""} selected`.replace("  ", " ");
  const what = epoch ? "this image" : "this point";
  $("btn-accept-all").textContent = `Accept all of ${what}`;
  $("btn-reject-all").textContent = `Reject all of ${what}`;
  const total = S.points.reduce((n, p) => n + (p.pending || 0), 0);
  $("rail-pending").hidden = !total;
  $("rail-pending").textContent = total > 99 ? "99+" : String(total);
  const inSeries = S.scope && S.series[S.scope] ? `, ${S.series[S.scope].pending} in ${S.scope}` : "";
  const reviewText = epoch
    ? `${entries.length} in this image${inSeries}, ${total} in all`
    : S.label
      ? `${entries.length} for ${S.label}${inSeries}, ${total} in all points`
      : `${total} in all points`;
  $("review-count").textContent = S.revSel.size ? `${reviewText} · ${S.revSel.size} selected` : reviewText;
  $("btn-accept-all").disabled = $("btn-reject-all").disabled = !entries.length;
  if (!entries.length) {
    const li = document.createElement("li");
    li.className = "dim";
    li.textContent = epoch ? "no pending matches in this image" : S.label ? `no pending matches for ${S.label}` : "select a point";
    list.append(li);
    renderWorkflowHints();
    return;
  }
  for (const { key, m, label, image } of entries) {
    const row = reviewRow(key, m, epoch ? `${label} in ${image}` : image);
    const chip = seriesChip(seriesOf(image));
    if (chip && !S.scope) row.text.prepend(chip);
    row.ok.onclick = row.decide(label, image, "accepted");
    row.no.onclick = row.decide(label, image, "rejected");
    list.append(row.li);
  }
  renderWorkflowHints();
}

$("btn-show-master").onclick = (e) => { e.currentTarget.blur(); showMaster().catch((err) => msgError(err)); };
$("btn-master").onclick = () => withBusy("btn-master", "Updating…", () => toggleMaster()).catch((err) => msgError(err));
$("btn-match-series").onclick = () => withBusy("btn-match-series", "Tracking…", () => matchScope(false)).catch((err) => msgError(err));
$("btn-match-all").onclick = () => withBusy("btn-match-all", "Tracking…", () => matchScope(true)).catch((err) => msgError(err));
$("scope-select").onchange = (e) => { e.target.blur(); setScope(e.target.value); };
$("review-sort").onchange = (e) => { e.target.blur(); S.revSort.key = e.target.value; renderReview(); };
$("review-dir").onclick = (e) => {
  e.currentTarget.blur();
  S.revSort.dir = -S.revSort.dir;
  e.currentTarget.textContent = S.revSort.dir > 0 ? "↑" : "↓";
  renderReview();
};
$("series-filter").onchange = (e) => { e.target.blur(); renderImages(); };
for (const r of document.querySelectorAll('#review-mode-row input')) r.onchange = () => { r.blur(); S.revSel = new Set(); S.revAnchor = null; renderReview(); };
$("btn-accept-sel").onclick = () => withBusy("btn-accept-sel", "Accepting…", () => reviewSelected("accepted")).catch((err) => msgError(err));
$("btn-reject-sel").onclick = () => withBusy("btn-reject-sel", "Rejecting…", () => reviewSelected("rejected")).catch((err) => msgError(err));
$("btn-accept-all").onclick = () => withBusy("btn-accept-all", "Accepting…", () => reviewAll("accepted")).catch((err) => msgError(err));
$("btn-reject-all").onclick = () => withBusy("btn-reject-all", "Rejecting…", () => reviewAll("rejected")).catch((err) => msgError(err));

// ------------------------------------------------------------- side panel width
// Drag the bar between the side panel and the windows; the width is kept per browser.
const SIDEBAR_KEY = "gcp-collimator.sidebar-width";
const SIDEBAR_DEFAULT = 400;
function setSidebarWidth(px) {
  const w = Math.min(Math.max(px, 240), Math.floor(window.innerWidth * 0.8));
  document.documentElement.style.setProperty("--sidebar-w", `${w}px`);
  return w;
}
try {
  const saved = Number(localStorage.getItem(SIDEBAR_KEY));
  if (saved) setSidebarWidth(saved);
} catch (e) { /* storage unavailable: keep the default */ }
$("resizer").addEventListener("pointerdown", (e) => {
  e.preventDefault();
  const bar = $("resizer");
  bar.setPointerCapture(e.pointerId);
  bar.classList.add("dragging");
  const move = (ev) => setSidebarWidth(ev.clientX);
  const up = (ev) => {
    bar.removeEventListener("pointermove", move);
    bar.removeEventListener("pointerup", up);
    bar.classList.remove("dragging");
    try { localStorage.setItem(SIDEBAR_KEY, String(Math.round($("sidebar").getBoundingClientRect().width))); } catch (err) { /* ignore */ }
  };
  bar.addEventListener("pointermove", move);
  bar.addEventListener("pointerup", up);
});
$("resizer").addEventListener("dblclick", () => {
  document.documentElement.style.removeProperty("--sidebar-w");
  try { localStorage.removeItem(SIDEBAR_KEY); } catch (err) { /* ignore */ }
});

// ------------------------------------------------------------- log panel height
// Drag the bar above the open log panel; the height is kept per browser.
const LOG_KEY = "gcp-collimator.log-height";
function setLogHeight(px) {
  const h = Math.min(Math.max(px, 60), Math.floor(window.innerHeight * 0.7));
  document.documentElement.style.setProperty("--log-h", `${h}px`);
  return h;
}
try {
  const saved = Number(localStorage.getItem(LOG_KEY));
  if (saved) setLogHeight(saved);
} catch (e) { /* storage unavailable: keep the default */ }
$("log-panel").addEventListener("toggle", () => {
  $("log-resizer").hidden = !$("log-panel").open;
  $("btn-log").setAttribute("aria-pressed", String($("log-panel").open));
});
$("btn-log").onclick = (e) => { e.currentTarget.blur(); $("log-panel").open = !$("log-panel").open; };
$("log-resizer").hidden = !$("log-panel").open;
$("log-resizer").addEventListener("pointerdown", (e) => {
  e.preventDefault();
  const bar = $("log-resizer");
  const startY = e.clientY;
  const startH = $("log-lines").getBoundingClientRect().height;
  bar.setPointerCapture(e.pointerId);
  bar.classList.add("dragging");
  const move = (ev) => setLogHeight(startH + startY - ev.clientY);
  const up = () => {
    bar.removeEventListener("pointermove", move);
    bar.removeEventListener("pointerup", up);
    bar.classList.remove("dragging");
    try { localStorage.setItem(LOG_KEY, String(Math.round($("log-lines").getBoundingClientRect().height))); } catch (err) { /* ignore */ }
  };
  bar.addEventListener("pointermove", move);
  bar.addEventListener("pointerup", up);
});
$("log-resizer").addEventListener("dblclick", () => {
  document.documentElement.style.removeProperty("--log-h");
  try { localStorage.removeItem(LOG_KEY); } catch (err) { /* ignore */ }
});

$("project-type").onchange = () => {
  const value = { auto: null, series: true, block: false }[$("project-type").value];
  api("POST", "/api/project/series", { enabled: value }).then(() => reloadState()).catch((err) => msgError(err));
};

// ------------------------------------------------------------------------ log
// The server keeps the log of every process (matching, import, export, ...);
// this panel polls it. The terminal shows the level chosen at start-up; the panel
// filters what it shows (DEBUG to ERROR) without changing the terminal.
const LOG_RANK = { DEBUG: 10, INFO: 20, WARNING: 30, ERROR: 40 };
const LOG_KEEP = 5000; // records kept in the page
const LOG = { after: 0, records: [], counts: { WARNING: 0, ERROR: 0 } };

function logTime(seconds) {
  const d = new Date(seconds * 1000);
  return [d.getHours(), d.getMinutes(), d.getSeconds()].map((n) => String(n).padStart(2, "0")).join(":");
}

function logLine(r) {
  const line = document.createElement("div");
  line.className = `lvl-${r.level}`;
  const name = r.name.replace(/^gcp_collimator\.?/, "") || "app";
  line.textContent = `${logTime(r.time)} ${r.level.padEnd(7)} ${name}: ${r.message}`;
  return line;
}

function renderLog() {
  const box = $("log-lines");
  const floor = LOG_RANK[$("log-level").value];
  box.replaceChildren(...LOG.records.filter((r) => LOG_RANK[r.level] >= floor).map(logLine));
  if ($("log-follow").checked) box.scrollTop = box.scrollHeight;
  updateLogBadge();
}

function updateLogBadge() {
  const { WARNING, ERROR } = LOG.counts;
  const badge = $("log-badge");
  badge.className = ERROR ? "log-badge-error" : WARNING ? "log-badge-warn" : "muted small";
  badge.textContent = ERROR || WARNING ? `⚠ ${WARNING + ERROR}` : "";
  badge.title = `${WARNING} warning(s), ${ERROR} error(s)`;
}

function addLogRecords(records) {
  const box = $("log-lines");
  const floor = LOG_RANK[$("log-level").value];
  for (const r of records) {
    LOG.records.push(r);
    if (r.level in LOG.counts) LOG.counts[r.level] += 1;
    if (LOG_RANK[r.level] >= floor) box.append(logLine(r));
  }
  if (LOG.records.length > LOG_KEEP) {
    LOG.records.splice(0, LOG.records.length - LOG_KEEP);
    renderLog();
    return;
  }
  while (box.childElementCount > LOG_KEEP) box.firstElementChild.remove();
  if ($("log-follow").checked) box.scrollTop = box.scrollHeight;
  updateLogBadge();
}

async function pollLog() {
  try {
    const r = await api("GET", `/api/log?after=${LOG.after}&limit=1000`);
    if (r.last < LOG.after) { // the server was restarted: its ids start again
      LOG.after = 0;
      LOG.records = [];
      renderLog();
      return setTimeout(pollLog, 1500);
    }
    LOG.after = r.last;
    $("log-terminal").textContent = `terminal: ${r.level}`;
    if (r.records.length) addLogRecords(r.records);
  } catch (err) {
    // the server is busy or gone: try again shortly
  }
  setTimeout(pollLog, 1500);
}

$("log-level").onchange = renderLog;
$("log-follow").onchange = renderLog;
$("log-clear").onclick = async () => {
  try {
    await api("POST", "/api/log/clear");
    const r = await api("GET", `/api/log?after=${LOG.after}`);
    LOG.after = r.last;
    LOG.records = [];
    LOG.counts = { WARNING: 0, ERROR: 0 };
    renderLog();
  } catch (err) {
    msgError(err, "clear log");
  }
};
pollLog();
