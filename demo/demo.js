"use strict";
// Static demo: answers the app's /api calls in the browser, from memory.
// Nothing is sent anywhere and nothing is written to storage: reloading resets
// the demo. Loaded only by the demo build (see build_demo.py).

// Preferences (layout, link mode) are not written either, so nothing persists.
Storage.prototype.setItem = function () {};

const nativeFetch = window.fetch.bind(window); // before it is replaced below
// Starting points (the GCPs) from demo/collimation.json, set by demo_points.js.
const DEMO = {
  points: new Map(Object.entries(window.DEMO_POINTS || {}).map(([label, p]) => [label, {
    label, world: p.world || null, check: !!p.check, observations: p.observations || {},
  }])),
  crs: null,
  images: window.DEMO_IMAGES || [],
};
const json = (data, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
const fail = (message, status = 400) => json({ error: message }, status);
const dec = (s) => decodeURIComponent(s);

const stem = (n) => n.replace(/\.[^.]+$/, "").split("/").pop();

function newPoint(label) {
  return { label, world: null, check: false, observations: {} };
}

// ------------------------------------------------------------- orientation
// Port of orientation.py (SIMPLE_PINHOLE) and predict.py (triangulation, world
// prediction, residuals, stats, epipolar lines for a point measured in one image).
const RECON = window.DEMO_RECON || null; // from build_demo.py --reconstruction
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm3 = (a) => Math.sqrt(dot(a, a));

function project(name, X) {
  const p = RECON && RECON.images[name];
  if (!p) return null;
  const R = p.R, t = p.t;
  const x = R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0];
  const y = R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1];
  const z = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
  if (z <= 0) return null;
  const u = p.fx * (x / z) + p.cx, v = p.fy * (y / z) + p.cy;
  return u >= 0 && v >= 0 && u < p.w && v < p.h ? [u, v] : null;
}

function ray(name, uv) {
  const p = RECON && RECON.images[name];
  if (!p) return null;
  const dc = [(uv[0] - p.cx) / p.fx, (uv[1] - p.cy) / p.fy, 1];
  const R = p.R; // direction = R^T dc
  const d = [
    R[0] * dc[0] + R[3] * dc[1] + R[6] * dc[2],
    R[1] * dc[0] + R[4] * dc[1] + R[7] * dc[2],
    R[2] * dc[0] + R[5] * dc[1] + R[8] * dc[2],
  ];
  const n = norm3(d);
  return { c: p.c, d: [d[0] / n, d[1] / n, d[2] / n] };
}

// Least-squares point nearest to several rays (predict.triangulate_rays).
function triangulate(rays) {
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
  for (const { c, d } of rays) {
    const P = [[1 - d[0] * d[0], -d[0] * d[1], -d[0] * d[2]],
      [-d[1] * d[0], 1 - d[1] * d[1], -d[1] * d[2]],
      [-d[2] * d[0], -d[2] * d[1], 1 - d[2] * d[2]]];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) A[i][j] += P[i][j];
      b[i] += P[i][0] * c[0] + P[i][1] * c[1] + P[i][2] * c[2];
    }
  }
  const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
    - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
    + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  if (Math.abs(det) < 1e-12) return null; // rays parallel: no intersection
  const cof = (i, j) => { const r = [0, 1, 2].filter((k) => k !== i), c = [0, 1, 2].filter((k) => k !== j);
    return ((i + j) % 2 ? -1 : 1) * (A[r[0]][c[0]] * A[r[1]][c[1]] - A[r[0]][c[1]] * A[r[1]][c[0]]); };
  const x = [0, 0, 0];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) x[i] += cof(j, i) * b[j] / det; // inverse via cofactors
  return x;
}

// orientation.depth_hint: median distance of the 15 tie points nearest to uv
function depthHint(name, uv) {
  const tie = RECON.images[name].tie;
  if (!tie || !tie.length) return null;
  const d = tie.map((t) => [Math.hypot(t[0] - uv[0], t[1] - uv[1]), t[2]]).sort((a, b) => a[0] - b[0]);
  const m = d.slice(0, 15).map((t) => t[1]).sort((a, b) => a - b);
  return m.length % 2 ? m[(m.length - 1) / 2] : (m[m.length / 2 - 1] + m[m.length / 2]) / 2;
}

// predict.epipolar_samples + polylines: image of the ray segment in `target`
function epipolar(target, ray0, range) {
  const MAX_GAP = 20, MAX_SPLITS = 12, MAX_SAMPLES = 6000, N = 64;
  const at = (d) => project(target, [0, 1, 2].map((i) => ray0.c[i] + d * ray0.d[i]));
  let s = [];
  for (let i = 0; i < N; i++) {
    const d = range[0] * Math.pow(range[1] / range[0], i / (N - 1));
    s.push([d, at(d)]);
  }
  for (let k = 0; k < MAX_SPLITS; k++) {
    const out = [s[0]];
    for (let i = 1; i < s.length; i++) {
      const [d0, u0] = s[i - 1], [d1, u1] = s[i];
      const split = (!u0) !== (!u1) || (u0 && u1 && Math.hypot(u0[0] - u1[0], u0[1] - u1[1]) > MAX_GAP);
      if (split && d1 / d0 > 1 + 1e-6 && s.length < MAX_SAMPLES) {
        const mid = Math.sqrt(d0 * d1);
        out.push([mid, at(mid)]);
      }
      out.push(s[i]);
    }
    if (out.length === s.length) break;
    s = out;
  }
  const lines = [];
  let cur = [];
  for (const [, uv] of s) {
    if (!uv) { if (cur.length > 1) lines.push(cur); cur = []; } else cur.push(uv);
  }
  if (cur.length > 1) lines.push(cur);
  return lines;
}

function rayObservations(point) {
  const out = {};
  for (const [name, o] of Object.entries(point.observations)) {
    const r = ray(name, [o.x, o.y]);
    if (r) out[name] = r;
  }
  return out;
}

// predict.predict_point: a status per image (measured, predicted, residual)
function predictPoint(point) {
  const rays = rayObservations(point);
  const useWorld = !!(RECON && RECON.georeferenced);
  let xyz = null, source = null;
  const rs = Object.values(rays);
  if (rs.length >= 2) { xyz = triangulate(rs); source = "triangulated"; }
  if (!xyz && useWorld && point.world) { xyz = point.world; source = "world"; }
  const names = Object.keys(rays);
  const single = names.length === 1 ? names[0] : null;
  if (!xyz && single) { // one measurement: the ray at the depth of nearby tie points (a guess)
    const o = point.observations[single], h = depthHint(single, [o.x, o.y]);
    if (h != null) { xyz = [0, 1, 2].map((i) => rays[single].c[i] + h * rays[single].d[i]); source = "depth"; }
  }
  const range = single && RECON.images[single].range;
  const status = {};
  for (const im of DEMO.images) {
    const o = point.observations[im.name];
    const measured = o ? [o.x, o.y] : null;
    const st = { measured, residual_px: null, predicted: null, source: null, epipolar: null };
    const uv = xyz && project(im.name, xyz);
    if (uv) {
      if (!measured) { st.predicted = uv; st.source = source; }
      else if (source !== "depth") { st.residual_px = Math.hypot(uv[0] - measured[0], uv[1] - measured[1]); }
    }
    if (single && range && !measured && RECON.images[im.name]) {
      const lines = epipolar(im.name, rays[single], range);
      if (lines.length) st.epipolar = lines;
    }
    status[im.name] = st;
  }
  return status;
}

// predict.point_stats: reprojection error, intersection angle and world error of a point
const MIN_INTERSECTION_DEG = 10;
function pointStats(point) {
  const stats = { n_images: Object.keys(point.observations).length, reproj_px: null, rms_px: null,
    max_px: null, angle_deg: null, low_angle: false, world_m: null };
  const rays = rayObservations(point);
  const rs = Object.values(rays);
  if (rs.length < 2) return stats;
  const xyz = triangulate(rs);
  if (!xyz) return stats;
  const errs = [];
  for (const name of Object.keys(rays)) {
    const uv = project(name, xyz);
    if (uv) { const o = point.observations[name]; errs.push(Math.hypot(uv[0] - o.x, uv[1] - o.y)); }
  }
  if (errs.length) {
    stats.reproj_px = errs.reduce((a, b) => a + b, 0) / errs.length;
    stats.rms_px = Math.sqrt(errs.reduce((a, b) => a + b * b, 0) / errs.length);
    stats.max_px = Math.max(...errs);
  }
  // largest angle at the point between the directions to two cameras (predict.intersection_angle)
  const v = rs.map(({ c }) => { const d = sub3(c, xyz), n = norm3(d); return [d[0] / n, d[1] / n, d[2] / n]; });
  let minCos = 1;
  for (let i = 0; i < v.length; i++) for (let j = i + 1; j < v.length; j++) minCos = Math.min(minCos, dot(v[i], v[j]));
  stats.angle_deg = Math.acos(Math.max(-1, Math.min(1, minCos))) * 180 / Math.PI;
  stats.low_angle = stats.angle_deg < MIN_INTERSECTION_DEG;
  if (RECON && RECON.georeferenced && point.world) stats.world_m = norm3(sub3(xyz, point.world));
  return stats;
}

function group(check) {
  const pts = [...DEMO.points.values()].filter((p) => p.check === check);
  const stats = pts.map(pointStats);
  const reproj = stats.map((s) => s.reproj_px).filter((v) => v != null);
  const world = stats.map((s) => s.world_m).filter((v) => v != null);
  return {
    n_points: pts.length,
    n_reproj: reproj.length,
    reproj_px: reproj.length ? reproj.reduce((a, b) => a + b, 0) / reproj.length : null,
    n_world: world.length,
    world_rms_m: world.length ? Math.sqrt(world.reduce((a, b) => a + b * b, 0) / world.length) : null,
    world_max_m: world.length ? Math.max(...world) : null,
    n_low_angle: stats.filter((st) => st.low_angle).length,
  };
}

function state() {
  const points = [...DEMO.points.values()].map((p) => ({
    label: p.label,
    world: p.world,
    check: p.check,
    observations: p.observations,
    stats: pointStats(p),
  }));
  return {
    images: DEMO.images,
    points,
    summary: { control: group(false), check: group(true) },
    oriented: DEMO.images.some((im) => im.oriented),
    sources: {
      image_dir: "demo images (downscaled, subset)",
      reconstruction: RECON ? "sparse_georef (demo, world frame)" : null,
      georeferenced: !!(RECON && RECON.georeferenced),
    },
    project_path: "demo: nothing is saved",
    crs: DEMO.crs,
    native_dialog: false,
  };
}

function detail(label) {
  const p = DEMO.points.get(label);
  if (!p) return null;
  return { label, world: p.world, check: p.check, status: predictPoint(p) };
}

// ------------------------------------------------------------- routes
const DEMO_FORMATS = [
  { name: "markers-csv", label: "Image coordinates (CSV)", coords: "image", software: "gcp-collimator", filename: "{stem}_markers.csv", extension: ".csv", needs_crs: false,
    description: "Image coordinates: image_name, marker_name, u, v, the pycolmap_ba layout",
    options: [{ name: "sort", label: "Sort by", choices: [["image", "image, then marker"], ["marker", "marker, then image"]], default: "image", kind: "choice", help: "" }],
    can_export: true, can_import: false },
  { name: "world-csv", label: "World coordinates (CSV)", coords: "world", software: "gcp-collimator", filename: "{stem}_world.csv", extension: ".csv", needs_crs: false,
    description: "World coordinates: marker_name, X, Y, Z (pycolmap_ba)", options: [], can_export: true, can_import: false },
  { name: "metashape-xml", label: "Markers XML (image + world)", coords: "image and world", software: "Metashape", filename: "{stem}_metashape_markers.xml", extension: ".xml", needs_crs: true,
    description: "Image and world coordinates in one file: Metashape Import Markers (replaces the chunk's markers)", options: [], can_export: true, can_import: false },
  { name: "metashape-txt", label: "Reference text (world only)", coords: "world", software: "Metashape", filename: "{stem}_metashape_reference.txt", extension: ".txt", needs_crs: false,
    description: "World coordinates only: Metashape Reference pane > Import", options: [], can_export: true, can_import: false },
];

async function route(method, url, body, form) {
  const u = new URL(url, location.href);
  const path = u.pathname;
  let m;
  if (method === "GET" && path === "/api/state") return json(state());
  if (method === "GET" && path === "/api/formats") return json(DEMO_FORMATS);
  if (method === "PUT" && path === "/api/crs") { DEMO.crs = (body.crs || "").trim() || null; return json({ crs: DEMO.crs }); }
  if (method === "POST" && path === "/api/points") {
    const label = String(body.label || "").trim();
    if (!label) return fail("empty label");
    const p = DEMO.points.get(label) || newPoint(label);
    if (body.world) p.world = body.world.map(Number);
    DEMO.points.set(label, p);
    return json(detail(label));
  }
  if (method === "POST" && path === "/api/points/delete") {
    let removed = 0;
    for (const l of body.labels) removed += DEMO.points.delete(l) ? 1 : 0;
    return json({ removed });
  }
  if (method === "POST" && path === "/api/import/markers") return fail("imports are disabled in the demo", 403);
  if (path.startsWith("/api/points/")) {
    const parts = path.split("/").slice(3).map(dec);
    const label = parts[0];
    const p = DEMO.points.get(label);
    if (!p) return fail("no such point", 404);
    if (method === "GET" && parts.length === 1) return json(detail(label));
    if (method === "PATCH" && parts.length === 1) { p.check = !!body.check; return json(detail(label)); }
    if (method === "DELETE" && parts.length === 1) { DEMO.points.delete(label); return json({ ok: true }); }
    if (parts[1] === "observations" && parts.length >= 3) {
      const name = parts.slice(2).join("/");
      if (method === "PUT") { p.observations[name] = { x: Number(body.x), y: Number(body.y) }; return json(detail(label)); }
      if (method === "DELETE") { delete p.observations[name]; return json(detail(label)); }
    }
  }
  if (method === "POST" && path === "/api/correspond") return json({ xy: null });
  return fail("not available in the demo: " + method + " " + path, 404);
}

window.fetch = async function (input, init = {}) {
  const url = typeof input === "string" ? input : input.url;
  if (!new URL(url, location.href).pathname.startsWith("/api/")) return nativeFetch(input, init);
  const method = (init.method || "GET").toUpperCase();
  let body = null, form = null;
  if (init.body instanceof FormData) form = init.body;
  else if (init.body) body = JSON.parse(init.body);
  try {
    return await route(method, url, body, form);
  } catch (err) {
    return fail(String(err.message || err), 500);
  }
};

// ------------------------------------------------------------- export
// The same files the server writes (interop/*.py), built in the browser and
// handed to the user as a download: nothing is stored by the demo.
const FILE_STEM = "demo_collimation";
const WKT = /^\s*(PROJCS|GEOGCS|GEOCCS|COMPD_CS|LOCAL_CS|PROJCRS|GEOGCRS|COMPOUNDCRS|ENGCRS|GEODCRS|BOUNDCRS)\s*\[/;
const num = (v) => String(v); // repr-like: shortest round-trip

function exportFile(format, options = {}) {
  const points = [...DEMO.points.values()];
  const warnings = [];
  if (format === "markers-csv") {
    const rows = ["image_name,marker_name,u,v"];
    const items = [];
    for (const p of points) for (const n of Object.keys(p.observations)) items.push([n, p.label, p.observations[n]]);
    const byImage = (options.sort || "image") === "image";
    const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
    items.sort((a, b) => (byImage ? cmp(a[0], b[0]) || cmp(a[1], b[1]) : cmp(a[1], b[1]) || cmp(a[0], b[0])));
    for (const [n, label, o] of items) rows.push(`${n},${label},${o.x.toFixed(3)},${o.y.toFixed(3)}`);
    return { name: `${FILE_STEM}_markers.csv`, text: rows.join("\n") + "\n", warnings };
  }
  if (format === "world-csv") {
    const rows = ["marker_name,X,Y,Z"];
    for (const p of points) if (p.world) rows.push(`${p.label},${p.world.map(num).join(",")}`);
    return { name: `${FILE_STEM}_world.csv`, text: rows.join("\n") + "\n", warnings };
  }
  if (format === "metashape-txt") {
    const rows = ["# label\tX\tY\tZ"];
    for (const p of points) if (p.world) rows.push([p.label, ...p.world.map(num)].join("\t"));
    return { name: `${FILE_STEM}_metashape_reference.txt`, text: rows.join("\n") + "\n", warnings };
  }
  if (format === "metashape-xml") {
    const names = [...new Set(points.flatMap((p) => Object.keys(p.observations)))].sort();
    const labels = new Map();
    for (const n of names) {
      const l = stem(n);
      if ([...labels.values()].includes(l)) throw new Error(`several images share the label ${l}`);
      labels.set(n, l);
    }
    const size = (n) => { const im = DEMO.images.find((x) => x.name === n); return im ? [im.width, im.height] : null; };
    const sizes = [...new Set(names.map((n) => size(n) && size(n).join("x")).filter(Boolean))];
    const sensorOf = (n) => sizes.indexOf(size(n).join("x"));
    const camId = new Map(names.map((n, i) => [n, i]));
    const x = [];
    x.push('<?xml version="1.0" encoding="UTF-8"?>', '<document version="1.2.0">', '  <chunk label="Chunk 1" enabled="true">');
    x.push("    <sensors>");
    sizes.forEach((s, i) => { const [w, h] = s.split("x"); x.push(`      <sensor id="${i}" label="gcp-collimator ${s}" type="frame">`, `        <resolution width="${w}" height="${h}"/>`, "      </sensor>"); });
    x.push("    </sensors>", "    <cameras>");
    for (const n of names) x.push(`      <camera id="${camId.get(n)}" sensor_id="${sensorOf(n)}" label="${labels.get(n)}"/>`);
    x.push("    </cameras>", "    <markers>");
    points.forEach((p, i) => {
      x.push(`      <marker id="${i}" label="${p.label}">`);
      if (p.world) x.push(`        <reference x="${num(p.world[0])}" y="${num(p.world[1])}" z="${num(p.world[2])}" enabled="${p.check ? "false" : "true"}"/>`);
      x.push("      </marker>");
    });
    x.push("    </markers>");
    if (DEMO.crs && WKT.test(DEMO.crs)) x.push(`    <reference>${DEMO.crs.trim()}</reference>`);
    else if (DEMO.crs) warnings.push(`CRS "${DEMO.crs}" is not WKT and was not written: Metashape will reset the chunk CRS to Local on import`);
    x.push('    <frames>', '      <frame id="0">', "        <markers>");
    points.forEach((p, i) => {
      x.push(`          <marker marker_id="${i}">`);
      for (const n of Object.keys(p.observations).sort()) {
        const o = p.observations[n];
        x.push(`            <location camera_id="${camId.get(n)}" pinned="true" x="${o.x.toFixed(5)}" y="${o.y.toFixed(5)}"/>`);
      }
      x.push("          </marker>");
    });
    x.push("        </markers>", "      </frame>", "    </frames>", "  </chunk>", "</document>");
    return { name: `${FILE_STEM}_metashape_markers.xml`, text: x.join("\n") + "\n", warnings };
  }
  throw new Error("unknown format " + format);
}
window.demoExport = exportFile; // for the browser tests

// report.report_csv: one row per point, a blank line, then the control / check summary.
function reportFile() {
  const fix = (v, d) => (v == null ? "" : v.toFixed(d));
  const points = [...DEMO.points.values()];
  const rows = ["label,role,n_images,reproj_mean_px,reproj_rms_px,reproj_max_px,intersection_angle_deg,world_error_m,flags"];
  for (const p of points) {
    const s = pointStats(p);
    const flags = [];
    if (s.low_angle) flags.push("low intersection angle");
    if (s.max_px != null && s.max_px > 3) flags.push("max residual above 3 px");
    rows.push([p.label, p.check ? "check" : "control", s.n_images, fix(s.reproj_px, 3), fix(s.rms_px, 3),
      fix(s.max_px, 3), fix(s.angle_deg, 1), fix(s.world_m, 4), flags.join("; ")].join(","));
  }
  rows.push("", "group,n_points,n_reproj,reproj_mean_px,n_world,world_rms_m,world_max_m,n_low_angle");
  for (const role of ["control", "check"]) {
    const g = group(role === "check");
    rows.push([role, g.n_points, g.n_reproj, fix(g.reproj_px, 3), g.n_world, fix(g.world_rms_m, 4),
      fix(g.world_max_m, 4), g.n_low_angle].join(","));
  }
  return { name: `${FILE_STEM}_report.csv`, text: rows.join("\n") + "\n" };
}

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Buttons that would touch the server's file system or save anything.
window.addEventListener("DOMContentLoaded", () => {
  // keep the fixed banner (it wraps on narrow windows) from covering the app
  const banner = document.getElementById("demo-banner");
  for (const id of ["match-section", "review-section"]) { const el = document.getElementById(id); if (el) el.hidden = true; }
  const start = document.querySelector('#dlg-help [data-panel="start"]');
  if (start) start.insertAdjacentHTML("afterbegin", '<p class="tip"><b>In this demo</b> the images and the reconstruction are already loaded and importing is disabled: skip steps 1 and 2, add a new point, collimate it, then export.</p>');
  const fit = () => { if (banner) document.body.style.paddingTop = banner.offsetHeight + "px"; };
  fit();
  window.addEventListener("resize", fit);
  for (const id of ["btn-open", "btn-images", "btn-reconstruction", "btn-markers"]) {
    const b = document.getElementById(id);
    if (b) { b.disabled = true; b.title = "not available in the demo: the images and the reconstruction are already loaded, and imports are disabled"; }
  }
  // the report is built here too: the app's link would point at /api/report.csv of the site root
  const report = document.getElementById("btn-report");
  if (report) {
    const btn = report.cloneNode(true);
    report.replaceWith(btn);
    btn.onclick = () => { const f = reportFile(); download(f.name, f.text); document.getElementById("st-msg").textContent = `downloaded ${f.name}`; };
  }
  // the app's export buttons (one per format, drawn by the app) ask the server: build the file
  // here instead and download it. A capture listener runs before the button's own handler.
  const blocks = document.getElementById("export-blocks");
  if (blocks) blocks.addEventListener("click", (e) => {
    const btn = e.target.closest(".export-btn");
    if (!btn) return;
    e.stopPropagation();
    const f0 = FORMATS.find((x) => x.name === btn.dataset.format); // the app's list and choices
    const options = Object.fromEntries(((f0 && f0.options) || []).map((o) => [o.name, exportChoices[optionKey(f0, o)] ?? o.default]));
    try {
      const f = exportFile(btn.dataset.format, options);
      download(f.name, f.text);
      const note = f.warnings.length ? " - " + f.warnings.join(" ") : "";
      document.getElementById("st-msg").textContent = `downloaded ${f.name}${note}`;
    } catch (err) {
      document.getElementById("st-msg").textContent = err.message;
    }
  }, true);
});
