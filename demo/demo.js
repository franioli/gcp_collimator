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

// ------------------------------------------------------------- CSV import
// Same rules as the server: delimiter sniffed (, ; tab), column names
// case-insensitive, label/image columns with the usual aliases.
const LABEL_KEYS = ["label", "marker_label", "marker_name", "marker", "name", "id"];
const IMAGE_KEYS = ["image_name", "image_label", "image", "photo", "camera"];
function parseTable(text) {
  text = text.replace(/^﻿/, "").trim();
  if (!text) return [];
  const first = text.split(/\r?\n/)[0];
  const delim = [";", "\t", ","].find((d) => first.includes(d)) || ",";
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  const head = lines[0].split(delim).map((h) => h.trim().toLowerCase());
  return lines.slice(1).map((l) => {
    const cells = l.split(delim);
    return Object.fromEntries(head.map((h, i) => [h, (cells[i] || "").trim()]));
  });
}
const pick = (row, keys) => keys.map((k) => row[k]).find((v) => v !== undefined && v !== "") ?? null;
const stem = (n) => n.replace(/\.[^.]+$/, "").split("/").pop();

function importCsv(text, world, observations) {
  const r = { world: 0, imported: 0, kept: 0, skipped: 0, unmatched: [], warnings: [] };
  const rows = parseTable(text);
  if (world) {
    for (const row of rows) {
      const label = pick(row, LABEL_KEYS);
      if (!label || row.x === undefined) { r.warnings.push("a world row without label or X,Y,Z was ignored"); continue; }
      const p = DEMO.points.get(label) || newPoint(label);
      p.world = [Number(row.x), Number(row.y), Number(row.z)];
      DEMO.points.set(label, p);
      r.world++;
    }
  } else {
    for (const row of rows) {
      const image = pick(row, IMAGE_KEYS), label = pick(row, LABEL_KEYS);
      const x = row.x ?? row.u, y = row.y ?? row.v;
      if (!image || !label || x === undefined || y === undefined) { r.warnings.push("an observation row was ignored"); continue; }
      const name = DEMO.images.find((im) => im.name === image || stem(im.name) === stem(image))?.name;
      if (!name) { r.skipped++; r.unmatched.push(image); continue; }
      const p = DEMO.points.get(label) || newPoint(label);
      if (p.observations[name] && !observations.overwrite) { r.kept++; continue; }
      p.observations[name] = { x: Number(x), y: Number(y) };
      DEMO.points.set(label, p);
      r.imported++;
    }
  }
  r.unmatched = [...new Set(r.unmatched)].sort();
  return r;
}

// Same wording as the app's ImportReport.summary()
function summarize(r) {
  const level = r.skipped && !(r.world || r.imported || r.kept) ? "problem" : r.skipped || r.warnings.length ? "note" : "ok";
  const names = (ns) => "e.g. " + ns.slice(0, 4).join(", ") + (ns.length > 4 ? ` and ${ns.length - 4} more` : "");
  let lines;
  if (level === "problem") {
    lines = [`Nothing imported: none of the ${r.skipped} image coordinates belongs to a loaded image (${names(r.unmatched)}). Load the images first, and check that the names match.`];
  } else {
    lines = [`${r.world} world coordinates set, ${r.imported} image coordinates added.`];
    if (r.kept) lines.push(`${r.kept} image coordinates were already in the project and left unchanged (use replace to overwrite them).`);
    if (r.skipped) lines.push(`${r.skipped} image coordinates skipped: their ${r.unmatched.length} images are not loaded (${names(r.unmatched)}).`);
  }
  return { ...r, level, summary: [...lines, ...r.warnings] };
}

function newPoint(label) {
  return { label, world: null, check: false, observations: {} };
}

// ------------------------------------------------------------- orientation
// Port of orientation.py (SIMPLE_PINHOLE) and predict.py (triangulation, world
// prediction, residuals, stats). Not ported: epipolar curves and depth guesses,
// so a point measured in one image only gets no prediction elsewhere.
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
  const status = {};
  for (const im of DEMO.images) {
    const o = point.observations[im.name];
    const measured = o ? [o.x, o.y] : null;
    const st = { measured, residual_px: null, predicted: null, source: null, epipolar: null };
    const uv = xyz && project(im.name, xyz);
    if (uv) {
      if (!measured) { st.predicted = uv; st.source = source; }
      else { st.residual_px = Math.hypot(uv[0] - measured[0], uv[1] - measured[1]); }
    }
    status[im.name] = st;
  }
  return status;
}

// predict.point_stats: reprojection error and world error of a point
function pointStats(point) {
  const stats = { n_images: Object.keys(point.observations).length, reproj_px: null, world_m: null };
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
  if (errs.length) stats.reproj_px = errs.reduce((a, b) => a + b, 0) / errs.length;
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
  { name: "markers-csv", description: "CSV image coordinates: image_name,marker_name,u,v (pycolmap_ba)", can_export: true, can_import: true },
  { name: "world-csv", description: "CSV world coordinates: marker_name,X,Y,Z (pycolmap_ba)", can_export: true, can_import: true },
  { name: "metashape-xml", description: "Metashape markers XML: world + image projections (Import Markers; replaces the chunk's markers)", can_export: true, can_import: false },
  { name: "metashape-txt", description: "Metashape reference text: label X Y Z (Reference pane > Import)", can_export: true, can_import: false },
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
  if (method === "POST" && path === "/api/import/markers") {
    const text = async (k) => { const f = form.get(k); return f && f.name ? await f.text() : null; };
    const world = await text("world"), obs = await text("observations"), other = await text("other");
    if (await text("project")) return fail("project files cannot be imported in the demo (use a CSV)");
    if (other) return fail("other-software formats are not available in the demo (use a CSV)");
    if (!world && !obs) return fail("choose at least one file");
    const overwrite = form.get("overwrite") === "true";
    const total = { world: 0, imported: 0, kept: 0, skipped: 0, unmatched: [], warnings: [] };
    for (const r of [world ? importCsv(world, true, {}) : null, obs ? importCsv(obs, false, { overwrite }) : null].filter(Boolean)) {
      for (const k of ["world", "imported", "kept", "skipped"]) total[k] += r[k];
      total.unmatched.push(...r.unmatched); total.warnings.push(...r.warnings);
    }
    total.unmatched = [...new Set(total.unmatched)].sort();
    return json(summarize(total));
  }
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

function exportFile(format) {
  const points = [...DEMO.points.values()];
  const warnings = [];
  if (format === "markers-csv") {
    const rows = ["image_name,marker_name,u,v"];
    for (const p of points) for (const n of Object.keys(p.observations).sort()) {
      const o = p.observations[n];
      rows.push(`${n},${p.label},${o.x.toFixed(3)},${o.y.toFixed(3)}`);
    }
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

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Buttons that would touch the server's file system or save anything.
window.addEventListener("DOMContentLoaded", () => {
  for (const id of ["btn-open", "btn-images", "btn-reconstruction"]) {
    const b = document.getElementById(id);
    if (b) { b.disabled = true; b.title = "not available in the demo"; }
  }
  // replace the app's export handler (it asks the server) with a browser download
  const old = document.getElementById("btn-export");
  if (old) {
    const btn = old.cloneNode(true);
    old.replaceWith(btn);
    btn.title = "exports are built in your browser and downloaded: nothing is stored";
    btn.onclick = () => {
      const format = document.getElementById("export-format").value;
      try {
        const f = exportFile(format);
        download(f.name, f.text);
        const note = f.warnings.length ? " - " + f.warnings.join(" ") : "";
        document.getElementById("st-msg").textContent = `downloaded ${f.name}${note}`;
      } catch (err) {
        document.getElementById("st-msg").textContent = err.message;
      }
    };
  }
});
