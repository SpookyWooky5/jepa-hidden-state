"""Interactive viewer for one cliff-toy run: a single self-contained HTML file.

    python -m toy.visualize runs/toy/<run>          # writes runs/toy/<run>/viewer.html
    xdg-open runs/toy/<run>/viewer.html

What it shows, for any gust / episode / planner, step by step:
- the executed trajectory and the gust that hit the agent at each step;
- the plan chosen at that step, as the planner's own model imagined it (coloured);
- the same plan rolled out in the true world (grey), so you can see when the model is over-confident;
- the fraction of those futures that end in the pit, imagined vs real.
Two panels share the gust and episode, so you can compare planners under the *same* wind.
Runs made before step logging was added only have trajectories; the viewer still works for them.
"""

import json
import sys
from pathlib import Path

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Cliff toy viewer: __RUN__</title>
<style>
  :root { --fg:#1d1d1f; --muted:#6b6b70; --line:#d9d9de; --bg:#fafafa; }
  * { box-sizing: border-box; }
  body { font: 14px/1.4 system-ui, sans-serif; color: var(--fg); background: var(--bg); margin: 0; padding: 18px 24px; }
  h1 { font-size: 18px; margin: 0 0 2px; }
  .meta { color: var(--muted); font-size: 12px; margin-bottom: 14px; }
  table.summary { border-collapse: collapse; margin-bottom: 14px; font-variant-numeric: tabular-nums; }
  table.summary th, table.summary td { border: 1px solid var(--line); padding: 4px 10px; text-align: center; }
  table.summary th { background: #f0f0f3; font-weight: 600; }
  table.summary td.cell { cursor: pointer; }
  table.summary td.sel { outline: 2px solid #1d1d1f; outline-offset: -2px; }
  .controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 10px; }
  .controls label { color: var(--muted); font-size: 12px; margin-right: 4px; }
  select, button { font: inherit; padding: 3px 8px; }
  #episodes { display: flex; flex-wrap: wrap; gap: 3px; margin-bottom: 12px; max-width: 1240px; }
  #episodes button { width: 34px; padding: 2px 0; font-size: 11px; border: 1px solid var(--line); border-radius: 3px; cursor: pointer; }
  #episodes button.cur { outline: 2px solid #1d1d1f; }
  .panels { display: flex; flex-wrap: wrap; gap: 18px; }
  .panel { background: white; border: 1px solid var(--line); border-radius: 6px; padding: 10px; }
  .panel-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .info { font-size: 12.5px; margin-top: 6px; min-height: 58px; font-variant-numeric: tabular-nums; }
  .info b.success { color: #3a7d44; } .info b.fell { color: #d1495b; } .info b.timeout { color: #8d8d8d; }
  .warn { color: #d1495b; font-weight: 600; }
  .legend { color: var(--muted); font-size: 12px; margin: 8px 0 0; }
  .legend span { display: inline-block; margin-right: 14px; }
  .sw { display: inline-block; width: 18px; height: 3px; vertical-align: middle; margin-right: 4px; }
  input[type=range] { width: 320px; vertical-align: middle; }
  kbd { border: 1px solid var(--line); border-radius: 3px; padding: 0 4px; font-size: 11px; background: white; }
</style>
</head>
<body>
<h1>Cliff toy viewer</h1>
<div class="meta" id="meta"></div>

<table class="summary" id="summary"></table>

<div class="controls">
  <span><label>gust</label><select id="gust"></select></span>
  <span><label>step</label><input type="range" id="step" min="0" max="0" value="0"> <span id="steplabel"></span></span>
  <button id="prev">&#9664;</button><button id="play">play</button><button id="next">&#9654;</button>
  <span><label>speed</label><select id="speed"><option value="900">slow</option><option value="450" selected>normal</option><option value="180">fast</option></select></span>
  <span><label><input type="checkbox" id="showImag" checked> imagined</label></span>
  <span><label><input type="checkbox" id="showReal" checked> real futures</label></span>
  <span class="meta" style="margin:0">keys: <kbd>&larr;</kbd> <kbd>&rarr;</kbd> step, <kbd>space</kbd> play, <kbd>[</kbd> <kbd>]</kbd> episode</span>
</div>
<div id="episodes"></div>

<div class="panels" id="panels"></div>
<div class="legend">
  <span><i class="sw" style="background:#1d1d1f"></i>executed path</span>
  <span><i class="sw" style="background:repeating-linear-gradient(90deg,#d1495b 0 5px,transparent 5px 8px,#2e86ab 8px 13px,transparent 13px 16px)"></i>chosen plan, as the planner's model imagines it (coloured by planner)</span>
  <span><i class="sw" style="background:#9a9aa0"></i>same plan in the true world</span>
  <span>&#8593;&#8595; gust that hit the agent this step</span>
</div>

<script>
const DATA = __DATA__;
const ENV = DATA.env;
const KINDS = ["mse", "oracle_mean", "flow", "oracle", "random"];
const COLORS = {mse:"#d1495b", flow:"#2e86ab", oracle:"#3a7d44", oracle_mean:"#e09f3e", random:"#8d8d8d"};
const LABELS = {mse:"MSE model (LeWM-style)", flow:"flow model, sampled", oracle:"true simulator, sampled",
                oracle_mean:"true mean dynamics", random:"random actions"};
const OUT = {success:"#3a7d44", fell:"#d1495b", timeout:"#8d8d8d"};
const gusts = Object.keys(DATA.results).sort((a, b) => +a - +b);

const state = {gust: gusts.includes("0.6") ? "0.6" : gusts[gusts.length - 1], ep: 0, step: 0,
               kinds: ["mse", "flow"], playing: null};

const inZone = p => p[0] >= ENV.zone_x[0] && p[0] <= ENV.zone_x[1];
const inPit = p => inZone(p) && p[1] < ENV.pit_y;
const pct = x => Math.round(100 * x) + "%";

// ---------- header and summary table ----------
document.getElementById("meta").textContent =
  `run ${DATA.run}  ·  git ${DATA.git}  ·  ${DATA.episodes} episodes per cell  ·  seed ${DATA.seed}`;

function buildSummary() {
  const t = document.getElementById("summary");
  let h = "<tr><th>success rate</th>" + gusts.map(g => `<th>gust ${g}</th>`).join("") + "</tr>";
  for (const k of KINDS) {
    h += `<tr><th style="text-align:left"><span style="color:${COLORS[k]}">&#9632;</span> ${LABELS[k]}</th>`;
    for (const g of gusts) {
      const r = DATA.results[g][k];
      const sel = g === state.gust && state.kinds.includes(k) ? " sel" : "";
      const shade = `rgba(58,125,68,${0.08 + 0.5 * r.success})`;
      h += `<td class="cell${sel}" style="background:${shade}" data-g="${g}" data-k="${k}"
             title="fell ${pct(r.fell)}, timeout ${pct(r.timeout)}">${pct(r.success)}</td>`;
    }
    h += "</tr>";
  }
  t.innerHTML = h;
  t.querySelectorAll("td.cell").forEach(td => td.onclick = () => {
    state.gust = td.dataset.g;
    state.kinds[0] = td.dataset.k;  // a click sets the left panel
    syncControls(); render();
  });
}

// ---------- controls ----------
const gustSel = document.getElementById("gust");
gustSel.innerHTML = gusts.map(g => `<option>${g}</option>`).join("");
gustSel.onchange = () => { state.gust = gustSel.value; state.step = 0; render(); };

const stepIn = document.getElementById("step");
stepIn.oninput = () => { state.step = +stepIn.value; render(); };
document.getElementById("prev").onclick = () => move(-1);
document.getElementById("next").onclick = () => move(1);
document.getElementById("play").onclick = togglePlay;
document.getElementById("showImag").onchange = render;
document.getElementById("showReal").onchange = render;

function episode(kind) { return DATA.results[state.gust][kind].episodes[state.ep]; }
function maxSteps() { return Math.max(...state.kinds.map(k => episode(k).steps)); }
function move(d) { state.step = Math.max(0, Math.min(maxSteps(), state.step + d)); render(); }
function togglePlay() {
  const b = document.getElementById("play");
  if (state.playing) { clearInterval(state.playing); state.playing = null; b.textContent = "play"; return; }
  if (state.step >= maxSteps()) state.step = 0;
  b.textContent = "pause";
  state.playing = setInterval(() => {
    if (state.step >= maxSteps()) { togglePlay(); return; }
    move(1);
  }, +document.getElementById("speed").value);
}
function setEpisode(i) {
  const n = DATA.results[state.gust][state.kinds[0]].episodes.length;
  state.ep = (i + n) % n; state.step = 0; render();
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT") return;
  if (e.key === "ArrowLeft") move(-1);
  else if (e.key === "ArrowRight") move(1);
  else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "[") setEpisode(state.ep - 1);
  else if (e.key === "]") setEpisode(state.ep + 1);
});

function buildEpisodes() {
  const eps = DATA.results[state.gust][state.kinds[0]].episodes;
  const other = DATA.results[state.gust][state.kinds[1]].episodes;
  const box = document.getElementById("episodes");
  box.innerHTML = "";
  eps.forEach((e, i) => {
    const b = document.createElement("button");
    b.textContent = i;
    // Top half: left panel's outcome. Bottom half: right panel's outcome.
    b.style.background = `linear-gradient(${OUT[e.outcome]} 50%, ${OUT[other[i].outcome]} 50%)`;
    b.style.color = "white";
    b.title = `episode ${i}: ${state.kinds[0]} ${e.outcome}, ${state.kinds[1]} ${other[i].outcome}`;
    if (i === state.ep) b.className = "cur";
    b.onclick = () => setEpisode(i);
    box.appendChild(b);
  });
}

function syncControls() { gustSel.value = state.gust; }

// ---------- drawing ----------
const W = 600, H = 250, X0 = ENV.bounds[0], X1 = ENV.bounds[1], Y0 = -2.2, Y1 = 2.8;
const sx = x => (x - X0) / (X1 - X0) * W;
const sy = y => H - (y - Y0) / (Y1 - Y0) * H;

function drawMap(ctx) {
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#e6f0f7";
  ctx.fillRect(sx(ENV.zone_x[0]), 0, sx(ENV.zone_x[1]) - sx(ENV.zone_x[0]), H);
  ctx.fillStyle = "#4a4a4f";
  ctx.fillRect(sx(ENV.zone_x[0]), sy(ENV.pit_y), sx(ENV.zone_x[1]) - sx(ENV.zone_x[0]), H - sy(ENV.pit_y));
  ctx.fillStyle = "white"; ctx.font = "13px system-ui"; ctx.textAlign = "center";
  ctx.fillText("pit", sx((ENV.zone_x[0] + ENV.zone_x[1]) / 2), sy((Y0 + ENV.pit_y) / 2) + 4);
  ctx.fillStyle = "#6b6b70";
  ctx.fillText(`gust zone: y ± ${state.gust}`, sx((ENV.zone_x[0] + ENV.zone_x[1]) / 2), 16);
  // goal radius and start
  ctx.strokeStyle = "#c9a400"; ctx.fillStyle = "rgba(255,215,0,0.35)";
  ctx.beginPath(); ctx.arc(sx(ENV.goal[0]), sy(ENV.goal[1]), ENV.goal_radius / (X1 - X0) * W, 0, 7); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#1d1d1f";
  ctx.beginPath(); ctx.arc(sx(ENV.start[0]), sy(ENV.start[1]), 4, 0, 7); ctx.fill();
  // axis ticks
  ctx.fillStyle = "#9a9aa0"; ctx.font = "10px system-ui";
  for (let x = 0; x <= 10; x += 2) ctx.fillText(x, sx(x), H - 3);
}

function path(ctx, pts, color, width, alpha, dash) {
  ctx.save();
  ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.setLineDash(dash || []);
  ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(sx(p[0]), sy(p[1])) : ctx.moveTo(sx(p[0]), sy(p[1])));
  ctx.stroke();
  ctx.restore();
}

function dot(ctx, p, color, r) {
  ctx.fillStyle = color; ctx.beginPath(); ctx.arc(sx(p[0]), sy(p[1]), r, 0, 7); ctx.fill();
}

function arrow(ctx, p, dy) {
  const x = sx(p[0]) + 12, y0 = sy(p[1]), y1 = y0 - Math.sign(dy) * 22;
  ctx.save(); ctx.strokeStyle = ctx.fillStyle = "#2e86ab"; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x, y1); ctx.lineTo(x - 5, y1 + Math.sign(dy) * 7); ctx.lineTo(x + 5, y1 + Math.sign(dy) * 7); ctx.fill();
  ctx.restore();
}

// Gust that hit the agent between step t and t+1: what moved it beyond its own action.
function gustAt(e, t) {
  if (!e.actions || t >= e.steps) return 0;
  const s = e.traj[t], s1 = e.traj[t + 1], a = e.actions[t];
  if (inPit(s)) return 0;
  const dy = s1[1] - s[1] - a[1];
  return Math.abs(dy) > 0.05 ? dy : 0;
}

const fallFrac = futures => futures.filter(f => f.some(inPit)).length / futures.length;

function drawPanel(i) {
  const kind = state.kinds[i];
  const e = episode(kind);
  const ctx = document.getElementById("cv" + i).getContext("2d");
  const t = Math.min(state.step, e.steps);
  drawMap(ctx);

  const hasLog = !!e.real;
  const showImag = document.getElementById("showImag").checked;
  const showReal = document.getElementById("showReal").checked;
  if (hasLog && t < e.steps) {
    if (showReal) e.real[t].forEach(f => path(ctx, f, "#9a9aa0", 1.2, 0.7));
    if (showImag && e.imagined.length) e.imagined[t].forEach(f => path(ctx, f, COLORS[kind], 2, e.imagined[t].length > 1 ? 0.55 : 0.95, [5, 3]));
  }
  path(ctx, e.traj.slice(0, t + 1), "#1d1d1f", 2.2, 1);
  e.traj.slice(0, t + 1).forEach(p => dot(ctx, p, "#1d1d1f", 2));
  const cur = e.traj[t];
  dot(ctx, cur, t === e.steps ? OUT[e.outcome] : COLORS[kind], 6);
  const g = t > 0 ? gustAt(e, t - 1) : 0;
  if (g) arrow(ctx, cur, g);

  // text
  let html = `step <b>${t}</b> / ${e.steps} · episode outcome <b class="${e.outcome}">${e.outcome}</b><br>`;
  html += `position (${cur[0].toFixed(2)}, ${cur[1].toFixed(2)})`;
  if (t > 0) html += ` · last gust ${g > 0 ? "&#8593; up" : g < 0 ? "&#8595; down" : "none"}`;
  if (hasLog && t < e.steps) {
    const a = e.actions[t];
    html += ` · action (${a[0].toFixed(2)}, ${a[1].toFixed(2)})<br>`;
    const real = fallFrac(e.real[t]);
    if (e.imagined.length) {
      const imag = fallFrac(e.imagined[t]);
      const n = e.imagined[t].length;
      html += `chance this plan falls within ${e.real[t][0].length - 1} steps: model thinks <b>${pct(imag)}</b>`
            + (n === 1 ? " (single prediction)" : ` (${n} samples)`) + `, true world <b>${pct(real)}</b>`;
      if (real - imag >= 0.25) html += ` <span class="warn">over-confident</span>`;
    } else {
      html += `chance this action leads to a fall (true world): <b>${pct(real)}</b>`;
    }
  } else if (!hasLog) {
    html += "<br><i>this run has no per-step planner logs (made before logging was added)</i>";
  }
  document.getElementById("info" + i).innerHTML = html;
}

function buildPanels() {
  const box = document.getElementById("panels");
  box.innerHTML = "";
  state.kinds.forEach((k, i) => {
    const d = document.createElement("div");
    d.className = "panel";
    d.style.setProperty("--c", COLORS[k]);
    d.innerHTML = `<div class="panel-head"><select id="kind${i}">${
        KINDS.map(x => `<option value="${x}" ${x === k ? "selected" : ""}>${LABELS[x]}</option>`).join("")
      }</select><span style="color:${COLORS[k]};font-weight:600" id="rate${i}"></span></div>
      <canvas id="cv${i}" width="${W}" height="${H}"></canvas><div class="info" id="info${i}"></div>`;
    box.appendChild(d);
    d.querySelector("select").onchange = ev => { state.kinds[i] = ev.target.value; render(); };
  });
}

function render() {
  syncControls();
  buildSummary();
  buildEpisodes();
  buildPanels();
  state.step = Math.min(state.step, maxSteps());
  stepIn.max = maxSteps(); stepIn.value = state.step;
  document.getElementById("steplabel").textContent = `${state.step} / ${maxSteps()}`;
  state.kinds.forEach((k, i) => {
    const r = DATA.results[state.gust][k];
    document.getElementById("rate" + i).textContent = `success ${pct(r.success)} · fell ${pct(r.fell)}`;
    drawPanel(i);
  });
}
render();
</script>
</body>
</html>
"""


def build(run_dir: Path) -> Path:
    cfg = json.loads((run_dir / "config.json").read_text())
    results = json.loads((run_dir / "results.json").read_text())
    data = {
        "run": run_dir.name,
        "git": cfg.get("git", "?")[:10],
        "seed": cfg["args"]["seed"],
        "episodes": cfg["args"]["episodes"],
        "env": cfg["env"],
        "results": results,
    }
    out = run_dir / "viewer.html"
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(HTML.replace("__RUN__", run_dir.name).replace("__DATA__", payload))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = build(Path(sys.argv[1]))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
