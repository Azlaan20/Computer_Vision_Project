"use strict";
const $ = (id) => document.getElementById(id);
const BONES = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17]];
const GESTURES = ["one finger", "two fingers", "open hand", "fist"];
const still = matchMedia("(prefers-reduced-motion: reduce)");
let data, current, t = 0, playing = false, last = 0;

const name = (c) => `${c.disturbed ? "Disturbed" : "Calm"}, ${c.rank}`;
const colour = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const shown = (label) => (GESTURES.includes(label) ? label : null);

function setPlaying(on) {
  playing = on;
  $("play").textContent = on ? "Pause" : "Play";
  if (on) { last = performance.now(); requestAnimationFrame(step); }
}

function choose(i) {
  current = data.clips[i];
  t = 0;
  document.querySelectorAll("#cases button").forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
  $("origin").textContent = (current.disturbed
    ? "Real photos, simulated movement, with short bursts of darkness, blur or a covered image. "
    : "Real photos, simulated movement. ") + "No gesture, gesture A, gesture B, no gesture.";
  draw();
}

function draw() {
  const k = Math.min(Math.floor(t * data.fps), current.frames.length - 1);
  const [label, confidence, reason] = current.plain[k], [stable, state] = current.stable[k];
  $("position").value = k;
  $("truth").textContent = current.truth[k] ?? "none";
  $("plain").textContent = label;
  $("confidence").textContent = shown(label) || label === "unknown" ? confidence.toFixed(2) : reason || "–";
  $("stable").textContent = stable;
  $("state").textContent = state;

  const c = $("plot"), ratio = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight, g = c.getContext("2d");
  c.width = W * ratio; c.height = H * ratio;
  g.scale(ratio, ratio);
  g.clearRect(0, 0, W, H);
  const h = H - 130, w = (h * data.size[0]) / data.size[1], x0 = (W - w) / 2, p = current.frames[k].p;
  g.strokeStyle = colour("--line");
  g.strokeRect(x0, 8, w, h);
  g.font = "14px system-ui, sans-serif";
  if (p) {
    const at = (i) => [x0 + (p[3 * i] / 1000) * w, 8 + (p[3 * i + 1] / 1000) * h];
    g.save(); g.beginPath(); g.rect(x0, 8, w, h); g.clip();
    g.strokeStyle = colour("--ink"); g.lineWidth = 2;
    for (const b of BONES) { g.beginPath(); b.forEach((i, n) => (n ? g.lineTo(...at(i)) : g.moveTo(...at(i)))); g.stroke(); }
    g.fillStyle = colour("--hit");
    for (let i = 0; i < 21; i++) { g.beginPath(); g.arc(...at(i), 3.5, 0, 7); g.fill(); }
    g.restore();
  } else {
    g.fillStyle = colour("--muted"); g.textAlign = "center";
    g.fillText("no hand found", W / 2, 8 + h / 2); g.textAlign = "left";
  }

  const n = current.frames.length, left = 92, bw = (W - left - 8) / n;
  const rows = [["truth", current.truth], ["single frame", current.plain.map((x) => shown(x[0]))], ["stabilised", current.stable.map((x) => shown(x[0]))]];
  rows.forEach(([title, values], r) => {
    const y = H - 104 + r * 32;
    g.fillStyle = colour("--muted"); g.fillText(title, 0, y + 15);
    values.forEach((v, i) => {
      g.fillStyle = colour(v === null ? "--line" : r === 0 || v === current.truth[i] ? "--hit" : "--bad");
      g.fillRect(left + i * bw, y, bw + 0.5, 20);
    });
    if (r === 0) for (const [i, v] of values.entries()) if (v && v !== values[i - 1]) {
      g.fillStyle = colour("--bg"); g.fillText(v, left + i * bw + 6, y + 15, 45 * bw - 10);
    }
  });
  g.strokeStyle = colour("--ink"); g.lineWidth = 2;
  g.beginPath(); g.moveTo(left + (k + 0.5) * bw, H - 110); g.lineTo(left + (k + 0.5) * bw, H - 14); g.stroke();
}

function step(now) {
  if (!playing) return;
  t += ((now - last) / 1000) * Number($("speed").value);
  last = now;
  if (t * data.fps >= current.frames.length) t = 0;
  draw();
  requestAnimationFrame(step);
}

async function start() {
  data = await (await fetch("data.json")).json();
  data.clips.forEach((c, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = name(c);
    b.addEventListener("click", () => choose(i));
    $("cases").append(b);
    const row = $("table").tBodies[0].insertRow(), s = c.score, share = (x) => `${Math.round((100 * x.right) / x.gesture_frames)} %`;
    [name(c), share(s.single_frame), share(s.stabilised), s.single_frame.changes, s.stabilised.changes].forEach((v) => (row.insertCell().textContent = v));
  });
  $("play").addEventListener("click", () => setPlaying(!playing));
  $("position").addEventListener("input", (e) => { setPlaying(false); t = (Number(e.target.value) + 0.01) / data.fps; draw(); });
  addEventListener("resize", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  choose(0);
  setPlaying(!still.matches);
}

start().catch(() => { $("origin").textContent = "The data could not be loaded."; });
