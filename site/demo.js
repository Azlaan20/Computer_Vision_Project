"use strict";
const $ = (id) => document.getElementById(id);
const BONES = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17]];
const GESTURES = ["one finger", "two fingers", "open hand", "fist"];
const still = matchMedia("(prefers-reduced-motion: reduce)");
let data, current, t = 0, playing = false, last = 0;

const name = (c) => (c.real ? `Video: ${c.sign}` : `${c.disturbed ? "Disturbed" : "Calm"}, ${c.rank}`);
const fps = () => current.fps ?? data.fps;
// Outside the labelled part of a video the hand is still moving, nothing is scored there
const inside = (i) => !current.held || (i >= current.held[0] && i < current.held[1]);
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
  $("position").max = current.frames.length - 1;
  document.querySelectorAll("#cases button").forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
  $("origin").textContent = current.real
    ? `Recorded video, real movement of one person. The pale parts of the bars are outside the labelled gesture and are not scored.${current.truth[0] ? "" : " This sign is none of the four gestures, so nothing should be named."}`
    : (current.disturbed
    ? "Real photos, simulated movement, with short bursts of darkness, blur or a covered image. "
    : "Real photos, simulated movement. ") + "No gesture, gesture A, gesture B, no gesture.";
  draw();
}

function hand(g, at, box, line, dot) {
  g.save(); g.beginPath(); g.rect(...box); g.clip();
  g.strokeStyle = colour("--ink"); g.lineWidth = line;
  for (const b of BONES) { g.beginPath(); b.forEach((i, n) => (n ? g.lineTo(...at(i)) : g.moveTo(...at(i)))); g.stroke(); }
  g.fillStyle = colour("--hit");
  for (let i = 0; i < 21; i++) { g.beginPath(); g.arc(...at(i), dot, 0, 7); g.fill(); }
  g.restore();
}

function draw() {
  const k = Math.min(Math.floor(t * fps()), current.frames.length - 1), size = current.size ?? data.size;
  const [label, confidence, reason] = current.plain[k], [stable, state] = current.stable[k];
  $("position").value = k;
  $("truth").textContent = current.real ? (inside(k) ? current.sign : "hand is moving") : current.truth[k] ?? "none";
  $("plain").textContent = label;
  $("confidence").textContent = shown(label) || label === "unknown" ? confidence.toFixed(2) : reason || "–";
  $("stable").textContent = stable;
  $("state").textContent = state;

  const c = $("plot"), ratio = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight, g = c.getContext("2d");
  c.width = W * ratio; c.height = H * ratio;
  g.scale(ratio, ratio);
  g.clearRect(0, 0, W, H);
  // left: the whole image, right: the hand enlarged
  const h = H - 130, w = (h * size[0]) / size[1], gap = 24, side = Math.min(h, W - w - gap), p = current.frames[k].p;
  const x0 = (W - w - gap - side) / 2, x1 = x0 + w + gap;
  g.strokeStyle = colour("--line");
  g.strokeRect(x0, 8, w, h);
  g.strokeRect(x1, 8, side, h);
  g.font = "14px system-ui, sans-serif";
  if (p) {
    const px = (i) => [(p[3 * i] / 1000) * w, (p[3 * i + 1] / 1000) * h];
    const all = Array.from({ length: 21 }, (_, i) => px(i)), xs = all.map((q) => q[0]), ys = all.map((q) => q[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const zoom = (0.8 * side) / Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1);
    hand(g, (i) => [x0 + px(i)[0], 8 + px(i)[1]], [x0, 8, w, h], 1, 1.2);
    hand(g, (i) => [x1 + side / 2 + zoom * (px(i)[0] - cx), 8 + h / 2 + zoom * (px(i)[1] - cy)], [x1, 8, side, h], 2.5, 4);
  } else {
    g.fillStyle = colour("--muted"); g.textAlign = "center";
    g.fillText("no hand found", x1 + side / 2, 8 + h / 2); g.textAlign = "left";
  }

  const n = current.frames.length, left = 92, bw = (W - left - 8) / n;
  const rows = [["truth", current.truth], ["single frame", current.plain.map((x) => shown(x[0]))], ["stabilised", current.stable.map((x) => shown(x[0]))]];
  rows.forEach(([title, values], r) => {
    const y = H - 104 + r * 32;
    g.fillStyle = colour("--muted"); g.fillText(title, 0, y + 15);
    values.forEach((v, i) => {
      const wanted = inside(i) ? current.truth[i] : undefined;
      g.fillStyle = colour(wanted === undefined ? "--idle" : v === null ? "--line" : r === 0 || v === wanted ? "--hit" : "--bad");
      g.fillRect(left + i * bw, y, bw + 0.5, 20);
    });
    if (r === 0) for (const [i, v] of values.entries()) if (v && (current.held ? i === current.held[0] : v !== values[i - 1])) {
      g.fillStyle = colour("--bg"); g.fillText(v, left + i * bw + 6, y + 15, 45 * bw - 10);
    }
  });
  g.strokeStyle = colour("--ink"); g.lineWidth = 2;
  g.beginPath(); g.moveTo(left + (k + 0.5) * bw, H - 110); g.lineTo(left + (k + 0.5) * bw, H - 14); g.stroke();
}

function step(now) {
  if (!playing) return;
  t += (Math.max(0, now - last) / 1000) * Number($("speed").value);
  last = now;
  if (t * fps() >= current.frames.length) t = 0;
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
  $("position").addEventListener("input", (e) => { setPlaying(false); t = (Number(e.target.value) + 0.01) / fps(); draw(); });
  addEventListener("resize", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  choose(0);
  setPlaying(!still.matches);
}

start().catch(() => { $("origin").textContent = "The data could not be loaded."; });
