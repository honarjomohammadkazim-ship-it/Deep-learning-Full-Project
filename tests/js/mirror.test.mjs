// Node tests for the Anatomy Mirror browser modules (run: node --test tests/js)
import { test } from "node:test";
import assert from "node:assert/strict";
import { Kalman1D, KalmanPoints, JitterMeter, OneEuro } from "../../frontend/public/mirror/js/filters.js";
import { posture, summarise, viewOf } from "../../frontend/public/mirror/js/posture.js";

function rng(seed) { let s = seed; return () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; }; }
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

test("Kalman filter reduces jitter on a still point", () => {
  const r = rng(1), k = new Kalman1D(3000, 6);
  let raw = 0, out = 0;
  for (let i = 0; i < 300; i++) {
    const z = 100 + 3 * gauss(r), y = k.filter(z, i / 30);
    if (i > 30) { raw += (z - 100) ** 2; out += (y - 100) ** 2; }
  }
  assert.ok(out < raw * 0.5, `filtered ${out.toFixed(0)} vs raw ${raw.toFixed(0)}`);
});

test("Kalman filter follows a moving point without a large lag", () => {
  const k = new Kalman1D(3000, 6);
  let y = 0;
  for (let i = 0; i < 90; i++) y = k.filter(i * 10, i / 30);   // 300 px per second
  assert.ok(Math.abs(y - 890) < 15, `at the end ${y.toFixed(1)}`);
});

test("One Euro filter keeps a constant value", () => {
  const f = new OneEuro(1.5, 0.3);
  let y = 0;
  for (let i = 0; i < 30; i++) y = f.filter(42, i / 30);
  assert.equal(Math.round(y), 42);
});

test("KalmanPoints filters every coordinate", () => {
  const kp = new KalmanPoints(2);
  const out = kp.update(new Float32Array([1, 2, 3, 4, 5, 6]), 0);
  assert.deepEqual(Array.from(out), [1, 2, 3, 4, 5, 6]);
});

test("JitterMeter reports millimetres from pixels", () => {
  const j = new JitterMeter(1, 45), r = rng(2);
  for (let i = 0; i < 45; i++) j.push([200 + 2 * gauss(r), 300 + 2 * gauss(r), 0]);
  const mm = j.mm(400, [0]);                                  // 2 px at 400 px per metre is about 5 mm
  assert.ok(mm > 3.5 && mm < 6.5, `jitter ${mm}`);
  assert.equal(new JitterMeter(1).mm(400, [0]), null);
});

function body({ shoulderDrop = 0, side = false } = {}) {
  const L = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.99 }));
  const w = side ? 0.01 : 0.1;
  const set = (i, x, y) => { L[i] = { x, y, visibility: 0.99 }; };
  set(7, 0.5 + w * 0.6, 0.2); set(8, 0.5 - w * 0.6, 0.2);      // ears
  set(11, 0.5 + w, 0.3 + shoulderDrop); set(12, 0.5 - w, 0.3); // shoulders
  set(23, 0.5 + w * 0.7, 0.55); set(24, 0.5 - w * 0.7, 0.55);  // hips
  return L;
}

test("posture: level shoulders are within range, a dropped shoulder is not", () => {
  const ok = posture(body(), null, 1);
  assert.equal(ok.view, "front");
  assert.equal(ok.shoulder_tilt.value, 0);
  assert.ok(ok.shoulder_tilt.ok);
  const tilted = posture(body({ shoulderDrop: 0.02 }), null, 1);
  assert.ok(tilted.shoulder_tilt.value > 2 && !tilted.shoulder_tilt.ok);
});

test("posture: side-view measures are refused in a front view, with a reason", () => {
  const r = posture(body(), null, 1);
  assert.equal(r.head_forward.value, null);
  assert.match(r.head_forward.reason, /sideways/);
});

test("posture: the view is recognised", () => {
  assert.equal(viewOf(body(), 1), "front");
  assert.equal(viewOf(body({ side: true }), 1), "side");
});

test("summarise needs at least five frames and takes the median", () => {
  const frames = [1, 5, 2, 3, 2].map(v => ({ shoulder_tilt: { value: v } }));
  assert.equal(summarise(frames).shoulder_tilt.value, 2);
  assert.equal(summarise(frames.slice(0, 3)).shoulder_tilt.value, null);
});
