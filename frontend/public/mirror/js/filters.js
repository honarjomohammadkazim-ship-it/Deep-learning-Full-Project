// See your Life X-ray - signal filters
// One Euro filter (Casiez, Roussel & Vogel, CHI 2012): smooths jitter when you hold still,
// and follows quickly when you move. Used for every tracked point.

class LowPass {
  constructor() { this.y = null; }
  filter(x, a) { this.y = this.y === null ? x : a * x + (1 - a) * this.y; return this.y; }
}

const alpha = (cutoff, dt) => { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); };

export class OneEuro {
  constructor(minCutoff = 1.2, beta = 0.01, dCutoff = 1.0) {
    this.minCutoff = minCutoff; this.beta = beta; this.dCutoff = dCutoff;
    this.x = new LowPass(); this.dx = new LowPass(); this.last = null;
  }
  reset() { this.x = new LowPass(); this.dx = new LowPass(); this.last = null; }
  filter(value, tSec) {
    if (this.last === null) { this.last = tSec; this.dx.filter(0, 1); return this.x.filter(value, 1); }
    const dt = Math.max(1e-3, Math.min(0.5, tSec - this.last)); this.last = tSec;
    const prev = this.x.y;
    const d = this.dx.filter((value - prev) / dt, alpha(this.dCutoff, dt));
    const cutoff = this.minCutoff + this.beta * Math.abs(d);
    return this.x.filter(value, alpha(cutoff, dt));
  }
}

// A bank of 3D One Euro filters for a list of points, with outlier rejection:
// a point that suddenly jumps much further than it can move in one frame is held
// for up to `holdFrames` frames; if the jump persists it is accepted (it was real).
export class PointFilter {
  constructor(n, opts = {}) {
    this.n = n; this.opts = Object.assign({ minCutoff: 1.2, beta: 0.008, maxJump: Infinity, holdFrames: 2 }, opts);
    this.f = Array.from({ length: n * 3 }, () => new OneEuro(this.opts.minCutoff, this.opts.beta));
    this.out = new Float32Array(n * 3); this.prev = null; this.held = new Uint8Array(n);
  }
  setParams(minCutoff, beta) { for (const f of this.f) { f.minCutoff = minCutoff; f.beta = beta; } this.opts.minCutoff = minCutoff; this.opts.beta = beta; }
  reset() { for (const f of this.f) f.reset(); this.prev = null; this.held.fill(0); }
  /** pts: Float32Array(n*3) raw; maxJump: allowed jump (same units) this frame */
  update(pts, tSec, maxJump = this.opts.maxJump) {
    const n = this.n;
    if (!this.prev) this.prev = Float32Array.from(pts);
    for (let i = 0; i < n; i++) {
      const j = i * 3;
      const dx = pts[j] - this.prev[j], dy = pts[j + 1] - this.prev[j + 1];
      const jump = Math.hypot(dx, dy);
      let src = pts;
      if (jump > maxJump && this.held[i] < this.opts.holdFrames) { this.held[i]++; src = this.prev; }
      else this.held[i] = 0;
      for (let k = 0; k < 3; k++) {
        this.prev[j + k] = src[j + k];
        this.out[j + k] = this.f[j + k].filter(src[j + k], tSec);
      }
    }
    return this.out;
  }
}

// Slow scalar smoother (exponential, time based)
export class Smooth {
  constructor(seconds = 0.5) { this.tc = seconds; this.v = null; this.t = null; }
  update(x, tSec) {
    if (this.v === null || !isFinite(this.v)) { this.v = x; this.t = tSec; return x; }
    const dt = Math.max(0, tSec - this.t); this.t = tSec;
    const a = 1 - Math.exp(-dt / this.tc); this.v += (x - this.v) * a; return this.v;
  }
}

// Constant-velocity Kalman filter for one coordinate (state: position and velocity).
// q: how much the velocity may change per second (process noise), r: measurement noise (same units squared).
export class Kalman1D {
  constructor(q = 400, r = 4) { this.q = q; this.r = r; this.reset(); }
  reset() { this.x = null; this.v = 0; this.P = [[1e4, 0], [0, 1e4]]; this.t = null; }
  filter(z, tSec) {
    if (this.x === null) { this.x = z; this.t = tSec; return z; }
    const dt = Math.max(1e-3, Math.min(0.5, tSec - this.t)); this.t = tSec;
    // predict
    this.x += this.v * dt;
    const [[a, b], [c, d]] = this.P, q = this.q;
    let p00 = a + dt * (b + c) + dt * dt * d + q * dt ** 4 / 4, p01 = b + dt * d + q * dt ** 3 / 2;
    let p10 = c + dt * d + q * dt ** 3 / 2, p11 = d + q * dt * dt;
    // update
    const s = p00 + this.r, k0 = p00 / s, k1 = p10 / s, y = z - this.x;
    this.x += k0 * y; this.v += k1 * y;
    this.P = [[(1 - k0) * p00, (1 - k0) * p01], [p10 - k1 * p00, p11 - k1 * p01]];
    return this.x;
  }
}

// Kalman filter bank for n 3D points; used after the One Euro filter (mode "both") or alone.
export class KalmanPoints {
  constructor(n, q = 400, r = 4) { this.n = n; this.f = Array.from({ length: n * 3 }, () => new Kalman1D(q, r)); this.out = new Float32Array(n * 3); }
  setParams(q, r) { for (const f of this.f) { f.q = q; f.r = r; } }
  reset() { for (const f of this.f) f.reset(); }
  update(pts, tSec) { for (let i = 0; i < this.n * 3; i++) this.out[i] = this.f[i].filter(pts[i], tSec); return this.out; }
}

// Measures jitter while the person stands still: the standard deviation of each point around its
// own running mean over the last `win` frames, averaged over the points, converted to millimetres.
export class JitterMeter {
  constructor(n, win = 45) { this.n = n; this.win = win; this.buf = []; }
  reset() { this.buf = []; }
  push(pts) { this.buf.push(Float32Array.from(pts)); if (this.buf.length > this.win) this.buf.shift(); }
  /** pts in pixels; pxPerM converts to metres. Returns mm, or null when too few frames. */
  mm(pxPerM, ids) {
    if (this.buf.length < this.win || !pxPerM) return null;
    let sum = 0, cnt = 0;
    for (const i of ids) {
      for (let k = 0; k < 2; k++) {
        let m = 0; for (const f of this.buf) m += f[i * 3 + k]; m /= this.buf.length;
        let v = 0; for (const f of this.buf) v += (f[i * 3 + k] - m) ** 2;
        sum += Math.sqrt(v / this.buf.length); cnt++;
      }
    }
    return cnt ? (sum / cnt) / pxPerM * 1000 : null;
  }
}
