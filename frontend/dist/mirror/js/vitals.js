// Anatomy Mirror - camera pulse and breathing.
// The browser averages the skin colour of the forehead and both cheeks in every frame (found from the body
// landmarks of the face) and the height of the shoulders. Only these numbers go to the Python server on this
// computer, which runs POS / CHROM (pulse) and a spectral breathing estimate. The picture is never sent.

const WINDOW_S = 30, SEND_EVERY_MS = 2000, MAX_POINTS = 900;

export class Vitals {
  constructor() {
    this.c = document.createElement("canvas"); this.c.width = 72; this.c.height = 16; this.face = "none";
    this.g = this.c.getContext("2d", { willReadFrequently: true });
    this.t = []; this.rgb = []; this.mt = []; this.my = [];
    this.result = null; this.busy = false; this.sentAt = 0; this.on = true; this.rois = null;
    this.beat = { bpm: null, last: null }; this.breath = { rpm: null, t0: 0 };
  }
  reset() { this.t = []; this.rgb = []; this.mt = []; this.my = []; this.result = null; this.beat = { bpm: null, last: null }; this.breath = { rpm: null, t0: 0 }; }

  /** pose: image landmarks; rig: for shoulder height in metres; tSec: seconds. */
  frame(video, pose, rig, tSec) {
    if (!this.on) return;
    if (!pose) { this.rois = null; return; }
    const vis = i => pose[i].visibility ?? 1;
    // face rectangles from eyes (2, 5) and mouth (9, 10), cut from the full-resolution video frame
    this.face = "none";
    if ([2, 5, 9, 10].every(i => vis(i) > 0.6) && video.videoWidth) {
      const W = video.videoWidth, H = video.videoHeight;
      const ex = (pose[2].x + pose[5].x) / 2 * W, ey = (pose[2].y + pose[5].y) / 2 * H;
      const mx = (pose[9].x + pose[10].x) / 2 * W, my = (pose[9].y + pose[10].y) / 2 * H;
      const em = Math.hypot(mx - ex, my - ey), eyeD = Math.hypot((pose[2].x - pose[5].x) * W, (pose[2].y - pose[5].y) * H);
      if (eyeD < 14) this.face = "small";
      else {
        this.face = "ok";
        const R = [
          [ex - eyeD * 0.45, ey - em * 1.05, eyeD * 0.9, em * 0.45],            // forehead
          [pose[2].x * W - eyeD * 0.25, ey + em * 0.35, eyeD * 0.4, em * 0.4],  // cheek under one eye
          [pose[5].x * W - eyeD * 0.15, ey + em * 0.35, eyeD * 0.4, em * 0.4],  // cheek under the other eye
        ];
        this.rois = R.map(([x, y, w, h]) => ({ x: x / W, y: y / H, w: w / W, h: h / H }));
        let r = 0, gg = 0, b = 0, n = 0;
        const cw = 24, ch = 16;
        R.forEach(([x, y, w, h], k) => {
          if (x < 0 || y < 0 || x + w > W || y + h > H || w < 2 || h < 2) return;
          this.g.drawImage(video, x, y, w, h, k * cw, 0, cw, ch);
          const d = this.g.getImageData(k * cw, 0, cw, ch).data;
          for (let q = 0; q < d.length; q += 4) {
            const R0 = d[q], G0 = d[q + 1], B0 = d[q + 2];
            if (R0 < 35 || R0 > 250 || R0 < G0 || R0 < B0) continue;            // skip non-skin, too dark or clipped pixels
            r += R0; gg += G0; b += B0; n++;
          }
        });
        if (n > 40) { this.t.push(tSec); this.rgb.push([r / n, gg / n, b / n]); }
      }
    } else this.rois = null;
    // breathing: shoulder height (image, converted to metres)
    if (rig && rig.found && rig.vis[11] > 0.7 && rig.vis[12] > 0.7 && rig.pxPerM.v) {
      this.mt.push(tSec); this.my.push((rig.raw[34] + rig.raw[37]) / 2 / rig.pxPerM.v);
    }
    const cut = tSec - WINDOW_S;
    while (this.t.length && this.t[0] < cut) { this.t.shift(); this.rgb.shift(); }
    while (this.mt.length && this.mt[0] < cut) { this.mt.shift(); this.my.shift(); }
  }

  async maybeSend(now) {
    if (!this.on || this.busy || now - this.sentAt < SEND_EVERY_MS) return null;
    this.sentAt = now; this.busy = true;
    const pick = (a, n) => { if (a.length <= n) return a; const s = a.length / n; return Array.from({ length: n }, (_, i) => a[Math.floor(i * s)]); };
    const idx = pick([...this.t.keys()], MAX_POINTS), midx = pick([...this.mt.keys()], MAX_POINTS);
    try {
      const r = await fetch("/api/mirror/vitals", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ t: idx.map(i => this.t[i]), rgb: idx.map(i => this.rgb[i].map(v => +v.toFixed(2))),
                               motion_t: midx.map(i => this.mt[i]), motion: midx.map(i => +this.my[i].toFixed(5)) }) });
      if (r.ok) {
        this.result = await r.json();
        if (this.face === "small" && this.t.length < 60) this.result.pulse = { bpm: null, reason: "Face too small in the picture for a pulse reading. Come closer (about 1 m) and face the camera." };
        const p = this.result.pulse;
        if (p && p.bpm) { this.beat.bpm = p.bpm; if (p.beats && p.beats.length) this.beat.last = p.beats[p.beats.length - 1]; }
        else this.beat = { bpm: null, last: null };
        const b = this.result.breathing;
        if (b && b.rpm) { if (!this.breath.rpm) this.breath.t0 = now / 1000; this.breath.rpm = b.rpm; } else this.breath.rpm = null;
      }
    } catch (e) { /* server not reachable: keep the last state */ }
    this.busy = false;
    return this.result;
  }

  /** Seconds since the current heartbeat started (null when no reliable pulse). The pulse wave reaches the face
   *  about 0.2-0.3 s after the ventricles contract, so the cycle start is placed 0.3 s before the measured peak. */
  beatSeconds(tSec) {
    if (!this.beat.bpm || this.beat.last === null) return null;
    const T = 60 / this.beat.bpm, start = this.beat.last - 0.3;
    return ((tSec - start) % T + T) % T;
  }
  /** 0..1 lung inflation from the measured breathing rate (null when not measured). */
  breathValue(tSec) {
    if (!this.breath.rpm) return null;
    const ph = (tSec - this.breath.t0) * this.breath.rpm / 60;
    return 0.5 * (1 - Math.cos(2 * Math.PI * ph));
  }
}
