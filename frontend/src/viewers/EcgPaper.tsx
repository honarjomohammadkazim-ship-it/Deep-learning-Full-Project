import { useEffect, useRef } from "react";

// Standard 12-lead print layout: 4 columns x 3 rows of 2.5 s, plus a 10 s lead II rhythm strip.
// Paper speed 25 mm/s, gain 10 mm/mV, like a hospital ECG printout.
const LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]];

export interface EcgData {
  fs: number; leads: string[]; signal_mv: number[][]; duration_s: number; lead_present: boolean[];
  attention?: number[]; cardiac_timing?: { r_peaks_s?: number[] };
}

export function EcgPaper({ ecg, cursor, highlight, showAttention, showBeats }: {
  ecg: EcgData; cursor?: number | null; highlight?: number[] | null; showAttention?: boolean; showBeats?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const draw = () => {
      const c = ref.current, w = wrap.current;
      if (!c || !w) return;
      const dpr = window.devicePixelRatio || 1;
      const totalMm = { w: 250 + 10, h: 4 * 38 + 6 };                 // 10 s * 25 mm/s, 4 rows of 38 mm
      const px = w.clientWidth / totalMm.w;                           // pixels per mm
      c.width = Math.round(w.clientWidth * dpr);
      c.height = Math.round(totalMm.h * px * dpr);
      c.style.height = `${totalMm.h * px}px`;
      const g = c.getContext("2d")!;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const W = w.clientWidth, H = totalMm.h * px;
      g.fillStyle = "#fffaf8"; g.fillRect(0, 0, W, H);
      // grid
      for (let mm = 0; mm * px <= W; mm++) {
        g.strokeStyle = mm % 5 === 0 ? "rgba(214,90,90,0.45)" : "rgba(214,90,90,0.16)";
        g.lineWidth = mm % 5 === 0 ? 0.8 : 0.5;
        g.beginPath(); g.moveTo(mm * px, 0); g.lineTo(mm * px, H); g.stroke();
      }
      for (let mm = 0; mm * px <= H; mm++) {
        g.strokeStyle = mm % 5 === 0 ? "rgba(214,90,90,0.45)" : "rgba(214,90,90,0.16)";
        g.lineWidth = mm % 5 === 0 ? 0.8 : 0.5;
        g.beginPath(); g.moveTo(0, mm * px); g.lineTo(W, mm * px); g.stroke();
      }
      const x0 = 10 * px;                                              // leave room for the calibration pulse
      const fs = ecg.fs;
      const trace = (lead: number, t0: number, t1: number, ox: number, oy: number, color = "#111") => {
        const s = ecg.signal_mv[lead];
        if (!s) return;
        g.strokeStyle = color; g.lineWidth = 1.1; g.beginPath();
        const i0 = Math.max(0, Math.floor(t0 * fs)), i1 = Math.min(s.length, Math.floor(t1 * fs));
        for (let i = i0; i < i1; i++) {
          const x = ox + (i / fs - t0) * 25 * px, y = oy - s[i] * 10 * px;
          if (i === i0) g.moveTo(x, y); else g.lineTo(x, y);
        }
        g.stroke();
      };
      const calib = (oy: number) => {                                  // 1 mV, 200 ms box
        g.strokeStyle = "#111"; g.lineWidth = 1.1; g.beginPath();
        g.moveTo(2 * px, oy); g.lineTo(3 * px, oy); g.lineTo(3 * px, oy - 10 * px); g.lineTo(8 * px, oy - 10 * px);
        g.lineTo(8 * px, oy); g.lineTo(9 * px, oy); g.stroke();
      };
      g.font = `${Math.max(10, 3.2 * px)}px system-ui, sans-serif`;
      LAYOUT.forEach((row, r) => {
        const oy = (r * 38 + 22) * px;
        calib(oy);
        row.forEach((name, col) => {
          const li = ecg.leads.indexOf(name);
          const t0 = col * 2.5;
          trace(li, t0, t0 + 2.5, x0 + col * 62.5 * px, oy, ecg.lead_present[li] ? "#111" : "#bbb");
          const imp = highlight?.[li] ?? 0;
          if (imp > 0.05) {
            g.fillStyle = `rgba(14,116,144,${0.15 + imp * 0.55})`;
            g.fillRect(x0 + col * 62.5 * px + 1, oy - 15 * px, 11 * px, 4.6 * px);
          }
          g.fillStyle = imp > 0.5 ? "#fff" : "#222";
          g.fillText(name, x0 + col * 62.5 * px + 2.2 * px, oy - 11.5 * px);
          if (col > 0) { g.strokeStyle = "#111"; g.lineWidth = 1; g.beginPath(); g.moveTo(x0 + col * 62.5 * px, oy - 3 * px); g.lineTo(x0 + col * 62.5 * px, oy + 3 * px); g.stroke(); }
        });
      });
      // rhythm strip, lead II, 10 s
      const oyR = (3 * 38 + 22) * px;
      calib(oyR);
      const II = ecg.leads.indexOf("II");
      if (showAttention && ecg.attention?.length) {
        const a = ecg.attention;
        for (let i = 0; i < a.length; i++) {
          g.fillStyle = `rgba(245,158,11,${a[i] * 0.35})`;
          g.fillRect(x0 + (i / a.length) * 250 * px, oyR - 17 * px, (250 * px) / a.length + 0.5, 34 * px);
        }
      }
      trace(II, 0, 10, x0, oyR);
      g.fillStyle = "#222"; g.fillText("II (rhythm)", x0 + 2.2 * px, oyR - 11.5 * px);
      if (showBeats && ecg.cardiac_timing?.r_peaks_s) {
        g.fillStyle = "#0e7490";
        for (const r of ecg.cardiac_timing.r_peaks_s) {
          const x = x0 + r * 25 * px;
          g.beginPath(); g.moveTo(x, oyR + 14 * px); g.lineTo(x - 1.2 * px, oyR + 16.5 * px); g.lineTo(x + 1.2 * px, oyR + 16.5 * px); g.fill();
        }
      }
      if (cursor != null) {
        const x = x0 + cursor * 25 * px;
        g.strokeStyle = "rgba(14,116,144,0.9)"; g.lineWidth = 2;
        g.beginPath(); g.moveTo(x, oyR - 17 * px); g.lineTo(x, oyR + 17 * px); g.stroke();
      }
      g.fillStyle = "#555"; g.font = `${Math.max(9, 2.6 * px)}px system-ui, sans-serif`;
      g.fillText("25 mm/s   10 mm/mV   0.5-40 Hz", W - 62 * px, H - 2 * px);
    };
    draw();
    const ro = new ResizeObserver(draw);
    if (wrap.current) ro.observe(wrap.current);
    return () => ro.disconnect();
  }, [ecg, cursor, highlight, showAttention, showBeats]);

  return <div ref={wrap} style={{ width: "100%" }}><canvas ref={ref} style={{ width: "100%", borderRadius: 8 }} /></div>;
}
