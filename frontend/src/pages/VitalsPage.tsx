import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { api, fmtDate, type Study } from "../api";
import { Disclaimer, PatientPicker, ReviewPanel } from "../components/common";

const MEASURE_S = 30;
// Face mesh landmarks used for skin regions: forehead centre, left and right cheek.
const FOREHEAD = [10, 67, 297, 108, 337];
const CHEEK_L = 50, CHEEK_R = 280, FACE_L = 234, FACE_R = 454;

export default function VitalsPage() {
  const [params] = useSearchParams();
  const [patient, setPatient] = useState<number | null>(params.get("patient") ? Number(params.get("patient")) : null);
  const [method, setMethod] = useState("pos");
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "measuring" | "sending">("idle");
  const [msg, setMsg] = useState("");
  const [face, setFace] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [wave, setWave] = useState<number[]>([]);
  const video = useRef<HTMLVideoElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const work = useRef<HTMLCanvasElement | null>(null);
  const lm = useRef<FaceLandmarker | null>(null);
  const samples = useRef<{ t: number[]; rgb: number[][] }>({ t: [], rgb: [] });
  const measuring = useRef(false);
  const t0 = useRef(0);
  const nav = useNavigate();

  const start = async () => {
    setStatus("loading"); setMsg("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 30, facingMode: "user" }, audio: false });
      video.current!.srcObject = stream;
      await video.current!.play();
      if (!lm.current) {
        const files = await FilesetResolver.forVisionTasks("/mediapipe/wasm");
        lm.current = await FaceLandmarker.createFromOptions(files, {
          baseOptions: { modelAssetPath: "/models/face_landmarker.task", delegate: "CPU" }, runningMode: "VIDEO", numFaces: 1 });
      }
      setStatus("ready");
    } catch (e: any) {
      setStatus("idle");
      setMsg(e?.name === "NotAllowedError" ? "Camera permission was refused. Allow the camera in the browser bar and try again." : `Camera could not start: ${e?.message || e}`);
    }
  };

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const v = video.current, o = overlay.current;
      if (!v || !o || !lm.current || v.readyState < 2) return;
      const now = performance.now();
      const res = lm.current.detectForVideo(v, now);
      const W = v.videoWidth, H = v.videoHeight;
      o.width = W; o.height = H;
      const g = o.getContext("2d")!;
      g.clearRect(0, 0, W, H);
      const pts = res.faceLandmarks?.[0];
      setFace(!!pts);
      if (!pts) return;
      if (!work.current) work.current = document.createElement("canvas");
      const wc = work.current; wc.width = W; wc.height = H;
      const wg = wc.getContext("2d", { willReadFrequently: true })!;
      wg.drawImage(v, 0, 0, W, H);
      const faceW = Math.abs(pts[FACE_R].x - pts[FACE_L].x) * W;
      const boxes: [number, number, number, number][] = [];
      const fx = FOREHEAD.map((i) => pts[i].x * W), fy = FOREHEAD.map((i) => pts[i].y * H);
      const fcx = fx.reduce((a, b) => a + b) / fx.length, fcy = fy.reduce((a, b) => a + b) / fy.length;
      boxes.push([fcx - faceW * 0.18, fcy - faceW * 0.07, faceW * 0.36, faceW * 0.12]);
      for (const i of [CHEEK_L, CHEEK_R]) boxes.push([pts[i].x * W - faceW * 0.08, pts[i].y * H - faceW * 0.06, faceW * 0.16, faceW * 0.12]);
      let r = 0, gr = 0, b = 0, n = 0;
      g.strokeStyle = "rgba(56,189,248,0.95)"; g.lineWidth = 2;
      for (const [x, y, w, h] of boxes) {
        const xi = Math.max(0, Math.round(x)), yi = Math.max(0, Math.round(y)), wi = Math.max(1, Math.round(w)), hi = Math.max(1, Math.round(h));
        g.strokeRect(xi, yi, wi, hi);
        const d = wg.getImageData(xi, yi, wi, hi).data;
        for (let k = 0; k < d.length; k += 4) { r += d[k]; gr += d[k + 1]; b += d[k + 2]; n++; }
      }
      if (measuring.current && n) {
        const t = (now - t0.current) / 1000;
        samples.current.t.push(t);
        samples.current.rgb.push([r / n, gr / n, b / n]);
        setElapsed(t);
        if (samples.current.t.length % 6 === 0) setWave(preview(samples.current.rgb.map((c) => c[1]), samples.current.t));
        if (t >= MEASURE_S) finish();
      }
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => () => { (video.current?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop()); }, []);

  const begin = () => { samples.current = { t: [], rgb: [] }; t0.current = performance.now(); measuring.current = true; setElapsed(0); setWave([]); setStatus("measuring"); };
  const finish = async () => {
    if (!measuring.current) return;
    measuring.current = false;
    setStatus("sending");
    try {
      const s = await api.vitals(samples.current.t, samples.current.rgb, method, patient);
      (video.current?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop());
      nav(`/studies/${s.id}`);
    } catch (e: any) { setMsg(e.message); setStatus("ready"); }
  };
  const uploadVideo = async (f: File) => {
    setStatus("sending"); setMsg("");
    try { const s = await api.vitalsVideo(f, method, patient); nav(`/studies/${s.id}`); } catch (e: any) { setMsg(e.message); setStatus("idle"); }
  };

  return (
    <>
      <div className="page-head"><div><h1>Camera vital signs</h1>
        <p>Measures pulse and breathing rate without contact, from tiny colour changes of the skin with every heartbeat (remote photoplethysmography).
          Sit still in even light, face the camera, and keep talking to a minimum for 30 seconds.</p></div></div>
      <div className="split">
        <div className="viewer" style={{ aspectRatio: "4 / 3" }}>
          <video ref={video} playsInline muted style={{ width: "100%", height: "100%", objectFit: "cover", transform: "scaleX(-1)" }} />
          <canvas ref={overlay} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", transform: "scaleX(-1)" }} />
          <div className="viewer-bar">
            <div className="vchip">{status === "idle" ? "Camera off" : face ? "Face found: skin areas in blue" : "Looking for a face..."}</div>
            {status === "measuring" && <div className="vchip num">{Math.max(0, MEASURE_S - elapsed).toFixed(0)} s left</div>}
          </div>
          {status === "measuring" && wave.length > 10 && (
            <svg viewBox="0 0 300 60" preserveAspectRatio="none" style={{ position: "absolute", left: 12, right: 12, bottom: 12, height: 70, width: "calc(100% - 24px)", background: "rgba(10,15,20,0.6)", borderRadius: 8 }}>
              <polyline fill="none" stroke="#4ade80" strokeWidth="1.6" points={wave.map((v, i) => `${(i / (wave.length - 1)) * 300},${30 - v * 12}`).join(" ")} />
            </svg>)}
          {status === "idle" && <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center" }}>
            <button className="btn primary" onClick={start}>Start camera</button></div>}
        </div>
        <div className="stack">
          <div className="card card-pad stack">
            <PatientPicker value={patient} onChange={setPatient} />
            <label className="field">Method
              <select value={method} onChange={(e) => setMethod(e.target.value)}>
                <option value="pos">POS - plane orthogonal to skin (Wang 2017, recommended)</option>
                <option value="chrom">CHROM - chrominance (de Haan 2013)</option>
                <option value="green">GREEN - green channel (Verkruysse 2008)</option>
              </select></label>
            {status === "ready" && <button className="btn primary" disabled={!face} onClick={begin}>Measure for {MEASURE_S} seconds</button>}
            {status === "measuring" && <button className="btn" onClick={finish} disabled={elapsed < 10}>Stop early {elapsed < 10 ? "(min 10 s)" : ""}</button>}
            {status === "sending" && <div className="row"><span className="spinner" /> Calculating...</div>}
            {msg && <div className="notice bad">{msg}</div>}
            <div className="hr" />
            <label className="field">Or analyse a recorded face video (MP4, MOV, AVI, WEBM)
              <input type="file" accept="video/*" onChange={(e) => e.target.files?.[0] && uploadVideo(e.target.files[0])} /></label>
          </div>
          <div className="notice info">Video stays on this computer; only the average skin colour of three small areas is sent to the server.</div>
        </div>
      </div>
    </>
  );
}

// Quick preview only (the server does the real filtering): remove the slow trend, smooth, normalise, last 8 s.
function preview(g: number[], t: number[]): number[] {
  const n = g.length, fs = n / Math.max(t[n - 1] - t[0], 1e-3), w = Math.max(3, Math.round(fs));
  const keep = Math.round(fs * 8);
  const out: number[] = [];
  for (let i = Math.max(w, n - keep); i < n; i++) {
    let m = 0; for (let k = i - w; k < i; k++) m += g[k];
    out.push(-(g[i] - m / w));
  }
  const sm = out.map((_, i) => { let s = 0, c = 0; for (let k = Math.max(0, i - 2); k <= Math.min(out.length - 1, i + 2); k++) { s += out[k]; c++; } return s / c; });
  const sd = Math.sqrt(sm.reduce((a, b) => a + b * b, 0) / Math.max(sm.length, 1)) || 1;
  return sm.map((v) => Math.max(-2.2, Math.min(2.2, v / sd)));
}

export function VitalsStudyView({ study, onChange }: { study: Study; onChange: (s: Study) => void }) {
  const r = study.result;
  if (!r) return null;
  const q = r.quality;
  const wave: number[] = r.pulse_wave.values.slice(-Math.round(r.pulse_wave.fs * 12));
  return (
    <>
      <div className="page-head"><div>
        <div className="small muted">Study #{study.id} &middot; Camera vital signs &middot; {fmtDate(study.created_at)}{study.patient_mrn ? ` · ${study.patient_mrn}` : ""}</div>
        <h1 style={{ marginTop: 4 }}>{study.summary.headline}</h1>
        <p>{r.duration_s} s of video &middot; method {r.method.toUpperCase()}</p></div></div>
      {q === "poor" && <div className="notice bad" style={{ marginBottom: 12 }}>The pulse signal was weak or unsteady. Repeat with better light and less movement.</div>}
      <div className="split">
        <div className="stack">
          <div className="grid g3">
            <div className="card stat"><div className="k">Pulse</div><div className="v">{r.heart_rate_bpm ? Math.round(r.heart_rate_bpm) : "-"} <span className="small muted">bpm</span></div>
              <div className="s">{r.hr_stability_bpm_sd != null ? `varied by ${r.hr_stability_bpm_sd} bpm during the recording` : ""}</div></div>
            <div className="card stat"><div className="k">Breathing</div><div className="v">{r.respiration_rate_bpm ? Math.round(r.respiration_rate_bpm) : "-"} <span className="small muted">/min</span></div>
              <div className="s">{r.respiration_rate_bpm ? "from slow skin colour changes" : "needs at least 15 s"}</div></div>
            <div className="card stat"><div className="k">Signal quality</div><div className="v" style={{ color: q === "good" ? "var(--ok)" : q === "fair" ? "var(--warn)" : "var(--bad)" }}>{q}</div>
              <div className="s">SNR {r.snr_db} dB</div></div>
          </div>
          <div className="card card-pad">
            <h3>Pulse wave (last 12 s)</h3>
            <svg viewBox="0 0 600 120" preserveAspectRatio="none" style={{ width: "100%", height: 140, marginTop: 8 }}>
              <polyline fill="none" stroke="var(--accent)" strokeWidth="1.8" points={wave.map((v, i) => `${(i / (wave.length - 1)) * 600},${60 - v * 22}`).join(" ")} />
            </svg>
          </div>
          <div className="grid g2">
            <div className="card card-pad">
              <h3>Frequency spectrum</h3>
              <svg viewBox="0 0 300 120" style={{ width: "100%", height: 150, marginTop: 8 }}>
                <polyline fill="none" stroke="var(--ink-2)" strokeWidth="1.4" points={r.spectrum.bpm.map((b: number, i: number) => `${((b - 30) / 180) * 300},${110 - r.spectrum.power[i] * 100}`).join(" ")} />
                {r.heart_rate_bpm && <line x1={((r.heart_rate_bpm - 30) / 180) * 300} x2={((r.heart_rate_bpm - 30) / 180) * 300} y1="5" y2="112" stroke="var(--bad)" strokeDasharray="3 3" />}
                {[60, 90, 120, 150, 180].map((b) => <text key={b} x={((b - 30) / 180) * 300} y="120" fontSize="9" textAnchor="middle" fill="var(--muted)">{b}</text>)}
              </svg>
              <div className="small muted">beats per minute; the tallest peak is the pulse</div>
            </div>
            <div className="card card-pad">
              <h3>Pulse over time</h3>
              <svg viewBox="0 0 300 120" style={{ width: "100%", height: 150, marginTop: 8 }}>
                {(() => { const pts = r.trend.filter((x: any) => x.bpm); if (pts.length < 2) return null;
                  const lo = Math.min(...pts.map((x: any) => x.bpm)) - 8, hi = Math.max(...pts.map((x: any) => x.bpm)) + 8, tm = pts[pts.length - 1].t;
                  return <><polyline fill="none" stroke="var(--accent)" strokeWidth="1.8" points={pts.map((x: any) => `${(x.t / tm) * 290 + 5},${110 - ((x.bpm - lo) / (hi - lo)) * 100}`).join(" ")} />
                    <text x="4" y="12" fontSize="9" fill="var(--muted)">{Math.round(hi)} bpm</text><text x="4" y="112" fontSize="9" fill="var(--muted)">{Math.round(lo)} bpm</text></>; })()}
              </svg>
              <div className="small muted">10-second windows; a flat line means a stable reading</div>
            </div>
          </div>
        </div>
        <div className="stack">
          <div className="card">
            <div className="card-head"><h3>Method comparison</h3></div>
            <table className="tbl"><tbody>
              <tr><td><strong>{r.method.toUpperCase()}</strong> (used)</td><td className="num">{r.heart_rate_bpm ?? "-"} bpm</td><td className="num small muted">{r.snr_db} dB</td></tr>
              {Object.entries(r.other_methods).map(([k, v]: any) => <tr key={k}><td>{k.toUpperCase()}</td><td className="num">{v.bpm ?? "-"} bpm</td><td className="num small muted">{v.snr_db} dB</td></tr>)}
            </tbody></table>
            <div className="card-pad small muted">When the three methods agree within a few bpm, the reading is trustworthy.</div>
          </div>
          <ReviewPanel study={study} onSaved={onChange} />
          <div className="small muted">{r.note}</div>
          <Disclaimer />
        </div>
      </div>
    </>
  );
}
