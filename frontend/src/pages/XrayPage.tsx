import { useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, fmtDate, type Study } from "../api";
import { Disclaimer, DropZone, PatientPicker, ReviewPanel, SamplePicker, ScoreRow } from "../components/common";

export default function XrayPage() {
  const [params] = useSearchParams();
  const [patient, setPatient] = useState<number | null>(params.get("patient") ? Number(params.get("patient")) : null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const nav = useNavigate();
  const run = async (fn: () => Promise<Study>) => {
    setBusy(true); setErr("");
    try { const s = await fn(); nav(`/studies/${s.id}`); } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <>
      <div className="page-head"><div><h1>Chest X-ray</h1>
        <p>Screens a frontal chest X-ray for 18 findings, shows a heatmap of where each finding was seen, outlines 14 anatomical
          structures and measures the cardiothoracic ratio. Images that are not chest X-rays are rejected.</p></div></div>
      <div className="split">
        <div className="card card-pad stack">
          <DropZone accept=".png,.jpg,.jpeg,.dcm" busy={busy} hint="DICOM (.dcm), PNG or JPG. Frontal view (PA or AP)."
            onFiles={(f) => run(() => api.upload("xray", f, patient))} />
          {err && <div className="notice bad">{err}</div>}
          <SamplePicker kind="xray" busy={busy} onRun={(s) => run(() => api.runSample("xray", s.id, patient))} />
        </div>
        <div className="card card-pad stack"><PatientPicker value={patient} onChange={setPatient} />
          <div className="small muted">Takes about 5-10 seconds on a normal computer. DICOM images keep their pixel size, so heart and chest widths are also given in millimetres.</div></div>
      </div>
    </>
  );
}

type Layer = "image" | "anatomy" | string;

export function XrayStudyView({ study, onChange }: { study: Study; onChange: (s: Study) => void }) {
  const r = study.result;
  const [layer, setLayer] = useState<Layer>(r?.quality?.is_chest_xray === false ? "image" : "anatomy");
  const [bright, setBright] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [invert, setInvert] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [showCtr, setShowCtr] = useState(true);
  const drag = useRef<{ x: number; y: number } | null>(null);
  if (!r) return null;
  const heat = r.heatmaps.find((h: any) => h.finding === layer);
  const src = layer === "image" ? r.image_png : layer === "anatomy" ? r.anatomy.overlay_png : heat?.png || r.image_png;
  const m = r.measurements;
  const size = m.image_size_px || 512;

  return (
    <>
      <div className="page-head">
        <div>
          <div className="small muted">Study #{study.id} &middot; Chest X-ray &middot; {fmtDate(study.created_at)}{study.patient_mrn ? ` · ${study.patient_mrn}` : ""}</div>
          <h1 style={{ marginTop: 4 }}>{study.summary.headline}</h1>
          <p>{!r.quality.is_chest_xray ? "No measurements" : `Cardiothoracic ratio ${m.ctr ?? "-"}`}{m.heart_width_mm ? ` · heart ${m.heart_width_mm} mm / chest ${m.thorax_width_mm} mm` : ""}</p>
        </div>
      </div>
      {!r.quality.is_chest_xray && <div className="notice bad" style={{ marginBottom: 12 }}>
        This image does not look like a frontal chest X-ray
        {r.quality.gate_probability != null ? ` (quality check ${(r.quality.gate_probability * 100).toFixed(0)}% chest X-ray-like, needs 50%)` : ""}.
        Findings and measurements are hidden. Upload a frontal (PA or AP) chest film.</div>}
      {r.notes.filter((n: string) => !n.startsWith("This image")).map((n: string) => <div key={n} className="notice warn" style={{ marginBottom: 12 }}>{n}</div>)}
      <div className="split">
        <div className="viewer" style={{ aspectRatio: "1 / 1", maxHeight: "78vh", cursor: zoom > 1 ? "grab" : "default" }}
          onWheel={(e) => { const z = Math.min(5, Math.max(1, zoom * (e.deltaY < 0 ? 1.12 : 0.89))); setZoom(z); if (z === 1) setPan({ x: 0, y: 0 }); }}
          onMouseDown={(e) => { drag.current = { x: e.clientX - pan.x, y: e.clientY - pan.y }; }}
          onMouseMove={(e) => { if (drag.current && zoom > 1) setPan({ x: e.clientX - drag.current.x, y: e.clientY - drag.current.y }); }}
          onMouseUp={() => { drag.current = null; }} onMouseLeave={() => { drag.current = null; }}>
          <div className="viewer-bar">
            <div className="vchip">
              <button className={layer === "image" ? "on" : ""} onClick={() => setLayer("image")}>Image</button>
              {r.quality.is_chest_xray && <button className={layer === "anatomy" ? "on" : ""} onClick={() => setLayer("anatomy")}>Anatomy</button>}
              {r.quality.is_chest_xray && r.heatmaps.map((h: any) => <button key={h.finding} className={layer === h.finding ? "on" : ""} onClick={() => setLayer(h.finding)}>Heatmap: {h.finding}</button>)}
            </div>
            <div className="vchip">
              <button className={showCtr ? "on" : ""} onClick={() => setShowCtr(!showCtr)}>CTR lines</button>
              <button className={invert ? "on" : ""} onClick={() => setInvert(!invert)}>Invert</button>
              <button onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); setBright(100); setContrast(100); }}>Reset</button>
            </div>
          </div>
          <div style={{ position: "absolute", inset: 0, transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`, transformOrigin: "center" }}>
            <img src={src} alt="chest X-ray" draggable={false} style={{ width: "100%", height: "100%", objectFit: "contain",
              filter: `brightness(${bright}%) contrast(${contrast}%) ${invert ? "invert(1)" : ""}` }} />
            {showCtr && r.quality.is_chest_xray && m.heart_span_px && m.heart_row_px != null && (
              <svg viewBox={`0 0 ${size} ${size}`} style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}>
                <line x1={m.thorax_span_px[0]} x2={m.thorax_span_px[1]} y1={m.thorax_row_px} y2={m.thorax_row_px} stroke="#38bdf8" strokeWidth="2" />
                <line x1={m.heart_span_px[0]} x2={m.heart_span_px[1]} y1={m.heart_row_px} y2={m.heart_row_px} stroke="#f87171" strokeWidth="2" />
                {[m.thorax_span_px[0], m.thorax_span_px[1]].map((x: number) => <line key={x} x1={x} x2={x} y1={m.thorax_row_px - 8} y2={m.thorax_row_px + 8} stroke="#38bdf8" strokeWidth="2" />)}
                {[m.heart_span_px[0], m.heart_span_px[1]].map((x: number) => <line key={x} x1={x} x2={x} y1={m.heart_row_px - 8} y2={m.heart_row_px + 8} stroke="#f87171" strokeWidth="2" />)}
                <text x={m.heart_span_px[0] + 4} y={m.heart_row_px - size * 0.015} fill="#fca5a5" fontSize={size * 0.024}>heart width</text>
                <text x={m.thorax_span_px[0] + 4} y={m.thorax_row_px + size * 0.035} fill="#7dd3fc" fontSize={size * 0.024}>chest width</text>
              </svg>)}
          </div>
          <div style={{ position: "absolute", left: 10, right: 10, bottom: 10, display: "flex", justifyContent: "space-between", gap: 8 }}>
            <div className="vchip row" style={{ gap: 10 }}>
              <label className="row small">Brightness <input type="range" min="50" max="180" value={bright} onChange={(e) => setBright(+e.target.value)} /></label>
              <label className="row small">Contrast <input type="range" min="50" max="220" value={contrast} onChange={(e) => setContrast(+e.target.value)} /></label>
            </div>
            <div className="vchip small">Scroll to zoom {zoom > 1 ? `(${zoom.toFixed(1)}x, drag to move)` : ""}</div>
          </div>
        </div>
        <div className="stack">
          {r.quality.is_chest_xray && <>
          <div className="card">
            <div className="card-head"><h3>Findings</h3><span className="small muted">0.70+ likely · 0.50-0.70 possible</span></div>
            <div className="card-pad" style={{ paddingTop: 4, paddingBottom: 4 }}>
              {r.findings.slice(0, 10).map((f: any) => <ScoreRow key={f.name} label={f.label} score={f.score} positive={f.score >= 0.5} sub={f.flag === "high" ? "likely" : f.flag === "possible" ? "possible" : undefined} />)}
            </div>
          </div>
          <div className="card">
            <div className="card-head"><h3>Measurements</h3></div>
            <div className="card-pad">
              <dl className="kv">
                <dt>Cardiothoracic ratio</dt><dd style={{ color: m.ctr > 0.5 ? "var(--warn)" : undefined }}>{m.ctr ?? "-"} <span className="small muted">(normal &lt; 0.50 on PA)</span></dd>
                {m.heart_width_mm && <><dt>Heart width</dt><dd>{m.heart_width_mm} mm</dd><dt>Chest width</dt><dd>{m.thorax_width_mm} mm</dd></>}
                <dt>Left / right lung area</dt><dd>{m.lung_area_ratio_left_right ?? "-"} <span className="small muted">(left is usually a little smaller)</span></dd>
              </dl>
              {layer === "anatomy" && <div className="legend" style={{ marginTop: 12 }}>
                {Object.entries(r.anatomy.legend).map(([k, c]: any) => <span key={k}><i style={{ background: `rgb(${c.join(",")})` }} />{k}</span>)}</div>}
            </div>
          </div>
          </>}
          <ReviewPanel study={study} onSaved={onChange} />
          <div className="small muted">{r.model.classifier}. {r.model.segmentation}. Quality gate: {r.model.quality_gate}.</div>
          <Disclaimer />
        </div>
      </div>
    </>
  );
}
