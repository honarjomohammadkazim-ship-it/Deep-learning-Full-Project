import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, fmtDate, type Study } from "../api";
import { Disclaimer, DropZone, PatientPicker, ReviewPanel, SamplePicker, ScoreRow } from "../components/common";
import { EcgPaper } from "../viewers/EcgPaper";
import { cardiacPhase, Heart3D } from "../viewers/Heart3D";

export default function EcgPage() {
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
      <div className="page-head"><div><h1>12-lead ECG</h1>
        <p>Finds five diagnostic groups and eight rhythms, measures heart rate, PR, QRS and QT, checks every lead for noise,
          and shows which leads drove each finding. The model was trained by our team on 21,799 real ECGs (PTB-XL).</p></div></div>
      <div className="split">
        <div className="card card-pad stack">
          <DropZone accept=".hea,.dat,.csv,.json" multiple busy={busy}
            hint="WFDB (.hea + .dat together), CSV with a header row of lead names (I, II, ... V6), or JSON. At least 5 s, any sampling rate."
            onFiles={(f) => run(() => api.upload("ecg", f, patient))} />
          {err && <div className="notice bad">{err}</div>}
          <SamplePicker kind="ecg" busy={busy} onRun={(s) => run(() => api.runSample("ecg", s.id, patient))} />
        </div>
        <div className="card card-pad stack">
          <PatientPicker value={patient} onChange={setPatient} />
          <div className="small muted">CSV example: first line <span className="mono"># fs=500</span>, second line
            <span className="mono"> I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6</span>, then one row per sample in millivolts.
            A device with only leads I and II also works; the other limb leads are calculated.</div>
        </div>
      </div>
    </>
  );
}

const NORMAL: Record<string, [string, (v: number) => boolean]> = {
  heart_rate_bpm: ["60-100 bpm", (v) => v >= 60 && v <= 100],
  pr_ms: ["120-200 ms", (v) => v >= 120 && v <= 200],
  qrs_ms: ["< 120 ms", (v) => v < 120],
  qt_ms: ["", () => true],
  qtc_ms: ["< 450 (M) / 470 (F) ms", (v) => v < 460],
  rr_sd_ms: ["", () => true],
};
const LABEL: Record<string, string> = { heart_rate_bpm: "Heart rate", pr_ms: "PR interval", qrs_ms: "QRS duration", qt_ms: "QT interval", qtc_ms: "QTc (Bazett)", rr_sd_ms: "RR variation (SD)" };

export function EcgStudyView({ study, onChange }: { study: Study; onChange: (s: Study) => void }) {
  const r = study.result;
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [sel, setSel] = useState<string | null>(null);
  const [showAtt, setShowAtt] = useState(false);
  const last = useRef<number | null>(null);

  useEffect(() => {
    if (!playing || !r) return;
    let raf = 0;
    const step = (now: number) => {
      if (last.current != null) setT((x) => (x + (now - last.current!) / 1000) % r.duration_s);
      last.current = now;
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => { cancelAnimationFrame(raf); last.current = null; };
  }, [playing, r]);

  const selected = sel || r?.diagnosis.find((d: any) => d.positive && d.code !== "NORM")?.code || r?.diagnosis[0]?.code;
  const highlight = useMemo(() => (r && selected ? r.lead_importance[selected] : null), [r, selected]);
  if (!r) return null;
  const phase = cardiacPhase(t, r.cardiac_timing);
  const iv = r.intervals;
  const badLeads = r.quality.filter((q: any) => q.status !== "good");

  return (
    <>
      <div className="page-head">
        <div>
          <div className="small muted">Study #{study.id} &middot; ECG &middot; {fmtDate(study.created_at)}{study.patient_mrn ? ` · ${study.patient_mrn}` : ""}</div>
          <h1 style={{ marginTop: 4 }}>{study.summary.headline}</h1>
          <p>{[study.summary.rhythm, iv.heart_rate_bpm ? `${Math.round(iv.heart_rate_bpm)} bpm` : null, `${r.duration_s} s recording`].filter(Boolean).join(" · ")}</p>
        </div>
      </div>
      {badLeads.length > 0 && <div className="notice warn" style={{ marginBottom: 12 }}>
        Check electrode contact: {badLeads.map((q: any) => `${q.lead} (${q.status})`).join(", ")}. Results on poor leads are less reliable.</div>}
      <div className="split">
        <div className="stack">
          <div className="card card-pad">
            <div className="spread" style={{ marginBottom: 10 }}>
              <div className="row">
                <button className="btn small" onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</button>
                <span className="small muted num">{t.toFixed(1)} s</span>
              </div>
              <div className="row">
                <label className="row small"><input type="checkbox" checked={showAtt} onChange={(e) => setShowAtt(e.target.checked)} /> Where the AI looked</label>
              </div>
            </div>
            <EcgPaper ecg={{ ...r, attention: r.attention }} cursor={t} highlight={highlight} showAttention={showAtt} showBeats />
            <div className="small muted" style={{ marginTop: 8 }}>Shaded lead names show which leads changed the selected finding most (tested by removing one lead at a time).</div>
          </div>
          <div className="grid g2">
            <div className="card">
              <div className="card-head"><h3>Heart motion from this ECG</h3><span className="badge info">{phase.label}</span></div>
              <div className="viewer" style={{ borderRadius: 0 }}><Heart3D timing={r.cardiac_timing} time={t} height={320} /></div>
              <div className="card-pad small muted">Reference heart model (BodyParts3D). The shape is not this patient's heart; the timing of atrial and
                ventricular contraction comes from the P, QRS and T waves detected in this recording. Drag to rotate.</div>
            </div>
            <div className="card">
              <div className="card-head"><h3>Measurements</h3></div>
              <table className="tbl"><tbody>
                {Object.keys(LABEL).filter((k) => iv[k] != null).map((k) => {
                  const ok = NORMAL[k][1](iv[k]);
                  return <tr key={k}><td>{LABEL[k]}</td><td className="num" style={{ fontWeight: 600, color: ok ? undefined : "var(--warn)" }}>{iv[k]}{k === "heart_rate_bpm" ? " bpm" : " ms"}</td>
                    <td className="small muted">{NORMAL[k][0]}</td></tr>;
                })}
              </tbody></table>
              {iv.flags?.length > 0 && <div className="card-pad stack" style={{ gap: 4 }}>{iv.flags.map((f: string) => <div key={f} className="notice warn">{f}</div>)}</div>}
              <div className="card-pad small muted">Measured on the median beat of all leads together ({iv.n_beats} beats), as hospital ECG machines do. Checked against cardiologists on 100 held-out LUDB ECGs.</div>
            </div>
          </div>
        </div>
        <div className="stack">
          <div className="card">
            <div className="card-head"><h3>Diagnosis</h3><span className="small muted">0.5 = decision threshold</span></div>
            <div className="card-pad" style={{ paddingTop: 4, paddingBottom: 4 }}>
              {r.diagnosis.map((d: any) => (
                <div key={d.code} onClick={() => setSel(d.code)} style={{ cursor: "pointer", background: selected === d.code ? "var(--accent-soft)" : undefined, borderRadius: 6, padding: "0 6px", margin: "0 -6px" }}>
                  <ScoreRow label={d.label} score={d.score} positive={d.positive} sub={selected === d.code ? "selected: lead shading shows its evidence" : undefined} />
                </div>))}
            </div>
          </div>
          {r.rhythm?.length > 0 && <div className="card">
            <div className="card-head"><h3>Rhythm</h3></div>
            <div className="card-pad" style={{ paddingTop: 4, paddingBottom: 4 }}>
              {r.rhythm.slice(0, 5).map((d: any) => <ScoreRow key={d.code} label={d.label} score={d.score} positive={d.positive} />)}
            </div>
          </div>}
          <ReviewPanel study={study} onSaved={onChange} />
          <div className="small muted">Model: {r.model.name}.{r.model.test_macro_auc ? ` Test-set macro AUC ${r.model.test_macro_auc.toFixed(3)}.` : ""}</div>
          <Disclaimer />
        </div>
      </div>
    </>
  );
}
