import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { api, fmtDate, MODALITY_NAME, type Patient, type Sample, type Study } from "../api";

export function StatusBadge({ s }: { s: Study }) {
  if (s.status === "failed") return <span className="badge bad">Failed</span>;
  if (s.status === "queued") return <span className="badge">Queued{s.queue_position ? ` #${s.queue_position}` : ""}</span>;
  if (s.status === "running") return <span className="badge info"><span className="spinner" style={{ width: 10, height: 10 }} /> Running</span>;
  return s.flagged ? <span className="badge warn">Needs attention</span> : <span className="badge ok">No flags</span>;
}

export function ReviewBadge({ s }: { s: Study }) {
  if (s.review.status === "confirmed") return <span className="badge ok">Confirmed</span>;
  if (s.review.status === "corrected") return <span className="badge info">Corrected</span>;
  return <span className="badge">Awaiting review</span>;
}

export function ModBadge({ m }: { m: Study["modality"] }) {
  return <span className="mod" title={MODALITY_NAME[m]}>{m}</span>;
}

export function ScoreRow({ label, score, positive, sub }: { label: ReactNode; score: number; positive: boolean; sub?: ReactNode }) {
  const cls = positive ? (score >= 0.7 ? "bar hi" : "bar pos") : "bar";
  return (
    <div className="score">
      <div>
        <div style={{ fontWeight: positive ? 600 : 400 }}>{label}</div>
        {sub && <div className="small muted">{sub}</div>}
      </div>
      <div className={cls}><i style={{ width: `${Math.min(100, score * 100)}%` }} /></div>
      <div className="num small" style={{ textAlign: "right" }}>{score.toFixed(2)}</div>
    </div>
  );
}

export function PatientPicker({ value, onChange }: { value: number | null; onChange: (id: number | null) => void }) {
  const [list, setList] = useState<Patient[]>([]);
  useEffect(() => { api.patients().then(setList).catch(() => setList([])); }, []);
  return (
    <label className="field">
      Patient
      <select value={value ?? ""} onChange={(e) => onChange(e.target.value ? Number(e.target.value) : null)}>
        <option value="">Not linked (anonymous test)</option>
        {list.map((p) => <option key={p.id} value={p.id}>{p.mrn}{p.display_name ? ` - ${p.display_name}` : ""}</option>)}
      </select>
    </label>
  );
}

export function DropZone({ accept, multiple, hint, onFiles, busy }: {
  accept: string; multiple?: boolean; hint: ReactNode; onFiles: (f: File[]) => void; busy?: boolean;
}) {
  const ref = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div className={`drop ${over ? "over" : ""}`} onClick={() => !busy && ref.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); if (!busy && e.dataTransfer.files.length) onFiles(Array.from(e.dataTransfer.files)); }}>
      {busy ? <div className="row" style={{ justifyContent: "center" }}><span className="spinner" /> Analysing...</div> : <>
        <strong>Drop files here or click to choose</strong>
        <span className="small muted">{hint}</span>
      </>}
      <input ref={ref} type="file" hidden accept={accept} multiple={multiple}
        onChange={(e) => { if (e.target.files?.length) onFiles(Array.from(e.target.files)); e.target.value = ""; }} />
    </div>
  );
}

export function SamplePicker({ kind, onRun, busy }: { kind: "ecg" | "xray" | "ct"; onRun: (s: Sample) => void; busy?: boolean }) {
  const [list, setList] = useState<Sample[]>([]);
  useEffect(() => { api.samples(kind).then(setList).catch(() => setList([])); }, [kind]);
  if (!list.length) return null;
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="small muted">Or open a public test case</div>
      {list.map((s) => (
        <button key={s.id} className="btn" style={{ justifyContent: "space-between", textAlign: "left", whiteSpace: "normal" }}
          disabled={busy} onClick={() => onRun(s)}>
          <span><strong style={{ fontWeight: 600 }}>{s.title}</strong><br /><span className="small muted">{s.description}</span></span>
          <span className="small muted">Open</span>
        </button>
      ))}
    </div>
  );
}

export function ReviewPanel({ study, onSaved }: { study: Study; onSaved: (s: Study) => void }) {
  const [reviewer, setReviewer] = useState(() => localStorage.getItem("lifexray.reviewer") || "");
  const [note, setNote] = useState(study.review.note);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const save = async (status: string) => {
    if (!reviewer.trim()) { setErr("Enter your name first."); return; }
    setBusy(true); setErr("");
    try {
      localStorage.setItem("lifexray.reviewer", reviewer.trim());
      onSaved(await api.review(study.id, { status, note, reviewer: reviewer.trim() }));
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  return (
    <div className="card">
      <div className="card-head"><h3>Clinician review</h3><ReviewBadge s={study} /></div>
      <div className="card-pad stack">
        {study.review.reviewer && <div className="small muted">Last review by {study.review.reviewer}, {fmtDate(study.review.at)}</div>}
        <label className="field">Your name<input type="text" value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Dr. ..." /></label>
        <label className="field">Note<textarea value={note} onChange={(e) => setNote(e.target.value)} placeholder="Agree / disagree, what you saw" /></label>
        {err && <div className="notice bad">{err}</div>}
        <div className="row">
          <button className="btn primary" disabled={busy} onClick={() => save("confirmed")}>Confirm AI result</button>
          <button className="btn" disabled={busy} onClick={() => save("corrected")}>Mark as corrected</button>
        </div>
        <div className="row">
          <a className="btn small" href={api.reportUrl(study.id)} target="_blank" rel="noreferrer">PDF report</a>
          {study.patient_id && <Link className="btn small" to={`/patients/${study.patient_id}`}>Patient {study.patient_mrn}</Link>}
        </div>
      </div>
    </div>
  );
}

export function Disclaimer() {
  return <div className="small muted" style={{ marginTop: 14 }}>
    AI output for clinical decision support. It is not a diagnosis and must be checked by a qualified clinician.
  </div>;
}

export function Loading({ text = "Loading..." }: { text?: string }) {
  return <div className="empty"><span className="spinner" /> <div style={{ marginTop: 8 }}>{text}</div></div>;
}

export function useStudyPoll(id: number | null, onDone?: (s: Study) => void) {
  const [study, setStudy] = useState<Study | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!id) return;
    let stop = false;
    let timer: number;
    const tick = async () => {
      try {
        const s = await api.study(id);
        if (stop) return;
        setStudy(s);
        if (s.status === "queued" || s.status === "running") timer = window.setTimeout(tick, 2500);
        else onDone?.(s);
      } catch (e: any) { if (!stop) setError(e.message); }
    };
    tick();
    return () => { stop = true; clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);
  return { study, setStudy, error };
}
