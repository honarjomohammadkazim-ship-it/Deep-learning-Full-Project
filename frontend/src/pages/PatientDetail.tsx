import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, fmtDate, MODALITY_NAME, type Patient } from "../api";
import { Loading, ModBadge, ReviewBadge, StatusBadge } from "../components/common";

export default function PatientDetail() {
  const { id } = useParams();
  const [p, setP] = useState<Patient | null>(null);
  const [err, setErr] = useState("");
  const nav = useNavigate();
  useEffect(() => { api.patient(Number(id)).then(setP).catch((e) => setErr(e.message)); }, [id]);
  if (err) return <div className="notice bad">{err}</div>;
  if (!p) return <Loading />;

  const del = async () => {
    if (!window.confirm(`Delete patient ${p.mrn} and all ${p.n_studies} studies? This cannot be undone.`)) return;
    await api.deletePatient(p.id);
    nav("/patients");
  };
  const hr = (p.studies || []).filter((s) => s.status === "done" && s.summary.heart_rate_bpm)
    .map((s) => ({ t: s.created_at, v: s.summary.heart_rate_bpm as number, m: s.modality })).reverse();

  return (
    <>
      <div className="page-head">
        <div>
          <div className="small muted"><Link to="/patients">Patients</Link> / {p.mrn}</div>
          <h1 style={{ marginTop: 4 }}>{p.display_name || p.mrn}</h1>
          <p>Record {p.mrn} &middot; {p.sex || "sex not set"} &middot; {p.birth_year ? `born ${p.birth_year}` : "birth year not set"}</p>
        </div>
        <div className="row">
          <Link className="btn" to={`/ecg?patient=${p.id}`}>ECG</Link>
          <Link className="btn" to={`/xray?patient=${p.id}`}>Chest X-ray</Link>
          <Link className="btn" to={`/ct?patient=${p.id}`}>CT</Link>
          <Link className="btn primary" to={`/vitals?patient=${p.id}`}>Measure pulse</Link>
          <button className="btn danger" onClick={del}>Delete</button>
        </div>
      </div>
      {hr.length > 1 && (
        <div className="card card-pad" style={{ marginBottom: 16 }}>
          <h3>Heart rate over time</h3>
          <TrendLine points={hr} />
        </div>)}
      <div className="card">
        <div className="card-head"><h3>Studies</h3><span className="small muted">{p.studies?.length || 0} total</span></div>
        {!p.studies?.length ? <div className="empty">No studies for this patient yet.</div> : (
          <table className="tbl">
            <thead><tr><th>#</th><th>Type</th><th>Result</th><th>Status</th><th>Review</th><th>Time</th></tr></thead>
            <tbody>{p.studies.map((s) => (
              <tr key={s.id} className="click" onClick={() => nav(`/studies/${s.id}`)}>
                <td className="num muted">{s.id}</td><td style={{ whiteSpace: "nowrap" }}><ModBadge m={s.modality} /> <span className="small muted">{MODALITY_NAME[s.modality]}</span></td>
                <td>{s.summary.headline || s.error || s.input_name}</td><td><StatusBadge s={s} /></td>
                <td>{s.status === "done" && <ReviewBadge s={s} />}</td><td className="small muted">{fmtDate(s.created_at)}</td>
              </tr>))}</tbody>
          </table>)}
      </div>
    </>
  );
}

function TrendLine({ points }: { points: { t: string; v: number; m: string }[] }) {
  const W = 760, H = 140, pad = 28;
  const vs = points.map((p) => p.v);
  const lo = Math.min(40, ...vs) - 5, hi = Math.max(120, ...vs) + 5;
  const x = (i: number) => pad + (i / Math.max(points.length - 1, 1)) * (W - pad * 2);
  const y = (v: number) => H - pad - ((v - lo) / (hi - lo)) * (H - pad * 2);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: 150 }}>
      <rect x={pad} y={y(100)} width={W - 2 * pad} height={y(60) - y(100)} fill="var(--ok-soft)" />
      <text x={W - pad} y={y(100) - 4} textAnchor="end" fontSize="10" fill="var(--muted)">usual resting range 60-100 bpm</text>
      <polyline fill="none" stroke="var(--accent)" strokeWidth="2" points={points.map((p, i) => `${x(i)},${y(p.v)}`).join(" ")} />
      {points.map((p, i) => <g key={i}><circle cx={x(i)} cy={y(p.v)} r="3.5" fill="var(--accent)" />
        <text x={x(i)} y={y(p.v) - 8} textAnchor="middle" fontSize="10" fill="var(--ink-2)">{Math.round(p.v)} {p.m === "ECG" ? "ECG" : "cam"}</text></g>)}
    </svg>
  );
}
