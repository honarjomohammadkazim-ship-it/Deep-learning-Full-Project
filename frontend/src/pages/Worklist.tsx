import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, fmtDate, type Study } from "../api";
import { Loading, ModBadge, ReviewBadge, StatusBadge } from "../components/common";

export default function Worklist() {
  const [rows, setRows] = useState<Study[] | null>(null);
  const [mod, setMod] = useState("");
  const [only, setOnly] = useState<"all" | "flagged" | "pending">("all");
  const nav = useNavigate();

  useEffect(() => {
    let t: number;
    const load = () => api.studies({ modality: mod, limit: 200 }).then((r) => {
      setRows(r);
      if (r.some((s) => s.status === "queued" || s.status === "running")) t = window.setTimeout(load, 4000);
    }).catch(() => setRows([]));
    load();
    return () => clearTimeout(t);
  }, [mod]);

  const shown = useMemo(() => (rows || []).filter((s) =>
    only === "flagged" ? s.flagged : only === "pending" ? s.review.status === "pending" && s.status === "done" : true), [rows, only]);
  const stats = useMemo(() => {
    const r = rows || [];
    return { total: r.length, flagged: r.filter((s) => s.flagged).length,
      pending: r.filter((s) => s.status === "done" && s.review.status === "pending").length,
      running: r.filter((s) => s.status === "queued" || s.status === "running").length };
  }, [rows]);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Worklist</h1>
          <p>Every analysis appears here. Flagged studies have at least one finding or measurement outside the usual range and should be read first.</p>
        </div>
        <div className="row">
          <Link className="btn" to="/ecg">New ECG</Link>
          <Link className="btn" to="/xray">New X-ray</Link>
          <Link className="btn" to="/ct">New CT</Link>
          <Link className="btn primary" to="/vitals">Measure pulse</Link>
        </div>
      </div>
      <div className="grid g4" style={{ marginBottom: 16 }}>
        <div className="card stat"><div className="k">Studies</div><div className="v">{stats.total}</div><div className="s">in this list</div></div>
        <div className="card stat"><div className="k">Needs attention</div><div className="v" style={{ color: "var(--warn)" }}>{stats.flagged}</div><div className="s">flagged by AI</div></div>
        <div className="card stat"><div className="k">Awaiting review</div><div className="v">{stats.pending}</div><div className="s">not yet checked by a clinician</div></div>
        <div className="card stat"><div className="k">In progress</div><div className="v">{stats.running}</div><div className="s">CT jobs run in the background</div></div>
      </div>
      <div className="card">
        <div className="card-head">
          <div className="seg">
            {(["all", "flagged", "pending"] as const).map((k) => (
              <button key={k} className={only === k ? "on" : ""} onClick={() => setOnly(k)}>
                {k === "all" ? "All" : k === "flagged" ? "Needs attention" : "Awaiting review"}
              </button>))}
          </div>
          <select style={{ width: 180 }} value={mod} onChange={(e) => setMod(e.target.value)}>
            <option value="">All types</option><option value="ECG">ECG</option><option value="CXR">Chest X-ray</option>
            <option value="CT">CT 3D body</option><option value="VITALS">Camera vitals</option>
          </select>
        </div>
        {rows === null ? <Loading /> : shown.length === 0 ? (
          <div className="empty">No studies yet. Start with an ECG, X-ray, CT or a camera pulse measurement.</div>
        ) : (
          <table className="tbl">
            <thead><tr><th>#</th><th>Type</th><th>Patient</th><th>Result</th><th>Status</th><th>Review</th><th>Time</th></tr></thead>
            <tbody>
              {shown.map((s) => (
                <tr key={s.id} className="click" onClick={() => nav(`/studies/${s.id}`)}>
                  <td className="num muted">{s.id}</td>
                  <td><ModBadge m={s.modality} /></td>
                  <td>{s.patient_mrn || <span className="muted">-</span>}</td>
                  <td style={{ maxWidth: 420 }}>{s.status === "failed" ? <span className="muted">{s.error}</span> : s.summary.headline || <span className="muted">{s.input_name}</span>}</td>
                  <td><StatusBadge s={s} /></td>
                  <td>{s.status === "done" ? <ReviewBadge s={s} /> : null}</td>
                  <td className="small muted">{fmtDate(s.created_at)}</td>
                </tr>))}
            </tbody>
          </table>)}
      </div>
    </>
  );
}
