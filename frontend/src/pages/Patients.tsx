import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, fmtDate, type Patient } from "../api";
import { Loading } from "../components/common";

export default function Patients() {
  const [rows, setRows] = useState<Patient[] | null>(null);
  const [q, setQ] = useState("");
  const [form, setForm] = useState({ mrn: "", display_name: "", sex: "", birth_year: "" });
  const [err, setErr] = useState("");
  const nav = useNavigate();
  const load = () => api.patients(q).then(setRows).catch(() => setRows([]));
  useEffect(() => { load(); }, [q]); // eslint-disable-line react-hooks/exhaustive-deps

  const add = async () => {
    setErr("");
    try {
      const p = await api.createPatient({ mrn: form.mrn, display_name: form.display_name, sex: form.sex,
        birth_year: form.birth_year ? Number(form.birth_year) : null });
      setForm({ mrn: "", display_name: "", sex: "", birth_year: "" });
      nav(`/patients/${p.id}`);
    } catch (e: any) { setErr(e.message); }
  };

  return (
    <>
      <div className="page-head"><div><h1>Patients</h1>
        <p>Use the hospital record number or a study code. For research tests, leave the name empty so no personal data is stored.</p></div></div>
      <div className="split">
        <div className="card">
          <div className="card-head"><input type="text" placeholder="Search record number or name" value={q} onChange={(e) => setQ(e.target.value)} style={{ maxWidth: 320 }} /></div>
          {rows === null ? <Loading /> : rows.length === 0 ? <div className="empty">No patients yet.</div> : (
            <table className="tbl">
              <thead><tr><th>Record</th><th>Name</th><th>Sex</th><th>Born</th><th>Studies</th><th>Flagged</th><th>Added</th></tr></thead>
              <tbody>{rows.map((p) => (
                <tr key={p.id} className="click" onClick={() => nav(`/patients/${p.id}`)}>
                  <td className="mono">{p.mrn}</td><td>{p.display_name || <span className="muted">-</span>}</td><td>{p.sex || "-"}</td>
                  <td className="num">{p.birth_year || "-"}</td><td className="num">{p.n_studies}</td>
                  <td>{p.n_flagged ? <span className="badge warn">{p.n_flagged}</span> : <span className="muted">0</span>}</td>
                  <td className="small muted">{fmtDate(p.created_at)}</td>
                </tr>))}</tbody>
            </table>)}
        </div>
        <div className="card">
          <div className="card-head"><h3>Add patient</h3></div>
          <div className="card-pad stack">
            <label className="field">Record number *<input type="text" value={form.mrn} onChange={(e) => setForm({ ...form, mrn: e.target.value })} placeholder="e.g. MRN-000123 or TEST-01" /></label>
            <label className="field">Name (optional)<input type="text" value={form.display_name} onChange={(e) => setForm({ ...form, display_name: e.target.value })} /></label>
            <div className="grid g2">
              <label className="field">Sex<select value={form.sex} onChange={(e) => setForm({ ...form, sex: e.target.value })}><option value="">-</option><option>F</option><option>M</option></select></label>
              <label className="field">Birth year<input type="number" value={form.birth_year} onChange={(e) => setForm({ ...form, birth_year: e.target.value })} /></label>
            </div>
            {err && <div className="notice bad">{err}</div>}
            <button className="btn primary" disabled={!form.mrn.trim()} onClick={add}>Add patient</button>
          </div>
        </div>
      </div>
    </>
  );
}
