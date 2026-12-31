import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDate } from "../api";
import { Loading } from "../components/common";

export default function AuditPage() {
  const [rows, setRows] = useState<any[] | null>(null);
  useEffect(() => { api.audit().then(setRows).catch(() => setRows([])); }, []);
  return (
    <>
      <div className="page-head"><div><h1>Audit log</h1><p>Who did what and when: analyses, reviews, report exports and deletions. Hospitals need this trail for any clinical software test.</p></div></div>
      <div className="card">
        {rows === null ? <Loading /> : rows.length === 0 ? <div className="empty">Nothing recorded yet.</div> : (
          <table className="tbl"><thead><tr><th>Time</th><th>Action</th><th>Detail</th><th>Patient</th><th>Study</th></tr></thead>
            <tbody>{rows.map((r, i) => (
              <tr key={i}><td className="small muted">{fmtDate(r.at)}</td><td className="mono small">{r.action}</td><td>{r.detail}</td>
                <td>{r.patient_id ? <Link to={`/patients/${r.patient_id}`}>#{r.patient_id}</Link> : "-"}</td>
                <td>{r.study_id ? <Link to={`/studies/${r.study_id}`}>#{r.study_id}</Link> : "-"}</td></tr>))}</tbody></table>)}
      </div>
    </>
  );
}
