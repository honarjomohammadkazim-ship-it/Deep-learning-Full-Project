import { useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, fmtDate, type Study } from "../api";
import { Disclaimer, DropZone, PatientPicker, ReviewPanel, SamplePicker } from "../components/common";
import { BodyViewer, type Structure } from "../viewers/BodyViewer";

export default function CtPage() {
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
      <div className="page-head"><div><h1>CT 3D body</h1>
        <p>Turns a CT scan into a labelled 3D model of the patient's own organs, bones, muscles and vessels (up to 117 structures),
          measures each one, and runs routine screening checks: liver fat, spleen size, bone density, kidney size and aorta width.</p></div></div>
      <div className="split">
        <div className="card card-pad stack">
          <DropZone accept=".nii,.gz,.zip" busy={busy} hint="NIfTI (.nii / .nii.gz) or a ZIP file with the DICOM slices of one CT series."
            onFiles={(f) => run(() => api.upload("ct", f, patient))} />
          {err && <div className="notice bad">{err}</div>}
          <SamplePicker kind="ct" busy={busy} onRun={(s) => run(() => api.runSample("ct", s.id, patient))} />
        </div>
        <div className="card card-pad stack"><PatientPicker value={patient} onChange={setPatient} />
          <div className="small muted">Runs in the background: about 30 seconds to a few minutes on a normal computer, depending on scan size.
            You can keep working; the study shows up in the worklist when it is ready.</div></div>
      </div>
    </>
  );
}

export function CtStudyView({ study, onChange }: { study: Study; onChange: (s: Study) => void }) {
  const r = study.result;
  const [visible, setVisible] = useState<Record<string, boolean>>({});
  const [ghost, setGhost] = useState(false);
  const [cut, setCut] = useState(1);
  const [sel, setSel] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const structures: Structure[] = r?.structures || [];
  const selRow = structures.find((s) => s.name === sel);
  const filtered = useMemo(() => structures.filter((s) => s.label.toLowerCase().includes(q.toLowerCase())), [structures, q]);

  if (study.status !== "done" || !r) {
    return <div className="card card-pad stack" style={{ maxWidth: 640 }}>
      <h2>CT study #{study.id}</h2>
      <div className="row"><span className="spinner" /> {study.status === "queued" ? `Waiting in queue${study.queue_position ? ` (position ${study.queue_position})` : ""}` : "Segmenting the scan..."}</div>
      <div className="small muted">This page updates by itself. Large scans can take a few minutes on a CPU.</div>
    </div>;
  }

  return (
    <>
      <div className="page-head">
        <div>
          <div className="small muted">Study #{study.id} &middot; CT &middot; {fmtDate(study.created_at)}{study.patient_mrn ? ` · ${study.patient_mrn}` : ""}</div>
          <h1 style={{ marginTop: 4 }}>{study.summary.headline}</h1>
          <p>{structures.length} structures found &middot; scan {r.shape.join(" x ")} voxels, {r.spacing_mm.join(" x ")} mm</p>
        </div>
        <a className="btn" href={api.meshUrl(study.id)} download>Download 3D model (.glb)</a>
      </div>
      <div className="split">
        <div className="stack">
          <div className="viewer">
            <div className="viewer-bar">
              <div className="vchip" style={{ display: "flex", flexWrap: "wrap", maxWidth: "70%" }}>
                {r.systems.map((s: any) => (
                  <button key={s.system} className={visible[s.system] !== false ? "on" : ""}
                    onClick={() => setVisible({ ...visible, [s.system]: visible[s.system] === false })}>
                    <i style={{ display: "inline-block", width: 8, height: 8, borderRadius: 2, marginRight: 5, background: `rgb(${s.color.map((c: number) => c * 255).join(",")})` }} />
                    {s.name}
                  </button>))}
              </div>
              <div className="vchip"><button className={ghost ? "on" : ""} onClick={() => setGhost(!ghost)}>X-ray view</button></div>
            </div>
            <BodyViewer url={api.meshUrl(study.id)} structures={structures} visible={visible} ghost={ghost} cut={cut} selected={sel} onSelect={setSel} />
            <div style={{ position: "absolute", left: 10, right: 10, bottom: 10, display: "flex", gap: 8, justifyContent: "space-between", alignItems: "flex-end" }}>
              <div className="vchip row"><label className="row small">Cut from front <input type="range" min="0.05" max="1" step="0.01" value={cut} onChange={(e) => setCut(+e.target.value)} /></label></div>
              {selRow ? <div className="vchip" style={{ fontSize: 13 }}>
                <strong>{selRow.label}</strong> &middot; {selRow.volume_ml} mL &middot; {selRow.mean_hu} HU <button onClick={() => setSel(null)}>x</button></div>
                : <div className="vchip small">Click a structure to measure it. Drag to rotate, scroll to zoom.</div>}
            </div>
          </div>
          <div className="grid g2">
            <div className="card card-pad"><h3 style={{ marginBottom: 8 }}>Axial slice</h3><img src={r.previews.axial} alt="axial" style={{ width: "100%", borderRadius: 6 }} /></div>
            <div className="card card-pad"><h3 style={{ marginBottom: 8 }}>Coronal slice</h3><img src={r.previews.coronal} alt="coronal" style={{ width: "100%", borderRadius: 6 }} /></div>
          </div>
        </div>
        <div className="stack">
          <div className="card">
            <div className="card-head"><h3>Screening checks</h3></div>
            <table className="tbl"><tbody>
              {r.screening.map((s: any) => (
                <tr key={s.title} title={`${s.rule} (${s.reference})`}>
                  <td><div style={{ fontWeight: 500 }}>{s.title}</div><div className="small muted">{s.rule}</div></td>
                  <td className="num" style={{ whiteSpace: "nowrap", fontWeight: 600, color: s.status === "attention" ? "var(--warn)" : undefined }}>{s.value} {s.unit}</td>
                </tr>))}
              {!r.screening.length && <tr><td className="muted">The organs needed for screening are not in this scan.</td></tr>}
            </tbody></table>
            <div className="card-pad small muted">Cut-offs come from published studies (hover a row for the reference). They prompt a closer look; they are not a diagnosis.</div>
          </div>
          <div className="card">
            <div className="card-head"><h3>Structures</h3><input type="text" placeholder="Search" value={q} onChange={(e) => setQ(e.target.value)} style={{ maxWidth: 160 }} /></div>
            <div style={{ maxHeight: 340, overflow: "auto" }}>
              <table className="tbl"><thead><tr><th>Name</th><th>mL</th><th>HU</th></tr></thead><tbody>
                {filtered.map((s) => (
                  <tr key={s.id} className="click" onClick={() => setSel(s.name)} style={{ background: sel === s.name ? "var(--accent-soft)" : undefined }}>
                    <td>{s.label}</td><td className="num">{s.volume_ml}</td><td className="num">{s.mean_hu}</td></tr>))}
              </tbody></table>
            </div>
          </div>
          <ReviewPanel study={study} onSaved={onChange} />
          <div className="small muted">{r.model.name}, {r.model.mode}.</div>
          <Disclaimer />
        </div>
      </div>
    </>
  );
}
