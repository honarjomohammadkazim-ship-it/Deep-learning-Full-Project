import { useEffect, useState } from "react";
import { Loading } from "../components/common";

// Shows reports/validation.json, written by ml/build_validation_report.py from the real test runs.
export default function ModelsPage() {
  const [v, setV] = useState<any | null>(null);
  const [err, setErr] = useState("");
  const [mv, setMv] = useState<any | null>(null);
  useEffect(() => { fetch("/api/mirror/validation").then((r) => (r.ok ? r.json() : null)).then(setMv).catch(() => setMv(null)); }, []);
  useEffect(() => { fetch("/api/validation").then((r) => (r.ok ? r.json() : Promise.reject(r.statusText))).then(setV).catch((e) => setErr(String(e))); }, []);
  if (err) return <div className="notice warn">Validation results are not available yet ({err}). Run the training and evaluation scripts first.</div>;
  if (!v) return <Loading />;
  const pct = (x: number | null | undefined, d = 3) => (x == null || Number.isNaN(x) ? "-" : x.toFixed(d));
  return (
    <>
      <div className="page-head"><div><h1>Model validation</h1>
        <p>How well each AI part performs on data it never saw during training. These numbers come from the evaluation scripts in the project
          and are what a hospital test committee should look at first.</p></div>
        <div className="small muted">Generated {v.generated}</div></div>

      {v.ecg && <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head"><h3>ECG diagnosis: model comparison (PTB-XL test fold, {v.ecg.n_test} ECGs from unseen patients)</h3></div>
        <table className="tbl"><thead><tr><th>Model</th><th>Type</th><th>Parameters</th><th>Macro AUC</th><th>Macro F1</th>{v.ecg.classes.map((c: string) => <th key={c}>AUC {c}</th>)}<th>CPU ms / ECG</th></tr></thead>
          <tbody>{v.ecg.models.map((m: any) => (
            <tr key={m.tag} style={{ fontWeight: m.deployed ? 600 : 400, background: m.deployed ? "var(--accent-soft)" : undefined }}>
              <td>{m.name}{m.deployed ? " (in the app)" : ""}</td><td className="small">{m.family}</td><td className="num">{m.params ? (m.params / 1e6).toFixed(2) + " M" : "-"}</td>
              <td className="num">{pct(m.macro_auc)}</td><td className="num">{pct(m.macro_f1)}</td>
              {v.ecg.classes.map((c: string) => <td key={c} className="num">{pct(m.per_class_auc[c])}</td>)}
              <td className="num">{m.cpu_ms ? m.cpu_ms.toFixed(1) : "-"}</td></tr>))}</tbody></table>
      </div>}

      <div className="grid g2" style={{ marginBottom: 16 }}>
        {v.ecg_deployed && <div className="card">
          <div className="card-head"><h3>ECG model in the app: per finding</h3></div>
          <table className="tbl"><thead><tr><th>Finding</th><th>Cases</th><th>Sensitivity</th><th>Specificity</th><th>AUC</th></tr></thead>
            <tbody>{Object.entries(v.ecg_deployed.per_class).map(([k, m]: any) => (
              <tr key={k}><td>{k}</td><td className="num">{m.n_pos}</td><td className="num">{pct(m.sensitivity)}</td><td className="num">{pct(m.specificity)}</td><td className="num">{pct(m.auc)}</td></tr>))}</tbody></table>
        </div>}
        {v.ablation && <div className="card">
          <div className="card-head"><h3>Ablation study (same 10-epoch budget)</h3></div>
          <table className="tbl"><thead><tr><th>Variant</th><th>Macro AUC</th><th>Change</th></tr></thead>
            <tbody>{v.ablation.map((a: any) => <tr key={a.tag}><td>{a.name}</td><td className="num">{pct(a.macro_auc)}</td>
              <td className="num" style={{ color: a.delta < 0 ? "var(--bad)" : "var(--ok)" }}>{a.delta == null ? "-" : (a.delta > 0 ? "+" : "") + a.delta.toFixed(3)}</td></tr>)}</tbody></table>
        </div>}
      </div>

      <div className="grid g2">
        {v.other?.map((o: any) => (
          <div key={o.title} className="card">
            <div className="card-head"><h3>{o.title}</h3></div>
            <div className="card-pad">
              <dl className="kv">{o.rows.map((r: [string, string]) => <><dt key={r[0]}>{r[0]}</dt><dd key={r[0] + "v"}>{r[1]}</dd></>)}</dl>
              {o.note && <div className="small muted" style={{ marginTop: 10 }}>{o.note}</div>}
            </div>
          </div>))}
      </div>
      {v.figures?.length > 0 && <div className="grid g2" style={{ marginTop: 16 }}>
        {v.figures.map((f: any) => <div key={f.file} className="card card-pad"><h3 style={{ marginBottom: 8 }}>{f.title}</h3><img src={`/api/figures/${f.file}`} alt={f.title} style={{ width: "100%" }} /></div>)}
      </div>}
      {mv && <MirrorValidation m={mv} pct={pct} />}
    </>
  );
}

const MODEL_NAMES: Record<string, [string, string]> = {
  mlp: ["MLP", "deep, window flattened"], cnn: ["1D-CNN", "deep, convolution over time"], gru: ["GRU", "deep, recurrent"],
  tcn: ["TCN", "deep, causal dilated convolution"], transformer: ["Transformer", "deep, causal self-attention"],
  random_forest: ["Random forest", "classical, frame + speed features"], grad_boost: ["Gradient boosting", "classical, frame + speed features"],
  rule: ["Knee-angle rule", "no learning"],
};

// Anatomy Mirror: temporal (squat phase) models, written by ml/mirror/temporal/train_temporal.py.
function MirrorValidation({ m, pct }: { m: any; pct: (x: number | null | undefined, d?: number) => string }) {
  const order = Object.keys(m.models).sort((a, b) => m.models[b].f1.mean - m.models[a].f1.mean);
  const live = m.deployed?.kind;
  const ms = (a: any, d = 3) => `${pct(a.mean, d)} ± ${pct(a.sd, d)}`;
  return (
    <>
      <div className="page-head" style={{ marginTop: 28 }}><div><h1 style={{ fontSize: 22 }}>Anatomy Mirror: movement models</h1>
        <p>Squat phase (standing, descending, bottom, ascending) from the last second of body points, and repetitions counted from it.
          {" "}{m.data.people} people, {m.data.recordings} recordings, {m.data.frames.toLocaleString()} frames. {m.evaluation}.</p></div></div>
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head"><h3>Model comparison (people never seen in training)</h3></div>
        <table className="tbl"><thead><tr><th>Model</th><th>Type</th><th>Parameters</th><th>Phase macro F1</th><th>Accuracy</th><th>F1 front / side camera</th><th>Rep error per video</th><th>Exact rep count</th><th>CPU ms</th></tr></thead>
          <tbody>{order.map((k) => { const r = m.models[k]; return (
            <tr key={k} style={{ fontWeight: k === live ? 600 : 400, background: k === live ? "var(--accent-soft)" : undefined }}>
              <td>{MODEL_NAMES[k]?.[0] ?? k}{k === live ? " (in the app)" : ""}</td><td className="small">{MODEL_NAMES[k]?.[1]}</td>
              <td className="num">{m.params?.[k] ? (m.params[k] / 1000).toFixed(0) + " k" : "-"}</td>
              <td className="num">{ms(r.f1)}</td><td className="num">{ms(r.acc)}</td>
              <td className="num">{pct(r.f1_front)} / {pct(r.f1_side)}</td><td className="num">{ms(r.rep_mae, 2)}</td>
              <td className="num">{Math.round(r.rep_exact.mean * 100)}%</td>
              <td className="num">{m.latency_ms?.[k] ? m.latency_ms[k].toFixed(1) : "-"}</td></tr>); })}</tbody></table>
        <div className="card-pad small muted">Reference labels come from an offline analysis of the front camera (hip height in the picture, smoothed
          with past and future frames); the side recording of the same squats gets the same labels after time alignment. The live models see only the past.
          Repetition count check: the reference agrees with an independent 3D knee-angle count for {m.label_check.same_count} of {m.label_check.recordings} front videos.
          {m.app_counter && <> The app's earlier counter (entries into the "squat" pose) had an error of {pct(m.app_counter.rep_mae, 2)} reps per video on people 17-20;
          the phase model {pct(m.app_counter.tcn_rep_mae_same_videos, 2)} on the same videos.</>}</div>
      </div>
      <div className="grid g2" style={{ marginBottom: 16 }}>
        <div className="card">
          <div className="card-head"><h3>Ablations (TCN, 5 folds)</h3></div>
          <table className="tbl"><thead><tr><th>Variant</th><th>Phase macro F1</th></tr></thead>
            <tbody>{Object.entries(m.ablations).map(([k, a]: any) => <tr key={k}><td>{k}</td><td className="num">{pct(a.f1_mean)} ± {pct(a.f1_sd)}</td></tr>)}</tbody></table>
        </div>
        <div className="card">
          <div className="card-head"><h3>Movement autoencoder (synthetic form faults)</h3></div>
          <table className="tbl"><thead><tr><th>Fault added to real squats</th><th>ROC AUC</th></tr></thead>
            <tbody>{Object.entries(m.autoencoder).map(([k, a]: any) => <tr key={k}><td>{k.replace("_", " ")}</td><td className="num">{pct(a.auc_mean)} ± {pct(a.auc_sd)}</td></tr>)}</tbody></table>
          <div className="card-pad small muted">The faults are made by moving body points of real test squats (knees inwards, trunk forward, heels up,
            hips sideways). 0.5 means the autoencoder cannot tell them apart. No real faulty squats were available.</div>
        </div>
      </div>
      {m.figures?.length > 0 && <div className="grid g2">
        {m.figures.map((f: any) => <div key={f.file} className="card card-pad"><h3 style={{ marginBottom: 8 }}>{f.title}</h3><img src={`/api/mirror/figures/${f.file}`} alt={f.title} style={{ width: "100%" }} /></div>)}
      </div>}
    </>
  );
}
