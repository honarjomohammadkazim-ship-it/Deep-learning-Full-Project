// Thin client for the FastAPI backend.

export type Modality = "ECG" | "CXR" | "CT" | "VITALS";

export interface Patient {
  id: number; mrn: string; display_name: string; sex: string; birth_year: number | null;
  notes: string; created_at: string; n_studies: number; n_flagged: number; studies?: Study[];
}

export interface Study<R = any> {
  id: number; modality: Modality; status: "queued" | "running" | "done" | "failed";
  patient_id: number | null; patient_mrn: string | null; input_name: string;
  summary: { headline?: string; [k: string]: any }; flagged: boolean; error: string;
  created_at: string; finished_at: string | null; queue_position: number;
  review: { status: "pending" | "confirmed" | "corrected"; note: string; reviewer: string; at: string | null };
  result: R | null;
}

export interface Sample { id: string; title: string; description: string; files: string[]; truth?: string; source?: string }

const token = () => localStorage.getItem("lifexray.token") || "";

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string>) };
  if (token()) headers["x-api-token"] = token();
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not json */ }
    throw new Error(msg);
  }
  if (res.status === 204) return undefined as T;
  return res.json();
}

const json = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  system: () => req<any>("/api/system"),
  patients: (q = "") => req<Patient[]>(`/api/patients?q=${encodeURIComponent(q)}`),
  patient: (id: number) => req<Patient>(`/api/patients/${id}`),
  createPatient: (p: Partial<Patient>) => req<Patient>("/api/patients", json(p)),
  updatePatient: (id: number, p: Partial<Patient>) => req<Patient>(`/api/patients/${id}`, { ...json(p), method: "PATCH" }),
  deletePatient: (id: number) => req<void>(`/api/patients/${id}`, { method: "DELETE" }),
  studies: (params: Record<string, string | number | boolean | undefined> = {}) => {
    const q = Object.entries(params).filter(([, v]) => v !== undefined && v !== "").map(([k, v]) => `${k}=${v}`).join("&");
    return req<Study[]>(`/api/studies${q ? "?" + q : ""}`);
  },
  study: (id: number) => req<Study>(`/api/studies/${id}`),
  deleteStudy: (id: number) => req<void>(`/api/studies/${id}`, { method: "DELETE" }),
  review: (id: number, body: { status: string; note: string; reviewer: string }) => req<Study>(`/api/studies/${id}/review`, json(body)),
  audit: () => req<any[]>("/api/audit"),
  samples: (kind: "ecg" | "xray" | "ct") => req<Sample[]>(`/api/samples/${kind}`),
  runSample: (kind: "ecg" | "xray" | "ct", id: string, patientId?: number | null) =>
    req<Study>(`/api/${kind}/samples/${encodeURIComponent(id)}${patientId ? `?patient_id=${patientId}` : ""}`, { method: "POST" }),
  upload: (kind: "ecg" | "xray" | "ct", files: File[], patientId?: number | null) => {
    const fd = new FormData();
    if (kind === "ecg") files.forEach((f) => fd.append("files", f));
    else fd.append("file", files[0]);
    if (patientId) fd.append("patient_id", String(patientId));
    return req<Study>(`/api/${kind}/analyze`, { method: "POST", body: fd });
  },
  vitals: (times_s: number[], rgb: number[][], method: string, patient_id?: number | null) =>
    req<Study>("/api/vitals/analyze", json({ times_s, rgb, method, patient_id: patient_id || null })),
  vitalsVideo: (file: File, method: string, patientId?: number | null) => {
    const fd = new FormData();
    fd.append("file", file); fd.append("method", method);
    if (patientId) fd.append("patient_id", String(patientId));
    return req<Study>("/api/vitals/video", { method: "POST", body: fd });
  },
  meshUrl: (id: number) => `/api/studies/${id}/mesh${token() ? `?token=${token()}` : ""}`,
  reportUrl: (id: number) => `/api/studies/${id}/report.pdf${token() ? `?token=${token()}` : ""}`,
};

export const MODALITY_NAME: Record<Modality, string> = { ECG: "ECG", CXR: "Chest X-ray", CT: "CT 3D body", VITALS: "Camera vitals" };
export const fmtDate = (s: string | null) => (s ? new Date(s).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "-");
