// Anatomy Mirror - standing posture screen from the body landmarks of one frame (or the average of many).
// Every value says how it was measured; a value that cannot be measured from this view is null with a reason.
// Landmarks: MediaPipe image landmarks (x, y in 0..1 of the picture, y down) with visibility.

const VIS = 0.7;
const deg = r => r * 180 / Math.PI;
const round1 = v => Math.round(v * 10) / 10;

export const POSTURE_RULES = {
  shoulder_tilt: { name: "Shoulder tilt", unit: "°", limit: 2.0,
    rule: "Angle of the line through both shoulders. Level is 0°. Above 2° is marked uneven.",
    source: "App rule. Photo-based posture tools measure the same angle (Ferreira et al., Clinics 2010, SAPO)." },
  hip_tilt: { name: "Hip tilt", unit: "°", limit: 2.0,
    rule: "Angle of the line through both hip joints. Level is 0°. Above 2° is marked uneven.",
    source: "App rule (same method as shoulder tilt)." },
  head_tilt: { name: "Head side tilt", unit: "°", limit: 4.0,
    rule: "Angle of the line through both ears. Above 4° is marked tilted.",
    source: "App rule." },
  head_forward: { name: "Ear-shoulder angle (side view)", unit: "°", limit: 50,
    rule: "Angle between the horizontal and the line from the shoulder to the ear, seen from the side. Lower means the head sits further forward. Below 50° is marked forward.",
    source: "Similar to the craniovertebral angle, where below about 48-50° is usually called forward head posture (Yip et al., Manual Therapy 2008). This app measures from the shoulder joint, not the C7 vertebra, so use it to follow change over time." },
};

function line(L, a, b, aspect) {
  if ((L[a].visibility ?? 1) < VIS || (L[b].visibility ?? 1) < VIS) return null;
  return { dx: (L[a].x - L[b].x) * aspect, dy: (L[a].y - L[b].y) };
}

/** Which way the person faces: "front", "side" or "turned" (in between). */
export function viewOf(L, aspect) {
  const sh = line(L, 11, 12, aspect);
  const hipY = ((L[23].y + L[24].y) / 2), shY = ((L[11].y + L[12].y) / 2);
  if (!sh) return "unknown";
  const torso = Math.abs(hipY - shY) || 0.25;
  const r = Math.abs(sh.dx) / torso;
  return r > 0.55 ? "front" : r < 0.25 ? "side" : "turned";
}

function tilt(L, a, b, aspect, rule) {
  const l = line(L, a, b, aspect);
  if (!l) return { value: null, reason: "Not visible. Step back so your whole body is in view." };
  const ang = deg(Math.atan2(-l.dy, Math.abs(l.dx))) * Math.sign(l.dx || 1);   // + : the person's left side higher
  const v = round1(Math.abs(ang));
  return { value: v, side: ang > 0 ? "left higher" : ang < 0 ? "right higher" : "level", ok: v <= rule.limit };
}

/** L: 33 image landmarks, aspect: picture width / height. */
export function posture(L, world, aspect) {
  const view = viewOf(L, aspect);
  const out = { view };
  const R = POSTURE_RULES;
  if (view === "front") {
    out.shoulder_tilt = tilt(L, 11, 12, aspect, R.shoulder_tilt);
    out.hip_tilt = tilt(L, 23, 24, aspect, R.hip_tilt);
    out.head_tilt = tilt(L, 7, 8, aspect, R.head_tilt);
  } else {
    const why = { value: null, reason: "Face the camera to measure this." };
    out.shoulder_tilt = why; out.hip_tilt = why; out.head_tilt = why;
  }
  if (view === "side") {
    // use the side nearer the camera (the one the tracker sees better)
    const left = (L[7].visibility ?? 0) + (L[11].visibility ?? 0) >= (L[8].visibility ?? 0) + (L[12].visibility ?? 0);
    const ear = left ? 7 : 8, sh = left ? 11 : 12;
    const l = line(L, ear, sh, aspect);
    if (!l) out.head_forward = { value: null, reason: "Ear or shoulder not visible." };
    else {
      const v = round1(deg(Math.atan2(-l.dy, Math.abs(l.dx))));
      out.head_forward = { value: v, ok: v >= R.head_forward.limit };
    }
  } else out.head_forward = { value: null, reason: "Turn sideways to the camera to measure this." };
  return out;
}

/** Averages many frames of posture() into one result (median of each value). */
export function summarise(list) {
  const out = {};
  for (const k of Object.keys(POSTURE_RULES)) {
    const vals = list.map(p => p[k] && p[k].value).filter(v => v !== null && v !== undefined).sort((a, b) => a - b);
    if (vals.length < 5) { out[k] = { value: null, reason: (list.find(p => p[k] && p[k].reason) || { [k]: {} })[k].reason || "Not enough frames." }; continue; }
    const v = vals[vals.length >> 1], R = POSTURE_RULES[k];
    out[k] = { value: v, ok: k === "head_forward" ? v >= R.limit : v <= R.limit, n: vals.length };
  }
  return out;
}
