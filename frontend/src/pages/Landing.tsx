import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import * as THREE from "three";

// Start page: a slowly turning reference anatomy (BodyParts3D) and the two parts of the app.
// The meshes are the same files the Anatomy Mirror uses (quantised positions, vertex colours).

type Layer = { name: string; file: string; nv: number; nt: number; min: number[]; size: number[];
  offsets: { pos: number; idx: number; col: number } };

const SHOW: Record<string, { opacity: number; tint?: number }> = {
  skin: { opacity: 0.1, tint: 0x9fd8e8 }, skeleton: { opacity: 0.95 }, heart: { opacity: 1 }, vessels: { opacity: 0.9 },
  lungs: { opacity: 0.55 }, organs: { opacity: 0.9 }, brain: { opacity: 0.9 },
};

async function loadAnatomy(group: THREE.Group, onProgress: (f: number) => void, signal: AbortSignal) {
  const base = "/mirror/assets/anatomy/";
  const man = await (await fetch(base + "manifest.json", { signal })).json();
  const layers: Layer[] = man.layers.filter((l: Layer) => SHOW[l.name]);
  let done = 0;
  for (const L of layers) {
    const buf = await (await fetch(base + L.file, { signal })).arrayBuffer();
    if (buf.byteLength < L.offsets.idx + L.nt * 12) continue;
    const q = new Uint16Array(buf, L.offsets.pos, L.nv * 3), pos = new Float32Array(L.nv * 3);
    for (let i = 0; i < L.nv * 3; i++) pos[i] = L.min[i % 3] + (q[i] / 65535) * L.size[i % 3];
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Uint8Array(buf, L.offsets.col, L.nv * 3), 3, true));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, L.offsets.idx, L.nt * 3), 1));
    g.computeVertexNormals();
    const s = SHOW[L.name];
    const skin = L.name === "skin";
    const mat = skin
      ? new THREE.MeshPhysicalMaterial({ color: s.tint, transparent: true, opacity: s.opacity, roughness: 0.35, metalness: 0,
          depthWrite: false, side: THREE.DoubleSide })
      : new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.05, transparent: s.opacity < 1, opacity: s.opacity });
    const mesh = new THREE.Mesh(g, mat);
    mesh.renderOrder = skin ? 10 : 1;
    group.add(mesh);
    onProgress(++done / layers.length);
  }
}

function AnatomyScene({ onReady }: { onReady: (f: number) => void }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(28, 1, 0.05, 50);
    camera.position.set(0, 0.98, 4.45);
    camera.lookAt(0, 0.97, 0);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8aa4b8, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(1.5, 2.5, 3); scene.add(key);
    const rim = new THREE.DirectionalLight(0x9fe3ff, 0.9); rim.position.set(-2, 1.5, -2.5); scene.add(rim);

    const body = new THREE.Group(); scene.add(body);
    // soft moving shapes: thin rings and small points drifting around the body
    const shapes = new THREE.Group(); scene.add(shapes);
    const ringMat = new THREE.MeshBasicMaterial({ color: 0x0f7c8f, transparent: true, opacity: 0.16, side: THREE.DoubleSide });
    const rings: THREE.Mesh[] = [];
    for (let i = 0; i < 5; i++) {
      const r = new THREE.Mesh(new THREE.TorusGeometry(0.3 + (i % 3) * 0.05, 0.003, 8, 128), ringMat);
      r.position.y = 0.35 + i * 0.33; r.rotation.x = Math.PI / 2; rings.push(r); shapes.add(r);
    }
    const n = 220, pts = new Float32Array(n * 3), seed = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const a = Math.random() * Math.PI * 2, rad = 0.4 + Math.random() * 0.6;
      pts[i * 3] = Math.cos(a) * rad; pts[i * 3 + 1] = Math.random() * 1.9; pts[i * 3 + 2] = Math.sin(a) * rad; seed[i] = Math.random();
    }
    const pg = new THREE.BufferGeometry(); pg.setAttribute("position", new THREE.BufferAttribute(pts, 3));
    const dots = new THREE.Points(pg, new THREE.PointsMaterial({ color: 0x1aa3b8, size: 0.012, transparent: true, opacity: 0.55 }));
    shapes.add(dots);

    const ctrl = new AbortController();
    loadAnatomy(body, onReady, ctrl.signal).catch(() => onReady(-1));

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h); camera.aspect = w / Math.max(1, h); camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize); ro.observe(el); resize();
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let raf = 0;
    const t0 = performance.now();
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      const t = (now - t0) / 1000;
      if (!reduce) {
        body.rotation.y = t * 0.22;
        rings.forEach((r, i) => { r.rotation.z = t * (0.12 + i * 0.03) * (i % 2 ? -1 : 1); r.position.y = 0.35 + i * 0.33 + Math.sin(t * 0.5 + i) * 0.03; });
        const p = pg.getAttribute("position") as THREE.BufferAttribute;
        for (let i = 0; i < n; i++) { let y = p.getY(i) + 0.0012 * (0.4 + seed[i]); if (y > 1.95) y = 0; p.setY(i, y); }
        p.needsUpdate = true;
        shapes.rotation.y = -t * 0.05;
      }
      renderer.render(scene, camera);
    };
    raf = requestAnimationFrame(loop);
    return () => { cancelAnimationFrame(raf); ctrl.abort(); ro.disconnect(); renderer.dispose(); el.removeChild(renderer.domElement); };
  }, [onReady]);
  return <div ref={host} className="landing-3d" aria-label="Reference anatomy model turning slowly" />;
}

export default function Landing() {
  const [progress, setProgress] = useState(0);
  return (
    <div className="landing">
      <div className="landing-bg" aria-hidden="true"><i /><i /><i /></div>
      <header className="landing-top">
        <div className="brand-mark">LX</div>
        <div><div className="brand-name">See your Life X-ray</div><div className="brand-sub">Deep learning for medical data and the moving body</div></div>
      </header>
      <section className="landing-main">
        <div className="landing-copy">
          <h1>Look inside, <span>measure honestly.</span></h1>
          <p className="lead">Two tools in one program. Both run on this computer; no data leaves it.</p>
          <div className="choices">
            <Link to="/worklist" className="choice">
              <div className="choice-k">1</div>
              <div>
                <h2>Clinical Assistant</h2>
                <p>Reads real patient files: 12-lead ECG, chest X-ray, CT (3D organs) and camera vital signs. Patient records, worklist, clinician review, audit log and PDF reports.</p>
                <div className="choice-meta">ECG test AUC 0.934 · CT organ Dice 0.937 · the body shown is the patient's own scan</div>
              </div>
              <span className="choice-go">Open</span>
            </Link>
            <a href="/mirror/" className="choice">
              <div className="choice-k">2</div>
              <div>
                <h2>Anatomy Mirror <small>3.0</small></h2>
                <p>Live camera mirror: a reference anatomy model fitted to your body. Pose and exercise recognition, form and repetitions, standing posture, pulse and breathing from the camera.</p>
                <div className="choice-meta">For training and awareness · the anatomy is a model, not a scan</div>
              </div>
              <span className="choice-go">Open</span>
            </a>
          </div>
        </div>
        <div className="landing-view">
          <AnatomyScene onReady={setProgress} />
          {progress >= 0 && progress < 1 && <div className="landing-load">Loading anatomy {Math.round(progress * 100)}%</div>}
          <div className="landing-cap">Reference anatomy (BodyParts3D, CC BY-SA 2.1 JP): skin, skeleton, heart, vessels, lungs, organs</div>
        </div>
      </section>
      <footer className="landing-foot">
        Decision support and training only. Not a certified medical device. Team project, Deep Learning Principles and Practice, Fall 2026.
      </footer>
    </div>
  );
}
