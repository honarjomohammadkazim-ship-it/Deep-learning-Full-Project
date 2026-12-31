import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface Structure { id: number; name: string; label: string; system: string; volume_ml: number; mean_hu: number }

export function BodyViewer({ url, structures, visible, ghost, cut, selected, onSelect, height = 560 }: {
  url: string; structures: Structure[]; visible: Record<string, boolean>; ghost: boolean; cut: number;
  selected: string | null; onSelect: (name: string | null) => void; height?: number;
}) {
  const mount = useRef<HTMLDivElement>(null);
  const state = useRef<{ meshes: THREE.Mesh[]; clip: THREE.Plane; box: THREE.Box3 } | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState("");
  const bySystem = useRef(new Map(structures.map((s) => [s.name, s.system])));
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;

  useEffect(() => {
    const el = mount.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, height);
    renderer.setClearColor(0x0b1016);
    renderer.localClippingEnabled = true;
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, el.clientWidth / height, 0.01, 20);
    camera.position.set(0, 0.05, 1.1);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x2a3440, 1.2));
    const key = new THREE.DirectionalLight(0xffffff, 1.8); key.position.set(0.6, 0.8, 1); scene.add(key);
    const back = new THREE.DirectionalLight(0x9fb8ff, 0.7); back.position.set(-0.6, 0.2, -1); scene.add(back);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    const clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 10);
    const meshes: THREE.Mesh[] = [];
    let disposed = false;

    new GLTFLoader().load(url, (gltf) => {
      if (disposed) return;
      gltf.scene.traverse((o) => {
        const m = o as THREE.Mesh;
        if (!m.isMesh) return;
        const name = m.name || m.parent?.name || "";
        m.userData.structure = name.replace(/_\d+$/, "");
        const mat = (m.material as THREE.MeshStandardMaterial).clone();
        mat.clippingPlanes = [clip];
        mat.side = THREE.DoubleSide;
        m.userData.baseColor = mat.color.clone();
        m.material = mat;
        meshes.push(m);
      });
      scene.add(gltf.scene);
      const box = new THREE.Box3().setFromObject(gltf.scene);
      const dims = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      // distance that fits the taller of height / width in view, plus room for the overlay bars
      const fov = (camera.fov * Math.PI) / 180;
      const fitH = dims.y / 2 / Math.tan(fov / 2);
      const fitW = dims.x / 2 / Math.tan(fov / 2) / camera.aspect;
      const dist = Math.max(fitH, fitW) * 1.55 + dims.z / 2;
      camera.position.set(center.x, center.y, center.z + dist);
      camera.far = dist * 10; camera.near = dist / 100; camera.updateProjectionMatrix();
      controls.target.copy(center);
      state.current = { meshes, clip, box };
      setLoading(false);
    }, undefined, () => { setErr("The 3D model could not be loaded."); setLoading(false); });

    const ray = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    let down = { x: 0, y: 0 };
    const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY }; };
    const onUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;          // it was a drag
      const r = renderer.domElement.getBoundingClientRect();
      ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
      const hits = ray.intersectObjects(meshes.filter((m) => m.visible), false)
        .filter((h) => clip.distanceToPoint(h.point) >= 0 && (h.object as THREE.Mesh).userData.opacity !== 0.12);
      onSelectRef.current(hits.length ? (hits[0].object as THREE.Mesh).userData.structure : null);
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);
    let raf = 0;
    const loop = () => { controls.update(); renderer.render(scene, camera); raf = requestAnimationFrame(loop); };
    loop();
    const ro = new ResizeObserver(() => { camera.aspect = el.clientWidth / height; camera.updateProjectionMatrix(); renderer.setSize(el.clientWidth, height); });
    ro.observe(el);
    return () => {
      disposed = true; cancelAnimationFrame(raf); ro.disconnect(); controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointerup", onUp);
      meshes.forEach((m) => { m.geometry.dispose(); (m.material as THREE.Material).dispose(); });
      renderer.dispose(); el.removeChild(renderer.domElement);
    };
  }, [url, height]);

  useEffect(() => {
    const st = state.current;
    if (!st) return;
    const zMin = st.box.min.z, zMax = st.box.max.z;
    st.clip.constant = zMin + (zMax - zMin) * cut + 1e-4;      // cut = 1 shows everything; lower values cut from the front
    st.meshes.forEach((m) => {
      const sys = bySystem.current.get(m.userData.structure) || "organ";
      m.visible = visible[sys] !== false;
      const mat = m.material as THREE.MeshStandardMaterial;
      const isSel = selected === m.userData.structure;
      const dim = ghost && sys !== "bone" && !isSel;
      mat.transparent = dim || (!!selected && !isSel);
      mat.opacity = dim ? 0.18 : selected && !isSel ? 0.35 : 1;
      mat.depthWrite = !mat.transparent;
      mat.color.copy(m.userData.baseColor);
      mat.emissive.setHex(isSel ? 0x3a6f80 : 0x000000);
      m.userData.opacity = mat.opacity;
    });
  }, [visible, ghost, cut, selected, loading]);

  return (
    <div ref={mount} style={{ width: "100%", height, position: "relative" }}>
      {loading && <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", color: "#9aa7b4" }}><span><span className="spinner" /> Loading 3D model...</span></div>}
      {err && <div className="notice bad" style={{ position: "absolute", top: 60, left: 20 }}>{err}</div>}
    </div>
  );
}
