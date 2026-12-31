import { useEffect, useRef } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

// Reference heart (BodyParts3D) whose atria and ventricles contract on the
// timing measured from the patient's ECG: atria after the P wave, ventricles
// from QRS onset until the end of the T wave.

export interface Timing {
  r_peaks_s?: number[]; p_onsets_s?: (number | null)[]; p_peaks_s?: (number | null)[];
  qrs_onsets_s?: (number | null)[]; t_peaks_s?: (number | null)[]; t_offsets_s?: (number | null)[];
}

export interface Phase { atria: number; ventricles: number; label: string }

const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export function cardiacPhase(t: number, tm: Timing): Phase {
  const r = tm.r_peaks_s || [];
  let atria = 0, ventricles = 0;
  for (let i = 0; i < r.length; i++) {
    const qrs = tm.qrs_onsets_s?.[i] ?? r[i] - 0.04;
    // no P wave found (e.g. atrial fibrillation): no organised atrial contraction is shown
    const pOn = tm.p_onsets_s ? tm.p_onsets_s[i] : qrs - 0.16;
    const tPeak = tm.t_peaks_s?.[i] ?? qrs + 0.28;
    const tOff = tm.t_offsets_s?.[i] ?? qrs + 0.38;
    // atrial systole: about 80-100 ms after the start of P, relaxes by QRS
    const a = pOn == null ? 0 : smooth(pOn + 0.02, pOn + 0.1, t) * (1 - smooth(qrs, qrs + 0.08, t));
    // ventricular systole: isovolumic start at QRS, maximal near T peak, relaxed after T end
    const v = smooth(qrs + 0.02, Math.max(tPeak - 0.02, qrs + 0.12), t) * (1 - smooth(tPeak, tOff + 0.06, t));
    atria = Math.max(atria, a);
    ventricles = Math.max(ventricles, v);
  }
  const noP = !!tm.p_onsets_s && tm.p_onsets_s.every((x) => x == null);
  const label = ventricles > 0.15 ? "Ventricles contracting (QRS to T)" : atria > 0.15 ? "Atria contracting (after P wave)"
    : noP ? "Filling (no P wave: atria not contracting in rhythm)" : "Filling (diastole)";
  return { atria, ventricles, label };
}

export function Heart3D({ timing, time, height = 360 }: { timing: Timing; time: number; height?: number }) {
  const mount = useRef<HTMLDivElement>(null);
  const uniforms = useRef({ uA: { value: 0 }, uV: { value: 0 } });
  const timeRef = useRef(time);
  timeRef.current = time;

  useEffect(() => {
    const el = mount.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, height);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, el.clientWidth / height, 0.01, 10);
    camera.position.set(0, 0.02, 0.34);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.3));
    const key = new THREE.DirectionalLight(0xffffff, 2.0); key.position.set(0.3, 0.4, 0.6); scene.add(key);
    const rim = new THREE.DirectionalLight(0x88aaff, 0.8); rim.position.set(-0.4, 0.1, -0.5); scene.add(rim);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true; controls.minDistance = 0.15; controls.maxDistance = 0.8;

    // long axis of the heart: base (top, back, right) to apex (bottom, front, patient's left)
    const axis = new THREE.Vector3(0.45, -0.7, 0.55).normalize();
    new GLTFLoader().load("/anatomy/heart.glb", (gltf) => {
      const root = gltf.scene;
      const box = new THREE.Box3().setFromObject(root);
      const c = box.getCenter(new THREE.Vector3());
      root.position.sub(c);
      let sMin = Infinity, sMax = -Infinity;
      const meshes: THREE.Mesh[] = [];
      root.traverse((o) => { if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh); });
      const v = new THREE.Vector3();
      meshes.forEach((m) => {
        const p = m.geometry.attributes.position;
        for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).sub(c); const s = v.dot(axis); sMin = Math.min(sMin, s); sMax = Math.max(sMax, s); }
      });
      meshes.forEach((m) => {
        const p = m.geometry.attributes.position;
        const sArr = new Float32Array(p.count);
        for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).sub(c); sArr[i] = (v.dot(axis) - sMin) / (sMax - sMin); }
        m.geometry.setAttribute("aS", new THREE.BufferAttribute(sArr, 1));
        m.geometry.computeVertexNormals();
        const mat = (m.material as THREE.MeshStandardMaterial).clone();
        mat.onBeforeCompile = (sh) => {
          sh.uniforms.uA = uniforms.current.uA; sh.uniforms.uV = uniforms.current.uV;
          sh.uniforms.uAxis = { value: axis }; sh.uniforms.uC = { value: new THREE.Vector3() };
          sh.vertexShader = sh.vertexShader.replace("#include <common>", `#include <common>
            attribute float aS; uniform float uA; uniform float uV; uniform vec3 uAxis;`)
            .replace("#include <begin_vertex>", `#include <begin_vertex>
              float wA = 1.0 - smoothstep(0.22, 0.42, aS);      // atria: base of the heart
              float wV = smoothstep(0.30, 0.50, aS);            // ventricles: towards the apex
              float along = dot(transformed, uAxis);
              vec3 radial = transformed - along * uAxis;
              float squeeze = 1.0 - 0.10 * uA * wA - 0.13 * uV * wV;
              float shorten = 1.0 - 0.05 * uV * wV;
              transformed = radial * squeeze + uAxis * along * shorten;`);
        };
        m.material = mat;
      });
      root.position.sub(new THREE.Vector3());
      scene.add(root);
    });

    let raf = 0;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();
    const onResize = () => { camera.aspect = el.clientWidth / height; camera.updateProjectionMatrix(); renderer.setSize(el.clientWidth, height); };
    const ro = new ResizeObserver(onResize); ro.observe(el);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); controls.dispose(); renderer.dispose(); el.removeChild(renderer.domElement); };
  }, [height]);

  useEffect(() => {
    const ph = cardiacPhase(time, timing);
    uniforms.current.uA.value = ph.atria;
    uniforms.current.uV.value = ph.ventricles;
  }, [time, timing]);

  return <div ref={mount} style={{ width: "100%", height }} />;
}
