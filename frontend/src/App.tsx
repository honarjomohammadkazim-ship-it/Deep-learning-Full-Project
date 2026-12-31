import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { Icon } from "./components/icons";
import Worklist from "./pages/Worklist";
import Patients from "./pages/Patients";
import PatientDetail from "./pages/PatientDetail";
import EcgPage from "./pages/EcgPage";
import XrayPage from "./pages/XrayPage";
import CtPage from "./pages/CtPage";
import VitalsPage from "./pages/VitalsPage";
import ModelsPage from "./pages/ModelsPage";
import AuditPage from "./pages/AuditPage";
import StudyPage from "./pages/StudyPage";
import Landing from "./pages/Landing";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="*" element={<Clinic />} />
    </Routes>
  );
}

function Clinic() {
  const [theme, setTheme] = useState(() => localStorage.getItem("lifexray.theme") || "light");
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("lifexray.theme", theme);
  }, [theme]);

  return (
    <div className="app">
      <aside className="side">
        <div className="brand">
          <div className="brand-mark">LX</div>
          <div><div className="brand-name">See your Life X-ray</div><div className="brand-sub">Clinical Assistant</div></div>
        </div>
        <nav className="nav">
          <NavLink to="/" end><Icon.body />Home</NavLink>
          <NavLink to="/worklist"><Icon.list />Worklist</NavLink>
          <NavLink to="/patients"><Icon.users />Patients</NavLink>
          <div className="nav-group">Analyse</div>
          <NavLink to="/ecg"><Icon.ecg />12-lead ECG</NavLink>
          <NavLink to="/xray"><Icon.xray />Chest X-ray</NavLink>
          <NavLink to="/ct"><Icon.body />CT 3D body</NavLink>
          <NavLink to="/vitals"><Icon.pulse />Camera vital signs</NavLink>
          <div className="nav-group">Quality</div>
          <NavLink to="/models"><Icon.chart />Model validation</NavLink>
          <NavLink to="/audit"><Icon.shield />Audit log</NavLink>
          <div className="nav-group">Other part</div>
          <a href="/mirror/"><Icon.pulse />Anatomy Mirror</a>
        </nav>
        <div className="side-foot">
          <button className="btn small" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}><Icon.moon />{theme === "dark" ? "Light" : "Dark"} theme</button>
          <div style={{ marginTop: 8 }}>Decision support only. Not a certified medical device.</div>
        </div>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/worklist" element={<Worklist />} />
          <Route path="*" element={<Worklist />} />
          <Route path="/patients" element={<Patients />} />
          <Route path="/patients/:id" element={<PatientDetail />} />
          <Route path="/ecg" element={<EcgPage />} />
          <Route path="/xray" element={<XrayPage />} />
          <Route path="/ct" element={<CtPage />} />
          <Route path="/vitals" element={<VitalsPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/audit" element={<AuditPage />} />
          <Route path="/studies/:id" element={<StudyPage />} />
        </Routes>
      </main>
    </div>
  );
}
