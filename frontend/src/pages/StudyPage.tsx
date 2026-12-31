import { useParams } from "react-router-dom";
import { Loading, useStudyPoll } from "../components/common";
import { EcgStudyView } from "./EcgPage";
import { XrayStudyView } from "./XrayPage";
import { CtStudyView } from "./CtPage";
import { VitalsStudyView } from "./VitalsPage";

export default function StudyPage() {
  const { id } = useParams();
  const { study, setStudy, error } = useStudyPoll(Number(id));
  if (error) return <div className="notice bad">{error}</div>;
  if (!study) return <Loading />;
  if (study.status === "failed") return <div className="card card-pad"><h2>Study #{study.id} failed</h2><p className="muted">{study.error}</p></div>;
  if (study.modality === "ECG") return <EcgStudyView study={study} onChange={setStudy} />;
  if (study.modality === "CXR") return <XrayStudyView study={study} onChange={setStudy} />;
  if (study.modality === "CT") return <CtStudyView study={study} onChange={setStudy} />;
  return <VitalsStudyView study={study} onChange={setStudy} />;
}
