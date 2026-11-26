import { useEffect } from "react";
import { API_BASE } from "./api/client";
import { ShockBar, Timeline, TopBar } from "./components/Controls";
import { StoryBar } from "./components/Story";
import { AdjointView, HindcastView, MultiverseView } from "./components/Views";
import { useStudio } from "./state/store";

export default function App() {
  const { boot, mode, error, meta } = useStudio();

  useEffect(() => {
    boot();
  }, [boot]);

  // keyboard: space play/pause, arrows step days, 1-3 switch modes
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      const s = useStudio.getState();
      if (e.key === " ") { e.preventDefault(); s.setPlaying(!s.playing); }
      else if (e.key === "ArrowRight") s.setDay(s.day + 1);
      else if (e.key === "ArrowLeft") s.setDay(s.day - 1);
      else if (e.key === "1") s.setMode("multiverse");
      else if (e.key === "2") s.setMode("adjoint");
      else if (e.key === "3") s.setMode("hindcast");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="studio">
      <TopBar />
      {error && (
        <div className="alert" role="alert">
          {error}
          {!meta && <span className="alert-sub">Looking for the twin at {API_BASE}.</span>}
        </div>
      )}
      <main>
        {mode === "multiverse" && <ShockBar />}
        {mode === "multiverse" && <MultiverseView />}
        {mode === "adjoint" && <AdjointView />}
        {mode === "hindcast" && <HindcastView />}
      </main>
      <Timeline />
      <StoryBar />
    </div>
  );
}
