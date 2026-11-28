"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Download,
  Layers,
  Map as MapIcon,
  Moon,
  Play,
  Sliders,
  Sun,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

interface EventSummary {
  event_name: string;
  retrieval_date: string;
  n_assets: number;
  synthetic_fallback: boolean;
}

interface SceneInfo {
  event_name: string;
  crs: string;
  bounds: [number, number, number, number];
  shape: [number, number, number];
}

interface CompareRow {
  method: string;
  n_scenes: number;
  iou_mean: number | null;
  f1_mean: number | null;
  boundary_f1_mean?: number | null;
}

interface JobRecord {
  job_id: string;
  status: string;
  progress: number;
  result?: {
    method: string;
    flooded_area_km2: number;
    runtime_seconds: number;
    component_stats?: Record<string, number>;
  };
}

const ALL_METHODS = [
  "static_db",
  "otsu",
  "kittler_illingworth",
  "hsba",
  "gmm_mrf",
  "log_ratio_otsu",
];

const UNCERTAIN_REGIONS = [
  { id: "R1", label: "Braided Channel Edge (High FN Risk)", risk: "FN", score: 0.78 },
  { id: "R2", label: "Dark Alluvial Soil (High FP Risk)", risk: "FP", score: 0.71 },
  { id: "R3", label: "Riparian Canopy Fringe (Conformal Ambiguous)", risk: "Conformal", score: 0.65 },
];

export default function EchoSarWorkbench() {
  const [dark, setDark] = useState(true);
  const [events, setEvents] = useState<EventSummary[]>([]);
  const [selectedEvent, setSelectedEvent] = useState("India_demo");
  const [scene, setScene] = useState<SceneInfo | null>(null);
  const [layer, setLayer] = useState("vh");
  const [speckleFilter, setSpeckleFilter] = useState("refined_lee");
  const [windowSize, setWindowSize] = useState(5);
  const [swipePct, setSwipePct] = useState(50);
  const [viewMode, setViewMode] = useState<"swipe" | "side_by_side">("swipe");
  const [activeMasks, setActiveMasks] = useState<string[]>(["flood_mask", "hand"]);
  const [selectedMethods, setSelectedMethods] = useState<string[]>(["otsu", "hsba", "gmm_mrf"]);
  const [compareRows, setCompareRows] = useState<CompareRow[]>([]);
  const [activeMethod, setActiveMethod] = useState("hsba");
  const [job, setJob] = useState<JobRecord | null>(null);
  const [activeRegion, setActiveRegion] = useState<string | null>(null);
  const [m9Summary, setM9Summary] = useState<string | null>(null);
  const enableM9 = process.env.NEXT_PUBLIC_FEATURE_M9 !== "0";

  useEffect(() => {
    fetch(`${API_BASE}/events`)
      .then((r) => r.json())
      .then((d: EventSummary[]) => {
        setEvents(d);
        if (d.length > 0 && !d.some((e) => e.event_name === selectedEvent)) {
          setSelectedEvent(d[0].event_name);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedEvent) return;
    fetch(`${API_BASE}/events/${selectedEvent}/scenes`)
      .then((r) => r.json())
      .then((d: SceneInfo) => setScene(d))
      .catch(() => {});
  }, [selectedEvent]);

  useEffect(() => {
    if (selectedMethods.length === 0) return;
    fetch(`${API_BASE}/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ methods: selectedMethods }),
    })
      .then((r) => r.json())
      .then((d: CompareRow[]) => setCompareRows(d))
      .catch(() => {});
  }, [selectedMethods]);

  const runDetection = async () => {
    const res = await fetch(`${API_BASE}/jobs/detect`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event_name: selectedEvent, method: activeMethod }),
    });
    const created: JobRecord = await res.json();
    setJob(created);

    const es = new EventSource(`${API_BASE}/jobs/${created.job_id}/events`);
    es.onmessage = (ev) => {
      const updated: JobRecord = JSON.parse(ev.data);
      setJob(updated);
      if (updated.status === "SUCCEEDED" || updated.status === "FAILED") {
        es.close();
      }
    };
  };

  const toggleMask = (m: string) => {
    setActiveMasks((prev) => (prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]));
  };

  const toggleCompareMethod = (m: string) => {
    setSelectedMethods((prev) =>
      prev.includes(m) ? prev.filter((x) => x !== m) : prev.length < 4 ? [...prev, m] : prev
    );
  };

  const rawUrl = `${API_BASE}/layers/${selectedEvent}/${layer}.png?speckle_filter=none`;
  const filtUrl = `${API_BASE}/layers/${selectedEvent}/${layer}.png?speckle_filter=${speckleFilter}&window_size=${windowSize}`;

  return (
    <div className={dark ? "min-h-screen bg-slate-950 text-slate-100" : "light min-h-screen bg-slate-50 text-slate-900"}>
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 px-6 py-3">
        <div className="flex items-center gap-3">
          <MapIcon className="h-6 w-6 text-sky-400" aria-hidden="true" />
          <h1 className="text-lg font-semibold tracking-tight">ECHO-SAR Flood Workbench</h1>
          <span className="rounded bg-sky-500/20 px-2 py-0.5 text-xs text-sky-300">Sentinel-1</span>
        </div>
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setDark((d) => !d)}
            aria-label="Toggle color theme"
            className="rounded-md border border-slate-700 px-3 py-1.5 text-xs hover:bg-slate-800"
          >
            {dark ? <Sun className="inline h-4 w-4" /> : <Moon className="inline h-4 w-4" />}
          </button>
        </div>
      </header>

      <main className="grid grid-cols-1 gap-4 p-4 lg:grid-cols-12">
        {/* Left Sidebar: Events, Layers, Uncertainty */}
        <aside className="space-y-4 lg:col-span-3" aria-label="Controls">
          <section className="rounded-lg border border-slate-800 p-4">
            <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
              <Activity className="h-4 w-4 text-sky-400" /> Event Browser
            </h2>
            <select
              aria-label="Select flood event"
              value={selectedEvent}
              onChange={(e) => setSelectedEvent(e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-slate-100"
            >
              {(events.length ? events : [{ event_name: "India_demo" } as EventSummary]).map((ev) => (
                <option key={ev.event_name} value={ev.event_name}>
                  {ev.event_name}
                </option>
              ))}
            </select>
            {scene && (
              <dl className="mt-3 space-y-1 text-xs text-slate-400">
                <div>CRS: {scene.crs}</div>
                <div>Shape: {scene.shape.join(" × ")}</div>
                <div>
                  BBox: [{scene.bounds.map((b) => b.toFixed(2)).join(", ")}]
                </div>
              </dl>
            )}
          </section>

          <section className="rounded-lg border border-slate-800 p-4">
            <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
              <Layers className="h-4 w-4 text-sky-400" /> Layer & Filter Control
            </h2>
            <div className="space-y-2 text-xs">
              <label className="block">
                Channel
                <select
                  aria-label="SAR channel"
                  value={layer}
                  onChange={(e) => setLayer(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                >
                  <option value="vh">VH (dB)</option>
                  <option value="vv">VV (dB)</option>
                  <option value="vh_vv">VH / VV Ratio (dB)</option>
                </select>
              </label>
              <label className="block">
                Speckle Filter
                <select
                  aria-label="Speckle filter"
                  value={speckleFilter}
                  onChange={(e) => setSpeckleFilter(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                >
                  <option value="none">Unfiltered</option>
                  <option value="boxcar">Boxcar</option>
                  <option value="lee">Lee</option>
                  <option value="refined_lee">Refined Lee</option>
                  <option value="gamma_map">Gamma-MAP</option>
                </select>
              </label>
              <label className="block">
                Window Size: {windowSize}x{windowSize}
                <input
                  type="range"
                  min={3}
                  max={9}
                  step={2}
                  value={windowSize}
                  onChange={(e) => setWindowSize(Number(e.target.value))}
                  className="w-full"
                />
              </label>
              <div className="pt-1">
                <div className="mb-1 font-medium">Overlay Masks</div>
                {["flood_mask", "hand", "slope", "jrc_perm_water", "s2_optical", "conformal_set"].map(
                  (m) => (
                    <label key={m} className="flex items-center gap-2 py-0.5">
                      <input
                        type="checkbox"
                        checked={activeMasks.includes(m)}
                        onChange={() => toggleMask(m)}
                      />
                      <span>{m}</span>
                    </label>
                  )
                )}
              </div>
            </div>
          </section>

          <section className="rounded-lg border border-slate-800 p-4">
            <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
              <AlertTriangle className="h-4 w-4 text-amber-400" /> Review Uncertain Areas
            </h2>
            <ul className="space-y-1.5 text-xs">
              {UNCERTAIN_REGIONS.map((r) => (
                <li key={r.id}>
                  <button
                    type="button"
                    onClick={() => setActiveRegion(r.id)}
                    className={`w-full rounded border px-2 py-1.5 text-left ${
                      activeRegion === r.id
                        ? "border-amber-400 bg-amber-500/10"
                        : "border-slate-800 hover:bg-slate-900"
                    }`}
                  >
                    <div className="font-medium">{r.label}</div>
                    <div className="text-slate-400">
                      Risk: {r.risk} | Uncertainty: {r.score}
                    </div>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </aside>

        {/* Center Map & Swipe / Side-by-Side Viewer */}
        <section className="space-y-4 lg:col-span-6" aria-label="Map Viewer">
          <div className="rounded-lg border border-slate-800 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold">
                <Sliders className="h-4 w-4 text-sky-400" />
                <span>{viewMode === "swipe" ? "Pre/Filtered Swipe" : "Synced Side-by-Side"}</span>
              </div>
              <div className="flex gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => setViewMode("swipe")}
                  className={`rounded px-2.5 py-1 ${viewMode === "swipe" ? "bg-sky-600 text-white" : "border border-slate-700"}`}
                >
                  Swipe
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode("side_by_side")}
                  className={`rounded px-2.5 py-1 ${viewMode === "side_by_side" ? "bg-sky-600 text-white" : "border border-slate-700"}`}
                >
                  Side-by-Side
                </button>
              </div>
            </div>

            {viewMode === "swipe" ? (
              <div className="relative aspect-square w-full overflow-hidden rounded border border-slate-800 bg-black">
                <img src={rawUrl} alt="Unfiltered SAR" className="h-full w-full object-cover" />
                <div
                  className="absolute inset-y-0 left-0 overflow-hidden border-r-2 border-sky-400"
                  style={{ width: `${swipePct}%` }}
                >
                  <img
                    src={filtUrl}
                    alt="Filtered SAR"
                    className="h-full max-w-none object-cover"
                    style={{ width: "100%" }}
                  />
                </div>
                <input
                  aria-label="Swipe comparison slider"
                  type="range"
                  min={5}
                  max={95}
                  value={swipePct}
                  onChange={(e) => setSwipePct(Number(e.target.value))}
                  className="absolute bottom-3 left-4 right-4 z-10"
                />
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                <div className="overflow-hidden rounded border border-slate-800">
                  <div className="bg-slate-900 px-2 py-1 text-xs">Unfiltered ({layer.toUpperCase()})</div>
                  <img src={rawUrl} alt="Unfiltered SAR" className="aspect-square w-full object-cover" />
                </div>
                <div className="overflow-hidden rounded border border-slate-800">
                  <div className="bg-slate-900 px-2 py-1 text-xs">
                    {speckleFilter} ({windowSize}x{windowSize})
                  </div>
                  <img src={filtUrl} alt="Filtered SAR" className="aspect-square w-full object-cover" />
                </div>
              </div>
            )}
          </div>

          {/* Algorithm Comparison Panel */}
          <div className="rounded-lg border border-slate-800 p-4">
            <h2 className="mb-2 text-sm font-semibold">Algorithm Comparison (Pick up to 4)</h2>
            <div className="mb-3 flex flex-wrap gap-2 text-xs">
              {ALL_METHODS.map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => toggleCompareMethod(m)}
                  className={`rounded border px-2 py-1 ${
                    selectedMethods.includes(m)
                      ? "border-sky-400 bg-sky-500/20 text-sky-200"
                      : "border-slate-700"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5">Method</th>
                  <th>Mean IoU</th>
                  <th>Mean F1</th>
                  <th>Boundary F1</th>
                </tr>
              </thead>
              <tbody>
                {compareRows.map((r) => (
                  <tr key={r.method} className="border-b border-slate-900">
                    <td className="py-1.5 font-mono">{r.method}</td>
                    <td>{r.iou_mean ?? "—"}</td>
                    <td>{r.f1_mean ?? "—"}</td>
                    <td>{r.boundary_f1_mean ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Right Sidebar: Run Detection, Stats, Exports */}
        <aside className="space-y-4 lg:col-span-3" aria-label="Detection & Exports">
          <section className="rounded-lg border border-slate-800 p-4">
            <h2 className="mb-2 text-sm font-semibold">Run Flood Detection</h2>
            <select
              aria-label="Detection method"
              value={activeMethod}
              onChange={(e) => setActiveMethod(e.target.value)}
              className="mb-3 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm text-slate-100"
            >
              {ALL_METHODS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={runDetection}
              className="flex w-full items-center justify-center gap-2 rounded bg-sky-600 px-3 py-2 text-sm font-medium text-white hover:bg-sky-500"
            >
              <Play className="h-4 w-4" /> Run Detection
            </button>

            {job && (
              <div className="mt-3 rounded border border-slate-800 bg-slate-900/60 p-3 text-xs">
                <div>
                  Job <span className="font-mono">{job.job_id}</span>: <strong>{job.status}</strong>{" "}
                  ({job.progress}%)
                </div>
                {job.result && (
                  <div className="mt-2 space-y-1 text-slate-300">
                    <div>Flooded Area: {job.result.flooded_area_km2} km²</div>
                    <div>Runtime: {job.result.runtime_seconds}s</div>
                    <div>Components: {job.result.component_stats?.n_components ?? "—"}</div>
                  </div>
                )}
              </div>
            )}
          </section>

          <section className="rounded-lg border border-slate-800 p-4">
            <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold">
              <Download className="h-4 w-4 text-sky-400" /> Exports
            </h2>
            {job?.status === "SUCCEEDED" ? (
              <div className="space-y-2 text-xs">
                <a
                  href={`${API_BASE}/exports/${job.job_id}/geojson`}
                  download={`${selectedEvent}_${job.job_id}.geojson`}
                  className="block rounded border border-slate-700 px-3 py-1.5 text-center hover:bg-slate-800"
                >
                  Download Flood Polygons (GeoJSON)
                </a>
                <a
                  href={`${API_BASE}/exports/${job.job_id}/geotiff`}
                  download={`${selectedEvent}_${job.job_id}.tif`}
                  className="block rounded border border-slate-700 px-3 py-1.5 text-center hover:bg-slate-800"
                >
                  Download Mask (GeoTIFF)
                </a>
                <a
                  href={`${API_BASE}/exports/${job.job_id}/pdf`}
                  download={`${selectedEvent}_${job.job_id}_report.pdf`}
                  className="block rounded border border-slate-700 px-3 py-1.5 text-center hover:bg-slate-800"
                >
                  Download Technical Report (PDF)
                </a>
              </div>
            ) : (
              <p className="text-xs text-slate-400">Run a detection job to enable exports.</p>
            )}
          </section>

          {enableM9 && (
            <section className="rounded-lg border border-slate-800 p-4">
              <h2 className="mb-2 text-sm font-semibold">M9 Extensions (Feature-Flagged)</h2>
              <div className="flex flex-col gap-2 text-xs">
                <button
                  type="button"
                  onClick={async () => {
                    const r = await fetch(`${API_BASE}/maritime/detect`, { method: "POST" });
                    setM9Summary(JSON.stringify(await r.json()));
                  }}
                  className="rounded border border-slate-700 px-3 py-1.5 hover:bg-slate-800"
                >
                  Run Maritime CFAR (SYNTHETIC)
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    const r = await fetch(`${API_BASE}/cross-app/detect`, { method: "POST" });
                    setM9Summary(JSON.stringify(await r.json()));
                  }}
                  className="rounded border border-slate-700 px-3 py-1.5 hover:bg-slate-800"
                >
                  Run Burn-Scar Change (SYNTHETIC)
                </button>
                {m9Summary && (
                  <pre className="max-h-24 overflow-auto rounded bg-slate-900 p-2 text-[10px] text-slate-300">
                    {m9Summary}
                  </pre>
                )}
              </div>
            </section>
          )}
        </aside>
      </main>
    </div>
  );
}
