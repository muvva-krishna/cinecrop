import type {
  AnalysisPayload,
  BenchmarkReport,
  HealthStatus,
  JobStatus,
  ModelCard,
  PlannerConfig,
  SampleClip,
} from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `HTTP ${res.status} on ${url}`);
  }
  return res.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthStatus> {
  return fetchJson<HealthStatus>("/api/health");
}

export async function getSamples(): Promise<SampleClip[]> {
  const data = await fetchJson<{ samples: SampleClip[] } | SampleClip[]>(
    "/api/samples"
  );
  return Array.isArray(data) ? data : data.samples;
}

export async function createJob(params: {
  sampleId?: string;
  file?: File;
  config: PlannerConfig;
}): Promise<JobStatus> {
  const form = new FormData();
  if (params.file) {
    form.append("file", params.file);
  } else if (params.sampleId) {
    form.append("sample_id", params.sampleId);
  }
  form.append("planner", params.config.planner);
  form.append("asd_mode", params.config.asd_mode);
  form.append("aspect_ratio", params.config.aspect_ratio);
  form.append("enable_split_screen", String(params.config.enable_split_screen));
  form.append("enable_vlm_judge", String(params.config.enable_vlm_judge));
  form.append("director_mode", params.config.director_mode);
  form.append("zoom_style", params.config.zoom_style);
  form.append("max_zoom", String(params.config.max_zoom));
  form.append("subject_priority", params.config.subject_priority);
  form.append("dominance_bias", String(params.config.dominance_bias));
  form.append("reaction_sensitivity", String(params.config.reaction_sensitivity));
  form.append("split_tendency", String(params.config.split_tendency));
  form.append("wide_fallback", String(params.config.wide_fallback));
  form.append("split_active_border", String(params.config.split_active_border));
  form.append("export_resolution", params.config.export_resolution);
  if (params.config.pinned_track_id !== null) {
    form.append("pinned_track_id", String(params.config.pinned_track_id));
  }
  if (params.config.segment_overrides.length > 0) {
    form.append("segment_overrides_json", JSON.stringify(params.config.segment_overrides));
  }

  return fetchJson<JobStatus>("/api/jobs", {
    method: "POST",
    body: form,
  });
}

export async function replanJob(
  jobId: string,
  config: PlannerConfig
): Promise<{ status: string; reframed_url: string; analysis: AnalysisPayload }> {
  return fetchJson(`/api/jobs/${encodeURIComponent(jobId)}/replan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
}

export async function exportHighlightClip(
  jobId: string,
  params: { start_sec: number; end_sec: number; clip_id: string }
): Promise<{ clip_filename: string; clip_url: string; download_url: string }> {
  return fetchJson(`/api/jobs/${encodeURIComponent(jobId)}/export-clip`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function getJob(jobId: string): Promise<JobStatus> {
  return fetchJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export async function getJobAnalysis(jobId: string): Promise<AnalysisPayload> {
  return fetchJson<AnalysisPayload>(
    `/api/jobs/${encodeURIComponent(jobId)}/analysis`
  );
}

export async function getBenchmarkLatest(): Promise<BenchmarkReport | null> {
  const res = await fetch("/api/benchmark/latest");
  if (res.status === 404) return null;
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `HTTP ${res.status} on /api/benchmark/latest`);
  }
  return res.json() as Promise<BenchmarkReport>;
}

export async function runBenchmark(enableVlmJudge = false): Promise<BenchmarkReport> {
  return fetchJson<BenchmarkReport>(
    `/api/benchmark/run?enable_vlm_judge=${String(enableVlmJudge)}`,
    { method: "POST" }
  );
}

export async function getModelCard(): Promise<ModelCard | null> {
  const res = await fetch("/api/model-card");
  if (res.status === 404) return null;
  if (!res.ok) return null;
  return res.json() as Promise<ModelCard>;
}
