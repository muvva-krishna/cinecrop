import type {
  AnalysisPayload,
  ClipModeMeta,
  HealthStatus,
  JobStatus,
  JobSummary,
  PlannerConfig,
  PresetMeta,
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

export async function getPresets(): Promise<{
  presets: PresetMeta[];
  clip_modes: ClipModeMeta[];
}> {
  return fetchJson("/api/presets");
}

export async function listJobs(): Promise<JobSummary[]> {
  const data = await fetchJson<{ jobs: JobSummary[] }>("/api/jobs");
  return data.jobs || [];
}

export async function deleteJob(jobId: string): Promise<void> {
  await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
}

export async function createJob(params: {
  file: File;
  config: PlannerConfig;
}): Promise<JobStatus> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("planner", params.config.planner);
  form.append("asd_mode", params.config.asd_mode);
  form.append("aspect_ratio", params.config.aspect_ratio);
  if (params.config.preset_mode) {
    form.append("preset_mode", params.config.preset_mode);
  }
  form.append("clip_mode", params.config.clip_mode);
  if (params.config.clip_start_sec !== null) {
    form.append("clip_start_sec", String(params.config.clip_start_sec));
  }
  if (params.config.clip_end_sec !== null) {
    form.append("clip_end_sec", String(params.config.clip_end_sec));
  }
  form.append("export_resolution", params.config.export_resolution);
  if (params.config.pinned_track_id !== null) {
    form.append("pinned_track_id", String(params.config.pinned_track_id));
  }

  return fetchJson<JobStatus>("/api/jobs", {
    method: "POST",
    body: form,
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
  params: {
    start_sec: number;
    end_sec: number;
    clip_id: string;
    aspect_ratio?: string;
    export_resolution?: string;
  }
): Promise<{ clip_filename: string; clip_url: string; download_url: string }> {
  return fetchJson(`/api/jobs/${encodeURIComponent(jobId)}/export-clip`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}
