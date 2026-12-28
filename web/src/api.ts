// The tagger API (src/sightline/api/app.py), served by `sightline serve` on the same origin.
import type { IncidentView, LabelIn, LabelOut, Progress } from "./types";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) throw new ApiError(response.status, await detail(response));
  return (await response.json()) as T;
}

/** FastAPI's error detail: our own message, or its validation errors. */
async function detail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((e: { loc?: unknown[]; msg?: string }) => `${(e.loc ?? []).slice(1).join(".")}: ${e.msg}`)
        .join("; ");
    }
  } catch {
    // not JSON: fall through
  }
  return `${response.status} ${response.statusText}`;
}

export function progress(): Promise<Progress> {
  return json("/api/progress");
}

export async function next(skip: Iterable<number>): Promise<number | null> {
  const query = new URLSearchParams();
  for (const id of skip) query.append("skip", String(id));
  const body = await json<{ incident_id: number | null }>(`/api/next?${query}`);
  return body.incident_id;
}

export function incident(id: number): Promise<IncidentView> {
  return json(`/api/incidents/${id}`);
}

export function saveLabel(id: number, label: LabelIn): Promise<LabelOut> {
  return json(`/api/incidents/${id}/label`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(label),
  });
}
