import type {
  ResearchDiagnostic,
  ResearchOverview,
  ResearchInterventions,
  BootstrapEstimate,
} from "../types/research";

const BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  "http://localhost:8000";

async function researchRequest<T>(path: string): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`);

  if (!response.ok) {
    const message = await response.text().catch(() => "");
    throw new Error(
      `Research API error (${response.status}): ${message}`
    );
  }

  return response.json() as Promise<T>;
}

export const researchApi = {
  overview: () =>
    researchRequest<ResearchOverview>("/api/research/overview"),

  diagnostics: () =>
    researchRequest<ResearchDiagnostic[]>("/api/research/diagnostics"),

  interventions: () =>
    researchRequest<ResearchInterventions>("/api/research/interventions"),

  confidenceIntervals: (sprint: 2 | 4) =>
    researchRequest<BootstrapEstimate[]>(
      `/api/research/confidence-intervals?sprint=${sprint}`
    ),
};
