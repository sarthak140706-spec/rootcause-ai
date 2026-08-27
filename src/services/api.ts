import {
  dataset,
  failure,
  investigation,
  investigations,
} from "../mocks/data";

import type {
  DashboardData,
  DatasetSummary,
  FailureScenario,
  InvestigationResponse,
} from "../types/api";


const BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  "http://localhost:8000";


const USE_MOCKS =
  String(
    import.meta.env.VITE_USE_MOCKS ??
      "true",
  ) === "true";


const wait = <T>(
  data: T,
  ms = 450,
) =>
  new Promise<T>((resolve) =>
    setTimeout(
      () => resolve(data),
      ms,
    ),
  );


async function request<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {

  const response = await fetch(
    `${BASE_URL}${path}`,
    {
      ...init,

      headers: {
        ...(init?.body instanceof FormData
          ? {}
          : {
              "Content-Type":
                "application/json",
            }),

        ...init?.headers,
      },
    },
  );

  if (!response.ok) {

    const message =
      await response
        .text()
        .catch(() => "");

    throw new Error(
      `API request failed (${response.status}) ${message}`,
    );
  }

  return response.json() as Promise<T>;
}


export const api = {

  health: () =>
    USE_MOCKS
      ? wait({
          status: "online",
        })
      : request<{
          status: string;
        }>("/api/health"),


  dashboard: (): Promise<DashboardData> =>
    USE_MOCKS
      ? wait({
          operational_health: 78,
          active_anomalies: 4,
          critical_issues: 1,
          assets_monitored: 24,
        })
      : request<DashboardData>(
          "/api/dashboard",
        ),


  anomalies: (): Promise<
    InvestigationResponse[]
  > =>
    USE_MOCKS
      ? wait(investigations)
      : request<
          InvestigationResponse[]
        >("/api/anomalies"),


  investigations: (): Promise<
    InvestigationResponse[]
  > =>
    USE_MOCKS
      ? wait(investigations)
      : request<
          InvestigationResponse[]
        >("/api/investigations"),


  investigation: (
    id: string,
  ): Promise<InvestigationResponse> =>
    USE_MOCKS
      ? wait({
          ...investigation,
          incident_id: id,
        })
      : request<InvestigationResponse>(
          `/api/investigations/${id}`,
        ),


  explanation: (
    id: string,
  ) =>
    USE_MOCKS
      ? wait(
          investigation.xai,
        )
      : request(
          `/api/investigations/${id}/explanation`,
        ),


  recommendations: (
    id: string,
  ) =>
    USE_MOCKS
      ? wait(
          investigation.recommendations,
        )
      : request(
          `/api/investigations/${id}/recommendations`,
        ),


  upload: (
    file: File,
  ): Promise<DatasetSummary> => {

    if (USE_MOCKS) {

      return wait({
        ...dataset,

        filename:
          file.name,

        size:
          `${(
            file.size /
            1048576
          ).toFixed(1)} MB`,
      });
    }

    const form =
      new FormData();

    form.append(
      "file",
      file,
    );

    return request<DatasetSummary>(
      "/api/upload",
      {
        method: "POST",
        body: form,
      },
    );
  },


  analyze:
    (): Promise<InvestigationResponse> =>
      USE_MOCKS
        ? wait(
            investigation,
            900,
          )
        : request<InvestigationResponse>(
            "/api/analyze",
            {
              method: "POST",
            },
          ),


  investigate: (
    incidentId: string,
  ): Promise<InvestigationResponse> =>
    USE_MOCKS
      ? wait(
          investigation,
          900,
        )
      : request<InvestigationResponse>(
          "/api/investigate",
          {
            method: "POST",

            body:
              JSON.stringify({
                incident_id:
                  incidentId,
              }),
          },
        ),


  simulateFailure: (
    scenario:
      FailureScenario["scenario"],
  ): Promise<FailureScenario> =>
    USE_MOCKS
      ? wait(
          {
            ...failure,
            scenario,
          },
          1200,
        )
      : request<FailureScenario>(
          "/api/simulate-failure",
          {
            method: "POST",

            body:
              JSON.stringify({
                scenario,
              }),
          },
        ),


  report: (
    id: string,
  ) =>
    `${BASE_URL}/api/reports/${id}`,
};


export {
  BASE_URL,
  USE_MOCKS,
};