import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bell,
  Boxes,
  BrainCircuit,
  Check,
  ChevronRight,
  CloudUpload,
  Download,
  FileDown,
  FileText,
  FlaskConical,
  Gauge,
  History,
  Info,
  LayoutDashboard,
  Menu,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Upload,
  UserRound,
  Wrench,
  X,
  Zap,
} from "lucide-react";

import {
  Area,
  AreaChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api, USE_MOCKS } from "./services/api";
import ResearchDashboard from "./ResearchDashboard";

import type {
  DashboardData,
  DatasetSummary,
  FailureScenario,
  InvestigationResponse,
  Severity,
} from "./types/api";

type Page =
  | "Dashboard"
  | "Data Upload"
  | "Investigations"
  | "Investigation Detail"
  | "Explainability"
  | "Recommendations"
  | "Reports"
  | "Research";

type SimulationResult = FailureScenario & {
  scenario_name?: string;
  description?: string;
  expected_failure_code?: string;
  deterministic?: boolean;
  incident_id?: string;
};

const nav = [
  ["Dashboard", LayoutDashboard],
  ["Data Upload", Upload],
  ["Investigations", Search],
  ["Explainability", Sparkles],
  ["Recommendations", ShieldCheck],
  ["Reports", FileText],
  ["Research", FlaskConical],
] as const;

const trend = [
  { t: "04:00", h: 82, temp: 72, vib: 21, p: 94, d: 18 },
  { t: "06:00", h: 81, temp: 74, vib: 23, p: 93, d: 20 },
  { t: "08:00", h: 84, temp: 73, vib: 22, p: 92, d: 22 },
  { t: "10:00", h: 79, temp: 79, vib: 31, p: 86, d: 34 },
  { t: "12:00", h: 76, temp: 88, vib: 42, p: 77, d: 59 },
  { t: "14:00", h: 72, temp: 105, vib: 58, p: 63, d: 94 },
  { t: "16:00", h: 78, temp: 91, vib: 41, p: 73, d: 62 },
];

const colors: Record<Severity, string> = {
  critical: "bg-red-500/10 text-red-400 border-red-500/20",
  high: "bg-orange-500/10 text-orange-400 border-orange-500/20",
  medium: "bg-amber-500/10 text-amber-400 border-amber-500/20",
  low: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20",
};

const Card = ({
  children,
  className = "",
}: {
  children: React.ReactNode;
  className?: string;
}) => <div className={`card rounded-xl ${className}`}>{children}</div>;

const Badge = ({ s }: { s: Severity }) => (
  <span className={`badge ${colors[s]}`}>{s}</span>
);

function Btn({
  children,
  onClick,
  ghost = false,
  danger = false,
  disabled = false,
}: {
  children: React.ReactNode;
  onClick?: () => void;
  ghost?: boolean;
  danger?: boolean;
  disabled?: boolean;
}) {
  return (
    <button
      disabled={disabled}
      onClick={onClick}
      className={`btn ${ghost ? "ghost" : danger ? "danger" : "primary"}`}
    >
      {children}
    </button>
  );
}

const Heading = ({ title, text }: { title: string; text: string }) => (
  <div className="mb-6">
    <p className="eyebrow">RootCause AI</p>
    <h2 className="page-title">{title}</h2>
    <p className="sub">{text}</p>
  </div>
);

const Title = ({ title, detail }: { title: string; detail: string }) => (
  <div>
    <h3>{title}</h3>
    <p className="sub">{detail}</p>
  </div>
);

function Chart({ children }: { children: React.ReactNode }) {
  return (
    <div className="h-52 mt-4">
      <ResponsiveContainer>
        {children as React.ReactElement}
      </ResponsiveContainer>
    </div>
  );
}

function Dashboard({
  go,
  simulate,
  simulated,
  dashboard,
  investigations,
  simulation,
  selectInvestigation,
}: {
  go: (p: Page) => void;
  simulate: () => void;
  simulated: boolean;
  dashboard: DashboardData | null;
  investigations: InvestigationResponse[];
  simulation: SimulationResult | null;
  selectInvestigation: (investigation: InvestigationResponse) => void;
}) {
  const operationalHealth = dashboard?.operational_health ?? 0;
  const activeAnomalies = dashboard?.active_anomalies ?? 0;
  const criticalIssues = dashboard?.critical_issues ?? 0;
  const assetsMonitored = dashboard?.assets_monitored ?? 0;

  const k = [
    [
      "Operational Health",
      `${operationalHealth.toFixed(2)}%`,
      "Live backend health score",
      Gauge,
      "cyan",
    ],
    [
      "Active Anomalies",
      activeAnomalies.toLocaleString(),
      "Detected failure records",
      Activity,
      "amber",
    ],
    [
      "Critical Issues",
      criticalIssues.toLocaleString(),
      "Requires attention",
      AlertTriangle,
      "red",
    ],
    [
      "Assets Monitored",
      assetsMonitored.toLocaleString(),
      "Dataset coverage",
      Boxes,
      "green",
    ],
  ] as const;

  const severityData = [
    {
      name: "Critical",
      v: investigations.filter((x) => x.severity === "critical").length,
    },
    {
      name: "High",
      v: investigations.filter((x) => x.severity === "high").length,
    },
    {
      name: "Medium",
      v: investigations.filter((x) => x.severity === "medium").length,
    },
  ];

  const severityTotal = severityData.reduce((sum, item) => sum + item.v, 0);

  return (
    <>
      <div className="top-intro">
        <Heading
          title="Operational Intelligence"
          text="Real-time asset health and anomaly overview"
        />

        <Btn danger onClick={simulate}>
          <AlertTriangle size={17} />
          Simulate Failure
        </Btn>
      </div>

      {simulated && simulation && (
        <Card className="critical-banner">
          <Zap />

          <div>
            <b>SIMULATED FAILURE DETECTED</b>

            <p>
              {simulation.asset.name}
              {" Â· "}
              {simulation.scenario_name ?? simulation.scenario}
            </p>
          </div>

          <Btn
            onClick={() => {
              const linked = investigations.find(
                (x) => x.incident_id === simulation.incident_id,
              );

              if (linked) {
                selectInvestigation(linked);
              }

              go("Investigation Detail");
            }}
          >
            View AI Investigation
            <ChevronRight size={16} />
          </Btn>
        </Card>
      )}

      <section className="kpis">
        {k.map(([a, b, c, I, t]) => (
          <Card className="metric" key={a}>
            <div className="metric-top">
              <span className={`metric-icon ${t}`}>
                <I />
              </span>

              <small>LIVE</small>
            </div>

            <strong>{b}</strong>

            <p>{a}</p>

            <small className={t === "red" ? "red" : "green"}>{c}</small>
          </Card>
        ))}
      </section>

      <section className="dash-grid">
        <Card className="chart-card wide">
          <Title
            title="Operational Health Trend"
            detail="Aggregate score Â· last 12 hours"
          />

          <Chart>
            <AreaChart data={trend}>
              <defs>
                <linearGradient id="g">
                  <stop stopColor="#06b6d4" stopOpacity=".4" />
                  <stop offset="1" stopColor="#06b6d4" stopOpacity="0" />
                </linearGradient>
              </defs>

              <CartesianGrid stroke="#243044" vertical={false} />
              <XAxis dataKey="t" stroke="#64748b" />
              <YAxis domain={[60, 100]} stroke="#64748b" />
              <Tooltip />
              <Area dataKey="h" stroke="#22d3ee" fill="url(#g)" />
            </AreaChart>
          </Chart>
        </Card>

        <Card className="chart-card">
          <Title
            title="Anomalies by Severity"
            detail="Current investigated distribution"
          />

          {severityTotal > 0 ? (
            <Chart>
              <PieChart>
                <Pie
                  data={severityData}
                  dataKey="v"
                  nameKey="name"
                  innerRadius={48}
                  outerRadius={72}
                >
                  {["#ef4444", "#f97316", "#f59e0b"].map((c) => (
                    <Cell key={c} fill={c} />
                  ))}
                </Pie>

                <Tooltip />
              </PieChart>
            </Chart>
          ) : (
            <div className="h-52 mt-4 flex items-center justify-center sub">
              No investigations yet
            </div>
          )}

          <div className="legend">
            <span>â— Critical</span>
            <span>â— High</span>
            <span>â— Medium</span>
          </div>
        </Card>
      </section>

      <section className="dash-grid">
        <Card className="chart-card wide">
          <Title
            title="Recent Operational Parameters"
            detail="Normalized sensor readings"
          />

          <Chart>
            <LineChart data={trend}>
              <CartesianGrid stroke="#243044" vertical={false} />
              <XAxis dataKey="t" stroke="#64748b" />
              <YAxis stroke="#64748b" />
              <Tooltip />
              <Line dataKey="temp" stroke="#ef4444" dot={false} />
              <Line dataKey="vib" stroke="#f59e0b" dot={false} />
              <Line dataKey="p" stroke="#06b6d4" dot={false} />
              <Line dataKey="d" stroke="#a78bfa" dot={false} />
            </LineChart>
          </Chart>
        </Card>

        <Card className="chart-card">
          <Title
            title="Recent Alerts"
            detail={`${investigations.length} investigations available`}
          />

          <div className="alerts">
            {investigations.length === 0 && (
              <p className="sub">
                Run an analysis or failure simulation to generate an
                investigation.
              </p>
            )}

            {investigations
              .slice(-3)
              .reverse()
              .map((x) => (
                <button
                  key={x.incident_id}
                  onClick={() => {
                    selectInvestigation(x);
                    go("Investigation Detail");
                  }}
                >
                  <i className={x.severity === "critical" ? "crit" : ""} />

                  <div>
                    <small>
                      <b>{x.severity}</b>
                      {" Â· "}
                      {x.asset.name}
                    </small>

                    <p>
                      {x.anomaly.parameter}
                      {" anomaly"}
                    </p>
                  </div>

                  <ChevronRight />
                </button>
              ))}
          </div>
        </Card>
      </section>
    </>
  );
}

function UploadPage({
  toast,
  onAnalysis,
}: {
  toast: (s: string) => void;
  onAnalysis: (investigation: InvestigationResponse) => void;
}) {
  const [uploaded, setUploaded] = useState<DatasetSummary | null>(null);
  const [chosenFile, setChosenFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);

  const pick = async (file?: File) => {
    if (!file) return;

    setChosenFile(file);
    setUploading(true);

    try {
      const summary = await api.upload(file);
      setUploaded(summary);
      toast(`${file.name} validated`);
    } catch {
      setUploaded(null);
      toast("Dataset upload failed");
    } finally {
      setUploading(false);
    }
  };

  const startAnalysis = async () => {
    setAnalyzing(true);

    try {
      const result = await api.analyze();
      onAnalysis(result);
      toast("AI investigation completed");
    } catch {
      toast("Analysis service unavailable");
    } finally {
      setAnalyzing(false);
    }
  };

  return (
    <>
      <Heading
        title="Data Upload"
        text="Connect operational data to the RootCause AI engine"
      />

      <Card className="drop">
        <input
          id="csv"
          type="file"
          accept=".csv"
          onChange={(e) => pick(e.target.files?.[0])}
        />

        <label
          htmlFor="csv"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            pick(e.dataTransfer.files[0]);
          }}
        >
          <CloudUpload />
          <h3>Drop your CSV dataset here</h3>
          <p>Upload operational data for schema validation</p>
          <span>{uploading ? "Validating..." : "Choose CSV file"}</span>
        </label>
      </Card>

      <div className="chips">{chosenFile && <i>{chosenFile.name}</i>}</div>

      {uploaded && (
        <>
          <Card className="upload-summary">
            <FileText />

            <div>
              <b>{uploaded.filename}</b>
              <p>
                {uploaded.rows.toLocaleString()}
                {" rows Â· "}
                {uploaded.columns}
                {" columns Â· "}
                {uploaded.size}
              </p>
            </div>

            <em>
              <Check />
              Ready
            </em>

            <div className="chips full">
              {uploaded.column_names.map((x) => (
                <i key={x}>{x}</i>
              ))}
            </div>
          </Card>

          <Card className="validation-card">
            <Title
              title="Dataset Validation"
              detail="Pre-analysis integrity checks"
            />

            <div className="validation-grid">
              {[
                [
                  "Schema Valid",
                  uploaded.validation.schema_valid ? "Yes" : "No",
                ],
                [
                  "Missing Values",
                  uploaded.validation.missing_values.toString(),
                ],
                [
                  "Duplicate Records",
                  uploaded.validation.duplicate_records.toString(),
                ],
                [
                  "Numeric Features",
                  uploaded.validation.numeric_features.toString(),
                ],
                [
                  "Timestamp Column",
                  uploaded.validation.timestamp_column || "Not detected",
                ],
              ].map(([a, b]) => (
                <div key={a}>
                  <small>{a}</small>
                  <b>{b}</b>
                </div>
              ))}
            </div>
          </Card>
        </>
      )}

      <div className="actions">
        <Btn
          ghost
          onClick={() =>
            toast("Built-in AI4I dataset is already available to the backend")
          }
        >
          Use Built-in Dataset
        </Btn>

        <Btn disabled={analyzing} onClick={startAnalysis}>
          <Activity />
          {analyzing ? "Analyzing..." : "Start Analysis"}
        </Btn>
      </div>
    </>
  );
}

function InvestigationList({
  go,
  investigations,
  selectInvestigation,
}: {
  go: (p: Page) => void;
  investigations: InvestigationResponse[];
  selectInvestigation: (investigation: InvestigationResponse) => void;
}) {
  const [f, setF] = useState("All");

  const list = useMemo(
    () =>
      investigations.filter(
        (x) =>
          f === "All" ||
          x.severity === f.toLowerCase() ||
          x.status === f.toLowerCase(),
      ),
    [f, investigations],
  );

  return (
    <>
      <Heading
        title="AI Investigations"
        text="Autonomous investigations across your operations"
      />

      <div className="filters">
        {["All", "Critical", "High", "Medium", "Completed"].map((x) => (
          <button
            key={x}
            onClick={() => setF(x)}
            className={f === x ? "active" : ""}
          >
            {x}
          </button>
        ))}
      </div>

      <Card className="investigations">
        <div className="inv-head">
          <span>Investigation</span>
          <span>Asset / anomaly</span>
          <span>Severity</span>
          <span>Status</span>
          <span>Root cause</span>
          <span>Confidence</span>
        </div>

        {list.length === 0 && (
          <div style={{ padding: "2rem" }} className="sub">
            No investigations have been generated yet.
          </div>
        )}

        {list.map((x) => (
          <button
            key={x.incident_id}
            className="inv-row"
            onClick={() => {
              selectInvestigation(x);
              go("Investigation Detail");
            }}
          >
            <div>
              <b>{x.incident_id}</b>

              <small>
                {x.completed_at
                  ? new Date(x.completed_at).toLocaleString()
                  : "Completed"}
              </small>
            </div>

            <div>
              <b>{x.asset.name}</b>

              <small>
                {x.anomaly.parameter}
                {" anomaly"}
              </small>
            </div>

            <Badge s={x.severity} />

            <span className={x.status === "completed" ? "green" : "cyan"}>
              {x.status}
            </span>

            <div>
              <b>{x.root_cause.name}</b>

              <small>
                {x.status === "completed" ? "Identified" : "Agents analyzing"}
              </small>
            </div>

            <b className="cyan">
              {x.root_cause.confidence
                ? `${Math.round(x.root_cause.confidence * 100)}%`
                : "â€”"}
            </b>
          </button>
        ))}
      </Card>
    </>
  );
}

function Evidence({ investigation }: { investigation: InvestigationResponse }) {
  return (
    <Card className="evidence-wrap">
      <Title
        title="Evidence Supporting the Conclusion"
        detail="Signals generated by the evidence and diagnostic engines"
      />

      <div className="evidence-grid">
        {investigation.evidence.map((e, index) => (
          <div className="evidence" key={`${e.feature}-${index}`}>
            <span>{e.type ?? "evidence"}</span>
            <b>{e.change ?? ""}</b>
            <p>{e.description}</p>
            <small>RELEVANCE Â· {Math.round(e.importance * 100)}%</small>
          </div>
        ))}
      </div>
    </Card>
  );
}

function Result({ investigation }: { investigation: InvestigationResponse }) {
  const confidence = Math.round(investigation.root_cause.confidence * 100);

  return (
    <Card className="result">
      <p className="eyebrow green">â— Root cause identified</p>

      <h2>{investigation.root_cause.name}</h2>

      <div className="score">
        <b>{confidence}</b>
        <sup>%</sup>
        <span>Confidence</span>
      </div>

      <div className="confidence">
        <i style={{ width: `${confidence}%` }} />
      </div>

      <div className="result-meta">
        <div>
          <small>Severity</small>
          <Badge s={investigation.severity} />
        </div>

        <div>
          <small>Affected Asset</small>
          <b>{investigation.asset.name}</b>
        </div>
      </div>

      <h3>Alternative causes</h3>

      {investigation.alternative_causes.map((c) => (
        <div className="alt" key={c.name}>
          <span>
            {c.name}
            <b>{Math.round(c.confidence * 100)}%</b>
          </span>

          <i>
            <em style={{ width: c.confidence * 100 + "%" }} />
          </i>
        </div>
      ))}
    </Card>
  );
}

function Detail({
  go,
  investigation,
}: {
  go: (p: Page) => void;
  investigation: InvestigationResponse | null;
}) {
  if (!investigation) {
    return (
      <>
        <Heading title="Investigation" text="No investigation selected" />
        <Card>Run an analysis or select an investigation first.</Card>
      </>
    );
  }

  return (
    <>
      <div className="top-intro">
        <Heading
          title={`Investigation ${investigation.incident_id}`}
          text="Autonomous multi-agent root-cause workflow"
        />

        <Btn ghost onClick={() => go("Reports")}>
          <FileDown />
          View Report
        </Btn>
      </div>

      <Card className="meta">
        {[
          ["Severity", <Badge s={investigation.severity} />],
          ["Machine", investigation.asset.name],
          ["Status", investigation.status],
          [
            "Started",
            investigation.started_at
              ? new Date(investigation.started_at).toLocaleTimeString()
              : "â€”",
          ],
          [
            "Completed",
            investigation.completed_at
              ? new Date(investigation.completed_at).toLocaleTimeString()
              : "â€”",
          ],
        ].map(([a, b]) => (
          <div key={String(a)}>
            <small>{a}</small>
            <span>{b}</span>
          </div>
        ))}
      </Card>

      <div className="detail-grid">
        <Card className="agents">
          <Title
            title="Agent Investigation Workflow"
            detail={`${investigation.agents.length} specialized agents collaborated on this incident`}
          />

          <div className="timeline">
            {investigation.agents.map((a, i) => (
              <div className="agent" key={`${a.name}-${i}`}>
                <i>
                  <Check />
                </i>

                <div>
                  <header>
                    <span>AGENT {i + 1}</span>
                    <em>
                      <Check />
                      {a.status}
                    </em>
                  </header>

                  <b>{a.name}</b>
                  <small>â€œ{a.question ?? "Investigation step"}â€</small>
                  <p>{a.result}</p>
                </div>
              </div>
            ))}
          </div>
        </Card>

        <Result investigation={investigation} />
      </div>

      <Evidence investigation={investigation} />

      <div className="actions">
        <Btn ghost onClick={() => go("Explainability")}>
          View Explainability
        </Btn>

        <Btn onClick={() => go("Recommendations")}>
          Corrective Actions
          <ChevronRight />
        </Btn>
      </div>
    </>
  );
}

function Explain({
  investigation,
}: {
  investigation: InvestigationResponse | null;
}) {
  if (!investigation) {
    return (
      <>
        <Heading title="Explainability" text="No investigation selected" />
        <Card>Run or select an investigation to inspect its explanation.</Card>
      </>
    );
  }

  const topFeatures = investigation.xai
    .slice()
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 3);

  const explanationText = topFeatures.length
    ? `The diagnosis of ${
        investigation.root_cause.name
      } was primarily influenced by ${topFeatures
        .map((x) => x.feature)
        .join(
          ", ",
        )}. These signals, together with the historical and operational evidence, produced the final ranked root-cause result.`
    : `The diagnosis of ${investigation.root_cause.name} was produced from the combined anomaly, evidence, and historical intelligence layers.`;

  return (
    <>
      <Heading
        title="Why did RootCause AI reach this conclusion?"
        text={`Transparent evidence and model attribution for ${investigation.incident_id}`}
      />

      <div className="explain-grid">
        <Card className="xai-card">
          <Title
            title="Feature Contribution"
            detail="Contribution scores generated by the explainability engine"
          />

          {investigation.xai.map((x) => {
            const absolute = Math.min(Math.abs(x.contribution), 100);

            return (
              <div className="xai" key={x.feature}>
                <span>
                  {x.feature}
                  <b>{x.contribution.toFixed(2)}%</b>
                </span>

                <i>
                  <em style={{ width: `${absolute}%` }} />
                </i>
              </div>
            );
          })}

          <p className="footnote">
            <Info />
            Contributions represent feature-level explanation scores generated
            by the backend XAI engine.
          </p>
        </Card>

        <Result investigation={investigation} />
      </div>

      <Card className="explanation">
        <Title
          title="AI Explanation"
          detail="Human-readable interpretation of the investigation"
        />

        <blockquote>â€œ{explanationText}â€</blockquote>
      </Card>

      <Card className="evidence-wrap">
        <Title
          title="Evidence Breakdown"
          detail="Independent evidence returned by the investigation pipeline"
        />

        <div className="evidence-grid four">
          {[
            [
              "Operational Evidence",
              `${
                investigation.evidence.filter((x) => x.type === "deviation")
                  .length
              } deviation signals`,
              Activity,
            ],
            [
              "Historical Evidence",
              `${
                investigation.evidence.filter((x) => x.type === "historical")
                  .length
              } historical signals`,
              History,
            ],
            [
              "Correlation Evidence",
              `${
                investigation.evidence.filter((x) => x.type === "correlation")
                  .length
              } correlations`,
              Wrench,
            ],
            [
              "Model Evidence",
              `${investigation.xai.length} feature contributions`,
              BrainCircuit,
            ],
          ].map(([a, b, I]: any) => (
            <div className="evidence" key={a}>
              <I />
              <b className="label">{a}</b>
              <p>{b}</p>
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}

function Recs({
  investigation,
}: {
  investigation: InvestigationResponse | null;
}) {
  if (!investigation) {
    return (
      <>
        <Heading
          title="Recommended Corrective Actions"
          text="No investigation selected"
        />

        <Card>
          Generate an investigation before viewing corrective actions.
        </Card>
      </>
    );
  }

  return (
    <>
      <Heading
        title="Recommended Corrective Actions"
        text={`Prioritized decisions generated for investigation ${investigation.incident_id}`}
      />

      <div className="rec-grid">
        <div>
          {investigation.recommendations.map((r, i) => (
            <Card className="rec" key={`${r.action}-${i}`}>
              <span>0{i + 1}</span>

              <div>
                <header>
                  <Badge s={r.priority} />
                  <i>{r.status ?? "pending"}</i>
                </header>

                <h3>{r.action}</h3>
                <p>{r.reason}</p>

                <small>
                  <b>Expected impact:</b>{" "}
                  {r.expected_impact ?? "Engineering verification recommended."}
                </small>
              </div>
            </Card>
          ))}
        </div>

        <Card className="impact">
          <Title
            title="Diagnosis Context"
            detail="Current backend investigation"
          />

          <div>
            <small>Root Cause</small>
            <b>{investigation.root_cause.name}</b>
          </div>

          <div>
            <small>Confidence</small>
            <b>{Math.round(investigation.root_cause.confidence * 100)}%</b>
          </div>

          <div>
            <small>Severity</small>
            <b>{investigation.severity}</b>
          </div>

          <p>
            <Info />
            Recommendations are generated by the Sprint 9 backend recommendation
            engine.
          </p>
        </Card>
      </div>
    </>
  );
}

function Reports({
  toast,
  investigations,
}: {
  toast: (s: string) => void;
  investigations: InvestigationResponse[];
}) {
  const [q, setQ] = useState("");

  const rows = investigations.filter((r) =>
    [r.incident_id, r.asset.name, r.root_cause.name, r.severity]
      .join(" ")
      .toLowerCase()
      .includes(q.toLowerCase()),
  );

  const downloadReport = (incidentId: string) => {
    window.open(api.report(incidentId), "_blank");
  };

  const downloadLatestReport = () => {
    if (investigations.length === 0) {
      toast("No investigation available");
      return;
    }

    const latestInvestigation = investigations[investigations.length - 1];

    downloadReport(latestInvestigation.incident_id);
  };

  return (
    <>
      <div className="top-intro">
        <Heading
          title="Investigation Reports"
          text="Search and review completed investigation records"
        />

        <Btn onClick={downloadLatestReport}>
          <FileDown />
          Generate Investigation Report
        </Btn>
      </div>

      <Card className="reports">
        <label>
          <Search />

          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Search reports, assets, or root causesâ€¦"
          />
        </label>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                {[
                  "Report ID",
                  "Investigation ID",
                  "Date",
                  "Asset",
                  "Severity",
                  "Root Cause",
                  "Confidence",
                  "Download",
                ].map((x) => (
                  <th key={x}>{x}</th>
                ))}
              </tr>
            </thead>

            <tbody>
              {rows.map((r, index) => (
                <tr key={r.incident_id}>
                  <td>
                    RPT-
                    {String(index + 1).padStart(4, "0")}
                  </td>

                  <td>{r.incident_id}</td>

                  <td>
                    {r.completed_at
                      ? new Date(r.completed_at).toLocaleDateString()
                      : "â€”"}
                  </td>

                  <td>{r.asset.name}</td>

                  <td>
                    <Badge s={r.severity} />
                  </td>

                  <td>{r.root_cause.name}</td>

                  <td>
                    <b className="cyan">
                      {Math.round(r.root_cause.confidence * 100)}%
                    </b>
                  </td>

                  <td>
                    <button
                      title={`Download report ${r.incident_id}`}
                      onClick={() => downloadReport(r.incident_id)}
                    >
                      <Download />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}

function Simulation({
  close,
  confirm,
  loading,
  result,
  simulation,
}: {
  close: () => void;
  confirm: (s: FailureScenario["scenario"]) => void;
  loading: boolean;
  result: boolean;
  simulation: SimulationResult | null;
}) {
  const [choice, setChoice] = useState<FailureScenario["scenario"]>("cooling");

  return (
    <div className="modal-bg">
      <Card className="modal">
        <header>
          <div>
            <p className="eyebrow red">Controlled simulation</p>
            <h2>Run a demonstration failure scenario?</h2>
          </div>

          <button onClick={close}>
            <X />
          </button>
        </header>

        {!result ? (
          <>
            <div className="scenarios">
              {[
                ["cooling", "Cooling System Failure"],
                ["bearing", "Tool Wear Failure"],
                ["pressure", "Power System Failure"],
                ["random", "Unclassified Failure Scenario"],
              ].map(([v, l]) => (
                <button
                  key={v}
                  className={choice === v ? "selected" : ""}
                  onClick={() => setChoice(v as FailureScenario["scenario"])}
                >
                  <Zap />
                  {l}
                </button>
              ))}
            </div>

            <p className="sub">
              The request is processed by the Python failure simulator and full
              AI investigation pipeline.
            </p>

            <div className="actions">
              <Btn ghost onClick={close}>
                Cancel
              </Btn>

              <Btn danger disabled={loading} onClick={() => confirm(choice)}>
                {loading ? "Running simulation..." : "Confirm Simulation"}
              </Btn>
            </div>
          </>
        ) : (
          <>
            <div className="anomaly">
              SIMULATED FAILURE Â· {simulation?.asset.name ?? "Machine"}
            </div>

            <div className="sim-values">
              {simulation?.parameters.map((p) => (
                <div key={p.name}>
                  <small>{p.name}</small>

                  <span>
                    <s>{p.previous}</s>
                    {" â†’ "}
                    <b>
                      {p.current} {p.unit}
                    </b>
                  </span>
                </div>
              ))}
            </div>

            <div className="actions">
              <Btn onClick={close}>View Updated Dashboard</Btn>
            </div>
          </>
        )}
      </Card>
    </div>
  );
}

export function App() {
  const [page, setPage] = useState<Page>("Dashboard");
  const [mobile, setMobile] = useState(false);
  const [modal, setModal] = useState(false);
  const [loading, setLoading] = useState(false);
  const [simulated, setSimulated] = useState(false);
  const [result, setResult] = useState(false);
  const [notice, setNotice] = useState("");

  const [dashboard, setDashboard] = useState<DashboardData | null>(null);

  const [investigations, setInvestigations] = useState<InvestigationResponse[]>(
    [],
  );

  const [selectedInvestigation, setSelectedInvestigation] =
    useState<InvestigationResponse | null>(null);

  const [simulation, setSimulation] = useState<SimulationResult | null>(null);

  const [apiOnline, setApiOnline] = useState(false);

  const toast = (message: string) => {
    setNotice(message);
    setTimeout(() => setNotice(""), 2600);
  };

  const go = (target: Page) => {
    setPage(target);
    setMobile(false);
    window.scrollTo(0, 0);
  };

  const refreshDashboard = async () => {
    try {
      const data = await api.dashboard();
      setDashboard(data);
    } catch {
      toast("Dashboard API unavailable");
    }
  };

  const refreshInvestigations = async () => {
    try {
      const data = await api.investigations();

      setInvestigations(data);

      if (!selectedInvestigation && data.length > 0) {
        setSelectedInvestigation(data[data.length - 1]);
      }

      return data;
    } catch {
      toast("Investigations API unavailable");
      return [];
    }
  };

  const handleAnalysis = async (investigation: InvestigationResponse) => {
    setSelectedInvestigation(investigation);

    await refreshInvestigations();
    await refreshDashboard();

    go("Investigation Detail");
  };

  const confirm = async (scenario: FailureScenario["scenario"]) => {
    setLoading(true);

    try {
      const response = (await api.simulateFailure(
        scenario,
      )) as SimulationResult;

      setSimulation(response);
      setResult(true);
      setSimulated(true);

      const updated = await refreshInvestigations();

      if (response.incident_id) {
        const linked = updated.find(
          (x) => x.incident_id === response.incident_id,
        );

        if (linked) {
          setSelectedInvestigation(linked);
        }
      }

      await refreshDashboard();

      toast("Simulation and AI investigation completed");
    } catch {
      toast("Simulation service unavailable");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const initialize = async () => {
      try {
        await api.health();
        setApiOnline(true);
      } catch {
        setApiOnline(false);
      }

      await Promise.all([refreshDashboard(), refreshInvestigations()]);
    };

    initialize();
  }, []);

  return (
    <div className="shell">
      <aside className={mobile ? "open" : ""}>
        <div className="brand">
          <div>R</div>

          <section>
            <b>
              RootCause <span>AI</span>
            </b>

            <small>INVESTIGATION ENGINE</small>
          </section>

          <button onClick={() => setMobile(false)}>
            <X />
          </button>
        </div>

        <nav>
          {nav.map(([n, I]) => (
            <button
              key={n}
              className={
                page === n ||
                (page === "Investigation Detail" && n === "Investigations")
                  ? "active"
                  : ""
              }
              onClick={() => go(n)}
            >
              <I />
              {n}
            </button>
          ))}
        </nav>

        <div className="system">
          <p>SYSTEM STATUS</p>

          <b>
            <i />
            AI Engine{" "}
            {USE_MOCKS ? "Demo Mode" : apiOnline ? "Online" : "Offline"}
          </b>

          <small>
            {USE_MOCKS
              ? "Mock data Â· API ready"
              : apiOnline
                ? "Connected to FastAPI"
                : "Backend connection unavailable"}
          </small>

          <button>
            <Settings />
            Settings
          </button>
        </div>
      </aside>

      {mobile && (
        <button className="backdrop" onClick={() => setMobile(false)} />
      )}

      <main>
        <header className="topbar">
          <button onClick={() => setMobile(true)}>
            <Menu />
          </button>

          <div>
            <b>{page}</b>
            <small>Detect. Investigate. Explain. Resolve.</small>
          </div>

          <section>
            <button>
              <Bell />
            </button>

            <span>
              <UserRound />
            </span>
          </section>
        </header>

        <div className="content">
          {page === "Dashboard" && (
            <Dashboard
              go={go}
              dashboard={dashboard}
              investigations={investigations}
              simulation={simulation}
              selectInvestigation={setSelectedInvestigation}
              simulated={simulated}
              simulate={() => {
                setModal(true);
                setResult(false);
              }}
            />
          )}

          {page === "Data Upload" && (
            <UploadPage toast={toast} onAnalysis={handleAnalysis} />
          )}

          {page === "Investigations" && (
            <InvestigationList
              go={go}
              investigations={investigations}
              selectInvestigation={setSelectedInvestigation}
            />
          )}

          {page === "Investigation Detail" && (
            <Detail go={go} investigation={selectedInvestigation} />
          )}

          {page === "Explainability" && (
            <Explain investigation={selectedInvestigation} />
          )}

          {page === "Recommendations" && (
            <Recs investigation={selectedInvestigation} />
          )}

          {page === "Reports" && (
            <Reports toast={toast} investigations={investigations} />
          )}

          {page === "Research" && <ResearchDashboard />}
        </div>
      </main>

      {modal && (
        <Simulation
          close={() => setModal(false)}
          confirm={confirm}
          loading={loading}
          result={result}
          simulation={simulation}
        />
      )}

      {notice && (
        <div className="toast">
          <Check />
          {notice}
        </div>
      )}
    </div>
  );
}




