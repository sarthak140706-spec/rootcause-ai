import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FlaskConical,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { researchApi } from "./services/researchApi";

import type {
  ResearchDiagnostic,
  ResearchOverview,
  ResearchInterventions,
  BootstrapEstimate,
} from "./types/research";

type ResearchData = {
  overview: ResearchOverview;
  diagnostics: ResearchDiagnostic[];
  interventions: ResearchInterventions;
  sprint2CI: BootstrapEstimate[];
  sprint4CI: BootstrapEstimate[];
};

const strategyColors: Record<string, string> = {
  adaptive: "#22d3ee",
  fixed_order: "#a78bfa",
  random: "#f59e0b",
  adaptive_cost_aware: "#22d3ee",
  adaptive_eig_only: "#a78bfa",
  fixed_cost_aware: "#f59e0b",
  random_feasible: "#fb7185",
};

const strategyNames: Record<string, string> = {
  adaptive: "Adaptive",
  fixed_order: "Fixed order",
  random: "Random",
  adaptive_cost_aware: "Adaptive cost-aware",
  adaptive_eig_only: "Adaptive EIG-only",
  fixed_cost_aware: "Fixed cost-aware",
  random_feasible: "Random feasible",
};

const percent = (value?: number | null) =>
  value == null ? "—" : `${(value * 100).toFixed(1)}%`;

const number = (value?: number | null) =>
  value == null ? "—" : value.toLocaleString("en-IN");

function MetricCard({
  label,
  value,
  detail,
  icon: Icon,
}: {
  label: string;
  value: string;
  detail: string;
  icon: typeof Activity;
}) {
  return (
    <section className="research-metric">
      <div className="research-metric-top">
        <span>{label}</span>
        <Icon size={19} />
      </div>
      <strong>{value}</strong>
      <small>{detail}</small>
    </section>
  );
}

function Panel({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: React.ReactNode;
}) {
  return (
    <section className="research-panel">
      <div className="research-panel-heading">
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
      </div>
      {children}
    </section>
  );
}

export default function ResearchDashboard() {
  const [data, setData] = useState<ResearchData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadResearch = async () => {
    setLoading(true);
    setError("");

    try {
      const [
        overview,
        diagnostics,
        interventions,
        sprint2CI,
        sprint4CI,
      ] = await Promise.all([
        researchApi.overview(),
        researchApi.diagnostics(),
        researchApi.interventions(),
        researchApi.confidenceIntervals(2),
        researchApi.confidenceIntervals(4),
      ]);

      setData({
        overview,
        diagnostics,
        interventions,
        sprint2CI,
        sprint4CI,
      });
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load research data."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadResearch();
  }, []);

  const sprint2Chart = useMemo(() => {
    if (!data) return [];

    const rows = data.diagnostics.filter(
      (row) =>
        row.sprint === 2 &&
        row.top1_accuracy != null
    );

    const budgets = [...new Set(rows.map((row) => row.budget))]
      .sort((a, b) => a - b);

    return budgets.map((budget) => {
      const point: Record<string, number> = { budget };

      rows
        .filter((row) => row.budget === budget)
        .forEach((row) => {
          point[row.strategy] = row.top1_accuracy! * 100;
        });

      return point;
    });
  }, [data]);

  const sprint4Chart = useMemo(() => {
    if (!data) return [];

    const rows = data.diagnostics.filter(
      (row) =>
        row.sprint === 4 &&
        row.condition_type === "gaussian_noise" &&
        row.budget === 5 &&
        row.top1_accuracy != null
    );

    const levels = [...new Set(
      rows.map((row) => row.condition_level)
    )].sort((a, b) => a - b);

    return levels.map((level) => {
      const point: Record<string, number> = {
        noise: level * 100,
      };

      rows
        .filter((row) => row.condition_level === level)
        .forEach((row) => {
          point[row.strategy] = row.top1_accuracy! * 100;
        });

      return point;
    });
  }, [data]);

  const confidenceRows = useMemo(() => {
    if (!data) return [];

    return [
      ...data.sprint2CI.filter(
        (row) => row.metric === "top1_accuracy"
      ),
      ...data.sprint4CI.filter(
        (row) =>
          row.metric === "top1_accuracy" &&
          row.condition_type === "gaussian_noise" &&
          row.condition_level === 0
      ),
    ];
  }, [data]);

  if (loading) {
    return (
      <div className="research-state">
        <RefreshCw className="research-spin" size={28} />
        <h2>Loading research results</h2>
        <p>Retrieving experimental data from the research API...</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="research-state research-error">
        <AlertTriangle size={30} />
        <h2>Research data unavailable</h2>
        <p>{error || "No research data was returned."}</p>
        <button onClick={() => void loadResearch()}>
          <RefreshCw size={16} />
          Retry connection
        </button>
        <small>
          Ensure the FastAPI backend is running on the configured API URL.
        </small>
      </div>
    );
  }

  const intervention = data.interventions.summary;
  const overall = intervention.overall;
  const manifest = data.overview.manifest;

  return (
    <div className="research-dashboard">
      <div className="research-hero">
        <div>
          <span className="research-eyebrow">
            ROOTCAUSE AI / EXPERIMENTAL EVALUATION
          </span>
          <h1>Research Dashboard</h1>
          <p>
            Experimental results, diagnostic performance,
            intervention verification and statistical robustness.
          </p>
        </div>

        <button
          className="research-refresh"
          onClick={() => void loadResearch()}
        >
          <RefreshCw size={16} />
          Refresh data
        </button>
      </div>

      <div className="research-notice">
        <FlaskConical size={19} />
        <div>
          <strong>Research evaluation environment</strong>
          <p>
            Results are based on the AI4I 2020 synthetic dataset.
            They should not be interpreted as physical industrial
            validation or deployment performance.
          </p>
        </div>
      </div>

      <div className="research-metrics-grid">
        <MetricCard
          label="Independent test records"
          value={number(intervention.total_rca_test_records)}
          detail="Held-out evaluation cohort"
          icon={Activity}
        />
        <MetricCard
          label="Diagnostic evaluations"
          value={number(data.diagnostics.length)}
          detail="Integrated Sprint 2 and Sprint 4 rows"
          icon={BarChart3}
        />
        <MetricCard
          label="Bootstrap iterations"
          value="10,000"
          detail="Statistical robustness analysis"
          icon={RefreshCw}
        />
        <MetricCard
          label="Supported interventions"
          value={number(intervention.supported_intervention_records)}
          detail={`${number(intervention.excluded_rnf_records)} RNF records excluded`}
          icon={ShieldCheck}
        />
      </div>

      <Panel
        title="Sprint 2 · Adaptive diagnosis"
        subtitle="Top-1 fault identification across diagnostic test budgets."
      >
        {sprint2Chart.length > 0 ? (
          <div className="research-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sprint2Chart}>
                <CartesianGrid stroke="#263548" strokeDasharray="3 3" />
                <XAxis
                  dataKey="budget"
                  stroke="#8b9bb0"
                  tick={{ fontSize: 12 }}
                  label={{
                    value: "Number of tests",
                    position: "insideBottom",
                    offset: -5,
                    fill: "#8b9bb0",
                  }}
                />
                <YAxis
                  domain={[0, 100]}
                  stroke="#8b9bb0"
                  tick={{ fontSize: 12 }}
                  tickFormatter={(v) => `${v}%`}
                />
                <Tooltip
                  contentStyle={{
                    background: "#101c2c",
                    border: "1px solid #304158",
                    borderRadius: 8,
                  }}
                  formatter={(value) => [`${Number(value).toFixed(2)}%`]}
                />
                <Legend />
                {["adaptive", "fixed_order", "random"].map((strategy) => (
                  <Line
                    key={strategy}
                    type="monotone"
                    dataKey={strategy}
                    name={strategyNames[strategy]}
                    stroke={strategyColors[strategy]}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                    connectNulls
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="research-empty">
            No Sprint 2 diagnostic chart data is available.
          </p>
        )}
        <p className="research-footnote">
          Budget here means number of sensor tests, not resource-cost units.
          The adaptive advantage is concentrated at intermediate budgets.
        </p>
      </Panel>

      <Panel
        title="Sprint 4 · Sensor noise robustness"
        subtitle="Top-1 diagnostic accuracy under increasing Gaussian noise, at synthetic resource budget 5."
      >
        {sprint4Chart.length > 0 ? (
          <div className="research-chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={sprint4Chart}>
                <CartesianGrid stroke="#263548" strokeDasharray="3 3" />
                <XAxis
                  dataKey="noise"
                  stroke="#8b9bb0"
                  tick={{ fontSize: 12 }}
                  tickFormatter={(v) => `${v}%`}
                  label={{
                    value: "Gaussian noise level",
                    position: "insideBottom",
                    offset: -5,
                    fill: "#8b9bb0",
                  }}
                />
                <YAxis
                  domain={[0, 100]}
                  stroke="#8b9bb0"
                  tick={{ fontSize: 12 }}
                  tickFormatter={(v) => `${v}%`}
                />
                <Tooltip
                  contentStyle={{
                    background: "#101c2c",
                    border: "1px solid #304158",
                    borderRadius: 8,
                  }}
                  formatter={(value) => [`${Number(value).toFixed(2)}%`]}
                />
                <Legend />
                {[
                  "adaptive_cost_aware",
                  "adaptive_eig_only",
                  "fixed_cost_aware",
                  "random_feasible",
                ].map((strategy) => (
                  <Line
                    key={strategy}
                    type="monotone"
                    dataKey={strategy}
                    name={strategyNames[strategy]}
                    stroke={strategyColors[strategy]}
                    strokeWidth={2.5}
                    dot={{ r: 3 }}
                    connectNulls
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="research-empty">
            No matching Gaussian noise results were returned.
          </p>
        )}
        <p className="research-footnote">
          Resource budget 5 uses synthetic normalized sensor costs.
          It is not equivalent to five tests in Sprint 2.
        </p>
      </Panel>

      <Panel
        title="Sprint 3 · Intervention verification"
        subtitle="Rule-based intervention evaluation on supported fault records."
      >
        <div className="research-result-grid">
          <div>
            <span>Verified interventions</span>
            <strong>
              {number(overall?.target_verified)} / {number(intervention.supported_intervention_records)}
            </strong>
            <small>
              Verification rate: {percent(overall?.target_verification_rate)}
            </small>
          </div>
          <div>
            <span>All rule indicators cleared</span>
            <strong>
              {number(overall?.all_rule_indicators_cleared)}
            </strong>
            <small>
              Clearance rate: {percent(overall?.system_rule_indicator_clearance_rate)}
            </small>
          </div>
          <div>
            <span>Cross-condition activations</span>
            <strong>
              {number(overall?.newly_activated_cross_conditions)}
            </strong>
            <small>Observed during intervention checks</small>
          </div>
        </div>

        <div className="research-caveat">
          <AlertTriangle size={18} />
          <div>
            <strong>Important methodological qualification</strong>
            <p>
              Intervention assignment was oracle-conditioned using
              ground-truth fault labels. These results measure rule
              verification, not end-to-end diagnostic prediction accuracy
              or physical machine repair.
            </p>
          </div>
        </div>
      </Panel>

      <Panel
        title="Sprint 5 · Statistical confidence"
        subtitle="Bootstrap estimates and confidence intervals for top-1 accuracy."
      >
        <div className="research-table-wrap">
          <table className="research-table">
            <thead>
              <tr>
                <th>Sprint</th>
                <th>Strategy</th>
                <th>Budget / step</th>
                <th>Estimate</th>
                <th>95% CI</th>
                <th>Independent units</th>
              </tr>
            </thead>
            <tbody>
              {confidenceRows.map((row, index) => (
                <tr key={`${row.sprint}-${row.strategy}-${row.step ?? row.resource_budget}-${index}`}>
                  <td>{row.sprint}</td>
                  <td>{strategyNames[row.strategy] ?? row.strategy}</td>
                  <td>{row.step ?? row.resource_budget ?? "—"}</td>
                  <td>{percent(row.estimate)}</td>
                  <td>
                    {percent(row.ci_lower)} – {percent(row.ci_upper)}
                  </td>
                  <td>{row.independent_units}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="research-footnote">
          Confidence intervals use held-out UDI clusters. Repeated
          stochastic simulations are not additional independent machines.
        </p>
      </Panel>

      <Panel
        title="Research methodology and limitations"
        subtitle="Interpretation constraints that must accompany the reported results."
      >
        <div className="research-limitations">
          <div>
            <CheckCircle2 size={18} />
            <span>Training and held-out evaluation separation was maintained.</span>
          </div>
          <div>
            <CheckCircle2 size={18} />
            <span>Statistical estimates use 65 independent held-out records.</span>
          </div>
          <div>
            <AlertTriangle size={18} />
            <span>AI4I 2020 is a synthetic tabular dataset.</span>
          </div>
          <div>
            <AlertTriangle size={18} />
            <span>Sensor corruption and resource costs are simulated.</span>
          </div>
          <div>
            <AlertTriangle size={18} />
            <span>Conditional independence assumptions apply to diagnosis.</span>
          </div>
          <div>
            <AlertTriangle size={18} />
            <span>Intervention verification is oracle-conditioned, not physical validation.</span>
          </div>
        </div>
        <div className="research-manifest">
          <strong>Evaluation manifest</strong>
          <p>
            Dataset hash:{" "}
            {String(
              (manifest.dataset as Record<string, unknown> | undefined)?.sha256 ??
              "See evaluation manifest"
            )}
          </p>
          <small>
            Source: versioned research evaluation artifacts.
          </small>
        </div>
      </Panel>

      <footer className="research-footer">
        <span>
          <CheckCircle2 size={15} />
          Research API connected
        </span>
        <span>ROOTCAUSE AI · RESEARCH MODULE</span>
      </footer>
    </div>
  );
}

