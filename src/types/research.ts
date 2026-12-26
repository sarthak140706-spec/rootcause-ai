export interface ResearchDiagnostic {
  sprint: number;
  experiment: string;
  strategy: string;
  budget_type: string;
  budget: number;
  condition_type: string;
  condition_level: number;
  evaluation_records: number;
  top1_accuracy: number | null;
  top3_accuracy: number | null;
  macro_f1: number | null;
  posterior_entropy_bits: number | null;
  entropy_reduction_bits: number | null;
  mean_resource_consumed: number | null;
  mean_budget_utilization: number | null;
}

export interface BootstrapEstimate {
  sprint: number;
  step?: number;
  condition_type?: string;
  condition_level?: number;
  resource_budget?: number;
  strategy: string;
  metric: string;
  estimate: number;
  ci_lower: number;
  ci_upper: number;
  bootstrap_iterations: number;
  independent_units: number;
}

export interface InterventionSummary {
  total_rca_test_records: number;
  supported_intervention_records: number;
  excluded_rnf_records: number;
  oracle_conditioned_intervention_assignment: boolean;
  end_to_end_diagnostic_accuracy_evaluated: boolean;
  research_only: boolean;
  overall: {
    target_verified: number;
    target_verification_rate: number;
    all_rule_indicators_cleared: number;
    system_rule_indicator_clearance_rate: number;
    newly_activated_cross_conditions: number;
  };
  limitations: string[];
}

export interface ResearchOverview {
  baseline: {
    metrics: Record<string, unknown>;
    metadata: Record<string, unknown>;
  };
  sprint2: Record<string, unknown>;
  sprint3: InterventionSummary;
  manifest: Record<string, unknown>;
}

export interface ResearchInterventions {
  summary: InterventionSummary;
  integrated: Record<string, unknown>[];
}

