# Sprint 5.3 - Statistical Robustness Audit

## 1. Status

Statistical computation: COMPLETE
Independent numerical validation: PASS
Point-estimate reconciliation: PASS
Artifact integrity audit: PASS

Sprint 5.3 is ready for formal freeze.

## 2. Statistical Protocol

- Bootstrap iterations: 10,000
- Confidence level: 95%
- Confidence interval: Percentile bootstrap
- Random seed: 20261223
- Independent sampling unit: UDI
- Independent units: 65 held-out machines
- Resampling: Stratified cluster bootstrap
- Fault strata: HDF 21, OSF 16, PWF 16, RNF 4, TWF 8

Sprint 2 random repetitions were averaged within UDI.
Sprint 4 simulation repetitions were averaged within each
UDI-condition-strategy-budget group before bootstrap resampling.

All paired comparisons use UDI-level pairing.

## 3. Sprint 2 Statistical Outputs

| Artifact | Rows |
|---|---:|
| sprint2_bootstrap_estimates.csv | 75 |
| sprint2_paired_comparisons.csv | 75 |

Validation:
- All 75 estimates reconciled with Sprint 5.2 integrated results.
- All 75 paired point differences reconciled.
- Confidence intervals contained finite values.
- Adaptive versus random Top-1 advantage was concentrated
  at intermediate diagnostic budgets.
- At five tests, the adaptive versus random Top-1 difference was zero.

## 4. Sprint 4 Statistical Outputs

| Artifact | Rows |
|---|---:|
| sprint4_bootstrap_estimates.csv | 1,792 |
| sprint4_paired_comparisons.csv | 2,688 |
| sprint4_condition_degradation.csv | 1,456 |
| Total | 5,936 |

Experiments:
- Missing telemetry: 6 condition levels.
- Gaussian sensor noise: 5 condition levels.
- Random replacement contamination: 5 condition levels.

Metrics:
- Top-1 accuracy
- Top-3 accuracy
- Posterior entropy
- Entropy reduction
- Resource consumed
- Budget utilization
- Tests completed

## 5. Independent Validation

### Output metadata and confidence intervals

All three Sprint 4 outputs passed:
- Expected row counts.
- Bootstrap iteration count of 10,000.
- Independent unit count of 65.
- Finite estimates and confidence interval bounds.
- Ordered confidence interval bounds.

### Point-estimate reconciliation

All 1,792 Sprint 4 point estimates matched Sprint 5.2
integrated evaluation results.

Maximum absolute differences:

| Metric | Maximum absolute difference |
|---|---:|
| Top-1 accuracy | 2.22e-16 |
| Top-3 accuracy | 3.33e-16 |
| Posterior entropy | 8.88e-16 |
| Entropy reduction | 4.44e-16 |
| Resource consumed | 1.78e-15 |
| Budget utilization | 4.44e-16 |
| Tests completed | 8.88e-16 |

### Paired comparison validation

All 2,688 paired comparisons were independently reconciled
against Strategy A estimate minus Strategy B estimate.

Maximum absolute difference error: 1.7763568394002505e-15.

Result: PASS.

### Condition degradation validation

All 1,456 condition degradation values were independently
reconciled against the current condition estimate minus
the zero-condition estimate.

Maximum absolute difference error: 2.8796409701214998e-15.

Result: PASS.

## 6. Artifact Integrity

All six files exist and are non-empty.

| Artifact | SHA256 |
|---|---|
| analyze_statistical_robustness.py | CFC22F09A67D145279759F6B3B0610A4A5ACD54FC0648385DAE32996239F79F3 |
| sprint2_bootstrap_estimates.csv | 03EF7A9CE2033764A6D9AF9065AE50856A61C40732025C06BC6C77D6C1CD5A31 |
| sprint2_paired_comparisons.csv | 4B2F3EF37A8A18DAA9C58A29F419B2C85C50DAA31A19B46079EB41C6AC524FBF |
| sprint4_bootstrap_estimates.csv | EA8A094E37771E1C23F3CD097526BC891103B5A9CD6C8BDCF81649C3EE0069D3 |
| sprint4_paired_comparisons.csv | FF22D9FEA9850004176C0463109B332071FC8AA6A2914ACAB56376A30B8E494E |
| sprint4_condition_degradation.csv | DB720A701455FEF67A562AF5872F7B415831947FFFBE85AF9D04A4492BC8D705 |

## 7. Statistical Interpretation and Limitations

1. Confidence intervals are pointwise percentile intervals.
   No multiple-comparison correction has been applied.
2. The independent sampling unit is the UDI, not an individual
   stochastic simulation repetition.
3. Sprint 4 repetitions are averaged within each UDI-condition-
   strategy-budget group before bootstrap resampling.
4. The intervals therefore characterize variation across the
   evaluated machines and do not independently quantify all
   within-machine simulation randomness.
5. Condition comparisons are paired at UDI level. Identical
   random draws across different condition levels are not assumed.
6. Diagnostic costs are synthetic normalized resource units.
7. Missingness, Gaussian noise and random replacement are
   simulated corruption models.
8. The Bayesian diagnostic model retains its conditional
   independence assumption.
9. Sprint 2 and Sprint 4 use different budget definitions.
   Their budget values must not be treated as interchangeable.
10. Sprint 3 intervention verification remains separate from
    diagnostic classification performance.
11. No macro-F1 values have been artificially generated for
    experiments where the metric was unavailable.

## 8. Reproducibility

The analysis script, input artifacts, output CSV files,
bootstrap parameters and SHA256 hashes are recorded.

The source experiments and Sprints 1-4 remain frozen.
No source experiment data or previously generated results
were modified by the statistical audit.

## 9. Final Status

Sprint 5.3 statistical computation: COMPLETE
Sprint 5.3 independent validation: PASS
Sprint 5.3 artifact integrity: PASS
Sprint 5.3 documentation: RECORDED

Formal freeze approval remains subject to project-owner review.
