# Results and interpretation

This repository records the experiments for **Behavior-Aware Hybrid Intrusion Detection Across Networks Without Target Retraining**. I report the fixed operating points used in the archived runs. The primary comparison concerns changes in recall and false-positive rate on identical labeled target populations; balanced accuracy (BA), precision, protocol-conditioned results, and attack-family coverage provide complementary checks.

## Model configurations

| ID | Configuration | Source data |
|---|---|---|
| A | Original stateless LightGBM baseline | IoT-23 Hakai and Muhstik |
| B | Pooled-source stateless LightGBM | IoT-23 and CIC-IDS2017 Tuesday |
| C | IoT-only behavioral hybrid; credential specialist inactive | IoT-23 Hakai and Muhstik |
| D | Original V9 dual-source behavioral hybrid | IoT-23 and CIC-IDS2017 Tuesday |

A–D and B–D compare complete systems. C–D preserves the hybrid inference pipeline but changes source pools, sampling, calibration and active specialists. It is a source-removal comparison, not an isolated causal estimate of one input dataset.

## Main replay results

Each cell is **recall / FPR / BA**, in percent. A dash denotes unavailable archived evidence. It does not denote zero performance.

| Case | A | B | C | D |
|---|---:|---:|---:|---:|
| IoT-SFC | 19.24 / 4.00 / 57.62 | 1.18 / 4.03 / 48.57 | 96.33 / 7.45 / 94.44 | 96.33 / 3.17 / 96.58 |
| CTU-SME-11 | 7.16 / 4.72 / 51.22 | 0.54 / 4.26 / 48.14 | 95.98 / 5.31 / 95.33 | 87.10 / 0.16 / 93.47 |
| CTU-IDSEVAL-6 | — | 8.07 / 0.00 / 54.04 | 93.91 / 0.49 / 96.71 | 93.88 / 0.79 / 96.54 |
| ToN-IoT (2M) | — | 3.66 / 0.26 / 51.70 | 98.25 / 10.89 / 93.68 | 98.25 / 0.32 / 98.96 |
| IoT-23 Mirai 34-1 | 32.78 / 5.77 / 63.50 | 0.57 / 0.10 / 50.23 | 99.85 / 5.36 / 97.25 | 98.10 / 3.38 / 97.36 |
| IoT-23 Hide-and-Seek | 99.04 / 9.17 / 94.93 | 49.46 / 10.07 / 69.70 | 99.99 / 9.27 / 95.36 | 99.99 / 9.30 / 95.35 |

The original A-to-D comparison improves recall and FPR simultaneously on IoT-SFC, CTU-SME-11 and Mirai. Hide-and-Seek has a smaller BA gain and exchanges a small recall improvement for a higher FPR. B–D comparisons are available for all six cases; D improves aggregate BA on each. The six cases comprise four external collections/subsets and two captures held out within the IoT-23 dataset family, rather than six independent external networks.

## What the source ablation shows

Figure 2 in the manuscript reports the following C-to-D changes, computed from the unrounded counts. A positive specificity gain means fewer false positives at the fixed operating point.

| Case | Specificity gain (pp) | Recall change (pp) | BA change (pp) |
|---|---:|---:|---:|---:|
| IoT-SFC | +4.282495 | -0.007324 | +2.137585 |
| CTU-SME-11 | +5.149387 | -8.881256 | -1.865935 |
| CTU-IDSEVAL-6 | -0.298443 | -0.028605 | -0.163524 |
| ToN-IoT (2M) | +10.573108 | +0.001306 | +5.287207 |
| IoT-23 Mirai 34-1 | +1.976079 | -1.748186 | +0.113947 |
| IoT-23 Hide-and-Seek | -0.034521 | +0.000000 | -0.017261 |

The added CIC source is useful on several targets, especially for specificity. On ToN-IoT, it removes 25,236 false positives while adding 23 true positives. On IoT-SFC, it removes 244,864 false positives while losing 427 true positives. The effect is target dependent: CTU-SME-11 gains specificity but loses recall, and C retains a slight advantage on CTU-IDSEVAL-6 and Hide-and-Seek.

For CTU-SME-11, C produces 11,144 positive flow decisions, including 1,956 true positives; D produces 2,049, including 1,775 true positives. Precision therefore rises from 17.55% to 86.63%, while 181 additional malicious flows are missed. These are flow decisions, not deduplicated incidents or measured analyst workload.

## Behavioral stages

On IoT-SFC, the D direct-specialist union has 2,024,061 true positives and 178,868 false positives. The final episode-plus-guard pipeline has 5,615,783 true positives and 181,351 false positives. Since the evidence guard only suppresses candidates, the net 3,591,722 additional detections come from episode propagation that survives filtering. This comparison does not isolate multiscale features, which appear in both stages.

In the original ToN development diagnostic, the evidence guard removes 22,040 false positives and six true positives from the episode-stage output. This diagnostic helps explain the filter but is not independent blind validation. The TQH-C2 guard-only ablation removes four false positives and no true positives: the guard does not explain the low TQH-C2 recall. All of these counts are retained in [stage_metrics.csv](results/summary/stage_metrics.csv).

## Coverage and portability stress tests

| Case | Model / mapping | Recall (%) | FPR (%) | BA (%) |
|---|---|---:|---:|---:|
| tqh-c2 | A: stateless | 52.9811 | 83.2872 | 34.8469 |
| tqh-c2 | D: hybrid | 1.1067 | 0.0128 | 50.5470 |
| insdn | D: reverse-packet proxy | 0.2821 | 0.0000 | 50.1410 |
| insdn | D: SYN-without-ACK proxy | 35.6942 | 10.8135 | 62.4404 |
| ctu13-s5 | A: stateless | 62.3583 | 33.5119 | 64.4232 |
| ctu13-s5 | D: hybrid | 0.1134 | 0.0214 | 50.0460 |

- **TQH-C2:** D detects only 310 of 28,010 malicious flows. Its low false-positive rate does not compensate for this coverage failure. Sparse seed alerts and the scan/failure-oriented representation are a mechanism-consistent explanation; encryption itself was not isolated as the cause. Longer temporal periodicity and broader C&C source coverage remain future work.
- **InSDN:** both reported mappings convert CICFlowMeter records into approximate Zeek-like fields. Neither establishes equivalence to native Zeek connection-state semantics. Both mappings are retained because their different outcomes expose representation sensitivity. A matched-PCAP study with native Zeek extraction is required to evaluate portability more directly.
- **CTU-13 scenario 5:** the ancillary result is a negative transfer case: A detects 550/882 known malicious flows and D detects 1/882. The 142,836 unknown/background records can contribute history but are excluded from scoring.

## Protocol and family diagnostics

Aggregate results must be read together with [protocol_metrics.csv](results/summary/protocol_metrics.csv) and the archived family-level tables. D benign-TCP FPR is 14.83% on IoT-SFC (1,222,853 benign TCP records), 77.50% on CTU-IDSEVAL-6 (800), 58.56% on Mirai (111), and 99.89% on Hide-and-Seek (43,695). On CTU-SME-11, all 1,775 final detections are human-attack records; 221 Trickbot and two Lockbit-SMB records are missed. All eight Hide-and-Seek C&C records are missed. These diagnostics limit claims based only on pooled recall and FPR.

## Measurement and provenance

Rates use the known-label population. Unknown records are not silently relabeled benign. For counts TP, FN, FP and TN, recall is TP/(TP+FN), FPR is FP/(FP+TN), BA is (recall + 1 − FPR)/2, precision is TP/(TP+FP), and F1 is 2TP/(2TP+FP+FN). Undefined divisions are recorded as null in JSON and empty cells in CSV. Rates in machine-readable exports are fractions; comparison columns ending in `_pp` are percentage points.

Each of the 28 selected result rows links to an exact archived JSON file and JSON Pointer in [evidence_manifest.json](results/evidence_manifest.json). The manifest also records raw-file checksums, population denominators, protocol aggregation components, and stage evidence. Summary CSV and JSON exports are computed from those counts. Checksums establish file identity; they do not establish the validity of dataset labels.

Run the arithmetic/provenance check without downloading datasets or loading models:

```bash
python scripts/reproduce_results.py --check
```

This checks 22 archived evidence files and reproduces 28 aggregate rows, 72 protocol rows, 16 stage rows and 16 comparison rows. It writes to `generated/reproduced_results/`; the committed evidence remains unchanged. This is a results regeneration check, not a new full-dataset inference run.

## Scope of the evidence

The study is retrospective. Target observations informed exploratory design, including the evidence filter, before the reported frozen replay. Learned parameters and thresholds are fixed during replay, while unlabeled histories and episode states evolve. Source weights being frozen does not make the study blind prospective validation. The B and D CIC label archives also have different checksums, so matched sensor archives and adapter code do not establish identical labels.

Flow observations are temporally dependent. Aggregate confusion matrices alone do not support independent-trial confidence intervals, event-level detection latency or alerts-per-hour estimates. Start-time replay uses completed-flow statistics, so an emission-time replay is a separate validation task. Source and target capture provenance, protocol conditioning, family coverage and the two proxy mappings are retained to make these boundaries explicit.

Archived A results are unavailable for CTU-IDSEVAL-6 and ToN-IoT. Detailed B/C Mirai protocol results are also unavailable in the supplied summary archive. These entries are left missing; no values are extrapolated from another model or capture.

## Figures

1. [Pipeline](figures/pipeline.png): source fitting, target replay, temporal inference and evidence verification.
2. [Source ablation](figures/source_ablation.png): C-to-D specificity and recall changes on all six main cases.
3. [Matched original-baseline comparison](figures/performance_gains.png): A and D recall/FPR on all four cases with both archived configurations.

```bash
python scripts/make_figures.py
```

The plotting script verifies archived file identity and recomputes counts before creating PNG, PDF and SVG copies in `generated/figures/`. The two chart-value CSV files preserve unrounded values. The pipeline is a method schematic.
