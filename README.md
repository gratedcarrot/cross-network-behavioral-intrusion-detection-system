# Behavior-Aware Cross-Network Intrusion Detection

**Research companion to _Behavior-Aware Hybrid Intrusion Detection Across Networks Without Target Retraining_**  
**Author:** Aryan Paode · Department of Computer Engineering, MPSTME, SVKM’s NMIMS, Mumbai, India

I investigate whether behavioral context can improve a source-trained intrusion detector when it is deployed on different network traffic without target-network retraining. The proposed V9 hybrid combines LightGBM specialists, multiscale connection histories, episode continuation, and three-path evidence verification over a common Zeek interface.

This repository contains the computational source, available fitted artifacts, archived experiment outputs, dataset identities, and scripts that regenerate the reported metrics and figures. The study is a **retrospective frozen-model replay**: learned parameters and thresholds stay fixed during evaluation, while unlabeled behavioral state evolves. Target observations informed earlier development, so the results are not presented as blind prospective validation.

## Final research implementation: V9 Hybrid Detector

**V9 is the final Hybrid Detector configuration evaluated in the manuscript (configuration D).** The numerical V8/V9 names retained in the source tree are historical implementation identifiers, not competing published models or different target-fitted configurations.

| Version / identifier | Role in the research implementation |
|---|---|
| **V9 — final Hybrid Detector** | Frozen dual-source model plus multiscale behavior, direct specialist decisions, episode continuation, and the final **three-path TCP/S0 evidence verifier**. This is the proposed model used for the paper's main results. |
| **V8 — underlying behavioral engine** | Feature extraction, fitted LightGBM specialist heads, direct decisions and episode logic used by the final V9 pipeline. It is preserved within V9, rather than replaced by new V9-trained weights. |
| **V3–V7 — historical experimental versions** | Earlier prototypes, source scripts or intermediate audits retained for research provenance and regression tests; they are **not** the final model claimed in the paper. |

The serialized V9 specialist bundle remains named `v8_multiscale_specialists.joblib` because the final V9 evidence verifier operates **after** the V8-trained specialist and episode stages. The fields `v8_direct` and `v9_three_path_episodes` in archived result JSONs name **detection stages**; the latter represents the final V9 output. Original directories, module names, recorded result keys, model hashes and training artifacts are preserved so that the evaluation pipeline remains traceable and runnable. The manuscript uses the scientific name **Hybrid Detector** instead of version identifiers.


## Main findings

Against the original IoT-only stateless baseline, the dual-source hybrid improves recall and aggregate false-positive rate simultaneously on IoT-SFC, CTU-SME-11 and the held-out Mirai capture. The Hide-and-Seek comparison exchanges a small recall gain for a higher false-positive rate. Both hybrid configurations exceed the pooled stateless classifier in aggregate balanced accuracy across all six main cases.

| Matched target | Baseline A recall / FPR (%) | Hybrid D recall / FPR (%) |
|---|---:|---:|
| IoT-SFC | 19.24 / 4.00 | 96.33 / 3.17 |
| CTU-SME-11 | 7.16 / 4.72 | 87.10 / 0.16 |
| IoT-23 Mirai 34-1 | 32.78 / 5.77 | 98.10 / 3.38 |
| IoT-23 Hide-and-Seek | 99.04 / 9.17 | 99.99 / 9.30 |

The [complete results](RESULTS.md) include all six main cases, protocol-conditioned errors, source ablations, the TQH-C2 and InSDN stress tests, and the ancillary CTU-13 scenario 5 negative result. A results are not available for ToN-IoT and CTU-IDSEVAL-6; those cases retain B/C/D comparisons. The six cases comprise four external collections/subsets and two held-out captures within IoT-23.

![Matched baseline and hybrid results](figures/performance_gains.png)

## Configurations

| ID | Configuration | Training source | Fitted artifact in this ZIP |
|---|---|---|---|
| A | Original stateless LightGBM, 61 features | IoT-23 Hakai + Muhstik | Included |
| B | Pooled stateless LightGBM, 61 features | IoT-23 + CIC-IDS2017 Tuesday | Original bundle not included; trainer and results included |
| C | IoT-only hybrid; credential specialist inactive | IoT-23 Hakai + Muhstik | Original bundle not included; trainer and results included |
| **D (final)** | **V9 Hybrid Detector:** dual-source hybrid, 37 features | IoT-23 + CIC-IDS2017 Tuesday | Included |

The source comparison changes training pools, sampling, calibration and active specialists. It does not isolate a causal effect of CIC alone. The original B/C artifact identities are pinned in [`models/artifacts.json`](models/artifacts.json). The checksum-checked importer is [`scripts/import_models.py`](scripts/import_models.py); its exact-file import behavior is described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Reproduce the reported numbers

The arithmetic/provenance check requires only Python’s standard library and does not require network datasets or model loading:

```bash
python scripts/verify_repository.py
python scripts/reproduce_results.py --check
```

The result script verifies the archived evidence and regenerates **28 aggregate result rows, 72 protocol rows, 16 stage rows, and 16 comparison rows** from integer confusion matrices. Each row has a source-file and JSON-pointer provenance record. Outputs are written to `generated/reproduced_results/`.

To regenerate all three manuscript figures:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/make_figures.py
```

The plotting script writes PNG, PDF, SVG and exact chart-value CSVs to `generated/figures/`. On Windows, the virtual-environment activation command is `.venv\Scripts\Activate.ps1`. Full experiment workflows were designed for Linux/WSL; the TQH batch runner requires Bash.

## Preparation, fitting and target-replay commands

The full dataset-dependent workflow uses the dataset identifiers and publisher URLs in [DATASETS.md](DATASETS.md), the scientific dependencies in `requirements.txt`, and a local configuration created from `configs/paths.example.json`. The commands below provide the documented command inventory, a replay plan and the frozen CTU-SME-11 replay entry point:

```bash
python -m pip install -r requirements.txt
cp configs/paths.example.json configs/paths.local.json
python scripts/run_experiment.py list
python scripts/run_experiment.py plan score_D_ctu_sme11 --config configs/paths.local.json
python scripts/run_experiment.py run score_D_ctu_sme11 --config configs/paths.local.json
```

The command inventory is maintained in [`configs/experiments.json`](configs/experiments.json) and exposed through [`scripts/run_experiment.py`](scripts/run_experiment.py). [REPRODUCIBILITY.md](REPRODUCIBILITY.md) defines the distinction between regenerating results, replaying the frozen artifacts, and producing a new refit. Exact B/C replay requires their original bundles; the runner fails clearly when they are absent or their hashes differ. A later refit is not silently substituted for an archived model.

## Repository contents

| Path | Purpose |
|---|---|
| `code/` | Original version-named computational source (V8 engine and final V9 verifier), tests and available model artifacts |
| `code/SOURCE_MANIFEST.json` | Original archive/member provenance and checksums for the recovered source |
| `scripts/` | Portable orchestration, result verification, figure generation and artifact import |
| `configs/` | Experiment commands and an editable local-path template |
| `results/raw/` | Unchanged archived experiment JSON files |
| `results/summary/` | Recomputed aggregate, protocol, stage and comparison exports |
| `results/evidence_manifest.json` | Result-to-source JSON-pointer mappings and population checks |
| `data/datasets.json` | Dataset links, filenames, hashes, subsets, label and chronology rules |
| `provenance/` | Training/preparation audits and repository validation record |
| `figures/` | The three manuscript figures and underlying chart values |
| `tests/` | Tests for the repository’s added orchestration and result checks |

Raw third-party traffic datasets, virtual environments and generated replay outputs are excluded from version control. The small fitted bundles already supplied with the research code are retained.

## Interpretation and reproducibility boundaries

- Recall, FPR and precision are reported jointly; aggregate performance does not resolve the documented benign-TCP and attack-family weaknesses.
- The evidence filter suppresses candidate alerts, whereas episode continuation can add detections. These are distinct contributions.
- The TQH-C2 result is a behavioral-coverage failure. Encryption was not isolated as its causal explanation. InSDN uses approximate exporter mappings; both are reported.
- Unknown labels contribute unlabeled history where specified but are excluded from scored denominators. Stable chronology and capture-reset rules are part of the detector evaluation.
- The B and D CIC label archives have different recorded checksums. Individual label equivalence remains unresolved.
- Completed-flow statistics replayed at connection start do not establish live feature availability, detection latency, or analyst workload.

[REPRODUCIBILITY.md](REPRODUCIBILITY.md), [RESULTS.md](RESULTS.md), and the frozen model identities in [`models/artifacts.json`](models/artifacts.json) retain these qualifications alongside the positive findings.

## Validation recorded for this release

The release checks regenerate the reported arithmetic and figures, verify source/artifact identities, and exercise the software with synthetic inputs. The final V9 three-path evidence suite passes **13 tests**; the underlying V8 behavioral-feature and episode tests also pass. Detailed commands and environment versions are recorded in [provenance/validation.json](provenance/validation.json). Full target-dataset replay and source refitting were **not** performed while assembling this repository.

## Citation, authorship and terms

The manuscript is not redistributed in this repository. [CITATION.cff](CITATION.cff) records its bibliographic identity without claiming an assigned publication DOI. Dataset sources are listed in [DATASETS.md](DATASETS.md), and the numerical prior-work evidence is catalogued in [`results/summary/prior_work_cross_network_results.csv`](results/summary/prior_work_cross_network_results.csv).

I retain responsibility for the research design, verification, interpretation and manuscript. AI assistance in drafting, code generation and figure preparation is disclosed in [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md). The repository is a review snapshot; [LICENSE.md](LICENSE.md) records its current licensing status and separates third-party dataset/dependency terms.
