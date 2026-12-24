# Datasets and replay populations

This catalog records the data used in **Behavior-Aware Hybrid Intrusion Detection Across Networks Without Target Retraining**. The study uses source-fitted models and frozen target replay. The entries distinguish original dataset releases, locally prepared inputs, and the populations actually scored in the paper. Dataset landing pages and distribution metadata were checked on 24 December 2026; full datasets were not downloaded or byte-verified during repository assembly.

The repository contains code, recorded results and provenance records. Raw third-party datasets are acquired from the publishers below. [data/datasets.json](data/datasets.json) provides machine-readable filenames, recorded checksums, label rules, replay rules and evidence-record names.

## 1. Acquisition links and study roles

| Dataset or capture | Role in this study | Publisher and distribution links |
|---|---|---|
| IoT-23 Hakai, capture 8-1 | Source fitting, calibration and source diagnostics | [IoT-23 release](https://doi.org/10.5281/zenodo.4743746); [individual Zeek files](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-8-1/bro/) |
| IoT-23 Muhstik, capture 3-1 | Source fitting, calibration and source diagnostics | [IoT-23 documentation](https://www.stratosphereips.org/datasets-iot23); [individual Zeek files](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-3-1/bro/) |
| CIC-IDS2017 Tuesday | Additional source for B and D | [UNB dataset page](https://www.unb.ca/cic/datasets/ids-2017.html); [dataset paper](https://doi.org/10.5220/0006639801080116) |
| IoT-SFC | External target, locally prepared V3 population | [Pinned public v2 release](https://zenodo.org/records/22055639) |
| CTU-SME-11 Windows7AD-1 | External target subset | [Version 1.0.0 release](https://zenodo.org/records/7958259) |
| CTU-IDSEVAL-6 | Six separately reset target captures | [Pinned release](https://zenodo.org/records/21027042) |
| ToN-IoT | Selected processed network files 1 and 10 | [Original UNSW dataset](https://research.unsw.edu.au/projects/toniot-datasets); [matching-name Zenodo repack](https://zenodo.org/records/19367312); [network dataset paper](https://doi.org/10.1016/j.scs.2021.102994) |
| IoT-23 Mirai 34-1 | Held-out capture from the source dataset family | [Individual Zeek files](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-34-1/bro/) |
| IoT-23 Hide-and-Seek 1-1 | Held-out capture from the source dataset family | [Individual Zeek files](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-1-1/bro/) |
| TQH-C2 v1.2.5 | Behavioral-coverage stress test, 48 cells | [Pinned release](https://zenodo.org/records/23905375) |
| InSDN 2020 | CICFlowMeter-to-Zeek compatibility stress test | [Author laboratory announcement](https://aseados.ucd-cs.ie/insdn-datasets-published/); [publisher download directory](https://aseados.ucd.ie/datasets/SDN/); [dataset paper](https://doi.org/10.1109/ACCESS.2020.3022633) |
| CTU-13 scenario 5 | Ancillary negative diagnostic | [Original dataset](https://www.stratosphereips.org/datasets-ctu13); [scenario 5 / capture Botnet-46](https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-46/) |

The six main cases comprise four external collections/subsets and two held-out IoT-23 captures. They are not six independent external networks. CTU-IDSEVAL-6 also contains multiple capture types rather than a single continuous deployment.

## 2. Exact populations used for evaluation

| Case | Rows processed or scored | Malicious | Benign | Unknown/background |
|---|---:|---:|---:|---:|
| IoT-SFC prepared V3 | 11,547,665 | 5,829,876 | 5,717,789 | 0 |
| CTU-SME-11 Windows7AD-1 | 184,540 | 2,038 | 173,108 | 9,394 |
| CTU-IDSEVAL-6 | 286,702 | 174,797 | 78,742 | 33,163 |
| ToN-IoT files 1 and 10 | 2,000,000 | 1,761,319 | 238,681 | 0 |
| IoT-23 Mirai 34-1 | 23,145 | 21,222 | 1,923 | 0 |
| IoT-23 Hide-and-Seek | 1,008,748 | 539,473 | 469,275 | 0 |
| TQH-C2, 48 scored cells | 152,765 scored | 28,010 | 124,755 | Outside-scoring total not established by the aggregate comparison |
| InSDN | 343,889 | 275,465 | 68,424 | 0 |
| CTU-13 scenario 5 | 148,385 | 882 | 4,667 | 142,836 |

These counts come from the archived experiment outputs, not from the aggregate sizes advertised on dataset landing pages. Unknown/background records may update unlabeled temporal state, but are excluded from TP/FN/FP/TN. Unknown transport and unknown ground-truth label are separate concepts.

## 3. Source inputs and partitions

### IoT-23 training captures

The recorded input aliases are:

- Hakai: `2018-07-31-15-15-09-192.168.100.113-zeek-conn-log.labeled` — 10,403 records.
- Muhstik: `2018-05-19-20-57-19-192.168.2.5-zeek-conn-log.labeled` — 156,103 records.

The original publisher directories use `conn.log.labeled`. The descriptive study filenames are aliases; the recorded SHA-256 values identify the actual training bytes. Each capture is stably ordered by timestamp, then divided into 60% fitting, 20% calibration and 20% source diagnostics. The original hybrid manifest swapped the Hakai/Muhstik argument slots. The IoT-only hybrid trainer preserves the original actual input ordering, as recorded in its audit.

### CIC-IDS2017 Tuesday

The experiment requires `Tuesday-WorkingHours_SENSOR_LOGS.zip` and `GeneratedLabelledFlows.zip`. The sensor ZIP is a local Zeek preparation artifact; an exact public distribution URL for this ZIP has not been established. The official Tuesday PCAP and labeled-flow distribution are the acquisition starting point.

The original adapter aligns homogeneous symmetric endpoint/protocol/minute groups, using its recorded time corrections. This is a retrospective group join, not a guaranteed one-to-one association. Pre-14:00 UTC records are divided 65/35 into fitting/calibration; later records form source diagnostics. Unknown supervised labels are removed after splitting.

The IoT source bytes, CIC sensor ZIP and adapter match across the relevant audits. The CIC label ZIP identities differ between pooled stateless B and original hybrid D. Packaging could account for this difference, but individual matched-label identity has not been reconciled. The repository retains both hashes rather than claiming identical complete training inputs.

## 4. Target preparation and state boundaries

### IoT-SFC

Use `iot_dataset_complete.zip` from the pinned public v2 release. The preparation code filters the mixed-log CSV to native connection rows and creates UTC 10-minute partitions. The recovered precursor manifest contains **49,902,287 mixed-log rows** and **14,742,168 valid connection rows**. The UID integrity audit identifies **3,194,503 exact repeated-content extras**, yielding **11,547,665 unique connection UIDs**. Deduplication retains the labels and native flow content.

The recovered `IoT_SFC_preparation_manifest.json` is the **pre-deduplication** audit, with status `audit_review_required`. Its SHA-256 is `ca4ba680290d3223b7ac36d6d700914b975d75edfd5dd125d9bd6c3a1835b1b7`. It is distinct from the final, score-ready `preparation_manifest.json`, whose identity is pinned in the pooled result. The deduplication script creates the final prepared work directory and preserves the precursor manifest and audit. Replay retains temporal state across partitions.

“V3” names the local preparation pipeline; it is not the public dataset version. The full mixed-log release must not be scored as if it were the paper's deduplicated connection population.

### CTU-SME-11

Acquire `CTU-SME-11_Experiment-VM-Microsoft-Windows7AD-1_v1.0.0.tar.bz2`. The selected members are `CTU-SME-11/Experiment-VM-Microsoft-Windows7AD-1/2023-02-DD/zeek/conn.log.labeled` for `DD = 20…26`. Combine the daily files, reject duplicate UIDs and globally stable-sort before replay. Histories continue across days. A converted ZIP is a packaging convenience for these logs, not a change of exporter or population.

### CTU-IDSEVAL-6

Acquire the pinned `zeek.zip`. The scorer requires exactly six `zeek/*.conn-labeled.log` files: one benign-user capture, two malicious-malware captures and three malicious-portscan captures. Each capture receives a fresh detector state. Sorting and state retention occur within each capture.

The public landing page currently states **286,704** flows; the archived experiment contains **286,702**. The two-row discrepancy is not silently resolved. The recorded archive identity and saved replay counts define the result reproduced here.

### ToN-IoT

The recorded ZIP member paths are exactly:

```text
Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_1.csv
Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_10.csv
```

Each file contains one million rows in this experiment. The iterator checks chronology and preserves one continuous state across the two files. This selected population contains scanning and DoS; it does not represent all ToN-IoT attack families. Sensor columns are renamed to the common interface and absent UID/history fields are supplied as `-`.

The original dataset is from UNSW. Zenodo record 19367312 is a third-party distribution containing a matching-name `Ton_Iot.zip`; it is not the original-author release. Its equivalence to the recorded archive requires the SHA-256 check below. Matching a filename or publisher MD5 from another copy is insufficient to establish that equivalence.

### Mirai and Hide-and-Seek

The recorded aliases are `2018-12-21-15-50-14-192.168.1.195-zeek-conn-log.labeled` and `2018-05-09-17-30-31-192.168.100.103-zeek-conn-log.labeled`. Use the full `conn.log.labeled` from the corresponding original capture directory. The Hide-and-Seek directory also contains a smaller similarly named file; it is not interchangeable with the full recorded population.

These logs are not assumed to be in timestamp order. The corrected iterator performs a stable external sort using numeric timestamp and original row index. Labels follow the identical permutation. This chronology correction preserves row values and labels and does not change the detector. Start with fresh state per capture and preserve it across processing bins.

### TQH-C2

Acquire `TQH-C2_labels_v110.zip` for profiles A/B/C and `TQH-C2_labels_D.zip` for D from release 1.2.5. These label archives include per-cell `conn.log` and `labeled.jsonl`; raw PCAP downloads are not required for the archived flow-level comparison. The older `_v110` suffix is retained by the publisher; it does not imply that a different study release was used. Consult the release's `SHA256SUMS_v125.txt`.

Match by UID within each of 48 cells, sort stably, and reset all detector state per cell. The scored positive class combines `malicious_c2` and `malicious_recon`; `benign` and `benign_external` form the negative class. The reported 1.11% aggregate hybrid recall is therefore not a separately established C&C-only recall. The failure is retained as a coverage limitation without attributing its cause solely to encryption.

### InSDN

The recorded CSV archive contains `Normal_data.csv`, `OVS.csv` and `metasploitable-2.csv` under a directory prefix. The recovered scorer used the local alias `archive (5).zip` and locates members by filename suffix; its packaging is not asserted to match the original publisher ZIP. Each file is stably ordered and replayed with separate state. Both fixed proxy mappings must be retained: reverse-packet and SYN-without-ACK. Aggregate CICFlowMeter TCP flags do not establish native Zeek connection states; counters are approximate and 75.05% of timestamps have minute precision in the inspected input. Benign records occur in the normal-traffic file. These results are compatibility stress tests, separate from native-Zeek transfer.

The official author-laboratory page remains available. Its linked download directory was not fetchable by the link-check tool during repository assembly; no replacement mirror is asserted to have identical bytes without its checksum.

### CTU-13 scenario 5

The retained diagnostic uses capture Botnet-46, local Zeek/binetflow label preparation, and the recorded prepared-input hash below. The local aliases `CTU13_S5_conn.log` and `CTU13_S5_binetflow` are not publisher release names. Only confirmed malicious and benign associations enter the scored denominators; background records retain their unknown status. A stale dataset string in an older reused scorer names CTU-GPC; the verified comparison corrects provenance using the input identity and timestamps.

## 5. Recorded file identities

The SHA-256 entries below come from the study's archived audits. Publisher MD5 checksums in [data/datasets.json](data/datasets.json) are recorded separately. They are integrity identifiers, not evidence that newly downloaded files were compared during repository assembly.

| Input and scope | Recorded SHA-256 |
|---|---|
| Hakai training input | `4877ca8f0f01902fbd18d28b7d06cb3d0be082355b7f2c8862c9deef1782eb8a` |
| Muhstik training input | `9851009bbca03e15089fa1a356dd4b5eee4a98161a51703626058a0b507f50d0` |
| CIC Tuesday sensor archive | `cf41f21d4cc8ef599c29e42a8319be935dadbba1205b761dc00335424166ec44` |
| CIC labels used by B | `7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a` |
| CIC labels recorded by D | `414f59848ae08b635caae8d57547c46c91c4941d83c882ce468fe3f398d7af1c` |
| IoT-SFC final prepared manifest | `6f078575ea5dc474692cb2775ff8494eafde89fe8672cd01087d71bf3991d988` |
| CTU-IDSEVAL-6 ZIP | `7350b5acfffbfd259266bf2f6ca1c3c7c721d80e59bc58502a8c82334a6f8065` |
| ToN-IoT ZIP | `f4b2f0e8668527509e01965c3f2ad2947c773d8bbd703f6cf6799593d170763f` |
| Mirai 34-1 evaluated file | `7d1d052835439d77dae246b588d7628813bbdef21fdf3b323f4b3eb2c61ef146` |
| Hide-and-Seek evaluated file | `803577ecc31cd67293feffa04cd0f4e26866f5fd1ed4b79eba48229b22ed9546` |
| InSDN CSV archive | `e11eff5c2b06f6ff456ebe76c684515c466e5018c90ba9537993c55b4813549c` |
| CTU-13 scenario 5 prepared input | `fdd6f91d5b9837dc935f60f4a0d605b2a778acb06f4dc82a9a1181fc277ff298` |

For an exact replay, validate data identities before running the experiment. A mismatch should be investigated as a provenance difference; changing an expected hash to accept different bytes does not reproduce the recorded run. Prepared manifests can also include machine-local paths, so semantic population checks and raw-input identities are required when preparation is repeated on another machine.

## 6. Attribution, terms and evidence

IoT-23, CTU-SME-11 and CTU-IDSEVAL-6 list CC BY 4.0 on their publisher records. TQH-C2 states CC BY 4.0 in its versioned README. UNB provides CIC-IDS2017 for researchers and requests citation of the dataset paper. UNSW grants academic research use of ToN-IoT and states separate conditions for commercial use. The catalog does not impose a new license on any dataset or infer that the repository's code terms cover third-party data. Current publisher terms govern acquisition and reuse.

Recorded population and preparation evidence is retained in the experiment JSON files named in [data/datasets.json](data/datasets.json), including the training audits, the IoT-SFC preparation/UID audits, the final-four results, and the TQH-C2, InSDN and CTU-13 comparisons. Results B/C/D cover all six main cases. Original baseline A results are available for four main cases; its missing ToN-IoT and CTU-IDSEVAL-6 results must not be replaced by B's results.
