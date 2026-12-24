# Research changes and issue reports

I welcome reproducible reports about data preparation, numerical discrepancies, portability or implementation errors. An issue should identify the repository version, Python/package versions, executed command, dataset/artifact checksums, and the smallest useful log excerpt. Raw private traffic, credentials and local account paths should be excluded from public reports.

Changes to detector logic, thresholds, source fitting, label alignment or event ordering constitute a new experimental configuration. They should write to a separate output directory and document the changed protocol. Archived results under `results/raw/` should remain unchanged; a new run receives a new result file and provenance record.

Before submitting a code change, run metric regeneration and the relevant synthetic tests. A software-test pass is not a substitute for target-dataset replay when the change affects predictions. Updates to an archived Python file require an explicit source-manifest change; expected hashes should not be changed solely to suppress an unexplained mismatch.

Feature additions should preserve the distinction between sensor fields and target labels, document reset/chronology behavior, and retain coverage failures alongside successful cases.
