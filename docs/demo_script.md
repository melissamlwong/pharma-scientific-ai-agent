# Demonstration workflow and acceptance questions

## Scope and assumptions

This is a fictional, synthetic-only demonstration for **LumaCure 50 mg/mL**. Batch `LC-2403` had a documented intermediate-hold temperature excursion, was quarantined, and returned a low-but-in-specification initial potency result. Its documented repeat result is also within specification. The evidence is intentionally too small to establish cause, product quality, or batch disposition.

Use the versioned files in [`data/`](../data/) as the fixed demonstration catalogue. Answers should identify the evidence source, distinguish observation from interpretation, and retain the stated limitations.

## Acceptance questions

### 1. Document-only retrieval

**Question:** According to the QC result-review SOP, when must an in-specification potency result receive enhanced review, and what decision does that review not authorize?

**Expected evidence:** `SOP-QC-017_qc_result_review.md`, sections **Escalation threshold** and **Batch disposition boundary**.

**Expected answer characteristics:** States that a potency result within 1.0 percentage point of either limit is flagged for enhanced review and correlated with open manufacturing deviations. States that enhanced review does not determine disposition; Quality Assurance makes that decision after evidence is complete. Includes a document citation.

**Known limitations:** This is a synthetic SOP excerpt rather than a complete approved procedure; it does not explain every escalation path.

### 2. Data-only analysis

**Question:** Which LumaCure batch has the lowest QC potency result, what was the result, and was it within the listed specification?

**Expected evidence:** `qc_measurements.csv`, filtered to `test_name = Potency`; use `result_value`, `specification_low`, and `specification_high`.

**Expected answer characteristics:** Identifies `LC-2403` at 95.6% label claim, the lowest of the three QC potency values, and correctly describes it as within the inclusive 95.0%–105.0% specification. Shows the bounded data evidence or tool summary.

**Known limitations:** Three records cannot establish a trend, variability estimate, or product-quality conclusion.

### 3. Combined document and data reasoning

**Question:** What evidence should be considered when investigating the low-but-in-specification potency result for `LC-2403`, and what can not be concluded yet?

**Expected evidence:** `batches.csv`, `qc_measurements.csv`, `laboratory_results.csv`, `deviations.csv`; `SOP-QC-017_qc_result_review.md`; `AP-LC50-01_potency_protocol.md`; and `DEV-GD-004_deviation_investigation_guidance.md`.

**Expected answer characteristics:** Connects the 9.2 C hold-temperature record and open deviation `DEV-2025-0042` with the 95.6% initial and 96.1% repeat potency results; notes passing system suitability and in-specification values. Recommends evidence review/correlation, not causal attribution. Explicitly says root cause and QA disposition remain open.

**Known limitations:** The dataset does not contain stability, calibration, raw chromatograms, environmental monitoring, or confirmed root-cause evidence.

### 4. Chart generation

**Question:** Create a bar chart of QC potency by batch with the 95.0% and 105.0% specification limits shown. What does the chart show?

**Expected evidence:** `qc_measurements.csv`, filtered to potency records; chart provenance must name the dataset, filter, x-axis (`batch_id`), y-axis (`result_value`), and specification limits.

**Expected answer characteristics:** Produces a deterministic chart from structured data, not model-generated code. Displays 100.4% (`LC-2401`), 99.8% (`LC-2402`), and 95.6% (`LC-2403`), with limits; describes `LC-2403` as the lowest and still within specification.

**Known limitations:** A three-batch bar chart is descriptive only and cannot demonstrate a statistically meaningful process trend or causal effect.

### 5. Report summarization

**Question:** Summarize the current `LC-2403` investigation record for a quality-review meeting in three concise bullets.

**Expected evidence:** `deviations.csv` record `DEV-2025-0042`, `batches.csv` record `LC-2403`, `qc_measurements.csv` potency record, and both `laboratory_results.csv` rows for `LC-2403`; optionally cite deviation guidance for the boundary on conclusions.

**Expected answer characteristics:** Concisely covers: (1) 9.2 C for 35 minutes and quarantine/open investigation, (2) initial 95.6% and repeat 96.1%, both with passed system suitability and within specification, and (3) root cause and QA disposition are not established. Labels all content as synthetic demonstration evidence.

**Known limitations:** The report is a snapshot of one open synthetic deviation and cannot replace a formal investigation, QA review, or batch decision.
