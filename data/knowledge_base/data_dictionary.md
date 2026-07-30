---
document_id: DD-LC-DEMO-01
title: LumaCure Demonstration Data Dictionary
document_type: data dictionary
revision: "1.0"
synthetic: true
---

# LumaCure Demonstration Data Dictionary

## Dataset relationships

`batch_id` links batch, QC, laboratory, and deviation records. `sample_id` links a QC potency record to laboratory runs. A batch can have zero or more deviations and laboratory results.

## Structured fields

| Dataset | Field | Definition |
| --- | --- | --- |
| batches | `hold_temperature_c` | Maximum recorded intermediate hold temperature in degrees Celsius. |
| batches | `status` | Demonstration workflow status, not a real disposition. |
| qc_measurements | `result_value` | Numeric result; interpret using `result_unit` and specification columns. |
| laboratory_results | `run_type` | `Initial` or documented `Repeat`; both remain investigation evidence. |
| laboratory_results | `system_suitability_pass` | Whether the synthetic HPLC run passed system suitability. |
| deviations | `initial_impact_assessment` | Preliminary assessment at deviation opening; not a root-cause conclusion. |

## Constraints

The data have only three batches, one open deviation, and no process replicates. They are designed to demonstrate joins, bounded summaries, and evidence citation, not statistical inference.
