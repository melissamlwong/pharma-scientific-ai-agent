# Synthetic demonstration data

All files in this directory are fictional, version-controlled demonstration inputs. They must not be used for patient care, batch release, product disposition, or regulated quality decisions.

The catalogue follows a single story: fictional **LumaCure 50 mg/mL** drug product is manufactured in three batches. `LC-2403` experienced a short hold-temperature excursion, was documented as deviation `DEV-2025-0042`, and showed the lowest reported potency result. The laboratory repeat was within specification; the records support investigation, not a release decision.

| File | Purpose | Join key(s) |
| --- | --- | --- |
| `structured/batches.csv` | Batch manufacture and disposition context | `batch_id` |
| `structured/qc_measurements.csv` | QC potency and appearance measurements | `batch_id`, `sample_id` |
| `structured/laboratory_results.csv` | Initial and repeat laboratory results | `batch_id`, `sample_id` |
| `structured/deviations.csv` | Deviation investigation record | `deviation_id`, `batch_id` |
| `knowledge_base/*.md` | Synthetic SOP, protocol, dictionary, and investigation guidance | Document metadata and section headings |

All dates use ISO 8601 format. Potency is reported as percent label claim.
