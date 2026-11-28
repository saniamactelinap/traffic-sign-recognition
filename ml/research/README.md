# Consolidated Research Reporting (`ml/research/`)

Reusable experiment registry, consolidated table exporter, publication-grade visualization generator, and Markdown research report compiler for the GTSRB Traffic Sign Recognition project.

## Module Structure

- `ml/research/__init__.py` — Public API exports (`build_experiment_registry`, `generate_research_consolidation`, `ExperimentRegistry`, `ExperimentRecord`).
- `ml/research/registry.py` — Validates and aggregates unrounded source metrics, metadata, seeds, file timestamps, and SHA-256 hashes from existing experiment outputs.
- `ml/research/report.py` — Exports unified CSV/JSON tables, generates consolidated research figures, writes `RESEARCH_REPORT.md`, and provides a CLI (`python -m ml.research.report`).

## Expected Source Artifacts

By default, the consolidation reads existing outputs from `artifacts/reports/` and verifies checkpoint hashes from `artifacts/`:

- Training histories: `training_history.json`, `augmented_training_history.json`, `illumination_training_history.json`
- Clean test evaluations: `test_metrics.json`, `augmented_test_metrics.json`, `illumination_test_test_metrics.json`
- 16-condition robustness evaluations: `robustness_results.json`, `augmented_robustness_results.json`, `illumination_robustness_results.json`
- Class-wise robustness diagnostics: `class_robustness_analysis.json`
- Grad-CAM explainability summary: `gradcam/gradcam_experiment_summary.json`
- Grad-CAM faithfulness summary: `gradcam_faithfulness/faithfulness_summary.json`

## Regenerating the Consolidated Report

Run without retraining or modifying any source artifacts:

```bash
python -m ml.research.report
```

Optional CLI flags:

- `--reports-dir <path>` (default: `artifacts/reports`)
- `--artifacts-dir <path>` (default: `artifacts`)
- `--output-dir <path>` (default: `artifacts/reports/research_consolidation`)

## Generated Outputs

Under `artifacts/reports/research_consolidation/` (ignored by Git):

- `RESEARCH_REPORT.md` — Structured 19-section scientific synthesis report
- `experiment_registry.json` — Full consolidated metadata + unrounded metric tables
- `tables/` — Consolidated machine-readable CSV tables:
  - `clean_performance_comparison.csv`
  - `robustness_16_conditions_comparison.csv`
  - `corruption_category_comparison.csv`
  - `class_wise_robustness_summary.csv`
  - `gradcam_experiment_summary_table.csv`
  - `gradcam_faithfulness_summary_table.csv`
- `figures/` — Consolidated comparison figures (`fig1_*.png` through `fig5_*.png`)

## Running Tests

```bash
pytest tests/test_research_consolidation.py -v
```
