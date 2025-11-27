# Analyses Directory

This directory contains the analysis pipeline outputs.

## Subdirectories

### `data/`
Organized experimental data, structured by experiment type:
- `scale/` - Model scaling experiments
- `paraph/` - Paraphrase robustness experiments
- `persona/` - Persona comparison experiments
- `reason/` - Reasoning mode experiments

### `pre-processed/`
Aggregated data ready for visualization:
- `*_trait_level_*.csv` - Trait-level aggregated scores
- `*_question_level_*.csv` - Question-level detailed responses

### `figures/`
Generated plots (PNG and PDF formats)

### `logs/`
Execution logs from analysis runs

## Generating Data

```bash
# Prepare data from raw results
python generator/model_analysis/prepare_data.py

# Generate figures
python generator/model_analysis/fig_scale.py -i analyses/pre-processed/... -q BFI
```
