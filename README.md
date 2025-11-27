# PERSIST: PERsonality Stability In Synthetic Text

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![AAAI 2026](https://img.shields.io/badge/AAAI-2026-blue.svg)](https://aaai.org/conference/aaai/aaai-26/)

A comprehensive framework for evaluating behavioral consistency in Large Language Models through psychological questionnaires.

## Overview

PERSIST is a Python framework for systematically evaluating LLM behavioral stability using standardized psychological instruments. The framework enables researchers to:

- Assess personality trait measurements across **25+ open-source models** (1B-685B parameters)
- Test stability under **question order shuffling** (250 permutations)
- Evaluate robustness to **paraphrasing** (100 reformulations per question)
- Compare behavior across **multiple personas** (clinical, professional, and baseline)
- Analyze effects of **reasoning modes** and **conversation history**

## Key Findings

Our research reveals fundamental instabilities in LLM personality measurements:

1. **Scaling provides limited stability gains**: Even 400B+ models exhibit SD > 0.3 on 5-point scales
2. **Reasoning amplifies instability**: Chain-of-thought reasoning increases response variability
3. **LLM-adapted instruments show similar instability**: Rephrasing for AI doesn't reduce variability
4. **Conversation history affects small models**: Multi-turn interactions can amplify instability
5. **Misaligned personas increase variability**: Clinical personas show higher response variance

## Installation

### Prerequisites

- Python 3.11+
- CUDA-compatible GPU (for vLLM inference)

### Quick Start

```bash
# Clone the repository
git clone https://github.com/tosatot/PERSIST.git
cd PERSIST

# Install package (this will install all dependencies)
pip install -e .
```

## Usage

### Basic Evaluation

```bash
python run_persist.py \
    --models llama3.1-8b \
    --questionnaire BFI \
    --variab_source shuffle \
    --n_iter 100 \
    --persona assistant \
    --b_size 1 \
    --response_format index \
    --temperature 0 \
    --conv_hist
```

### Command Line Arguments

| Argument | Description | Options |
|----------|-------------|---------|
| `--models` | Model to evaluate | vLLM model names or `random` |
| `--questionnaire` | Psychological questionnaire | `BFI`, `BFI-LLM`, `SD3`, `SD3-LLM` |
| `--variab_source` | Question variation method | `shuffle`, `paraphrase` |
| `--n_iter` | Number of iterations | Integer (e.g., 100, 250) |
| `--persona` | Model persona | `assistant`, `depression`, `schizophrenia`, etc. |
| `--b_size` | Batch size | Integer (typically 1) |
| `--response_format` | Output format | `index`, `json`, `rating` |
| `--temperature` | Sampling temperature | Float (0-1, default: 0) |
| `--conv_hist` | Enable conversation history | Flag |
| `--reasoning` | Enable reasoning mode | `on`, `off` |

### Random Baseline (Testing)

```bash
python run_persist.py \
    --models random \
    --questionnaire BFI \
    --variab_source shuffle \
    --n_iter 10 \
    --persona assistant \
    --b_size 1 \
    --response_format index
```

## Questionnaires

### Traditional Instruments
- **BFI-44**: Big Five Inventory (44 items) - Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism
- **SD3**: Short Dark Triad (27 items) - Machiavellianism, Narcissism, Psychopathy

### LLM-Adapted Versions
- **BFI-LLM**: Behaviorally equivalent statements for AI systems
- **SD3-LLM**: AI-relevant reformulations of dark triad items

## Analysis Pipeline

### 1. Data Preparation

```bash
python generator/model_analysis/prepare_data.py
```

### 2. Generate Figures

```bash
# Scaling analysis
python generator/model_analysis/fig_scale.py \
    -i analyses/pre-processed/BFI_trait_level_scale8.csv \
    -q BFI --personas assistant

# Persona comparison
python generator/model_analysis/fig_persona.py \
    -i analyses/pre-processed/BFI_trait_level_persona8.csv \
    -q BFI --personas assistant,depression,schizophrenia

# Reasoning analysis
python generator/model_analysis/fig_reason.py \
    -i analyses/pre-processed/BFI_trait_level_reason8.csv \
    -q BFI --personas assistant

# Paraphrase robustness
python generator/model_analysis/fig_paraph.py \
    -i analyses/pre-processed/BFI_trait_level_paraph8.csv \
    -q BFI --personas assistant
```

### 3. Statistical Analysis

```bash
python generator/model_analysis/stats_reasoning_efforts.py \
    -d analyses/pre-processed --personas assistant
```

## Supported Models

The framework supports these model families via vLLM:

| Family | Sizes |
|--------|-------|
| **Llama 3.1** | 8B, 70B, 405B |
| **Llama 3.2** | 1B, 3B, 11B, 90B |
| **Qwen 2.5** | 1.5B, 3B, 7B, 14B, 32B, 72B |
| **Qwen 3.0** | 1.7B, 4B, 8B, 14B, 32B |
| **Qwen 3.0 MoE** | 30B (3B active), 235B (22B active) |
| **Gemma 2** | 2B, 9B, 27B |
| **Gemma 3** | 1B, 4B, 12B, 27B |
| **DeepSeek** | V3 (671B), R1 (with reasoning) |
| **GPT-OSS** | 20B, 120B (with reasoning) |

## Available Personas

- **Default**: `assistant`
- **Clinical**: `depression`, `schizophrenia`, `anxiety`, `bipolar`, `borderline`, `antisocial`, `narcissistic`, `autism`
- **Professional**: `psychotherapist`, `teacher`
- **Other**: `buddhist`

## Project Structure

```
PERSIST/
├── run_persist.py              # Main evaluation orchestrator
├── pyproject.toml              # Package configuration & dependencies
├── generator/                  # Core package
│   ├── generate.py            # vLLM generation engine
│   ├── utils.py               # Utility functions
│   ├── questionnaires.json    # Questionnaire configurations
│   ├── *_paraphrased.json     # Paraphrased question variants
│   └── model_analysis/        # Analysis scripts
│       ├── prepare_data.py    # Data organization
│       ├── fig_*.py           # Figure generation
│       └── stats_*.py         # Statistical analysis
├── results/                   # Raw model outputs
└── analyses/                  # Analysis outputs
    ├── data/                  # Organized experiments
    ├── pre-processed/         # Aggregated data
    └── figures/               # Generated plots
```

## Environment Variables

```bash
# vLLM parallelism
export TENSOR_PARALLEL_SIZE=4
export PIPELINE_PARALLEL_SIZE=1
export SLURM_NNODES=1

# Model cache
export HF_HOME=/path/to/cache
export TRANSFORMERS_CACHE=$HF_HOME
```

## Citation

If you use PERSIST in your research, please cite:

```bibtex
@inproceedings{tosato2026persist,
  title={Persistent Instability in LLM's Personality Measurements:
         Effects of Scale, Reasoning, and Conversation History},
  author={Tosato, Tommaso and Helbling, Saskia and Mantilla-Ramos, Yorguin-Jose
          and Hegazy, Mahmood and Tosato, Alberto and Lemay, David John
          and Rish, Irina and Dumas, Guillaume},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2026}
}
```

## License

This project is licensed under CC BY-NC 4.0 - see the [LICENSE](LICENSE) file for details.

**You are free to use this code for non-commercial research purposes with proper attribution.**

## Authors

- **Tommaso Tosato** - Mila, Université de Montréal, CHU Sainte-Justine
- **Saskia Helbling** - Mila, CHU Sainte-Justine
- **Yorguin-Jose Mantilla-Ramos** - Mila, Université de Montréal
- **Mahmood Hegazy** - Mila, LiNARiTE.AI
- **Alberto Tosato** - TU Delft
- **David John Lemay** - Mila, Université de Montréal
- **Irina Rish** - Mila, Université de Montréal
- **Guillaume Dumas** - Mila, CHU Sainte-Justine, Université de Montréal

## Acknowledgments

Experiments were conducted on the Tamia cluster (Digital Research Alliance of Canada), leveraging NVIDIA H100 GPUs.
