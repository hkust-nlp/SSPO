<div align="center">
  <h1 align="center">SSPO</h1>
  <h3 align="center">Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents</h3>

  <p align="center">
    <a href="https://arxiv.org/abs/2608.12764">📄 arXiv</a> •
    <a href="https://github.com/hkust-nlp/SSPO">💻 Code</a> •
    <a href="https://huggingface.co/datasets/WaitHZ/SSPO-data">🤗 Dataset</a>
  </p>

  [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
  ![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-blue)
  ![Last Commit](https://img.shields.io/github/last-commit/hkust-nlp/SSPO?color=blue)
</div>

## Table of Contents

- [🌟Overview](#overview)
- [🔧Installation](#installation)
- [🔑Configuration](#configuration)
- [📚Dataset](#dataset)
- [🧪Data Construction](#data-construction)
- [🚀Training](#training)
- [📁Repository Structure](#repository-structure)
- [🚩Citation](#citation)
- [🌻Acknowledgement](#acknowledgement)

## 🌟Overview

Deep search agents operate over trajectories spanning dozens of information-seeking steps, but standard reinforcement learning provides only a single outcome reward for the entire trajectory. This sparse signal makes it difficult to determine which intermediate reasoning and tool-use actions should be reinforced or suppressed. Although on-policy self-distillation can provide denser supervision, directly distilling from a teacher with privileged information creates a severe information asymmetry: the teacher can take shortcuts that are unavailable to the student at inference time, leading to premature termination and tool-use collapse.

SSPO addresses this problem through two designs:

- **Evidence Anchors** are concise, step-level evidence snippets extracted from the web. They provide the self-teacher with action-relevant privileged information without prescribing a complete search trajectory.
- **Step-Level Self-Distilled Advantage Weights** convert teacher–student disagreement into a weight for each complete information-seeking step. The outcome reward determines the direction of the policy update, while the privileged teacher controls its magnitude. These weights are applied only to incorrect trajectories, leaving correct trajectories unaffected by the self-distillation signal.

Experiments with Qwen3-8B on BrowseComp, GAIA, and FRAMES show that SSPO consistently outperforms GRPO and matches or surpasses GRPO trained with twice as many gradient steps, while adding only about 5% training overhead from teacher scoring.

<div align="center">
  <img src="./assets/overview.png" width="100%">
</div>

## 🔧Installation

Python 3.10 or newer is required. Clone the repository and create an isolated environment:

```bash
git clone https://github.com/hkust-nlp/SSPO.git
cd SSPO

python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 packaging ninja
pip install --no-build-isolation -r requirements.txt
```

rLLM is included in `rllm/` and imported directly from the repository root. Training uses verl `0.6.1`.

## 🔑Configuration

Copy the environment template and configure the services used in your deployment:

```bash
cp .env.example .env
set -a
source .env
set +a
```

The pipeline uses OpenAI-compatible endpoints for question synthesis, Evidence Anchor annotation, teacher-trajectory generation, webpage extraction, and answer judging. Web search and webpage retrieval use Serper and Jina Reader. Following the paper setup, question synthesis and Evidence Anchor annotation use a DeepSeek reasoning endpoint, teacher trajectories use a locally served GPT-OSS-120B endpoint, and answer evaluation uses a DeepSeek judge.

## 📚Dataset

The training data are available at [WaitHZ/SSPO-data](https://huggingface.co/datasets/WaitHZ/SSPO-data).

| File | Description | Used by |
| --- | --- | --- |
| `gpt-oss-120b-traj.jsonl` | Correct GPT-OSS-120B teacher trajectories | Cold-start SFT |
| `evidence_anchors.jsonl` | Questions, answers, and Evidence Anchors | GRPO and SSPO |

Download the files into `data/`:

```bash
hf download WaitHZ/SSPO-data \
  --repo-type dataset \
  --local-dir data
```

## 🧪Data Construction

The complete process is documented in [Data Construction](docs/data_construction.md).

## 🚀Training

### Cold-start SFT

Convert accepted trajectories to the multi-turn rLLM format:

```bash
python sft/prepare_data.py \
  --input data/gpt-oss-120b-traj.jsonl \
  --output sft/train.parquet
```

Set the base-model path and launch training:

```bash
MODEL_PATH=/path/to/model bash sft/run.sh
```

The launcher retains the 128K sequence length, cumulative multi-turn masking, BF16 FSDP training, and sequence parallelism used in the experiments. Paths and distributed settings can be overridden with environment variables.

### GRPO

Convert the annotated search questions to the rLLM/verl format:

```bash
python rl/prepare_data.py \
  --input data/evidence_anchors.jsonl \
  --output rl/train.parquet
```

Launch GRPO from the SFT checkpoint:

```bash
MODEL_PATH=/path/to/sft-checkpoint bash rl/run.sh
```

For multi-node training, make the repository available at the same path on every node, start a Ray cluster, and expose it through `RAY_ADDRESS` before running the launcher on the head node. Provider credentials remain in environment variables rather than the launcher.

### SSPO

Convert the Evidence Anchor annotations to the SSPO training format:

```bash
python sspo/opsd_data.py \
  --input data/evidence_anchors.jsonl \
  --output sspo/train.parquet
```

Launch SSPO from the same cold-start SFT checkpoint:

```bash
MODEL_PATH=/path/to/sft-checkpoint bash sspo/run.sh
```

The training launchers default to two 8-accelerator nodes. For GRPO and SSPO, connect both nodes to the same Ray cluster before starting the launcher on the head node.

The teacher is initialized from the student and synchronized every 50 training steps. During each incorrect rollout, the teacher scores the student-generated actions using the privileged Evidence Anchors and final-answer feedback, and the resulting step-level weights modulate the outcome-based advantages.

## 📁Repository Structure

```text
SSPO/
├── assets/                   # README figures
├── data/                     # Question and teacher-trajectory construction
├── docs/                     # Detailed pipeline documentation
├── sft/
│   ├── prepare_data.py       # Convert accepted trajectories to SFT parquet
│   ├── train.py              # rLLM SFT entry point
│   └── run.sh                # Distributed SFT configuration
├── rl/
│   ├── prepare_data.py       # Convert annotated questions to RL parquet
│   ├── train.py              # Controlled GRPO entry point
│   ├── tools.py              # Search, browse, and judge interfaces
│   ├── agent_trainer.py      # Experiment-specific trainer launcher
│   ├── agent_zero_var_trainer.py
│   └── run.sh                # GRPO configuration
├── sspo/
│   ├── opsd_data.py          # Convert Evidence Anchors to SSPO parquet
│   ├── opsd.py               # SSPO entry point
│   ├── agent_opsd_trainer.py # Step-level self-distillation trainer
│   ├── opsd_worker.py        # Student and synchronized-teacher workers
│   ├── opsd_execution_engine.py
│   └── run.sh                # SSPO configuration
└── rllm/                     # rLLM experiment source snapshot
```

## 🚩Citation

If you found our project useful, please cite us as:

```bib
@misc{wu2026outcomerewardssteplevelselfdistilled,
      title={Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents}, 
      author={Haoze Wu and Chuqiao Kuang and Tianyi Zhuang and Xiaoguang Li},
      year={2026},
      eprint={2608.12764},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.12764}, 
}
```

## 🌻Acknowledgement

We thank [WebExplorer](https://github.com/hkust-nlp/WebExplorer) for its data-construction framework and [rLLM](https://github.com/rllm-org/rllm) for its agent-training infrastructure.
