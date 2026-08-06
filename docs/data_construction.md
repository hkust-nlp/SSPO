# Data Construction

SSPO follows the two-stage question-synthesis procedure used by WebExplorer and
then generates teacher trajectories and Evidence Anchors for the resulting
questions.

## 1. Wikipedia seeds

```bash
python data/wiki_seed.py --target_count 50000 --en_ratio 0.8
```

## 2. Question synthesis

The first stage explores the web from a sampled seed and constructs a question
with a unique answer:

```bash
python data/model_explore.py \
  --seed_file data/wiki_entries.txt \
  --num_qa 500 \
  --num_procs 10 \
  --output_file data/qa_results.jsonl
```

The second stage increases the question difficulty while preserving the answer:

```bash
python data/query_evolution.py \
  --qa_file data/qa_results.jsonl \
  --output_file data/query_evolution_results.jsonl \
  --num_procs 10
```

## 3. Teacher trajectories

We generate the cold-start trajectories with a self-hosted GPT-OSS-120B
OpenAI-compatible endpoint. See the
[vLLM OpenAI-compatible server documentation](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)
for a reference deployment.

```bash
python data/trajectory_generation.py \
  --qa_file data/query_evolution_results.jsonl \
  --output_file data/gpt-oss-120b-traj.jsonl \
  --num_procs 10
```

Only trajectories accepted by the configured judge are used for cold-start SFT.

## 4. Evidence Anchors

Evidence Anchors are annotated from the synthesized question-answer pairs using
an OpenAI-compatible reasoning endpoint with access to the same search and
browse tools:

```bash
python data/evidence_anchors.py \
  --qa_file data/query_evolution_results.jsonl \
  --output_file data/evidence_anchors.jsonl \
  --num_qa 10000 \
  --num_procs 10
```

The released versions of both generated files are available from
[WaitHZ/SSPO-data](https://huggingface.co/datasets/WaitHZ/SSPO-data).

