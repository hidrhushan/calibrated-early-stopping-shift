# Calibrated early stopping for small reasoning models under easy-to-hard shift

Code, reasoning traces and results for the paper
"Calibrated Early Stopping for Small Reasoning Models Does Not Survive Easy-to-Hard Shift"
by Bhushan S. Chaudhari (PCET's Pimpri Chinchwad University, Pune, India).

## What is here
- `data/qwen3_1p7b.part00-05.jsonl.gz` and `data/r1d_1p5b.part00-09.jsonl.gz` (each model's trace file, split by lines into gzip parts) - 2,862 reasoning traces (Qwen3-1.7B: 1,088 problems; DeepSeek-R1-Distill-Qwen-1.5B: 1,774 problems) from GSM8K, MATH-500, AIME 2024, AIME 2025, AMC 2023 and OlympiadBench. One JSON line per problem: two sampled completions (temperature 0.6, top-p 0.95, 4,096 tokens) with token counts and finish reasons, plus greedy forced answers after 256, 512, 768, 1024, 1536, 2048 and 3072 thinking tokens. `*.log` are the generation logs.
- `code/gen.py` - trace generation with vLLM (run on one NVIDIA T4 in Kaggle).
- `code/analysis/grade.py` - grading with Math-Verify.
- `code/analysis/sched.py` - stopping rules, Learn-then-Test calibration, runtime-feature bins and the shared-budget scheduler.
- `code/analysis/shift.py` - the shift study: pooled, mixture, hard-only and importance-weighted calibration over 200 random splits.
- `code/kaggle_notebooks/` - the notebooks that ran each step.
- `results/` - summaries of every number in the paper and, in `results/raw/`, the per-question and per-split tables.

## Reproducing the shift study (CPU, about 2 minutes)
```
pip install -r code/requirements.txt
mkdir -p run/traces && cat data/qwen3_1p7b.part*.jsonl.gz | gunzip -c > run/traces/qwen3_1p7b.jsonl && cat data/r1d_1p5b.part*.jsonl.gz | gunzip -c > run/traces/r1d_1p5b.jsonl
python code/analysis/shift.py run out 200
```
`out/shift_summary.txt` matches `results/raw/shift_summary.txt` line for line.

## Licences
Code: MIT (see LICENSE). Traces and result tables: CC BY 4.0. The benchmark problems belong to their original authors under their own licences; the models used are Qwen3-1.7B (Apache 2.0) and DeepSeek-R1-Distill-Qwen-1.5B (MIT).
