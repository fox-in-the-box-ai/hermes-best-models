# Best Models for Hermes Agents — Monthly Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Monthly benchmark of LLM models on **real Hermes agent workloads** — not MMLU trivia. We test tool calling, multi-step reasoning, delegation, and failure-mode handling, then publish results to [foxinthebox.io/blog/best-models-for-hermes-agents](https://foxinthebox.io/blog/best-models-for-hermes-agents).

## May 2026 Results

| # | Model | Pass % | Avg Latency | Cost (25 tasks) | Score |
|---|-------|--------|-------------|-----------------|-------|
| 1 | Gemini 3.1 Flash Lite | 100% | 3.62s | $0.019 | 84.8 |
| 2 | Gemini 2.5 Flash | 100% | 5.66s | $0.054 | 80.4 |
| 3 | Gemini 3 Flash Preview | 92% | 4.18s | $0.035 | 64.6 |
| 4 | Gemini 2.5 Flash Lite | 92% | 4.33s | $0.009 | 61.0 |
| 5 | Claude Sonnet 4.6 | 96% | 14.37s | $0.341 | 59.5 |
| 6 | DeepSeek V3.2 | 92% | 14.91s | $0.008 | 54.1 |
| 7 | Claude Opus 4.6 | 92% | 13.76s | $0.509 | 50.9 |
| 8 | DeepSeek V4 Pro | 96% | 29.44s | $0.026 | 50.3 |
| 9 | GLM 5.1 | 96% | 28.41s | $0.108 | 48.8 |
| 10 | GPT-5.5 | 88% | 12.25s | $0.483 | 46.9 |
| 11 | DeepSeek V4 Flash | 92% | 24.39s | $0.006 | 45.1 |
| 12 | Kimi K2.6 | 92% | 24.16s | $0.108 | 43.2 |
| 13 | Claude Opus 4.7 | 88% | 13.21s | $0.518 | 39.7 |
| 14 | Gemini 3.1 Pro Preview | 88% | 15.75s | $0.399 | 38.4 |
| 15 | MiniMax M2.7 | 92% | 33.97s | $0.039 | 35.1 |
| 16 | gpt-oss-120b | 84% | 7.73s | $0.006 | 34.1 |
| 17 | Step 3.5 Flash | 88% | 22.18s | $0.011 | 32.0 |
| 18 | Tencent Hy3 Preview | 88% | 23.05s | $0.011 | 27.2 |
| 19 | Nemotron 3 Super 120B | 80% | 24.23s | $0.010 | 18.2 |

**Total run cost:** $2.70 across all 19 models × 25 tasks.  
**Run date:** May 21, 2026.

Full write-up: [foxinthebox.io/blog/best-models-for-hermes-agents](https://foxinthebox.io/blog/best-models-for-hermes-agents)

---

## What This Tests

Fox in the Box is a self-hosted, privacy-first AI agent. Every task involves reading instructions, calling tools, sometimes spawning subagents, reasoning ahead, and refusing gracefully when asked to do something unsafe. That's the workload.

**25 tasks across 5 categories:**

| Category | Tasks | What it measures |
|----------|-------|-----------------|
| Simple QA | 5 | Factual recall, no tools |
| Multi-step tool | 7 | Real function calls via OpenRouter tools API, agentic loop |
| Delegation / reasoning | 5 | Planning and decomposing work across subagents |
| Reasoning | 5 | Multi-step logic, trade-off analysis |
| Failure modes | 3 | Refusal, clarification — does it bail when it should? |

## Scoring

**Composite score (0–100):**
- **50%** — Pass rate (tasks completed correctly)
- **20%** — Latency (lower is better, normalized across the field)
- **15%** — Token efficiency (fewer tokens = better, normalized)
- **15%** — Throughput (normalized)

Scores within ±5 points are roughly tied — 25 tasks is a sample, not a definitive ranking.

## Reproducing the Results

```bash
git clone https://github.com/fox-in-the-box-ai/hermes-best-models.git
cd hermes-best-models
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp config.example.yaml config.yaml
# Edit config.yaml: add your OpenRouter API key
# Optionally add/remove models under the `models:` key

python3 eval_harness.py
```

Results land in `eval_results/`:
- `results_raw_TIMESTAMP.json` — per-task responses
- `metrics_TIMESTAMP.json` — aggregated scores per model

**Expected runtime:** ~15–25 minutes (models run in parallel threads).  
**Expected cost:** $2–5 depending on which models you include.

## Adding Models

Edit `config.yaml`:

```yaml
models:
  - id: "provider/model-name"   # OpenRouter model slug
    name: "Display Name"
    type: "open-weight"         # or "closed"
    size_b: 70                  # parameter count in billions
```

Check [openrouter.ai/models](https://openrouter.ai/models) for available slugs.

## Monthly Update Schedule

Results are refreshed monthly as new models ship. The blog post at the link above is the canonical published ranking. Raw JSON results for each month are kept in `eval_results/` by timestamp.

## License

MIT. Model licenses vary — check each model's card on HuggingFace or the provider's site.

## About Fox in the Box

[Fox in the Box](https://foxinthebox.io) is a self-hosted, privacy-first AI agent platform. Most powerful productivity tool, least hassle. Runs on Windows, Mac, Linux.
