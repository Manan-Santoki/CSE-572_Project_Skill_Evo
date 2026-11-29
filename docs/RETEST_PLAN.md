# SkillEvo retest plan (hosted APIs)

A full, fair rerun of SkillEvo across every model: all five arms, three seeds, one fixed
evolver, everything on DeepInfra. Run with `scripts/run_plan.py`; settings in
`configs/plan/base.yaml`.

## Why a retest

An audit of all branches (Nov 2026) found:

- **Benchmarks** (`venkat/qwen-benchmark`, `srikar/phi4-mini-benchmark`, `manan/gemma-benchmark`,
  `charan-llama`) all use the same `splits.json` and execution accuracy, but each owner picked
  their own methods, Llama ran at Q8 while the others ran at Q4, and some branches evaluated many
  setups on the test sets. The ranking holds; exact gaps between neighbouring models don't.
  `kamalesh/smollm2-benchmark` has a harness but no committed results.
- **SkillEvo** was only run on Qwen-Coder-7B (16 edits proposed, 0 kept) and Phi-4-mini
  (18 proposed, 0 kept), with ~4 rounds and 10–20 probe questions instead of the planned
  8 rounds and 50 probes. Gemma, Llama and SmolLM2 never ran it.
- **Never tested:** guarded vs unguarded (the `unguarded`, `append_only` and `gate_only` arms
  were never run), whether the monitor recognises a *good* edit (none was ever produced), and
  whether a stronger evolver helps (the GLM-evolver run in `docs/C05_GLM_HANDOFF.md` on
  `venkat/qwen-benchmark` is still open).

## What runs

### Models (all DeepInfra; IDs at the top of `scripts/run_plan.py`)

| Short name | DeepInfra ID | Stands in for |
|---|---|---|
| llama1b | `meta-llama/Llama-3.2-1B-Instruct` | Llama 3.2 1B (exact) |
| gemma4e4b | `google/gemma-4-E4B-it` | Gemma 4 E2B (next size up; E2B not hosted) |
| phi4mm | `microsoft/Phi-4-multimodal-instruct` | Phi-4-mini (built on it; mini not hosted) |
| qwen7b | `Qwen/Qwen2.5-7B-Instruct` | Qwen2.5-7B-Instruct (exact) |
| qwen3coder30b | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | Qwen2.5-Coder-7B (only the base model is hosted) |
| gptoss120b | `openai/gpt-oss-120b` | new: ceiling solver and main evolver |
| glm47flash | `zai-org/GLM-4.7-Flash` | repo's original evolver (exact) |

Hosted models run at 8- or 16-bit, not the 4-bit used locally, so numbers won't match the old
branches exactly. That's fine: every model in this plan is served the same way.

### Solver × evolver pairs

| # | Solver | Evolver | Phase | Arms | Runs |
|---|---|---|---|---|---|
| 1 | qwen7b | gptoss120b | 2 | 4 evolving | 12 |
| 2–6 | llama1b, gemma4e4b, phi4mm, qwen3coder30b, gptoss120b | gptoss120b | 3 | 4 evolving | 60 |
| 7 | qwen7b | glm47flash | 4 | unguarded, guarded | 6 |
| 8 | qwen7b | qwen7b (self) | 4 | unguarded, guarded | 6 |

"4 evolving" = `append_only`, `unguarded`, `gate_only`, `guarded`, each with seeds 0, 1, 2.
Every solver also gets two baselines in Phase 0: `noskill` and `noskill` + 3 solved examples.

### Phases

| Phase | What | Runs | Wall-clock time (est.) |
|---|---|---|---|
| 0 | Baselines, all 6 solvers | 12 | ~5–10 min |
| 1 | Pilot: first 2 rounds of Phase 2's seed-0 runs (replayed free by Phase 2) | 4 | ~5–10 min |
| 2 | Core: qwen7b + gpt-oss, guarded vs unguarded | 12 | ~15 min |
| 3 | Other 5 solvers | 60 | ~30 min; ~1–1.5 h for gpt-oss as solver |
| 4 | Evolver test | 12 | ~15 min |
| | **Total** | **100** | **~1.5–2 hours** |

A run can't go faster than ~10–15 min (each round depends on the last), but runs go side by
side. The script caps calls at 180 per model at once (DeepInfra's default limit is 200
concurrent requests per model) and 24 runs at once.

## Cost (estimate)

Almost all of it is the solver re-reading the schema: ~1,900 input tokens per BIRD question,
thousands of questions per run. The evolver makes ~8 calls per run and costs about $1 in total.

| Solver | $ / 1M tokens (in / out) | Runs | Est. cost |
|---|---|---|---|
| qwen7b | 0.04 / 0.10 | 24 | ~$10 |
| qwen3coder30b | 0.07 / 0.26 | 12 | ~$9 |
| gptoss120b (as solver; reasoning billed as output) | 0.04 / 0.17 | 12 | ~$8 |
| phi4mm | 0.05 / 0.10 | 12 | ~$6 |
| gemma4e4b | 0.02 / 0.10 | 12 | ~$3 |
| llama1b | ~0.005 / 0.01 | 12 | <$1 |
| Evolvers, baselines, pilot | | | ~$2 |
| **Total** | | | **~$35–40** (could be off by up to 2×) |

Where a run's calls go (an unguarded run, ~8,000 calls): edit probes ~25%, held-out audits ~25%,
test-set scoring ~25%, validation re-scoring ~13%, leave-one-out ~9%, training ~5%, plus ~20%
repair retries. A guarded run costs about half (rejected edits leave the library unchanged, so
answers come from the cache). Prices are from DeepInfra's catalog in Nov 2026; check the usage
page after Phase 1 for the real per-run cost.

Cheaper subsets if needed: qwen7b + llama1b + Phase 4 ≈ $11; add gemma and phi ≈ $20.

OpenRouter's free tier doesn't help here: 20 requests/minute and 1,000/day (after $10 of credits)
versus ~5,000 calls per run. It would only fit the evolver, which saves about $1.

## Changes in this branch

- `skillevo/llm.py`: `deepinfra:<id>` and `openrouter:<id>` models (OpenAI-compatible client,
  retries on 429/5xx, reasoning effort only for gpt-oss); cache uses WAL so many runs can share it.
- `skillevo/monitor.py`: probe, baseline and leave-one-out solves run in parallel (`workers`);
  verdicts are identical to serial (tested).
- `skillevo/runner.py`: Spider test sample uses `data.sample_seed`, so every seed is scored on
  the same questions (previously it changed with the run seed); `fewshot_k` wiring.
- `skillevo/solver.py`: `fewshot_k` adds k solved training questions to the prompt (picked by
  keyword overlap, same dataset, train split only). Simpler than the BM25 few-shot on
  `venkat/qwen-benchmark`, so numbers may differ a little.
- `configs/plan/base.yaml`, `scripts/run_plan.py`, `config.openrouter.yaml`.
- `tests/test_api_plan.py`: 5 offline tests (12 total pass).

**Not yet done:** nothing has been run against the real API or the real BIRD/Spider data.
`--preflight` and Phase 1 are the first real check.
