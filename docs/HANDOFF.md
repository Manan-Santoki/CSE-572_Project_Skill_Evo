# SkillEvo phase 2: results handoff for the final report

Everything below was run on branch `retest/api-plan` on 29 Nov 2026 (39 runs, "lite" plan). Every number
comes from `results/lite/*.csv`, which `scripts/report_results.py --plan lite` builds from the run logs
in `runs/` (logs stay local; they are git-ignored). Full tables: `docs/RESULTS_LITE.md`.

**Read this first:** most comparisons use 1 or 2 seeds and a 154-question test set (95% intervals about
±8 points). Treat differences under about 5 points as direction, not proof; the paired McNemar p-values
in Section 3 of `RESULTS_LITE.md` are the evidence. Almost none are below 0.05.

## 1. Headline findings

1. **The monitor recognises harmful edits only a little better than chance, and helpful edits not at all.**
   Across 520 audited edits (validation verdict vs the same edit re-tested on held-out BIRD test):
   label agreement 54%, sign agreement 43%, **Cohen's κ = 0.11**. "Positive" verdicts were right 48% of
   the time, "negative" verdicts 57%. Most edits change 1 to 3 answers, which a 50-question probe cannot
   separate from noise (a 2-0 split has p = 0.5). Answers progress report Sec. 6.4.
2. **Guarded evolution is safe because it keeps almost nothing.** It kept 0 to 2 edits per run (Llama-8B:
   0 of 39 with gpt-oss-120b, 2 of 39 with Sonnet 5.5), so BIRD test never moved from the no-skill score,
   with no drawdown, no forgetting and no rollbacks. It admits nothing harmful, and nothing helpful either.
3. **Unguarded and append-only evolution admit harmful edits about as often as helpful ones.** Llama-8B +
   gpt-oss-120b, unguarded: 34 edits kept, 13 hurt and 15 helped on held-out questions, BIRD test +2.6
   (p = 0.31). With Sonnet 5.5 writing the edits: 40 kept, 17 hurt, 19 helped, BIRD test −0.3. On the
   weakest solver (Gemma-3-4B) unguarded evolution cost 6.5 points (p = 0.06); append-only libraries grow
   to 20 skills with validation drawdowns up to 10 points.
4. **The aggregate gate (gate-only, SkillOpt style) overfits the validation set.** Llama-8B + Sonnet 5.5:
   validation 39.2 → 46.9 (+7.7) but BIRD test 32.5 → 31.2 (−1.3). With gpt-oss-120b: validation +4.6,
   test ±0. Keeping an edit because the whole 97-question validation score went up selects for noise.
5. **A stronger evolver did not help.** Llama-8B solver, unguarded, BIRD test (no skills = 32.5):
   gpt-oss-120b 35.1 (2 seeds), Claude Sonnet 5.5 32.1 (2 seeds), GLM-4.7-Flash 32.5, gpt-oss-20b 31.8,
   Llama-8B writing its own skills 31.8. This answers progress report Sec. 7: the bottleneck is not that a
   7B evolver writes bad skills, but that skills help little and the evidence for each one is too thin.
6. **Three solved examples beat every skill setup.** Llama-8B: no skills 32.5, 3 examples 42.9, best skill
   setup 35.1. Same for every solver (Table A).
7. **The cost-saving extension (Sec. 8) did not work.** Letting retrieved skills replace the 3 examples was
   kept only if accuracy held and the prompt got shorter: 18 of 19 proposals were rejected because they lost
   answers; prompt size fell 1% (2,018 → 1,993 tokens per question); BIRD test 42.2 vs 42.9 for 3 examples.
   Short skills do not carry what worked examples carry.
8. **Skills help the strongest solver most, but not significantly.** gpt-oss-120b as solver, unguarded:
   46.1 → 50.6 (+4.5, 1 seed, p = 0.17). Phi-4 +0.6, Llama-8B +2.6, Gemma-3-4B −6.5.

Suggested one-paragraph conclusion: *Self-evolving skill libraries need per-edit evaluation: without it,
harmful edits are admitted at the same rate as helpful ones, and an aggregate validation gate overfits.
But a paired probe of 50 questions can barely detect harm and cannot detect help, so a guard built on it
becomes conservative enough to stop all improvement. Larger or pooled probes, and skills that complement
rather than replace worked examples, are the next step.*

## 2. What changed since the progress report (say this in the final report)

| Change | Why |
|---|---|
| Models are hosted (DeepInfra, plus OpenRouter for GLM and the Anthropic API for Claude), not local Ollama | 2-3 hour budget; parallel runs |
| **Model lineup changed** (Sec. 3 below) | DeepInfra silently redirects retired model IDs: requests for Qwen2.5-7B were answered by Qwen3-14B, Llama-3.2-1B and Gemma-4-E4B by gemma-4-31B, etc. Found because "Llama 1B" scored 62% on BIRD. Those runs were discarded (kept in `runs/_invalid_model_redirect/`). `skillevo/llm.py` now stops any call whose response names a different model. Neither DeepInfra nor OpenRouter still hosts Qwen2.5-7B/Coder-7B, Llama-3.2-1B, Phi-4-mini or Gemma 4 E2B. |
| The four pipeline issues of Sec. 3.2 are fixed | SQL extraction (`sqlite` fence), read-only access (`immutable=1`), schema truncation (all CREATE TABLEs always kept), duplicated questions (bird-137/138 kept only in test). So baselines differ from Table 2 and are re-measured here. |
| BIRD test has 154 questions, not 155 | bird-701's gold SQL takes over 2 minutes on the run machine, so data preparation drops it |
| Scale ("lite" plan): 5 rounds of 30 episodes, test scored at round 0 and the end, 1-2 seeds | budget; the monitor itself is exactly as in Sec. 4.2 (30 relevant + 20 random probe questions, net ≥ 2, rollback at −3, audit on BIRD test) |
| New arm: `efficient` (Sec. 8 extension) | implemented as described: skills replace the 3 examples when retrieved; keep an edit only if probe accuracy does not drop and the prompt gets shorter |
| Evolver: gpt-oss-120b (reasoning effort low); GLM-4.7-Flash, gpt-oss-20b, Llama-8B itself and Claude Sonnet 5.5 for comparison | Sec. 8 plan; Sec. 7 hypothesis |

Limitations to state: 1-2 seeds; BIRD test is both the audit set and the final test set (as before);
hosted models run at 8/16-bit; Claude Sonnet 5.5 cannot run at temperature 0 (responses are cached, so
reruns replay the same skills, but a fresh run could differ); GLM-4.7-Flash returned an empty reply in 4 of
its 10 evolver calls even with 16k output tokens; gpt-oss-120b solver runs needed restarts after DeepInfra
"model busy" errors (they resumed from the cache, so results are unaffected).

## 3. Models

| Short name | Model | Provider | Role | Stands in for |
|---|---|---|---|---|
| llama8b | Meta-Llama-3.1-8B-Instruct-Turbo | DeepInfra | main solver | Qwen2.5-(Coder-)7B |
| gemma3_4b | gemma-3-4b-it | DeepInfra | small solver | Llama-3.2-1B / Gemma 4 E2B |
| phi4 | phi-4 (14B) | DeepInfra | Phi family | Phi-4-mini |
| gptoss120b | gpt-oss-120b | DeepInfra | strong solver, main evolver | exact (Sec. 8) |
| gptoss20b | gpt-oss-20b | DeepInfra | weaker evolver | new |
| glm47flash | glm-4.7-flash | OpenRouter | evolver | exact (repo default) |
| sonnet55 | claude-sonnet-5-5 | Anthropic API | frontier evolver | new |

## 4. Tables for the final report

### Table A: baselines (replaces Table 2; fixed pipeline, BIRD test 154 / Spider seeded 200, EX %)

| Solver | No skills BIRD / Spider | 3 examples BIRD / Spider | Prompt tokens per question (no skills → 3 examples) |
|---|---|---|---|
| Llama-3.1-8B | 32.5 / 66.5 | 42.9 / 66.0 | 1,621 → 2,018 |
| Gemma-3-4B | 35.7 / 73.5 | 40.3 / 71.0 | 1,555 → 2,179 |
| Phi-4 | 50.0 / 69.5 | 56.5 / 73.5 | 1,348 → 1,795 |
| gpt-oss-120b | 46.1 / 73.0 | 58.4 / 74.5 | 1,285 → 1,678 |

### Table B: evolution arms (fills Tables 1 and 4; final round, mean over seeds)

| Solver | Evolver | Arm | Seeds | BIRD test | vs no skills | Spider | Edits | Kept | Kept that hurt / helped (held-out) | Max val drawdown | Library |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-8B | gpt-oss-120b | append-only | 2 | 33.8 | +1.3 | 66.0 | 39 | 39 | 16 / 12 | 10.3 | 19.5 |
| Llama-8B | gpt-oss-120b | unguarded | 2 | 35.1 | +2.6 | 68.2 | 34 | 34 | 13 / 15 | 5.2 | 11.0 |
| Llama-8B | gpt-oss-120b | gate-only | 2 | 32.5 | 0.0 | 66.8 | 34 | 7 | 3 / 2 | 0.0 | 3.5 |
| Llama-8B | gpt-oss-120b | guarded | 2 | 32.5 | 0.0 | 66.5 | 39 | 0 | 0 / 0 | 0.0 | 0 |
| Llama-8B | gpt-oss-120b | efficient | 1 | 42.2 | −0.6 vs 3 examples | 66.5 | 19 | 1 | 1 / 0 | 0.0 | 1 |
| Llama-8B | Sonnet 5.5 | append-only | 2 | 30.5 | −1.9 | 63.8 | 40 | 40 | 17 / 13 | 7.2 | 20.0 |
| Llama-8B | Sonnet 5.5 | unguarded | 2 | 32.1 | −0.3 | 67.0 | 40 | 40 | 17 / 19 | 9.3 | 6.0 |
| Llama-8B | Sonnet 5.5 | gate-only | 2 | 31.2 | −1.3 | 66.5 | 40 | 10 | 6 / 4 | 0.0 | 3.5 |
| Llama-8B | Sonnet 5.5 | guarded | 2 | 32.5 | 0.0 | 66.2 | 39 | 2 | 1 / 1 | 0.0 | 0.5 |
| Llama-8B | GLM-4.7-Flash | unguarded | 1 | 32.5 | 0.0 | 67.5 | 11 | 11 | 4 / 4 | 5.2 | 6 |
| Llama-8B | GLM-4.7-Flash | guarded | 1 | 32.5 | 0.0 | 66.5 | 12 | 0 | 0 / 0 | 0.0 | 0 |
| Llama-8B | gpt-oss-20b | unguarded | 1 | 31.8 | −0.6 | 69.0 | 17 | 17 | 5 / 7 | 5.2 | 10 |
| Llama-8B | gpt-oss-20b | guarded | 1 | 31.8 | −0.6 | 66.5 | 20 | 1 | 1 / 0 | 0.0 | 1 |
| Llama-8B | itself | unguarded | 1 | 31.8 | −0.6 | 66.5 | 11 | 11 | 2 / 3 | 3.1 | 2 |
| Llama-8B | itself | guarded | 1 | 32.5 | 0.0 | 66.5 | 11 | 0 | 0 / 0 | 0.0 | 0 |
| Gemma-3-4B | gpt-oss-120b | append-only | 1 | 32.5 | −3.2 | 67.5 | 20 | 20 | 9 / 5 | 4.1 | 20 |
| Gemma-3-4B | gpt-oss-120b | unguarded | 1 | 29.2 | −6.5 | 71.0 | 17 | 17 | 7 / 5 | 5.2 | 11 |
| Gemma-3-4B | gpt-oss-120b | gate-only | 1 | 35.1 | −0.6 | 72.0 | 18 | 3 | 2 / 1 | 0.0 | 3 |
| Gemma-3-4B | gpt-oss-120b | guarded | 1 | 35.1 | −0.6 | 71.5 | 16 | 2 | 1 / 1 | 0.0 | 2 |
| Phi-4 | gpt-oss-120b | unguarded | 1 | 50.6 | +0.6 | 67.5 | 18 | 18 | 7 / 7 | 0.0 | 8 |
| Phi-4 | gpt-oss-120b | guarded | 1 | 49.4 | −0.6 | 70.0 | 20 | 1 | 1 / 0 | 1.0 | 1 |
| gpt-oss-120b | gpt-oss-120b | unguarded | 1 | 50.6 | +4.5 | 71.5 | 14 | 14 | 4 / 6 | 1.0 | 10 |
| gpt-oss-120b | gpt-oss-120b | guarded | 1 | 46.1 | 0.0 | 73.0 | 20 | 0 | 0 / 0 | 0.0 | 0 |

Rollbacks: 0 in every run (the guarded arm never accepted enough to drift).

### Table C: monitor reliability (fills Sec. 6.4; inert edits excluded)

| Group | Edits | Label agreement | Sign agreement | Cohen's κ | "Positive" correct | "Negative" correct |
|---|---|---|---|---|---|---|
| All edits | 520 | 0.54 | 0.43 | 0.11 | 0.48 | 0.57 |
| Llama-8B, evolver gpt-oss-120b | 163 | 0.60 | 0.51 | 0.26 | 0.60 | 0.75 |
| Llama-8B, evolver Sonnet 5.5 | 158 | 0.48 | 0.44 | 0.04 | 0.42 | 0.40 |
| Gemma-3-4B, evolver gpt-oss-120b | 70 | 0.50 | 0.34 | 0.05 | 0.40 | 0.53 |

Validation verdict (rows) vs held-out audit label (columns), all 549 edits including inert ones:

| verdict \ audit | inert | negative | neutral | positive |
|---|---|---|---|---|
| inert | 14 | 0 | 9 | 0 |
| negative | 0 | 44 | 53 | 14 |
| neutral | 6 | 74 | 232 | 55 |
| positive | 0 | 10 | 31 | 7 |

### Table 5 status (remaining work from the progress report)

| Task | Status |
|---|---|
| Fix the four pipeline issues | done (commit e0f90fa) |
| Benchmark gpt-oss-120b | done (Table A) |
| Run append-only, unguarded, gate-only; five-arm comparison | done (Table B) |
| Validation verdicts vs held-out audits; reliability, harmful edits retained, forgetting, drawdown | done (Tables B, C; per-run forgetting in `results/lite/runs.csv`) |
| Consolidate results and evaluation code | done (`scripts/report_results.py`, `results/lite/`) |
| Cost-saving skills (Sec. 8 extension) | done; negative result (finding 7) |
| Table 3 leftovers: 5-sample vote on Coder-7B, LoRA on Qwen | not run (local GPU work; Coder-7B is no longer hosted) |

## 5. Cost and reproduction

About 44,000 new solver calls plus a few hundred evolver calls. Check the DeepInfra, OpenRouter and Anthropic
dashboards for exact spend (estimate: DeepInfra about $3-4, Anthropic about $2-5, OpenRouter under $0.50).

```
git switch retest/api-plan
pip install -r requirements.txt
# data: README "Setup", then python scripts/prepare_data.py (keep the committed splits.json)
# .env: DEEPINFRA_API_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY
python scripts/run_plan.py --plan lite --dry-run      # the 43 planned runs (39 reported; see below)
python scripts/run_plan.py --plan lite                 # resumes from the cache; finished runs are skipped
python scripts/report_results.py --plan lite           # results/lite/*.csv + docs/RESULTS_LITE.md
```

The 4 pilot runs (phase 1) are not reported separately; phase 2 replays them. Superseded runs are kept
outside the report: `runs/_invalid_model_redirect/` (wrong models), `runs/_superseded_glm_empty/`
(GLM with 4k output tokens), `runs/_superseded_sonnet16k/` (stopped before any Sonnet call).
