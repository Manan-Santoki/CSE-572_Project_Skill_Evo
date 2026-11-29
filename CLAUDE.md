# SkillEvo: notes for Claude Code

This branch (`retest/api-plan`) reruns SkillEvo on hosted APIs. Read `docs/RETEST_PLAN.md` first:
it has the models, pairs, phases, time and cost estimates.

## Getting started

1. `pip install -r requirements.txt`
2. Data: follow "Setup" in `README.md` (download BIRD mini-dev + Spider, then
   `python scripts/prepare_data.py`). Check `data/processed/` has `bird.jsonl`, `spider.jsonl`
   and that `data/processed/splits.json` is unchanged (it's committed; don't regenerate it).
3. `python -m pytest -q tests` should pass (offline, no API).
4. `export DEEPINFRA_API_KEY=...` (ask the user; never commit it).
5. `python scripts/run_plan.py --preflight`: one call per model. If a model ID fails, find the
   current ID in DeepInfra's catalog and update `MODELS` in `scripts/run_plan.py`, then tell the user.

## Running

- `python scripts/run_plan.py --phase 0,1` first (baselines + pilot, a few dollars). Then report
  per-run time and cost from the DeepInfra usage page to the user before going on.
- `python scripts/run_plan.py --phase 2,3,4` for the rest (~$35–40 total for the whole plan).
- Long runs: start with `nohup ... > runs/_plan/main.log 2>&1 &` and check
  `runs/_plan/status.jsonl` and `runs/_plan/logs/<run>.log`.
- Safe to stop and restart: finished runs are skipped, unfinished ones replay from the cache in
  `data/cache/plan-<solver>.sqlite` (don't delete these).
- `--dry-run` lists all 100 runs; `--only <text>` runs a subset.

## Rules for this experiment

- Keep `configs/plan/base.yaml` and `splits.json` the same for every run. If something must
  change, change it for all runs and rerun, and note it in `docs/RETEST_PLAN.md`.
- Don't pick settings by looking at test-set results. Validation only.
- Don't commit `runs/`, `data/cache/` or API keys.
- If a run fails twice, read its log, fix the cause, rerun it with `--only`, and say what happened.

## Results

At the end the script runs `analyze.py`, which writes `runs/summary.csv`. Report per solver and
arm: BIRD/Spider test accuracy (mean of 3 seeds), gain vs noskill and vs the examples baseline,
edits proposed/kept/harmful-kept, worst drop, and monitor agreement on held-out questions.
The dashboard: `streamlit run dashboard/app.py`.
