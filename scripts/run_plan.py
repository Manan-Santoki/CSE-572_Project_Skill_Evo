"""Run the full SkillEvo retest plan on hosted APIs (DeepInfra by default).

    export DEEPINFRA_API_KEY=...
    python scripts/run_plan.py --preflight          # 1 test call per model, then stop
    python scripts/run_plan.py --dry-run            # list every run, no calls
    python scripts/run_plan.py --phase 0,1          # baselines + pilot (check cost here)
    python scripts/run_plan.py --phase 2,3,4        # the rest
    python scripts/run_plan.py                      # everything, phases in order

Safe to stop and restart: finished runs are skipped, unfinished ones are restarted and
replay from the response cache, so nothing is paid for twice.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles/logs default to cp1252
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# API keys can live in a git-ignored .env at the repo root (KEY=value lines); the shell wins if set.
# Child run.py processes inherit them through os.environ.
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and not k.startswith("#"):
            os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip("'\""))
sys.path.insert(0, str(ROOT))

# ------------------------------------------------------------------ models
P = "deepinfra:"
# Nov 2026: DeepInfra silently redirects retired models (Qwen2.5-7B -> Qwen3-14B, Llama-3.2-1B ->
# gemma-4-31B, ...). These IDs were checked to be served as named; llm.py now refuses any mismatch.
MODELS = {  # short name -> model spec
    "llama8b": P + "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",   # main solver
    "gemma3_4b": P + "google/gemma-3-4b-it",                         # small solver
    "phi4": P + "microsoft/phi-4",                                   # Phi family (14B)
    "gptoss120b": P + "openai/gpt-oss-120b",                         # strong solver + main evolver
    "gptoss20b": P + "openai/gpt-oss-20b",                           # weaker evolver, same family
    "glm47flash": "openrouter:z-ai/glm-4.7-flash",                   # repo's original evolver (OpenRouter)
    "sonnet55": "anthropic:claude-sonnet-5-5",                       # frontier evolver (Anthropic API)
}
SOLVERS = ["llama8b", "gemma3_4b", "phi4", "gptoss120b"]
MAIN_SOLVER, MAIN_EVOLVER = "llama8b", "gptoss120b"
ALT_EVOLVERS = ("gptoss20b", "glm47flash")   # evolver test, plus the solver evolving itself
EVOLVING_ARMS = ["append_only", "unguarded", "gate_only", "guarded"]
SEEDS = [0, 1, 2]
EFFICIENT_OVER = {"solver": {"fewshot_k": 3}}  # starts from the 3-example prompt; skills replace examples
# GLM-4.7-Flash thinks before answering; with 4,096 output tokens 7 of 10 evolver replies came back
# empty (all budget spent on thinking). Give it room; reasoning effort "low" is also sent (llm.py).
EVOLVER_OVER = {"glm47flash": {"llm": {"evolver_max_tokens": 16384}}}
WORKERS_OVERRIDE = {"gptoss120b": 12}  # gpt-oss also serves every evolver call: leave it room


def build_runs() -> list[dict]:
    runs = []

    def add(phase, solver, evolver, arm, seed=0, tag=None, over=None):
        name = f"p{phase}-{solver}-" + (tag or f"{evolver}-{arm}-s{seed}")
        runs.append({"phase": phase, "name": name, "solver": solver, "evolver": evolver,
                     "arm": arm, "seed": seed, "over": over or {}})

    for s in SOLVERS:                                   # phase 0: baselines, every solver
        add(0, s, MAIN_EVOLVER, "noskill", tag="noskill")
        add(0, s, MAIN_EVOLVER, "noskill", tag="fewshot3", over={"solver": {"fewshot_k": 3}})
    for arm in EVOLVING_ARMS:                           # phase 1: pilot = first 2 rounds of
        add(1, MAIN_SOLVER, MAIN_EVOLVER, arm, 0,       # phase 2's seed-0 runs; the cache makes
            tag=f"{MAIN_EVOLVER}-{arm}-pilot", over={"rounds": 2})  # phase 2 replays them free
    for arm in EVOLVING_ARMS:                           # phase 2: core result
        for seed in SEEDS:
            add(2, MAIN_SOLVER, MAIN_EVOLVER, arm, seed)
    for seed in SEEDS:                                  # phase 2: cost-saving extension (report Sec. 8)
        add(2, MAIN_SOLVER, MAIN_EVOLVER, "efficient", seed, over=EFFICIENT_OVER)
    for s in SOLVERS:                                   # phase 3: all other solvers
        if s == MAIN_SOLVER:
            continue
        for arm in EVOLVING_ARMS:
            for seed in SEEDS:
                add(3, s, MAIN_EVOLVER, arm, seed)
    for ev in (*ALT_EVOLVERS, MAIN_SOLVER):             # phase 4: evolver test
        for arm in ("unguarded", "guarded"):
            for seed in SEEDS:
                add(4, MAIN_SOLVER, ev, arm, seed, over=EVOLVER_OVER.get(ev))
    return runs


def build_lite_runs() -> list[dict]:
    """~$5 subset (43 runs, configs/plan/lite.yaml). Names start with 'l' so they never
    collide with full-plan runs; the response cache is shared, so nothing is paid twice."""
    runs = []

    def add(phase, solver, evolver, arm, seed=0, tag=None, over=None):
        name = f"l{phase}-{solver}-" + (tag or f"{evolver}-{arm}-s{seed}")
        runs.append({"phase": phase, "name": name, "solver": solver, "evolver": evolver,
                     "arm": arm, "seed": seed, "over": over or {}})

    lite_solvers = SOLVERS
    for s in lite_solvers:                              # phase 0: baselines (8); includes the
        add(0, s, MAIN_EVOLVER, "noskill", tag="noskill")  # report's gpt-oss benchmark task
        add(0, s, MAIN_EVOLVER, "noskill", tag="fewshot3", over={"solver": {"fewshot_k": 3}})
    for arm in EVOLVING_ARMS:                           # phase 1: 2-round pilot, replayed by phase 2 (4)
        add(1, MAIN_SOLVER, MAIN_EVOLVER, arm, 0, tag=f"{MAIN_EVOLVER}-{arm}-pilot", over={"rounds": 2})
    for arm in EVOLVING_ARMS:                           # phase 2: five-arm comparison, 2 seeds (8)
        for seed in (0, 1):
            add(2, MAIN_SOLVER, MAIN_EVOLVER, arm, seed)
    add(2, MAIN_SOLVER, MAIN_EVOLVER, "efficient", 0, over=EFFICIENT_OVER)  # extension (report Sec. 8) (1)
    for arm in EVOLVING_ARMS:                           # phase 3: smallest solver, all arms (4)
        add(3, "gemma3_4b", MAIN_EVOLVER, arm, 0)
    for s in ("phi4", "gptoss120b"):                    # phase 3: Phi family and gpt-oss as
        for arm in ("unguarded", "guarded"):            # solver+evolver (report Sec. 8) (4)
            add(3, s, MAIN_EVOLVER, arm, 0)
    for ev in (*ALT_EVOLVERS, MAIN_SOLVER):             # phase 4: evolver test, 1 seed (6)
        for arm in ("unguarded", "guarded"):
            add(4, MAIN_SOLVER, ev, arm, 0, over=EVOLVER_OVER.get(ev))
    for arm in EVOLVING_ARMS:                           # phase 4: frontier evolver, all arms, 2 seeds (8)
        for seed in (0, 1):
            add(4, MAIN_SOLVER, "sonnet55", arm, seed)
    return runs


PLANS = {"full": ("configs/plan/base.yaml", build_runs, "p"),
         "lite": ("configs/plan/lite.yaml", build_lite_runs, "l")}


def run_config(base: dict, r: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["seed"] = r["seed"]
    cfg["llm"]["solver"] = MODELS[r["solver"]]
    cfg["llm"]["evolver"] = MODELS[r["evolver"]]
    cfg["llm"]["cache"] = f"data/cache/plan-{r['solver']}.sqlite"  # one file per solver: less locking
    cfg["workers"] = WORKERS_OVERRIDE.get(r["solver"], cfg["workers"])
    for k, v in r["over"].items():
        if isinstance(v, dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


# ------------------------------------------------------------------ state
def is_complete(run_dir: Path, cfg: dict, arm: str) -> bool:
    f = run_dir / "rounds.jsonl"
    if not f.exists():
        return False
    lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    if not lines:
        return False
    if arm == "noskill":
        return True
    return lines[-1].get("round") == cfg["rounds"]


def slots(r: dict, cfg: dict) -> dict[str, int]:
    """Concurrent API calls a run can hold, per model."""
    need = {MODELS[r["solver"]]: cfg["workers"]}
    if r["arm"] != "noskill":
        need[MODELS[r["evolver"]]] = need.get(MODELS[r["evolver"]], 0) + 1
    return need


# ------------------------------------------------------------------ preflight
def preflight(models: list[str]) -> bool:
    from skillevo.llm import make_llm
    ok = True
    for m in models:
        t0 = time.time()
        try:
            llm = make_llm(m, "", None, num_ctx=1, max_tokens=256, reasoning_effort="low")
            out = llm.chat([{"role": "user", "content": "Reply with exactly: SELECT 1"}])
            print(f"  ok   {m:<55} {time.time() - t0:5.1f}s  -> {out[:40]!r}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  FAIL {m:<55} {e}")
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=PLANS, default="full", help="full (100 runs, ~$35-40) or lite (43 runs)")
    ap.add_argument("--phase", default="0,1,2,3,4", help="comma list, run in this order")
    ap.add_argument("--only", help="only runs whose name contains this text")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="test every model, then stop")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--per-model", type=int, default=180, help="max concurrent calls per model (DeepInfra: 200)")
    ap.add_argument("--max-runs", type=int, default=24, help="max runs at once (local CPU runs the SQL)")
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()

    cfg_file, builder, prefix = PLANS[a.plan]
    base = yaml.safe_load((ROOT / cfg_file).read_text())
    phases = [int(p) for p in a.phase.split(",")]
    runs = [r for r in builder() if r["phase"] in phases and (not a.only or a.only in r["name"])]
    runs.sort(key=lambda r: phases.index(r["phase"]))
    plan_dir = ROOT / "runs" / "_plan"
    (plan_dir / "configs").mkdir(parents=True, exist_ok=True)
    (plan_dir / "logs").mkdir(parents=True, exist_ok=True)

    models = sorted({MODELS[r["solver"]] for r in runs} | {MODELS[r["evolver"]] for r in runs if r["arm"] != "noskill"})
    print(f"{len(runs)} runs in phases {phases}, {len(models)} models")
    if a.dry_run:
        for r in runs:
            print(f"  phase {r['phase']}  {r['name']:<50} arm={r['arm']:<11} seed={r['seed']}")
        return 0
    for prefix, env in (("deepinfra:", "DEEPINFRA_API_KEY"), ("openrouter:", "OPENROUTER_API_KEY"),
                        ("anthropic:", "ANTHROPIC_API_KEY")):
        if any(m.startswith(prefix) for m in models) and not os.environ.get(env, "").strip()                 or os.environ.get(env, "").startswith("paste_your"):
            if any(m.startswith(prefix) for m in models):
                sys.exit(f"Set {env} in .env first")
    if a.preflight or not a.skip_preflight:
        print("preflight:")
        if not preflight(models):
            sys.exit("Fix the failing model IDs in MODELS (scripts/run_plan.py) and retry")
        if a.preflight:
            return 0

    # Phases run in order: a phase starts only when the previous one is done.
    status = plan_dir / "status.jsonl"
    for phase in phases:
        queue = [r for r in runs if r["phase"] == phase]
        todo, attempts = [], {}
        for r in queue:
            cfg = run_config(base, r)
            run_dir = ROOT / "runs" / r["name"]
            if is_complete(run_dir, cfg, r["arm"]):
                continue
            if run_dir.exists():  # unfinished: move aside, rerun replays from the cache
                dest = ROOT / "runs" / "_incomplete" / f"{r['name']}-{int(time.time())}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(run_dir), dest)
            todo.append((r, cfg))
        print(f"\nphase {phase}: {len(todo)} to run, {len(queue) - len(todo)} already done")
        active, used = [], {}
        while todo or active:
            # start what fits under the per-model and max-runs limits
            for item in list(todo):
                r, cfg = item
                need = slots(r, cfg)
                if len(active) >= a.max_runs or any(used.get(m, 0) + n > a.per_model for m, n in need.items()):
                    continue
                cfg_path = plan_dir / "configs" / f"{r['name']}.yaml"
                cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                log = open(plan_dir / "logs" / f"{r['name']}.log", "a")
                cmd = [sys.executable, str(ROOT / "run.py"), "--arm", r["arm"], "--config", str(cfg_path),
                       "--seed", str(r["seed"]), "--name", r["name"]]
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                active.append((proc, r, cfg, need, log, time.time()))
                for m, n in need.items():
                    used[m] = used.get(m, 0) + n
                todo.remove(item)
                print(f"  start {r['name']}")
            time.sleep(5)
            for entry in list(active):
                proc, r, cfg, need, log, t0 = entry
                if proc.poll() is None:
                    continue
                active.remove(entry)
                log.close()
                for m, n in need.items():
                    used[m] -= n
                ok = proc.returncode == 0 and is_complete(ROOT / "runs" / r["name"], cfg, r["arm"])
                mins = (time.time() - t0) / 60
                with open(status, "a") as f:
                    f.write(json.dumps({"name": r["name"], "ok": ok, "minutes": round(mins, 1), "time": time.time()}) + "\n")
                if ok:
                    print(f"  done  {r['name']}  ({mins:.1f} min)")
                    continue
                attempts[r["name"]] = attempts.get(r["name"], 0) + 1
                print(f"  FAIL  {r['name']}  (attempt {attempts[r['name']]}, see runs/_plan/logs/{r['name']}.log)")
                if attempts[r["name"]] <= a.retries:
                    d = ROOT / "runs" / r["name"]
                    if d.exists():
                        dest = ROOT / "runs" / "_incomplete" / f"{r['name']}-{int(time.time())}"
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(d), dest)
                    todo.append((r, cfg))

    done = sorted(p for p in (ROOT / "runs").glob(f"{prefix}[0-9]-*") if (p / "rounds.jsonl").exists())
    if done:
        subprocess.run([sys.executable, str(ROOT / "analyze.py"), *map(str, done)], cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
