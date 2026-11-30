"""Turn finished plan runs into the tables the final report needs.

    python scripts/report_results.py --plan lite      # runs/l*-*  -> results/lite/*.csv + docs/RESULTS_LITE.md
    python scripts/report_results.py --plan full      # runs/p*-*  -> results/full/...

Reads only run logs (no API calls). Every number is computed from runs/<name>/*.jsonl.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skillevo.analysis import Run, forgetting, max_drawdown, monitor_audit  # noqa: E402

TESTS = ("bird_test", "spider_transfer")


def parse(name: str) -> dict:
    """l2-qwen7b-gptoss120b-guarded-s0 / l0-qwen7b-fewshot3 / l1-...-pilot"""
    head, rest = name.split("-", 1)
    phase = int(head[1:])
    solver, rest = rest.split("-", 1)
    if rest in ("noskill", "fewshot3"):
        return {"phase": phase, "solver": solver, "evolver": "-", "arm": rest, "seed": 0}
    parts = rest.split("-")
    if parts[-1] == "pilot":
        return {"phase": phase, "solver": solver, "evolver": parts[0], "arm": parts[1], "seed": None}
    return {"phase": phase, "solver": solver, "evolver": parts[0], "arm": "-".join(parts[1:-1]), "seed": int(parts[-1][1:])}


def final_outcomes(run: Run, split: str) -> dict[str, bool]:
    t = run.trajectories
    if t.empty:
        return {}
    t = t[t.phase == split]
    if t.empty:
        return {}
    last = t[t["round"] == t["round"].max()]
    return dict(zip(last.task_id, last.correct.astype(bool)))


def mcnemar(a: dict, b: dict) -> dict:
    ids = sorted(set(a) & set(b))
    gained = sum(1 for i in ids if not a[i] and b[i])
    lost = sum(1 for i in ids if a[i] and not b[i])
    p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
    return {"n": len(ids), "gained": gained, "lost": lost, "net": gained - lost, "p": p}


def run_row(run: Run, meta: dict) -> dict:
    r = {**meta, "run": run.name}
    rounds = run.rounds
    for split in ("val", *TESTS):
        out = final_outcomes(run, split)
        r[f"{split}_final"] = 100 * np.mean(list(out.values())) if out else np.nan
        start = run.trajectories
        if not start.empty:
            s0 = start[(start.phase == split) & (start["round"] == 0)]
            r[f"{split}_start"] = 100 * s0.correct.mean() if len(s0) else np.nan
    if "prompt_chars" in rounds:
        pc = rounds.prompt_chars.iloc[-1]
        r["prompt_tokens_val"] = pc.get("val", np.nan) / 4 if isinstance(pc, dict) else np.nan
    r["llm_calls"] = int(rounds.llm_calls.iloc[-1]) if "llm_calls" in rounds and len(rounds) else 0
    acc_val = [a.get("val", np.nan) for a in rounds.acc] if "acc" in rounds else []
    r["val_max_drawdown"] = 100 * max_drawdown(acc_val) if acc_val else np.nan
    if not run.trajectories.empty:
        f = forgetting(run.trajectories)
        r["forgotten_val"] = f["forgotten"]
        r["forgetting_rate"] = f["forgetting_rate"]
    r["rollbacks"] = int(rounds.rolled_back.sum()) if "rolled_back" in rounds else 0
    r["library_final"] = int(rounds.library_size.iloc[-1]) if "library_size" in rounds and len(rounds) else 0
    e = run.edits
    r["edits"] = len(e)
    if len(e):
        kept = e[e.accepted]
        r["kept"] = len(kept)
        for lbl in ("positive", "neutral", "negative", "inert"):
            r[f"v_{lbl}"] = int((e.v_label == lbl).sum())
        r["kept_neg_val"] = int((kept.v_label == "negative").sum())          # harmful by the monitor's own probe
        if "a_net" in e:
            r["kept_harmful_audit"] = int((kept.a_net < 0).sum())           # harmful on held-out BIRD test
            r["kept_helpful_audit"] = int((kept.a_net > 0).sum())
            r["audit_net_kept"] = int(kept.a_net.sum())
        if "v_chars_old" in e and len(kept):
            r["kept_token_change"] = float(((kept.v_chars_new - kept.v_chars_old) / 4).mean())
    else:
        r["kept"] = 0
    return r


def fmt(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def md_table(df: pd.DataFrame, nd=1) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=("lite", "full"), default="lite")
    a = ap.parse_args()
    prefix = "l" if a.plan == "lite" else "p"
    out_dir = ROOT / "results" / a.plan
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = {}
    for p in sorted((ROOT / "runs").glob(f"{prefix}[0-9]-*")):
        if (p / "rounds.jsonl").exists():
            meta = parse(p.name)
            if meta["seed"] is None:      # pilot: replayed inside phase 2, not reported separately
                continue
            run = Run(p)
            want = 0 if run.arm == "noskill" else run.config.get("rounds", 0)
            if run.rounds.empty or int(run.rounds["round"].max()) < want:
                print(f"  skip unfinished {p.name}")
                continue
            runs[p.name] = (run, meta)
    if not runs:
        sys.exit("no finished runs found")
    rows = pd.DataFrame([run_row(r, m) for r, m in runs.values()])
    rows.to_csv(out_dir / "runs.csv", index=False)

    # ---- 1. baselines (re-measured on the fixed pipeline, hosted models)
    base = rows[rows.arm.isin(["noskill", "fewshot3"])]
    bt = base.pivot_table(index="solver", columns="arm", values=["bird_test_final", "spider_transfer_final", "prompt_tokens_val"])
    bt.columns = [f"{v}:{k}" for v, k in bt.columns]
    bt = bt.reset_index()
    bt.to_csv(out_dir / "baselines.csv", index=False)

    # ---- 2. arms: mean over seeds
    evo = rows[~rows.arm.isin(["noskill", "fewshot3"])].copy()
    agg_cols = {"bird_test_final": "mean", "spider_transfer_final": "mean", "val_final": "mean",
                "edits": "sum", "kept": "sum", "kept_neg_val": "sum", "kept_harmful_audit": "sum",
                "kept_helpful_audit": "sum", "val_max_drawdown": "max", "forgetting_rate": "mean",
                "rollbacks": "sum", "library_final": "mean", "prompt_tokens_val": "mean", "seed": "count"}
    agg_cols = {k: v for k, v in agg_cols.items() if k in evo}
    arms = evo.groupby(["solver", "evolver", "arm"]).agg(agg_cols).rename(columns={"seed": "seeds"}).reset_index()
    sd = evo.groupby(["solver", "evolver", "arm"]).bird_test_final.std().reset_index(name="bird_test_sd")
    arms = arms.merge(sd, on=["solver", "evolver", "arm"])
    nos = base[base.arm == "noskill"].set_index("solver")
    fs = base[base.arm == "fewshot3"].set_index("solver")
    arms["bird_vs_noskill"] = arms.apply(lambda r: r.bird_test_final - nos.bird_test_final.get(r.solver, np.nan), axis=1)
    arms["bird_vs_fewshot3"] = arms.apply(lambda r: r.bird_test_final - fs.bird_test_final.get(r.solver, np.nan), axis=1)
    arms.to_csv(out_dir / "arms.csv", index=False)

    # ---- 3. paired tests on BIRD test (final round), per seed, then pooled over seeds
    tests = []
    by = {(m["solver"], m["evolver"], m["arm"], m["seed"]): r for r, m in runs.values()}
    nos_out = {m["solver"]: final_outcomes(r, "bird_test") for r, m in runs.values() if m["arm"] == "noskill"}
    fs_out = {m["solver"]: final_outcomes(r, "bird_test") for r, m in runs.values() if m["arm"] == "fewshot3"}
    for (s, ev, arm, seed), r in by.items():
        if arm in ("noskill", "fewshot3"):
            continue
        cur = final_outcomes(r, "bird_test")
        ref, ref_name = (fs_out, "fewshot3") if arm == "efficient" else (nos_out, "noskill")  # efficient starts from 3 examples
        if s in ref:
            tests.append({"solver": s, "evolver": ev, "comparison": f"{arm} vs {ref_name}", "seed": seed, **mcnemar(ref[s], cur)})
        if arm != "unguarded" and (s, ev, "unguarded", seed) in by:
            tests.append({"solver": s, "evolver": ev, "comparison": f"{arm} vs unguarded", "seed": seed,
                          **mcnemar(final_outcomes(by[(s, ev, "unguarded", seed)], "bird_test"), cur)})
    tests = pd.DataFrame(tests)
    if len(tests):
        pooled = tests.groupby(["solver", "evolver", "comparison"]).agg(
            seeds=("seed", "count"), gained=("gained", "sum"), lost=("lost", "sum")).reset_index()
        pooled["net"] = pooled.gained - pooled.lost
        pooled["p_pooled"] = [binomtest(g, g + l, 0.5).pvalue if g + l else 1.0 for g, l in zip(pooled.gained, pooled.lost)]
        tests.to_csv(out_dir / "paired_tests_per_seed.csv", index=False)
        pooled.to_csv(out_dir / "paired_tests.csv", index=False)
    else:
        pooled = pd.DataFrame()

    # ---- 4. monitor reliability: validation verdict vs held-out audit, pooled over edits
    rel = []
    all_edits = []
    for r, m in runs.values():
        if len(r.edits) and "a_label" in r.edits:
            e = r.edits.assign(solver=m["solver"], evolver=m["evolver"], arm=m["arm"], seed=m["seed"])
            all_edits.append(e)
    if all_edits:
        E = pd.concat(all_edits, ignore_index=True)
        E.to_csv(out_dir / "edits.csv", index=False)
        rel.append({"group": "all edits", **monitor_audit(E)})
        for arm, g in E.groupby("arm"):
            rel.append({"group": f"arm={arm}", **monitor_audit(g)})
        for (s, ev), g in E.groupby(["solver", "evolver"]):
            rel.append({"group": f"{s} / evolver {ev}", **monitor_audit(g)})
        conf = pd.crosstab(E.v_label, E.a_label)
        conf.to_csv(out_dir / "verdict_vs_audit.csv")
    else:
        conf = pd.DataFrame()
    rel = pd.DataFrame(rel)
    rel.to_csv(out_dir / "monitor_reliability.csv", index=False)

    # ---- markdown handoff
    md = [f"# SkillEvo results ({a.plan} plan)\n",
          "Generated by `scripts/report_results.py` from the run logs; CSVs in `results/" + a.plan + "/`.",
          "Accuracy is execution accuracy (%) on the final round. BIRD test = 154 questions, Spider = seeded 200.",
          "All solvers run on DeepInfra (hosted, 8/16-bit), temperature 0, fixed pipeline (see docs/RETEST_PLAN.md).\n",
          "## 1. Baselines (no skills; and 3 retrieved examples)\n", md_table(bt), "",
          "## 2. Evolution arms (mean over seeds)\n",
          "`kept_neg_val` = kept edits the monitor itself labelled negative; `kept_harmful_audit` / `kept_helpful_audit` = kept edits "
          "that lost / gained answers on held-out BIRD test. `prompt_tokens_val` ≈ solver prompt tokens per validation question.\n",
          md_table(arms), "",
          "## 3. Paired tests on BIRD test (McNemar, pooled over seeds)\n", md_table(pooled, 3) if len(pooled) else "(none)", "",
          "## 4. Monitor reliability (validation verdict vs held-out audit; inert edits excluded)\n",
          md_table(rel, 3) if len(rel) else "(no audited edits)", "",
          "Verdict (rows) vs audit label (columns):\n", md_table(conf.reset_index().rename(columns={"v_label": "verdict \\ audit"}), 0) if len(conf) else "(none)", ""]
    doc = ROOT / "docs" / f"RESULTS_{a.plan.upper()}.md"
    doc.write_text("\n".join(md), encoding="utf-8")
    print(f"{len(runs)} runs -> {out_dir} and {doc.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
