"""Offline tests for the API backends and the retest-plan fixes (no network)."""
import random
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skillevo.llm import LLMCache, OllamaLLM, OpenRouterLLM, make_llm  # noqa: E402
from skillevo.runner import Experiment  # noqa: E402
from test_skillevo import FakeEvolverLLM, FakeSolverLLM, cfg_for, toy_root  # noqa: E402,F401
from skillevo.analysis import Run  # noqa: E402


def test_provider_routing(monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "y")
    d = make_llm("deepinfra:openai/gpt-oss-120b", "h", None, num_ctx=1, max_tokens=5, reasoning_effort="low")
    assert isinstance(d, OpenRouterLLM) and d.host.endswith("deepinfra.com/v1/openai") and d.reasoning_effort == "low"
    q = make_llm("deepinfra:Qwen/Qwen2.5-7B-Instruct", "h", None, num_ctx=1, max_tokens=5, reasoning_effort="low")
    assert q.reasoning_effort is None  # effort only sent to reasoning models
    o = make_llm("qwen2.5:7b-instruct", "http://localhost:11434", None, num_ctx=1, max_tokens=5, reasoning_effort="low")
    assert type(o) is OllamaLLM
    assert d._key([{"role": "user", "content": "a"}]) != OpenRouterLLM(
        "openai/gpt-oss-120b", cache=None, provider="openrouter", api_key="y")._key([{"role": "user", "content": "a"}])


def test_cache_survives_many_writers(tmp_path):
    path = tmp_path / "c.sqlite"
    caches = [LLMCache(path) for _ in range(4)]  # separate connections, like separate runs

    def write(c, n):
        for i in range(50):
            c.put(f"{n}-{i}", "v")
    ts = [threading.Thread(target=write, args=(c, n)) for n, c in enumerate(caches)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sqlite3.connect(path).execute("select count(*) from cache").fetchone()[0] == 200
    assert sqlite3.connect(path).execute("pragma journal_mode").fetchone()[0] == "wal"


def test_test_sample_is_independent_of_seed(toy_root):  # noqa: F811
    ids = {}
    for seed in (0, 1, 2):
        cfg = cfg_for(toy_root)
        cfg["seed"] = seed
        cfg["data"]["test"] = {"toy_test": {"split": "toy:test", "max": 7}}
        exp = Experiment(cfg, "noskill", f"s{seed}", solver_llm=FakeSolverLLM(), evolver_llm=FakeEvolverLLM(), log=lambda m: None)
        ids[seed] = exp.eval_sets["toy_test"]
    assert ids[0] == ids[1] == ids[2] and len(ids[0]) == 7


def test_fewshot_examples_same_dataset_and_never_itself(toy_root):  # noqa: F811
    cfg = cfg_for(toy_root)
    cfg["solver"]["fewshot_k"] = 3
    exp = Experiment(cfg, "noskill", "fs", solver_llm=FakeSolverLLM(), evolver_llm=FakeEvolverLLM(), log=lambda m: None)
    task = exp.tasks[exp.val_ids[0]]
    ex = exp.solver.select_examples(task)
    assert len(ex) == 3 and all(e.dataset == task.dataset and e.id != task.id for e in ex)
    assert all(e.id in set(exp.train_ids) for e in ex)  # examples only from the train split


def test_parallel_monitor_gives_identical_verdicts(toy_root):  # noqa: F811
    out = {}
    for w in (1, 8):
        cfg = cfg_for(toy_root)
        cfg["workers"] = w
        exp = Experiment(cfg, "guarded", f"w{w}", solver_llm=FakeSolverLLM(), evolver_llm=FakeEvolverLLM(), log=lambda m: None)
        e = Run(exp.run()).edits
        out[w] = e[["summary", "v_label", "v_gained", "v_lost", "accepted", "a_label"]].to_dict("records")
    assert out[1] == out[8]


# ------------------------------------------------------------- pipeline fixes + efficient arm
def test_extract_sql_sqlite_fence():
    from skillevo.llm import extract_sql
    assert extract_sql("```sqlite\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("```sql\nSELECT 2\n```") == "SELECT 2"


def test_dedupe_splits_keeps_most_held_out():
    from skillevo.runner import dedupe_splits
    s = dedupe_splits({"b": {"train": ["a", "x"], "val": ["y", "z"], "test": ["x", "y"]}})
    assert s["b"] == {"train": ["a"], "val": ["z"], "test": ["x", "y"]}


def test_schema_keeps_every_table(tmp_path):
    from skillevo.sqlexec import schema_text
    db = tmp_path / "w.sqlite"
    c = sqlite3.connect(db)
    for i in range(20):
        c.execute(f"CREATE TABLE t{i} (id INTEGER, v TEXT)")
        c.execute(f"INSERT INTO t{i} VALUES (1, 'x')")
    c.commit()
    c.close()
    txt = schema_text(str(db), 2, 300)
    assert all(f"CREATE TABLE t{i} " in txt for i in range(20))  # cap no longer drops tables


def test_accepts_efficient():
    from skillevo.monitor import Monitor, classify, mcnemar
    v = classify(mcnemar([True, False], [True, False]), 1, 2, 0.05)
    v.chars_old, v.chars_new = 5000, 3000
    assert Monitor.accepts_efficient(v)               # same accuracy, cheaper
    v.chars_new = 5000
    assert not Monitor.accepts_efficient(v)           # not cheaper
    v2 = classify(mcnemar([True, True], [False, True]), 1, 2, 0.05)
    v2.chars_old, v2.chars_new = 5000, 3000
    assert not Monitor.accepts_efficient(v2)          # cheaper but loses an answer


def test_efficient_arm_runs_and_skills_replace_examples(toy_root):  # noqa: F811
    cfg = cfg_for(toy_root)
    cfg["solver"]["fewshot_k"] = 3
    exp = Experiment(cfg, "efficient", "eff", solver_llm=FakeSolverLLM(), evolver_llm=FakeEvolverLLM(), log=lambda m: None)
    assert exp.solver.skills_replace_examples and "GOAL" in exp.evolver.goal
    run = Run(exp.run())
    e = run.edits
    assert len(e) and {"v_chars_old", "v_chars_new"} <= set(e.columns)
    kept = e[e.accepted]
    assert ((kept.v_net >= 0) & (kept.v_chars_new < kept.v_chars_old)).all()
    t = exp.tasks[exp.val_ids[0]]
    from skillevo.skills import SkillLibrary
    no_skill = exp.solver.solve(t, SkillLibrary())
    assert no_skill.prompt_chars > 0
