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
