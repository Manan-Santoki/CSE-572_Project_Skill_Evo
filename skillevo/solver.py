"""The task agent: question + schema + retrieved skills -> SQL, with one repair turn."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .llm import extract_sql
from .retrieval import retrieve, task_query
from .skills import Skill, SkillLibrary
from .sqlexec import is_correct, schema_text

SYSTEM = (
    "You are an expert SQLite analyst. Write ONE SQLite query that answers the question. "
    "Return only the query inside a ```sql code block."
)


@dataclass
class Trajectory:
    task_id: str
    skills: list[str]            # version keys of skills in context
    sql: str
    correct: bool
    error: str | None
    n_rows: int
    repaired: bool = False
    first_sql: str | None = None
    first_error: str | None = None
    extra: dict = field(default_factory=dict)
    prompt_chars: int = 0        # characters sent to the solver (all turns); ~4 chars per token

    def to_dict(self):
        return asdict(self)


def build_prompt(task, skills: list[Skill], schema: str, examples=None) -> list[dict]:
    parts = [f"Database schema:\n{schema}"]
    if examples:
        shots = "\n\n".join(f"Question: {e.question}\n" + (f"External knowledge: {e.evidence}\n" if e.evidence else "")
                             + f"```sql\n{e.gold_sql}\n```" for e in examples)
        parts.append("Solved examples from other questions (follow their style):\n" + shots)
    if skills:
        guide = "\n\n".join(s.text() for s in skills)
        parts.append("Skills that may help (follow them when relevant):\n" + guide)
    if task.evidence:
        parts.append(f"External knowledge: {task.evidence}")
    parts.append(f"Question: {task.question}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


class Solver:
    def __init__(self, llm, top_k: int = 3, min_score: float = 0.5, repair: bool = True,
                 sql_timeout: float = 30.0, schema_rows: int = 2):
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.repair = repair
        self.sql_timeout = sql_timeout
        self.schema_rows = schema_rows
        self.examples, self.fewshot_k = [], 0
        # efficient arm: when any skill is retrieved for a question, the skills replace the
        # solved examples in the prompt, so a good short skill makes the prompt cheaper
        self.skills_replace_examples = False

    def set_examples(self, pool, k: int = 3):
        """Few-shot baseline: pick k solved training questions (same dataset) by keyword overlap."""
        from .retrieval import tokenize
        self.examples, self.fewshot_k = list(pool), k
        self._ex_toks = [set(tokenize(f"{e.question} {e.evidence}")) for e in self.examples]

    def select_examples(self, task):
        if not self.fewshot_k:
            return []
        from .retrieval import tokenize
        q = set(tokenize(f"{task.question} {task.evidence}"))
        cand = [(len(q & toks), e.id, e) for e, toks in zip(self.examples, self._ex_toks)
                if e.dataset == task.dataset and e.id != task.id]
        cand.sort(key=lambda x: (-x[0], x[1]))
        return [e for _, _, e in cand[: self.fewshot_k]]

    def select_skills(self, task, library: SkillLibrary) -> list[Skill]:
        return retrieve(library.active(), task_query(task), self.top_k, self.min_score)

    def solve(self, task, library: SkillLibrary | None = None, skills: list[Skill] | None = None) -> Trajectory:
        if skills is None:
            skills = self.select_skills(task, library) if library is not None else []
        schema = schema_text(task.db_path, self.schema_rows)
        examples = [] if (self.skills_replace_examples and skills) else self.select_examples(task)
        msgs = build_prompt(task, skills, schema, examples)
        chars = sum(len(m["content"]) for m in msgs)
        reply = self.llm.chat(msgs)
        sql = extract_sql(reply)
        ok, err, n = is_correct(task.db_path, sql, task.gold_sql, self.sql_timeout)
        traj = Trajectory(task.id, [s.key for s in skills], sql, ok, err, n, prompt_chars=chars)
        if self.repair and err:
            # Execution feedback only (no gold), as a deployed agent would see.
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": f"That query failed with: {err}\nFix it. Return only the corrected ```sql block."}]
            chars += sum(len(m["content"]) for m in msgs)
            sql2 = extract_sql(self.llm.chat(msgs))
            ok2, err2, n2 = is_correct(task.db_path, sql2, task.gold_sql, self.sql_timeout)
            traj = Trajectory(task.id, traj.skills, sql2, ok2, err2, n2, True, sql, err, prompt_chars=chars)
        return traj
