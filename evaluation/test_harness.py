"""Offline self-test of the harness: scoring, REPL, ReAct loop, query-expansion fallback, and a full
run + resume + report with a fake LLM and a fake embedder (no API key, no model downloads).

    python evaluation/test_harness.py
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import make_titanic_questions as mq  # noqa: E402
import methods  # noqa: E402
import run_eval  # noqa: E402
import scoring  # noqa: E402
import tablerag as tr  # noqa: E402


# ----------------------------------------------------------------------------- fakes


class ScriptedLLM(tr.LLMBase):
    """Returns the scripted replies in order (the last one repeats)."""

    def __init__(self, replies):
        super().__init__()
        self.replies, self.i, self.prompts = list(replies), 0, []

    def chat(self, messages, stop=None):
        self.prompts.append(messages)
        reply = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        self.usage.calls += 1
        self.usage.prompt_tokens += 10
        self.usage.completion_tokens += 5
        if isinstance(reply, Exception):
            raise reply
        return reply


class RoutingLLM(tr.LLMBase):
    """Answers each kind of prompt the way a cooperative model would."""

    def chat(self, messages, stop=None):
        text = messages[-1]["content"]
        self.usage.calls += 1
        self.usage.prompt_tokens += len(text) // 4
        self.usage.completion_tokens += 10
        if "suggest some column names" in text:
            return '```json\n["name", "survived"]\n```'
        if "extract some keywords" in text:
            return '["Montreal"]'
        if "Retrieved rows:" in text:
            return "The rows suggest 3.\nFinal Answer: 3"
        if "Observation:" in text.split("Begin!")[-1]:
            return "Thought: I have it.\nFinal Answer: " + text.split("Observation:")[-1].strip().split()[0]
        return "Thought: count the rows.\nAction: len(df)"


class FakeEmbedder:
    cache_id = "fake"

    def _vec(self, text):
        v = np.zeros(128, dtype=np.float32)
        t = text.lower()
        for i in range(len(t) - 2):
            v[int(hashlib.md5(t[i:i + 3].encode()).hexdigest(), 16) % 128] += 1
        return v / (np.linalg.norm(v) or 1)

    def encode_documents(self, texts, batch_size=32, show_progress_bar=False):
        return np.stack([self._vec(t) for t in texts])

    encode_queries = encode_documents


def synthetic_titanic(n=300):
    rng = np.random.default_rng(1)
    names = [f"Surname{i}, Mr. First{i}" for i in range(n)]
    names[5], names[6] = "Allison, Master. Hudson", "Allison, Miss. Helen"
    return pd.DataFrame({
        "pclass": rng.integers(1, 4, n), "survived": rng.integers(0, 2, n), "name": names,
        "sex": rng.choice(["male", "female"], n),
        "age": np.where(rng.random(n) < .2, np.nan, np.round(rng.uniform(1, 79, n), 1)),
        "sibsp": rng.integers(0, 4, n), "parch": rng.integers(0, 3, n),
        "ticket": [f"T{i % 150}" for i in range(n)], "fare": np.round(rng.uniform(5, 300, n), 2),
        "cabin": np.where(rng.random(n) < .7, None, [f"C{i % 40}" for i in range(n)]),
        "embarked": rng.choice(["S", "C", "Q"], n, p=[.7, .2, .1]),
        "boat": np.where(rng.random(n) < .6, None, rng.choice(["13", "C", "4"], n)),
        "body": np.where(rng.random(n) < .9, np.nan, 1.0),
        "home.dest": np.where(rng.random(n) < .4, None, rng.choice(["New York, NY", "Montreal, PQ", "London"], n)),
    })


# ----------------------------------------------------------------------------- tests


def test_scoring():
    s = scoring
    assert s.is_correct("500", 500, "number")
    assert s.is_correct("500 passengers", 500, "number")
    assert s.is_correct("1,309", 1309, "number")
    assert s.is_correct("72.7%", 72.7, "number", 1)
    assert s.is_correct("29.881", 29.88, "number", 2)  # rounded to the stated decimals
    assert s.is_correct("28", 28.0, "number")
    assert not s.is_correct("29.89", 29.88, "number", 2)
    assert not s.is_correct("1 or 2", 1, "number")  # two numbers: not a single answer
    assert s.is_correct("512.3292", 512.3292, "number")
    assert s.is_correct("Yes, she did.", "Yes", "boolean") and not s.is_correct("No", "Yes", "boolean")
    assert not s.is_correct("Maybe", "Yes", "boolean")
    assert s.is_correct("'S'", "S", "category") and s.is_correct(" c23  c25 c27.", "C23 C25 C27", "category")
    assert s.is_correct("Dean, Miss. Elizabeth Gladys 'Millvina'", "Dean, Miss. Elizabeth Gladys 'Millvina'", "category")
    assert s.is_correct("S and C", ["C", "S"], "list") and s.is_correct("c, s", ["C", "S"], "list")
    assert not s.is_correct("C", ["C", "S"], "list")
    assert not s.is_correct(None, 1, "number")
    assert s.majority_vote(["3", "4", "3"], "number", 0) == s.canonical("3", "number", 0)
    assert s.majority_vote([None, "x"], "number") is None


def test_repl():
    repl = tr.PythonREPL(pd.DataFrame({"a": [1, 2, 3], "name": ["x" * 80] * 3}))
    assert tr.run_action(repl, "df['a'].sum()") == "6"
    assert tr.run_action(repl, "df['b'] = df['a'] * 2") == "success!"
    assert tr.run_action(repl, "df['b'].tolist()") == "[2, 4, 6]"
    assert tr.run_action(repl, "print('hi')") == "hi"
    assert "x" * 80 in tr.run_action(repl, "df[['name']].head(1)")  # no '...' truncation of cells
    assert tr.run_action(repl, "df['zzz']").startswith("KeyError")
    assert tr.run_action(repl, "exit()") == "SystemExit: exit() is not available here"
    assert tr.run_action(repl, "1 +") .startswith("SyntaxError")
    assert "truncated" in tr.run_action(repl, "'a' * 10000")
    # the next question gets a fresh copy of the table
    assert "b" not in tr.PythonREPL(pd.DataFrame({"a": [1]})).globals["df"].columns


def test_solver():
    table = pd.DataFrame({"a": [1, 2, 3]})
    args = ("q?", "d", "intro", "evidence", table)
    # format error is fed back, then the loop recovers
    llm = ScriptedLLM(["I am not sure.", "Thought: x\nAction: df['a'].sum()", "Thought: y\nFinal Answer: 6"])
    result = tr.run_react(llm, *args)
    assert (result.answer, result.status, result.steps) == ("6", "ok", 3)
    assert "Invalid format" in llm.prompts[1][0]["content"] and "Observation: 6" in llm.prompts[2][0]["content"]
    # a model that writes its own Observation is cut off at it
    llm = ScriptedLLM(["Thought: x\nAction: len(df)\nObservation: 99\nFinal Answer: 99", "Final Answer: 3"])
    result = tr.run_react(llm, *args)
    assert result.answer == "3" and result.steps == 2
    # step limit is a status, not an exception
    result = tr.run_react(ScriptedLLM(["Thought: x\nAction: len(df)"]), *args, max_steps=3)
    assert (result.answer, result.status, result.steps) == (None, "step_limit", 3)


def test_expansion():
    good = ScriptedLLM(['["name"]', '["Montreal"]'])
    exp = tr.expand_queries("q", "d", good)
    assert (exp.schema_queries, exp.cell_queries, exp.notes) == (["name"], ["Montreal"], [])
    # a malformed reply is retried with a correction
    retry = ScriptedLLM(["not json", '["name"]', '["Montreal"]'])
    exp = tr.expand_queries("q", "d", retry)
    assert exp.schema_queries == ["name"] and "valid JSON list" in retry.prompts[1][-1]["content"]
    # persistent failure falls back to the question and never raises
    bad = ScriptedLLM(["```json\n[", RuntimeError("empty")])
    exp = tr.expand_queries("the question", "d", bad)
    assert exp.schema_queries == exp.cell_queries == ["the question"] and len(exp.notes) >= 2


def test_end_to_end():
    table = synthetic_titanic()
    questions = [q for q in mq.build(mq.normalize(table)).items]
    questions = [q for q in questions if q["qtype"] in ("count", "boolean", "cell_match")][:6]
    llm = RoutingLLM()
    ctx = tr.TableContext(table, "Titanic", llm, FakeEmbedder, cache_dir=Path(tempfile.mkdtemp()))

    # the exact pipeline pieces the methods rely on
    assert ctx.typed["survived"].dtype.kind == "i" and "survived" not in tr.categorical_columns(ctx.typed)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        lines = []
        run_eval.run_with(ctx, questions, methods.METHOD_NAMES, out, runs=1, log=lines.append)
        for name in methods.METHOD_NAMES:
            records = run_eval.read_results(out / f"{name}.jsonl")
            assert len(records) == len(questions), name
            assert all(r["status"] == "ok" for r in records), (name, [r["status"] for r in records])
            assert all(r["usage"]["calls"] >= 1 for r in records)
        tr_rec = run_eval.read_results(out / "tablerag.jsonl")[0]
        assert tr_rec["retrieved_columns"] and tr_rec["retrieved_cells"] and tr_rec["steps"] == 2
        assert run_eval.read_results(out / "readschema.jsonl")[0]["retrieved_cells"] == []

        # resuming does nothing when everything is done, and retries only errors
        before = len(lines)
        run_eval.run_with(ctx, questions, ["readschema"], out, runs=1, log=lines.append)
        assert not any("readschema" in l and "[run" in l for l in lines[before:])

        path = out / "readschema.jsonl"
        kept = run_eval.read_results(path)
        kept[0]["status"], kept[0]["answer"], kept[0]["error"] = "error", None, "boom"
        path.write_text("".join(json.dumps(r) + "\n" for r in kept))
        run_eval.run_with(ctx, questions, ["readschema"], out, runs=1, log=lines.append)
        final = run_eval.latest_records(path)
        assert len(final) == len(questions) and all(r["status"] == "ok" for r in final)

        gold = {q["id"]: q for q in questions}
        report = run_eval.build_report(out, gold)
        for heading in ("## Overall", "## Accuracy by question type", "## Retrieval quality"):
            assert heading in report
        for name in methods.METHOD_NAMES:
            assert name in report
        print(report)


def test_prompt_variants():
    ctx = tr.TableContext(synthetic_titanic(50), "Titanic", RoutingLLM(), FakeEmbedder, cache_dir=Path(tempfile.mkdtemp()))
    plain = methods.ReadSchema(ctx)._evidence
    rich = methods.ReadSchema(ctx, profile=True)._evidence
    assert '"dtype": "int64"' in plain and "min" not in plain and "cell_examples" not in plain
    assert '"min"' in rich and "cell_examples" in rich


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
