"""Run methods over a question set, then report.

Run (from the project folder):
    python evaluation/run_eval.py run --table titanic.parquet \
        --questions evaluation/data/titanic_questions.jsonl --out evaluation/results/titanic
    python evaluation/run_eval.py report --out evaluation/results/titanic

`run` is resumable: it appends one JSON line per (method, question, run) to <out>/<method>.jsonl and skips
what is already there. Records that ended in status "error" (API failures) are retried on the next run.
Results store raw answers only; scoring happens in `report`, so scoring rules can change without re-running.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# Find tablerag.py, methods.py and scoring.py whether they sit next to this file or in the project root.
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import scoring
import tablerag as tr
from methods import METHOD_NAMES, make_method

DEFAULT_DESCRIPTION = "The original Titanic dataset, describing the survival status of individual passengers on the Titanic"


# ----------------------------------------------------------------------------- loading


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Table not found: {p}. Run the notebook once to create titanic.parquet, or pass --table.")
    return pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------- run


def cmd_run(args) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    questions = load_questions(args.questions)
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        raise SystemExit("No questions selected.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps({
        "questions": str(Path(args.questions).resolve()), "table": str(Path(args.table).resolve()),
        "model": args.model, "temperature": args.temperature, "embedding": args.embedding,
        "runs": args.runs, "rag_k": args.rag_k, "max_steps": args.max_steps,
    }, indent=2))

    llm = tr.OpenRouterLLM(args.model, temperature=args.temperature)
    ctx = tr.TableContext(
        load_table(args.table), args.description, llm,
        lambda: tr.Embedder(tr.EMBEDDING_CONFIGS[args.embedding]),
        cache_dir=Path(args.cache_dir),
    )
    run_with(ctx, questions, args.methods, out, runs=args.runs, max_steps=args.max_steps, rag_k=args.rag_k)
    print(f"\nDone. Now: python evaluation/run_eval.py report --out {out}")


def run_with(ctx, questions, method_names, out: Path, *, runs=1, max_steps=10, rag_k=20, log=print) -> None:
    methods = {}
    for name in method_names:
        method = make_method(name, ctx, max_steps=max_steps, rag_k=rag_k)
        log(f"Preparing {name} ...")
        method.prepare()
        methods[method.name] = method

    done = {
        name: {(r["id"], r["run"]) for r in read_results(out / f"{name}.jsonl") if r["status"] != "error"}
        for name in methods
    }
    files = {name: open(out / f"{name}.jsonl", "a", encoding="utf-8") for name in methods}
    try:
        for run in range(1, runs + 1):
            for n, q in enumerate(questions, 1):
                for name, method in methods.items():
                    if (q["id"], run) in done[name]:
                        continue
                    result = method.answer(q["question"])
                    record = {"id": q["id"], "method": name, "run": run, **vars(result)}
                    files[name].write(json.dumps(record, ensure_ascii=False) + "\n")
                    files[name].flush()
                    log(f"[run {run}] {q['id']} ({n}/{len(questions)}) {name:<19} {result.status:<10} "
                        f"{str(result.answer)[:40]!r}")
    finally:
        for f in files.values():
            f.close()


# ----------------------------------------------------------------------------- report


def latest_records(path: Path) -> list[dict]:
    """One record per (id, run): the last one written, so retried errors replace the failed attempt."""
    latest = {}
    for r in read_results(path):
        latest[(r["id"], r["run"])] = r
    return list(latest.values())


def _cell_recall(gold_cells, retrieved) -> float | None:
    if not gold_cells or retrieved is None:
        return None
    hits = sum(
        any(rc == gc and gv.casefold() in rv.casefold() for rc, rv in retrieved) for gc, gv in gold_cells
    )
    return hits / len(gold_cells)


def score_records(out: Path, questions: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for path in sorted(out.glob("*.jsonl")):
        for r in latest_records(path):
            q = questions.get(r["id"])
            if q is None:
                continue
            ok = r["status"] == "ok"
            gold_cols = set(q["gold_columns"])
            got_cols = set(r["retrieved_columns"]) if r.get("retrieved_columns") is not None else None
            rows.append({
                "method": r["method"], "id": r["id"], "run": r["run"], "status": r["status"],
                "qtype": q["qtype"], "cells": q["needs_cell_retrieval"],
                "answer": r["answer"],
                "correct": ok and scoring.is_correct(r["answer"], q["answer"], q["answer_type"], q["decimals"]),
                "steps": r["steps"], "calls": r["usage"].get("calls", 0),
                "prompt_tokens": r["usage"].get("prompt_tokens", 0),
                "completion_tokens": r["usage"].get("completion_tokens", 0), "seconds": r["seconds"],
                "col_recall": len(gold_cols & got_cols) / len(gold_cols) if got_cols is not None and gold_cols else None,
                "col_precision": len(gold_cols & got_cols) / len(got_cols) if got_cols else None,
                "cell_recall": _cell_recall(q["gold_cells"], r.get("retrieved_cells")),
                "fallback": any("fell back" in n for n in r.get("notes", [])),
            })
    return pd.DataFrame(rows)


def _pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.1f}%"


def _md(frame: pd.DataFrame) -> str:
    cols = [frame.index.name or ""] + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for index, row in frame.iterrows():
        lines.append("| " + " | ".join([str(index)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def build_report(out: Path, questions: dict[str, dict]) -> str:
    scored = score_records(out, questions)
    if scored.empty:
        return "No results found."

    # majority vote across runs, per method and question
    voted = []
    for (method, qid), group in scored.groupby(["method", "id"]):
        q = questions[qid]
        gold = scoring.canonical(q["answer"], q["answer_type"], q["decimals"])
        winner = scoring.majority_vote(group.sort_values("run")["answer"].where(group["status"] == "ok").tolist(),
                                       q["answer_type"], q["decimals"])
        voted.append({"method": method, "id": qid, "qtype": q["qtype"], "cells": q["needs_cell_retrieval"],
                      "correct": winner is not None and winner == gold})
    voted = pd.DataFrame(voted)
    runs = scored["run"].nunique()

    parts = [f"# Evaluation report\n\nQuestions: {len(questions)} · runs per question: {runs}\n"]

    overall = scored.groupby("method").agg(
        n=("id", "nunique"), accuracy=("correct", "mean"), failed=("status", lambda s: (s != "ok").mean()),
        steps=("steps", "mean"), calls=("calls", "mean"), prompt=("prompt_tokens", "mean"),
        completion=("completion_tokens", "mean"), seconds=("seconds", "mean"),
    )
    overall["majority-vote"] = voted.groupby("method")["correct"].mean()
    table = pd.DataFrame({
        "questions": overall["n"], "accuracy": overall["accuracy"].map(_pct),
        "majority vote": overall["majority-vote"].map(_pct), "failed": overall["failed"].map(_pct),
        "LLM calls/q": overall["calls"].round(1), "prompt tokens/q": overall["prompt"].round(0).astype(int),
        "output tokens/q": overall["completion"].round(0).astype(int), "seconds/q": overall["seconds"].round(1),
    })
    table.index.name = "method"
    parts.append("## Overall\n\n" + _md(table))
    parts.append("\n`accuracy` is the mean over all runs; `failed` counts errors, step limits and missing answers "
                 "(all scored wrong).\n")
    if overall["n"].nunique() > 1:
        parts.append("**Warning: methods have different numbers of answered questions; finish the run before comparing.**\n")

    by_type = scored.pivot_table(index="qtype", columns="method", values="correct", aggfunc="mean")
    counts = scored.groupby("qtype")["id"].nunique()
    by_type.insert(0, "questions", counts)
    parts.append("## Accuracy by question type\n\n" + _md(by_type.apply(
        lambda col: col if col.name == "questions" else col.map(_pct))))

    needs = scored.pivot_table(index="cells", columns="method", values="correct", aggfunc="mean")
    needs.index = ["names a specific cell value" if v else "no specific cell value" for v in needs.index]
    parts.append("## Accuracy: questions that name a specific cell value\n\n" + _md(needs.map(_pct)))

    retrieval = scored.groupby("method").agg(
        col_recall=("col_recall", "mean"), col_precision=("col_precision", "mean"), cell_recall=("cell_recall", "mean"))
    parts.append("## Retrieval quality\n\n" + _md(retrieval.map(_pct)))
    parts.append("\nColumn recall/precision compare retrieved columns with the columns the question needs. "
                 "Cell recall is the share of named cell values present in the evidence (ReadSchema has none; "
                 "text RAG counts cells of the retrieved rows).\n")

    status = scored.groupby("method")["status"].agg(lambda s: dict(Counter(s)))
    parts.append("## Run statuses\n\n" + "\n".join(f"- {m}: {d}" for m, d in status.items()))
    fallbacks = scored[scored["method"] == "tablerag"]["fallback"].sum() if "tablerag" in set(scored["method"]) else 0
    if fallbacks:
        parts.append(f"\nTableRAG query expansion fell back to the raw question in {int(fallbacks)} runs.")
    return "\n\n".join(parts) + "\n"


def cmd_report(args) -> None:
    out = Path(args.out)
    config_path = out / "run_config.json"
    questions_path = args.questions or (json.loads(config_path.read_text())["questions"] if config_path.exists() else None)
    if not questions_path:
        raise SystemExit("Pass --questions (no run_config.json found).")
    questions = {q["id"]: q for q in load_questions(questions_path)}

    report = build_report(out, questions)
    (out / "report.md").write_text(report, encoding="utf-8")
    scored = score_records(out, questions)
    if not scored.empty:
        wide = scored.pivot_table(index="id", columns="method", values="correct", aggfunc="mean")
        wide.insert(0, "question", [questions[i]["question"] for i in wide.index])
        wide.insert(1, "gold", [questions[i]["answer"] for i in wide.index])
        wide.to_csv(out / "per_question.csv")
    print(report)
    print(f"Saved {out / 'report.md'} and {out / 'per_question.csv'}")


# ----------------------------------------------------------------------------- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="answer the questions with each method")
    run.add_argument("--table", default="titanic.parquet")
    run.add_argument("--questions", default="evaluation/data/titanic_questions.jsonl")
    run.add_argument("--out", default="evaluation/results/titanic")
    run.add_argument("--methods", nargs="+", default=METHOD_NAMES, choices=METHOD_NAMES)
    run.add_argument("--runs", type=int, default=1, help="answers per question per method (majority vote in the report)")
    run.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    run.add_argument("--ids", nargs="+", help="only these question ids")
    run.add_argument("--model", default="google/gemma-4-31b-it")
    run.add_argument("--temperature", type=float, default=0.0, help="use > 0 with --runs > 1, or runs repeat each other")
    run.add_argument("--embedding", default="qwen3-0.6b", choices=list(tr.EMBEDDING_CONFIGS))
    run.add_argument("--cache-dir", default=str(tr.EMBEDDING_CACHE_DIR))
    run.add_argument("--rag-k", type=int, default=20, help="rows retrieved by the text RAG baseline")
    run.add_argument("--max-steps", type=int, default=10)
    run.add_argument("--description", default=DEFAULT_DESCRIPTION)
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="score the stored answers and write report.md")
    report.add_argument("--out", default="evaluation/results/titanic")
    report.add_argument("--questions")
    report.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())