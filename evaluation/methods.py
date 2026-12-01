"""The methods being compared. Every method answers a question about the same table.

    tablerag            query expansion -> schema + cell retrieval -> ReAct solver with code execution
    readschema          column names and dtypes only (the paper's ReadSchema) -> same solver
    readschema-profile  full schema profile (dtype, min/max, example values) for every column -> same solver
    textrag             classic text RAG: one text chunk per row, top-k rows by similarity to the question,
                        one LLM call, no code execution
"""

import re
import time
from dataclasses import dataclass, field

import pandas as pd
import tablerag as tr


@dataclass
class MethodResult:
    answer: str | None
    status: str  # ok | step_limit | no_answer | error
    steps: int = 0
    retrieved_columns: list[str] | None = None  # None: the method has no notion of columns
    retrieved_cells: list[list[str]] | None = None  # [[column, value], ...]
    notes: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    error: str | None = None
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0


class Method:
    name = "base"

    def __init__(self, ctx: tr.TableContext):
        self.ctx = ctx

    def prepare(self) -> None:
        """Build anything that depends only on the table (indexes). Called once."""

    def solve(self, question: str) -> MethodResult:
        raise NotImplementedError

    def answer(self, question: str) -> MethodResult:
        """solve() plus timing, token usage, and turning any exception into status "error"."""
        before = self.ctx.llm.usage.snapshot()
        start = time.perf_counter()
        try:
            result = self.solve(question)
        except Exception as exc:
            result = MethodResult(None, "error", error=f"{type(exc).__name__}: {exc}")
        result.seconds = round(time.perf_counter() - start, 3)
        after = self.ctx.llm.usage.snapshot()
        result.usage = {key: after[key] - before[key] for key in after}
        return result


class TableRAG(Method):
    name = "tablerag"

    def __init__(self, ctx, max_steps: int = 10):
        super().__init__(ctx)
        self.max_steps = max_steps

    def prepare(self):
        _ = self.ctx.schema_index, self.ctx.cell_index

    def solve(self, question):
        ctx = self.ctx
        expansion = tr.expand_queries(question, ctx.description, ctx.llm)

        schema_hits = tr.merge_retrieval_results(ctx.schema_index.search(expansion.schema_queries, ctx.k))
        columns = [name for name, _ in schema_hits]
        cell_hits = tr.merge_retrieval_results(ctx.cell_index.search(expansion.cell_queries, ctx.k))
        cells = [candidate for candidate, _ in cell_hits]

        intro, evidence = tr.retrieved_evidence(
            [ctx.schema_metadata[c] for c in columns], expansion.cell_queries, cells
        )
        solved = tr.run_react(ctx.llm, question, ctx.description, intro, evidence, ctx.typed,
                              max_steps=self.max_steps)
        return MethodResult(
            solved.answer, solved.status, solved.steps,
            retrieved_columns=columns,
            retrieved_cells=[list(c.partition(" = ")[::2]) for c in cells],
            notes=expansion.notes, trace=solved.trace,
        )


class ReadSchema(Method):
    """Column names and dtypes only. With profile=True: the full TableRAG profile for every column."""

    def __init__(self, ctx, profile: bool = False, max_steps: int = 10):
        super().__init__(ctx)
        self.profile = profile
        self.max_steps = max_steps
        self.name = "readschema-profile" if profile else "readschema"
        if profile:
            records = list(ctx.schema_metadata.values())
        else:
            records = [{"column_name": c, "dtype": r["dtype"]} for c, r in ctx.schema_metadata.items()]
        self._intro, self._evidence = tr.schema_evidence(records)

    def solve(self, question):
        ctx = self.ctx
        solved = tr.run_react(ctx.llm, question, ctx.description, self._intro, self._evidence, ctx.typed,
                              max_steps=self.max_steps)
        return MethodResult(solved.answer, solved.status, solved.steps,
                            retrieved_columns=list(ctx.schema_metadata), retrieved_cells=[], trace=solved.trace)


def row_to_text(row: pd.Series) -> str:
    return " | ".join(f"{column}: {value}" for column, value in row.items() if pd.notna(value))


_RAG_PROMPT = """You are answering a question about a table. You cannot see the whole table: below are the rows \
that were retrieved as most similar to the question, most similar first. Answer using only these rows.

Retrieved rows:
{rows}

Question: {question}

Reason briefly, then give the answer on the last line in the form "Final Answer: <answer>"."""


class TextRAG(Method):
    """Classic text RAG over the table: each row is one chunk, the top-k chunks go into one prompt."""

    name = "textrag"

    def __init__(self, ctx, rag_k: int = 20):
        super().__init__(ctx)
        self.rag_k = rag_k

    def prepare(self):
        typed = self.ctx.typed
        self.row_texts = [row_to_text(row) for _, row in typed.iterrows()]
        self.row_index = tr.EmbeddingIndex(self.row_texts, "rows", self.ctx.embedder, self.ctx.cache_dir)
        self.text_columns = tr.categorical_columns(typed)

    def solve(self, question):
        hits = self.row_index.search_ids([question], self.rag_k)[question]
        rows = "\n".join(f"{n}. {self.row_texts[i]}" for n, (i, _) in enumerate(hits, 1))
        raw = self.ctx.llm.chat([{"role": "user", "content": _RAG_PROMPT.format(rows=rows, question=question)}])

        cells = []
        for i, _ in hits:
            row = self.ctx.typed.iloc[i]
            cells += [[c, str(row[c])] for c in self.text_columns if pd.notna(row[c])]

        found = re.findall(r"(?m)^\W*Final Answer:\s*(.+)$", raw)
        if not found:
            return MethodResult(None, "no_answer", 1, retrieved_cells=cells, notes=[raw[-300:]])
        return MethodResult(found[-1].strip(), "ok", 1, retrieved_cells=cells)


METHOD_NAMES = ["tablerag", "readschema", "readschema-profile", "textrag"]


def make_method(name: str, ctx: tr.TableContext, *, max_steps: int = 10, rag_k: int = 20) -> Method:
    if name == "tablerag":
        return TableRAG(ctx, max_steps)
    if name == "readschema":
        return ReadSchema(ctx, profile=False, max_steps=max_steps)
    if name == "readschema-profile":
        return ReadSchema(ctx, profile=True, max_steps=max_steps)
    if name == "textrag":
        return TextRAG(ctx, rag_k)
    raise ValueError(f"Unknown method {name!r}. Choose from {METHOD_NAMES}.")
