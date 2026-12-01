"""The TableRAG pipeline from main.ipynb, as an importable module.
 
The logic follows the notebook (type inference, JSON-lines schema profile, frequency-ranked text cell catalog, local embedding index with a disk cache, ReAct solver) with the goal of running thousands of questions unattended:

* Query expansion retries on a malformed reply and falls back to using the question itself as the query. A bad reply from the model cannot crash a run.
* The ReAct loop never raises for model mistakes. A reply with neither Action nor Final Answer is fed back as an invalid-format observation; hitting the step limit is returned as a status.
* The LLM wrapper counts calls and tokens so methods can be compared on cost.
"""

import os
import re
import json
import warnings
import hashlib
import io
import ast
import contextlib
import textwrap

import pandas as pd
import numpy as np

from openai import OpenAI
from dataclasses import dataclass, field
from pathlib import Path
from sentence_transformers import SentenceTransformer
from functools import cached_property
from typing import Callable


# ----------------------------------------------------------------------------- LLM


class LLMBase:
    """Anything with chat(messages, stop) -> str and a usage counter."""
 
    def __init__(self):
        self.usage = Usage()
 
    def chat(self, messages: list[dict], stop: list[str] | None = None) -> str:
        raise NotImplementedError
 
 
class Usage:
    def __init__(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
 
    def snapshot(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}


class OpenRouterLLM(LLMBase):
    def __init__(self, model: str = "google/gemma-4-31b-it", temperature: float = 0.0, api_key: str | None = None, max_retries: int = 3):
        super().__init__()
 
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY in your environment or .env file.")
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=max_retries)

    def chat(self, messages, stop=None) -> str:
        response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=self.temperature, stop=stop)
        self.usage.calls += 1
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.usage.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        if not response.choices:
            raise RuntimeError("OpenRouter returned no response choices.")
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenRouter returned an empty text response.")
        return content.strip()


# Chat-template control tokens that sometimes leak into completions, e.g. "<channel|>".
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^<>\s]*\|?>|<[^<>\s]*\|>")
 
 
def clean_solver_response(text: str) -> str:
    """Cut at the first "Observation:" (the model must not write it) and strip leaked special tokens."""
    text = text.split("Observation:", 1)[0]
    text = _SPECIAL_TOKEN_RE.sub("", text)
    return text.strip()


# ----------------------------------------------------------------------------- Schema Profile and Cell Catalog


def _as_integer_if_lossless(numeric: pd.Series) -> pd.Series:
    """Whole-number floats without missing values become int64; anything else is unchanged."""
    if pd.api.types.is_integer_dtype(numeric) or numeric.isna().any():
        return numeric
    values = numeric.to_numpy(dtype="float64")
    if np.isfinite(values).all() and (np.abs(values) < 2**53).all() and (values == np.floor(values)).all():
        return numeric.astype("int64")
    return numeric


def infer_column_types(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with columns converted to int / float / datetime when every value parses."""
    typed = table.copy()

    for column in typed.columns:
        series = typed[column]
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue

        present = series.notna()
        if not present.any():
            continue

        try:
            if pd.api.types.is_numeric_dtype(series):
                typed[column] = _as_integer_if_lossless(series)
                continue

            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().sum() == present.sum():  # nothing was lost in the conversion
                typed[column] = _as_integer_if_lossless(numeric)
                continue

            # Only try dates on columns where every value contains a digit, so words like
            # "May" or "Sun" are not mistaken for dates.
            if series[present].astype(str).str.contains(r"\d").all():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(series, errors="coerce")
                if parsed.notna().sum() == present.sum():
                    typed[column] = parsed
        except (TypeError, ValueError):
            continue  # unusual values (lists, mixed objects): leave the column as it is

    return typed


def _plain(value):
    """numpy / pandas scalar -> JSON-friendly Python value."""
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, (int, float, str, bool)) else str(value)


def build_schema_metadata(table: pd.DataFrame) -> dict[str, dict]:
    """One profile record per column, in the paper's format (see Fig. 11)."""
    metadata = {}

    for column in table.columns:
        series = table[column]
        values = series.dropna()  # Remove any None-values
        record = {"column_name": str(column), "dtype": str(series.dtype)}

        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            if not values.empty:
                record["min"] = _plain(values.min())
                record["max"] = _plain(values.max())
        else:
            record["cell_examples"] = [str(v) for v in values.value_counts().head(3).index]

        metadata[str(column)] = record

    return metadata


def format_schema_evidence(records: list[dict]) -> str:
    """Render profile records as JSON lines, one column per line."""
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in records) or "(none)"


BUDGET = 10_000 # Budget outlined in the paper


def categorical_columns(table: pd.DataFrame) -> list[str]:
    """Columns whose values are text-like: neither numeric (incl. bool) nor datetime.

    The paper indexes distinct *text* cell values. Numbers and dates are summarized by the
    schema's min/max instead, and the solver computes over them with code.
    """
    return [
        column
        for column in table.columns
        if not pd.api.types.is_numeric_dtype(table[column])
        and not pd.api.types.is_datetime64_any_dtype(table[column])
    ]


def build_cell_catalog(typed: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    """Frequency-ranked distinct (column, value) pairs of the text columns, capped at the budget."""
    pairs = []
    for column in categorical_columns(typed):
        for value, freq in typed[column].value_counts(dropna=True).items():
            if freq > 0:
                pairs.append({"column": column, "value": str(value), "frequency": int(freq)})
    return (
        pd.DataFrame(pairs, columns=["column", "value", "frequency"])
        .sort_values("frequency", ascending=False, kind="stable")
        .head(budget)
        .reset_index(drop=True)
    )


# ----------------------------------------------------------------------------- Embedding Class


@dataclass(frozen=True)
class EmbeddingConfig:
    """How to load one embedding model and which prompts it expects.

    Some retrieval models are trained with a prefix on the *query* side (and sometimes on the
    document side). `query_prompt_name` / `document_prompt_name` pick a prompt stored in the
    model's own config; `query_prompt` overrides the query side with a literal string.
    """
    model_name: str
    query_prompt_name: str | None = None
    document_prompt_name: str | None = None
    query_prompt: str | None = None
    max_seq_length: int = 256  # table cells are short; capping keeps encoding fast and light


EMBEDDING_CONFIGS = {
    # Default. Apache 2.0, 1024-dim. Queries take an instruction prefix; documents do not.
    "qwen3-0.6b": EmbeddingConfig("Qwen/Qwen3-Embedding-0.6B", query_prompt_name="query"),
    # Gemma license (gated on Hugging Face: accept the terms and log in first). 768-dim.
    "embeddinggemma": EmbeddingConfig(
        "google/embeddinggemma-300m", query_prompt_name="query", document_prompt_name="document"
    ),
    # The original lightweight baseline: no prompts.
    "minilm": EmbeddingConfig("sentence-transformers/all-MiniLM-L6-v2"),
}
EMBEDDING_CACHE_DIR = Path(".embedding_cache")
K = 5


class Embedder:
    """Wraps a SentenceTransformer so queries and candidates are encoded the way the model expects."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.model = SentenceTransformer(config.model_name)
        current = getattr(self.model, "max_seq_length", None)
        self.model.max_seq_length = min(current, config.max_seq_length) if current else config.max_seq_length

    @property
    def cache_id(self) -> str:
        # Everything that changes the stored candidate vectors belongs in the cache key.
        c = self.config
        return f"{c.model_name}|doc_prompt={c.document_prompt_name}|max_len={c.max_seq_length}"

    def encode_documents(self, texts: list[str], batch_size: int = 32, show_progress_bar: bool = False) -> np.ndarray:
        kwargs = {"prompt_name": self.config.document_prompt_name} if self.config.document_prompt_name else {}
        return self.model.encode(
            texts, normalize_embeddings=True, batch_size=batch_size,
            show_progress_bar=show_progress_bar, **kwargs,
        )

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        if self.config.query_prompt:
            kwargs = {"prompt": self.config.query_prompt}
        elif self.config.query_prompt_name:
            kwargs = {"prompt_name": self.config.query_prompt_name}
        else:
            kwargs = {}
        return self.model.encode(texts, normalize_embeddings=True, **kwargs)


class EmbeddingIndex:
    """Candidate strings embedded once, then searched by cosine similarity.

    Mirrors the paper's schema_db / cell_db: candidates are encoded when the index is built
    (and cached on disk), and only the queries are encoded at question time. Vectors are
    L2-normalised, so cosine similarity is just a dot product.
    """

    def __init__(
        self,
        candidates: list[str],
        name: str,
        embedder,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        batch_size: int = 32,
    ):
        self.candidates = list(candidates)
        self.embedder = embedder
        self.embeddings = self._load_or_build(name, cache_dir, batch_size)

    def _load_or_build(self, name, cache_dir, batch_size) -> np.ndarray:
        # The key covers the model, its document prompt and every candidate, so a different
        # model or a changed table can never silently reuse stale vectors.
        digest = hashlib.sha256(
            "\x00".join([self.embedder.cache_id, *self.candidates]).encode("utf-8")
        ).hexdigest()[:16]
        cache_path = Path(cache_dir) / f"{name}-{digest}.npy"

        if cache_path.exists():
            cached = np.load(cache_path)
            if cached.shape[0] == len(self.candidates):
                return cached

        if not self.candidates:
            return np.zeros((0, 0), dtype=np.float32)

        embeddings = self.embedder.encode_documents(
            self.candidates,
            batch_size=batch_size,
            show_progress_bar=len(self.candidates) > 1000,
        ).astype(np.float32)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        return embeddings

    def search_ids(self, queries: list[str], k: int = K) -> dict[str, list[tuple[int, float]]]:
        """Top-k (candidate index, cosine similarity) per query, best first."""
        if not queries or not self.candidates:
            return {}

        query_embeddings = self.embedder.encode_queries(queries)
        # float32 rounding can push a perfect match to 1.0000002, so clip to the valid cosine range.
        similarities = np.clip(query_embeddings @ self.embeddings.T, -1.0, 1.0)
        k = min(k, len(self.candidates))

        results: dict[str, list[tuple[int, float]]] = {}
        for query, row in zip(queries, similarities):
            top = np.argpartition(-row, k - 1)[:k]   # k best, unordered
            top = top[np.argsort(-row[top])]          # order them best first
            results[query] = [(int(i), float(row[i])) for i in top]
        return results

    def search(self, queries: list[str], k: int = K) -> dict[str, list[tuple[str, float]]]:
        return {q: [(self.candidates[i], s) for i, s in hits] for q, hits in self.search_ids(queries, k).items()}


def merge_retrieval_results(query_results: dict[str, list[tuple[str, float]]]) -> list[tuple[str, float]]:
    highest_scores: dict[str, float] = {}

    for matches in query_results.values():
        for candidate, score in matches:
            highest_scores[candidate] = max(highest_scores.get(candidate, -1.0), score)

    return sorted(highest_scores.items(), key=lambda item: item[1], reverse=True)


# ----------------------------------------------------------------------------- table context
 
 
class TableContext:
    """Everything that depends only on the table. Built once and shared by all methods."""
 
    def __init__(self, table: pd.DataFrame, description: str, llm: LLMBase,
                 embedder_factory: Callable[[], object], *, budget: int = BUDGET, k: int = K,
                 cache_dir: Path = EMBEDDING_CACHE_DIR):
        self.table = table
        self.description = description
        self.llm = llm
        self.k = k
        self.cache_dir = Path(cache_dir)
        self._embedder_factory = embedder_factory
        self.typed = infer_column_types(table)
        self.schema_metadata = build_schema_metadata(self.typed)
        self.cell_catalog = build_cell_catalog(self.typed, budget)
        self.cell_candidates = [f"{c} = {v}" for c, v in zip(self.cell_catalog["column"], self.cell_catalog["value"])]
 
    @cached_property
    def embedder(self):
        return self._embedder_factory()
 
    @cached_property
    def schema_index(self) -> EmbeddingIndex:
        return EmbeddingIndex(list(self.schema_metadata), "schema", self.embedder, self.cache_dir)
 
    @cached_property
    def cell_index(self) -> EmbeddingIndex:
        return EmbeddingIndex(self.cell_candidates, "cells", self.embedder, self.cache_dir)
 

# ----------------------------------------------------------------------------- Query Expansion


def parse_query_list(raw: str) -> list[str]:
    text = raw.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or not lines[-1].strip().startswith("```"):
            raise ValueError("The model response has an unclosed code fence.")
        text = "\n".join(lines[1:-1]).strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("The model response was not a valid JSON list.") from exc

    if (
        not isinstance(result, list)
        or any(not isinstance(item, str) or not item.strip() for item in result)
    ):
        raise ValueError("Expected a JSON list of non-empty strings.")

    return [item.strip() for item in result]


def schema_expansion_prompt(description: str, question: str) -> str:
    return f"""
Given a large table regarding "{description}", I want to answer a question: "{question}"
Since I cannot view the table directly, please suggest some column names that might contain
the necessary data to answer this question.
Please answer with a list of column names in JSON format without any additional explanation.
Example:
["column1", "column2", "column3"]
"""
 
 
def cell_expansion_prompt(description: str, question: str) -> str:
    return f"""
Given a large table regarding "{description}", I want to answer a question: "{question}"
Please extract some keywords which might appear in the table cells and help answer the question.
The keywords should be categorical values rather than numerical values.
The keywords should be contained in the question.
Please answer with a list of keywords in JSON format without any additional explanation.
Example:
["keyword1", "keyword2", "keyword3"]
"""


@dataclass
class Expansion:
    schema_queries: list[str]
    cell_queries: list[str]
    notes: list[str] = field(default_factory=list)  # e.g. "schema expansion fell back to the question"
 
 
def _ask_for_list(llm: LLMBase, prompt: str, attempts: int) -> list[str]:
    messages = [{"role": "user", "content": prompt}]
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            raw = llm.chat(messages)
        except RuntimeError as exc:  # empty reply
            last_error = exc
            continue
        try:
            return parse_query_list(raw)
        except ValueError as exc:
            last_error = exc
            messages = messages[:1] + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "That was not a valid JSON list of strings. "
                                            "Reply again with only the JSON list, nothing else."},
            ]
    raise ValueError(str(last_error))
 
 
def expand_queries(question: str, description: str, llm: LLMBase, attempts: int = 3) -> Expansion:
    """Schema and cell search queries. On repeated failure the question itself is used as the query."""
    notes = []
    try:
        schema_queries = _ask_for_list(llm, schema_expansion_prompt(description, question), attempts)
    except ValueError as exc:
        schema_queries = []
        notes.append(f"schema expansion failed ({exc})")
    if not schema_queries:
        schema_queries = [question]
        notes.append("schema queries fell back to the question")
    try:
        cell_queries = _ask_for_list(llm, cell_expansion_prompt(description, question), attempts)
    except ValueError as exc:
        cell_queries = [question]
        notes.append(f"cell expansion failed ({exc}); cell queries fell back to the question")
    return Expansion(schema_queries, cell_queries, notes)


# ----------------------------------------------------------------------------- Python Repl Tool


class PythonREPL:
    """Runs one-line Python actions against a private copy of the table.
 
    Like a notebook cell: statements run, and the value of a final expression is printed.
    Errors come back as text ("KeyError: 'x'") so the model can react to them.
    """
 
    def __init__(self, table: pd.DataFrame, max_chars: int = 4000):
        self.globals = {"df": table.copy(), "pd": pd, "np": np}
        self.max_chars = max_chars
 
    def run(self, command: str) -> str:
        command = command.strip().strip("`").strip()
        if command.startswith("python\n"):
            command = command[len("python\n"):]
        buffer = io.StringIO()
        try:
            tree = ast.parse(command)
            last = ast.Expression(tree.body.pop().value) if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            options = ("display.max_colwidth", None, "display.width", 200, "display.max_columns", 30,
                       "display.max_rows", 60)
            with contextlib.redirect_stdout(buffer), pd.option_context(*options):
                exec(compile(tree, "<action>", "exec"), self.globals)
                if last is not None:
                    value = eval(compile(last, "<action>", "eval"), self.globals)
                    if value is not None:
                        print(str(value))
        except (Exception, SystemExit) as exc:
            message = str(exc)
            if isinstance(exc, SystemExit):
                message = "exit() is not available here"
            output = buffer.getvalue()
            return (output + "\n" if output else "") + f"{type(exc).__name__}: {message}"
        output = buffer.getvalue()
        if len(output) > self.max_chars:
            output = output[: self.max_chars] + f"\n... [output truncated: {len(output) - self.max_chars} more characters]"
        return output
 
 
def run_action(repl: PythonREPL, action: str) -> str:
    """One Action -> Observation text. Empty output becomes "success!" as in the paper's example."""
    try:
        output = repl.run(action)
    except Exception as exc:  # backstop; run() already returns errors as text
        output = f"{type(exc).__name__}: {exc}"
    output = ("" if output is None else str(output)).rstrip()
    return output or "success!"
 
 
# ----------------------------------------------------------------------------- ReAct solver


_PROMPT_TEMPLATE = textwrap.dedent("""\
    You are working with a pandas dataframe regarding "{table_description}" in Python. The name of the dataframe is 'df'. Your task is to use 'python_repl_ast' to answer the question: "{question}"
 
    Tool description:
    - 'python_repl_ast': A Python interactive shell. Use this to execute python commands. Input should be a valid single line python command.
 
    {intro}
 
    {evidence}
 
    Strictly follow the given format to respond:
    Thought: you should always think about what to do
    Action: the single line Python command to execute
    Observation: the result of the action
    ... (this Thought/Action/Observation can repeat N times)
    Thought: before giving the final answer, you should think about the observations
    Final Answer: the final answer to the original input question (Answer1, Answer2, ...)
 
    Notes:
    - Do not use markdown or any other formatting in your responses.
    - Ensure the last line is only "Final Answer: Answer1, Answer2, ..." form, no other form.
    - Directly output the Final Answer rather than outputting by Python.
    - Ensure to have a concluding thought that verifies the table, observations and the
    question before giving the final answer.
 
    Now, given a table regarding "{table_description}", please use 'python_repl_ast' with the column names and cell values above to answer the question: "{question}"
 
    Begin!
    """)


def retrieved_evidence(schema_records: list[dict], cell_queries: list[str], cell_candidates: list[str]) -> tuple[str, str]:
    """(intro, evidence) for TableRAG: retrieved schema and retrieved cells."""
    records = []
    for candidate in cell_candidates:
        column, separator, value = candidate.partition(" = ")
        if not separator:
            raise ValueError(f"Unexpected cell candidate format: {candidate!r}")
        records.append({"column_name": column, "cell_value": value})
    cells = json.dumps(records, ensure_ascii=False, indent=2) if records else "(none)"
    evidence = (
        f"Schema Retrieval Results:\n{format_schema_evidence(schema_records)}\n\n"
        f"Cell Retrieval Queries:\n{', '.join(cell_queries) or '(none)'}\n\n"
        f"Cell Retrieval Results:\n{cells}"
    )
    return "Since you cannot view the table directly, here are some schemas and cell values retrieved from the table.", evidence
 
 
def schema_evidence(schema_records: list[dict]) -> tuple[str, str]:
    """(intro, evidence) for the schema-only baselines."""
    return ("Since you cannot view the table directly, here is the schema of the table.",
            f"Schema:\n{format_schema_evidence(schema_records)}")
 
 
@dataclass
class SolverResult:
    answer: str | None
    status: str  # "ok" or "step_limit"
    steps: int
    trace: list[dict]
 
 
def run_react(llm: LLMBase, question: str, description: str, intro: str, evidence: str, table: pd.DataFrame, *, max_steps: int = 10, verbose: bool = False) -> SolverResult:
    repl = PythonREPL(table)  # fresh copy of the table for this question only
    prompt = _PROMPT_TEMPLATE.format(table_description=description, question=question, intro=intro, evidence=evidence)
    history = ""
    trace: list[dict] = []
 
    for step in range(1, max_steps + 1):
        raw = llm.chat([{"role": "user", "content": prompt + history}], stop=["Observation:"])
        response = clean_solver_response(raw)
        thought = re.search(r"(?ms)^Thought:\s*(.*?)(?=^(?:Action|Final Answer):|\Z)", response)
        thought_text = thought.group(1).strip() if thought else ""
 
        final = re.search(r"(?m)^Final Answer:\s*(.+)$", response)
        if final:
            answer = final.group(1).strip()
            trace.append({"thought": thought_text, "final_answer": answer})
            if verbose:
                print(f"[{step}] Final Answer: {answer}")
            return SolverResult(answer, "ok", step, trace)
 
        action = re.search(r"(?m)^Action:\s*(.+)$", response)
        if not action:
            observation = ("Invalid format. Reply with a Thought followed by either one Action line "
                           "or a Final Answer line.")
            trace.append({"thought": thought_text, "format_error": response[:500]})
            history += f"{response}\nObservation: {observation}\n"
            continue
 
        command = action.group(1).strip()
        observation = run_action(repl, command)
        trace.append({"thought": thought_text, "action": command, "observation": observation[:1000]})
        if verbose:
            print(f"[{step}] Action: {command}\n    Observation: {observation[:300]}")
        history += f"{response}\nObservation: {observation}\n"
 
    return SolverResult(None, "step_limit", max_steps, trace)
