# TableRAG MVP

A Python notebook prototype inspired by [*TableRAG: Million-Token Table Understanding with Language Models*](https://arxiv.org/abs/2410.04739). It answers questions about a table by retrieving relevant schema and cell-value evidence, then giving that evidence to a language-model solver rather than putting the entire table in the prompt.

## Current implementation

The implementation is in [`main.ipynb`](./main.ipynb) and uses the Titanic dataset from OpenML (dataset ID `40945`), which contains 1,309 rows and 14 columns.

The notebook follows these steps:

1. **Load the table.** Download the OpenML dataset on first run, save it as `titanic.parquet`, then load that local copy on later runs. The full DataFrame remains available to the Python solver tool.
2. **Build a schema profile.** Record each column's inferred type and compact examples: minimum/maximum for numeric and datetime columns, or up to three frequent values for categorical columns.
3. **Build a cell catalog.** Count non-missing values per column, rank the `(column, value)` pairs by frequency, and keep at most `B = 10,000` entries. The current Titanic catalog has 3,343 entries, so it fits under the budget.
4. **Expand the question.** Use the OpenRouter chat model `google/gemma-4-31b-it` to generate separate schema-search and cell-search queries. Parse and validate the model's JSON-list responses before retrieval.
5. **Retrieve evidence.** Use the local `sentence-transformers/all-MiniLM-L6-v2` embedding model to compare queries with column names and `column = value` candidates using cosine similarity. Keep the top `K = 5` matches per query and merge duplicate candidates by their best score.
6. **Solve with ReAct.** Give the question, retrieved evidence, and interaction history to the OpenRouter model. The controller executes requested Python actions against the table through `PythonAstREPLTool`, feeds the actual tool results back as observations, and stops when the model returns a final answer. Set `verbose=True` in `run_react_solver()` to print each explicit Thought, Action, and Observation.

This is an experimental MVP, not a full reproduction of the paper. In particular, candidate embeddings are currently recomputed during retrieval rather than persisted in an embedding index, and the notebook has not yet been evaluated across a representative set of questions and larger datasets.

## Setup

The notebook was developed with Python 3.14.6 on macOS. Create an environment and install the pinned packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The notebook also imports packages not currently listed in `requirements.txt`. Install those into the same environment:

```bash
python -m pip install openai sentence-transformers langchain-experimental
```

The OpenRouter-compatible client uses the `openai` package.

Create an OpenRouter API key and store it in a `.env` file in the project directory:

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
```

The notebook loads this variable with `python-dotenv`. `.env` is ignored by Git; do not put API keys in notebook cells or commit them.

## Run the notebook

Open `main.ipynb` in Jupyter or VS Code, choose the `.venv` environment as the notebook kernel, and run the cells from top to bottom. The first run downloads OpenML dataset `40945` and writes `titanic.parquet` to the notebook's current working directory. Subsequent runs load that Parquet file.

The chat calls require OpenRouter access and may incur charges according to the selected model and account limits. Embedding runs use MiniLM locally and do not call OpenRouter.

## Scaling considerations

MiniLM is a lightweight local embedding model and is suitable for this small prototype. However, the current retrieval function encodes all candidates again on each call and computes a dense query-by-candidate similarity matrix. That approach becomes slower and more memory-intensive as the catalog grows.

For larger tables, consider:

- Encoding candidates once, caching the vectors, and embedding only new queries.
- Computing embeddings and similarities in batches to control peak memory use.
- Using a vector index such as FAISS or HNSW when exact all-candidate search becomes too costly.
- Comparing embedding models on a task-specific evaluation set before replacing MiniLM. A larger model is not automatically more useful for every retrieval task.

The OpenRouter free embedding endpoint is not used by this notebook. If switching to hosted embeddings, account for request limits and costs, batch and cache candidate embeddings, and ensure query and candidate vectors are produced by the same model.

`PythonAstREPLTool` executes model-requested Python in the local notebook process; it is not a security sandbox. Use it only with trusted notebook inputs and do not expose secrets or sensitive data to the solver.
