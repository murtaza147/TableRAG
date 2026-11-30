"""Generate the Titanic evaluation question set.

Every gold answer is computed with pandas from the table itself, so nothing is typed in by
hand. Questions about a specific passenger, ticket or cell are filled in from a seeded sample of
the table, so they are always valid for the data you run this on and are the same on every run.

Usage (from the project folder):
    python evaluation/make_titanic_questions.py
    python evaluation/make_titanic_questions.py --table titanic.parquet --out evaluation/data

Outputs:
    <out>/titanic_questions.jsonl   one question per line (used by the evaluation harness)
    <out>/titanic_questions.csv     same content, easy to open and spot-check

Record fields:
    id                     "tq-001", ...
    question               text sent to every method (includes the answer format, e.g. "Answer Yes or No.")
    answer                 gold answer: a number, "Yes"/"No", a string, or a list of strings
    answer_type            "number" | "boolean" | "category" | "list"
    qtype                  lookup | boolean | count | aggregate | extreme | groupby | list | cell_match | family
    needs_cell_retrieval   true when the question names a specific cell value (tests cell retrieval)
    gold_columns           columns needed to answer (for column-retrieval precision / recall)
    gold_cells             [column, value] pairs the question refers to (for cell-retrieval recall)
    decimals               number of decimals the question asks to round to, or null
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0

# Facts about OpenML dataset 40945 taken from the notebook's own printed outputs. If any of these
# fails, the table is not the one the question set was designed for.
EXPECTED = [
    ("rows", lambda d: len(d), 1309),
    ("survived == 0", lambda d: int((d["survived"] == 0).sum()), 809),
    ("survived == 1", lambda d: int((d["survived"] == 1).sum()), 500),
    ("sex == male", lambda d: int((d["sex"] == "male").sum()), 843),
    ("sex == female", lambda d: int((d["sex"] == "female").sum()), 466),
    ("embarked == S", lambda d: int((d["embarked"] == "S").sum()), 914),
    ("embarked == C", lambda d: int((d["embarked"] == "C").sum()), 270),
    ("embarked == Q", lambda d: int((d["embarked"] == "Q").sum()), 123),
    ("pclass == 3", lambda d: int((d["pclass"] == 3).sum()), 709),
    ("pclass == 1", lambda d: int((d["pclass"] == 1).sum()), 323),
    ("boat == '13'", lambda d: int((d["boat"] == "13").sum()), 39),
    ("boat == 'C'", lambda d: int((d["boat"] == "C").sum()), 38),
    ("ticket == 'CA. 2343'", lambda d: int((d["ticket"] == "CA. 2343").sum()), 11),
    ("cabin == 'C23 C25 C27'", lambda d: int((d["cabin"] == "C23 C25 C27").sum()), 6),
    ("home.dest == 'New York, NY'", lambda d: int((d["home.dest"] == "New York, NY").sum()), 64),
    ("ticket '24160' holders", lambda d: int((d["ticket"] == "24160").sum()), 4),
    ("min age", lambda d: float(d["age"].min()), 0.1667),
    ("max age", lambda d: float(d["age"].max()), 80.0),
    ("max fare", lambda d: float(d["fare"].max()), 512.3292),
]


# ----------------------------------------------------------------------------- loading


def load_table(path: str) -> pd.DataFrame:
    if Path(path).exists():
        df = pd.read_parquet(path)
    else:
        from sklearn.datasets import fetch_openml

        df = fetch_openml(data_id=40945, as_frame=True).frame
    return normalize(df)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Plain types for answering: whole-number columns as int, category columns as text."""
    df = df.copy()
    for column in ("survived", "pclass", "sibsp", "parch"):
        df[column] = pd.to_numeric(df[column]).astype("int64")
    for column in ("sex", "embarked"):
        df[column] = df[column].astype(object)  # keeps missing values as NaN
    return df


def check_expected(df: pd.DataFrame) -> None:
    problems = []
    for label, fn, want in EXPECTED:
        got = fn(df)
        if not np.isclose(got, want):
            problems.append(f"  {label}: expected {want}, got {got}")
    if problems:
        raise SystemExit(
            "This does not look like OpenML Titanic 40945 (1309 rows). Mismatches:\n" + "\n".join(problems)
        )


# ----------------------------------------------------------------------------- helpers


def plain(value):
    """numpy / pandas value -> plain Python value for JSON."""
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        raise ValueError("a gold answer is NaN")
    return value


class Skip(Exception):
    """A question that would be ambiguous on this data (e.g. a tie); it is left out and reported."""


def only_max(series: pd.Series, label: str):
    top = series.max()
    winners = series[series == top].index.tolist()
    if len(winners) != 1:
        raise Skip(f"{label}: tie between {winners}")
    return winners[0]


class QuestionSet:
    def __init__(self):
        self.items: list[dict] = []
        self.skipped: list[str] = []

    def add(self, qtype, question, answer, answer_type, columns, *, cells=(), decimals=None):
        answer = plain(answer)
        if answer_type == "list":
            answer = sorted(str(a) for a in answer)
        self.items.append(
            {
                "id": f"tq-{len(self.items) + 1:03d}",
                "question": question,
                "answer": answer,
                "answer_type": answer_type,
                "qtype": qtype,
                "needs_cell_retrieval": bool(cells),
                "gold_columns": sorted(columns),
                "gold_cells": [list(c) for c in cells],
                "decimals": decimals,
            }
        )

    def try_add(self, build):
        """Run a builder that may raise Skip."""
        try:
            build()
        except Skip as skip:
            self.skipped.append(str(skip))


YES_NO = "Answer Yes or No."


# ----------------------------------------------------------------------------- the questions


def build(df: pd.DataFrame) -> QuestionSet:
    qs = QuestionSet()
    q_ = lambda text: f'"{text}"'  # names and tickets are quoted inside questions

    # Passengers whose name is unique in the table and safe to quote.
    name_counts = df["name"].value_counts()
    clean = df[(df["name"].map(name_counts) == 1) & ~df["name"].str.contains('"', regex=False)]
    draw = iter(range(1000))

    def pick(pool: pd.DataFrame) -> pd.Series:
        return pool.sample(n=1, random_state=SEED + next(draw)).iloc[0]

    # --- lookup: one cell of one named passenger ------------------------------------------
    r = pick(clean[clean["age"].notna()])
    qs.add("lookup", f"What is the recorded age of {q_(r['name'])}?", r["age"], "number",
           ["name", "age"], cells=[("name", r["name"])])
    r = pick(clean[clean["fare"].notna()])
    qs.add("lookup", f"What fare did {q_(r['name'])} pay?", r["fare"], "number",
           ["name", "fare"], cells=[("name", r["name"])])
    r = pick(clean[clean["cabin"].notna()])
    qs.add("lookup", f"Which cabin is listed for {q_(r['name'])}?", r["cabin"], "category",
           ["name", "cabin"], cells=[("name", r["name"])])
    r = pick(clean[clean["ticket"].notna()])
    qs.add("lookup", f"What is the ticket number of {q_(r['name'])}?", r["ticket"], "category",
           ["name", "ticket"], cells=[("name", r["name"])])
    r = pick(clean[clean["embarked"].notna()])
    qs.add("lookup", f"At which port (C, Q or S) did {q_(r['name'])} embark?", r["embarked"], "category",
           ["name", "embarked"], cells=[("name", r["name"])])
    r = pick(clean)
    qs.add("lookup", f"Which passenger class (1, 2 or 3) was {q_(r['name'])} in?", r["pclass"], "number",
           ["name", "pclass"], cells=[("name", r["name"])])
    r = pick(clean[clean["boat"].notna()])
    qs.add("lookup", f"Which lifeboat was {q_(r['name'])} in?", r["boat"], "category",
           ["name", "boat"], cells=[("name", r["name"])])

    # --- boolean: balanced Yes / No ---------------------------------------------------------
    for survived, pool in ((1, clean[clean["survived"] == 1]), (0, clean[clean["survived"] == 0])):
        r = pick(pool)
        qs.add("boolean", f"Did {q_(r['name'])} survive? {YES_NO}", "Yes" if r["survived"] == 1 else "No",
               "boolean", ["name", "survived"], cells=[("name", r["name"])])
    for first in (True, False):
        r = pick(clean[clean["pclass"] == 1] if first else clean[clean["pclass"] != 1])
        qs.add("boolean", f"Was {q_(r['name'])} in first class? {YES_NO}", "Yes" if r["pclass"] == 1 else "No",
               "boolean", ["name", "pclass"], cells=[("name", r["name"])])
    for has_family in (True, False):
        r = pick(clean[clean["parch"] > 0] if has_family else clean[clean["parch"] == 0])
        qs.add("boolean", f"Did {q_(r['name'])} have any parents or children aboard? {YES_NO}",
               "Yes" if r["parch"] > 0 else "No", "boolean", ["name", "parch"], cells=[("name", r["name"])])

    # --- count: filtered counts over many rows ----------------------------------------------
    n = lambda mask: int(mask.sum())
    qs.add("count", "How many passengers are in the table?", len(df), "number", ["name"])
    qs.add("count", "How many passengers survived?", n(df["survived"] == 1), "number", ["survived"])
    qs.add("count", "How many female passengers survived?", n((df["sex"] == "female") & (df["survived"] == 1)),
           "number", ["sex", "survived"])
    qs.add("count", "How many male passengers were in third class?", n((df["sex"] == "male") & (df["pclass"] == 3)),
           "number", ["sex", "pclass"])
    qs.add("count", "How many passengers with a recorded age were younger than 10?", n(df["age"] < 10),
           "number", ["age"])
    qs.add("count", "How many passengers paid a fare above 100?", n(df["fare"] > 100), "number", ["fare"])
    qs.add("count", "How many passengers have a cabin recorded?", n(df["cabin"].notna()), "number", ["cabin"])
    qs.add("count", "How many passengers had at least one parent or child aboard?", n(df["parch"] > 0),
           "number", ["parch"])
    qs.add("count", "How many first-class passengers survived?", n((df["pclass"] == 1) & (df["survived"] == 1)),
           "number", ["pclass", "survived"])
    qs.add("count", "How many female passengers in third class survived?",
           n((df["sex"] == "female") & (df["pclass"] == 3) & (df["survived"] == 1)),
           "number", ["sex", "pclass", "survived"])
    qs.add("count", "How many passengers embarked at port C?", n(df["embarked"] == "C"), "number", ["embarked"],
           cells=[("embarked", "C")])
    qs.add("count", "How many passengers have no recorded age?", n(df["age"].isna()), "number", ["age"])
    qs.add("count", "How many passengers have a recorded body number?", n(df["body"].notna()), "number", ["body"])

    # --- aggregate: numbers computed over a column ------------------------------------------
    rnd = lambda x, d: float(round(float(x), d))
    qs.add("aggregate", "What is the average age of all passengers with a recorded age? Round to 2 decimal places.",
           rnd(df["age"].mean(), 2), "number", ["age"], decimals=2)
    qs.add("aggregate", "What is the median age of all passengers with a recorded age?",
           float(df["age"].median()), "number", ["age"])
    qs.add("aggregate", "What is the highest fare paid by any passenger?", float(df["fare"].max()),
           "number", ["fare"])
    qs.add("aggregate", "What is the average fare paid by first-class passengers? Round to 2 decimal places.",
           rnd(df.loc[df["pclass"] == 1, "fare"].mean(), 2), "number", ["fare", "pclass"], decimals=2)
    qs.add("aggregate", "What is the average fare paid by third-class passengers? Round to 2 decimal places.",
           rnd(df.loc[df["pclass"] == 3, "fare"].mean(), 2), "number", ["fare", "pclass"], decimals=2)
    qs.add("aggregate", "What is the total number of siblings and spouses aboard, summed over all passengers?",
           int(df["sibsp"].sum()), "number", ["sibsp"])
    qs.add("aggregate", "What is the average age of the passengers who survived? Round to 2 decimal places.",
           rnd(df.loc[df["survived"] == 1, "age"].mean(), 2), "number", ["age", "survived"], decimals=2)
    qs.add("aggregate", "What is the average age of the female passengers? Round to 2 decimal places.",
           rnd(df.loc[df["sex"] == "female", "age"].mean(), 2), "number", ["age", "sex"], decimals=2)
    qs.add("aggregate", "What is the total fare paid by passengers who embarked at port Q? Round to 2 decimal places.",
           rnd(df.loc[df["embarked"] == "Q", "fare"].sum(), 2), "number", ["fare", "embarked"],
           cells=[("embarked", "Q")], decimals=2)

    # --- extreme: who / how many at the maximum or minimum -----------------------------------
    def oldest():
        rows = df[df["age"] == df["age"].max()]
        if len(rows) != 1:
            raise Skip(f"oldest passenger: {len(rows)} passengers share the maximum age")
        qs.add("extreme", "What is the name of the oldest passenger?", rows.iloc[0]["name"], "category",
               ["name", "age"])

    def youngest():
        rows = df[df["age"] == df["age"].min()]
        if len(rows) != 1:
            raise Skip(f"youngest passenger: {len(rows)} passengers share the minimum age")
        qs.add("extreme", "What is the name of the youngest passenger?", rows.iloc[0]["name"], "category",
               ["name", "age"])

    qs.try_add(oldest)
    qs.try_add(youngest)
    qs.add("extreme", "How many passengers paid the highest fare in the table?", n(df["fare"] == df["fare"].max()),
           "number", ["fare"])
    qs.add("extreme", "What is the largest number of siblings or spouses any single passenger had aboard?",
           int(df["sibsp"].max()), "number", ["sibsp"])

    # --- groupby: compare groups -------------------------------------------------------------
    def groupby_cases():
        qs.add("groupby", "Which embarkation port (C, Q or S) had the most passengers?",
               only_max(df["embarked"].value_counts(), "port with most passengers"), "category", ["embarked"])
        qs.add("groupby", "Which passenger class (1, 2 or 3) had the highest survival rate?",
               only_max(df.groupby("pclass")["survived"].mean(), "class with highest survival rate"),
               "number", ["pclass", "survived"])
        qs.add("groupby", "Which passenger class (1, 2 or 3) had the most survivors?",
               only_max(df.loc[df["survived"] == 1, "pclass"].value_counts(), "class with most survivors"),
               "number", ["pclass", "survived"])
        qs.add("groupby", "Which sex had the higher average fare, male or female?",
               only_max(df.groupby("sex")["fare"].mean(), "sex with higher average fare"), "category",
               ["sex", "fare"])
        qs.add("groupby", "Which embarkation port (C, Q or S) had the highest survival rate?",
               only_max(df.groupby("embarked")["survived"].mean(), "port with highest survival rate"),
               "category", ["embarked", "survived"])
        qs.add("groupby", "What percentage of female passengers survived? Round to 1 decimal place.",
               rnd(100 * df.loc[df["sex"] == "female", "survived"].mean(), 1), "number",
               ["sex", "survived"], decimals=1)
        qs.add("groupby", "What percentage of male passengers survived? Round to 1 decimal place.",
               rnd(100 * df.loc[df["sex"] == "male", "survived"].mean(), 1), "number",
               ["sex", "survived"], decimals=1)

    qs.try_add(groupby_cases)

    # --- list: several values ---------------------------------------------------------------
    ports = df["embarked"].value_counts()
    qs.add("list", "Which embarkation ports had more than 200 passengers? List the port letters separated by commas.",
           list(ports[ports > 200].index), "list", ["embarked"])
    classes = df["pclass"].value_counts()
    qs.add("list", "Which passenger classes had more than 300 passengers? List the class numbers separated by commas.",
           [str(c) for c in classes[classes > 300].index], "list", ["pclass"])

    # --- cell_match: the question names a value that must be found in a column --------------
    contains = lambda col, text: df[col].str.contains(text, regex=False, na=False)
    qs.add("cell_match", "How many passengers list Montreal in their home destination?",
           n(contains("home.dest", "Montreal")), "number", ["home.dest"], cells=[("home.dest", "Montreal")])
    qs.add("cell_match", "How many passengers list London in their home destination?",
           n(contains("home.dest", "London")), "number", ["home.dest"], cells=[("home.dest", "London")])
    qs.add("cell_match", 'How many passengers traveled on ticket "CA. 2343"?', n(df["ticket"] == "CA. 2343"),
           "number", ["ticket"], cells=[("ticket", "CA. 2343")])
    qs.add("cell_match", 'How many of the passengers on ticket "CA. 2343" survived?',
           n((df["ticket"] == "CA. 2343") & (df["survived"] == 1)), "number", ["ticket", "survived"],
           cells=[("ticket", "CA. 2343")])
    qs.add("cell_match", 'How many passengers were assigned cabin "C23 C25 C27"?', n(df["cabin"] == "C23 C25 C27"),
           "number", ["cabin"], cells=[("cabin", "C23 C25 C27")])
    qs.add("cell_match", "How many passengers were in lifeboat 13?", n(df["boat"] == "13"), "number", ["boat"],
           cells=[("boat", "13")])
    qs.add("cell_match", "How many passengers were in lifeboat C?", n(df["boat"] == "C"), "number", ["boat"],
           cells=[("boat", "C")])  # the value "C" also exists in the embarked column
    qs.add("cell_match", 'How many passengers have "Master." in their name?', n(contains("name", "Master.")),
           "number", ["name"], cells=[("name", "Master.")])
    qs.add("cell_match", "How many passengers have the surname Allison?", n(df["name"].str.startswith("Allison,")),
           "number", ["name"], cells=[("name", "Allison")])

    # --- family: relationships between rows or columns of one passenger ---------------------
    r = pick(clean[(clean["sibsp"] + clean["parch"]) >= 2])
    qs.add("family", f"How many siblings, spouses, parents and children in total did {q_(r['name'])} have aboard?",
           int(r["sibsp"] + r["parch"]), "number", ["name", "sibsp", "parch"], cells=[("name", r["name"])])
    ticket_counts = df["ticket"].map(df["ticket"].value_counts())
    r = pick(clean[ticket_counts.loc[clean.index].between(2, 4)])
    qs.add("family", f"How many passengers, including {q_(r['name'])} themselves, traveled on the same ticket?",
           int(ticket_counts.loc[r.name]), "number", ["name", "ticket"], cells=[("name", r["name"])])

    return qs


# ----------------------------------------------------------------------------- output


def write_outputs(qs: QuestionSet, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = [q["question"] for q in qs.items]
    assert len(set(questions)) == len(questions), "duplicate question text"

    with open(out_dir / "titanic_questions.jsonl", "w", encoding="utf-8") as f:
        for item in qs.items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    table = pd.DataFrame(qs.items)[["id", "qtype", "answer_type", "needs_cell_retrieval", "question", "answer"]]
    table["answer"] = table["answer"].map(lambda a: json.dumps(a, ensure_ascii=False) if isinstance(a, list) else a)
    table.to_csv(out_dir / "titanic_questions.csv", index=False)


def summarize(qs: QuestionSet) -> None:
    df = pd.DataFrame(qs.items)
    print(f"\n{len(df)} questions written.\n")
    print("By question type:\n" + df["qtype"].value_counts().to_string())
    print("\nBy answer type:\n" + df["answer_type"].value_counts().to_string())
    print(f"\nNeed a specific cell value: {int(df['needs_cell_retrieval'].sum())}")
    yes = (df.loc[df["answer_type"] == "boolean", "answer"] == "Yes").mean()
    print(f"Boolean answers that are 'Yes': {yes:.0%} (should be near 50%)")
    if qs.skipped:
        print("\nSkipped (ambiguous on this data):")
        for reason in qs.skipped:
            print("  -", reason)
    print("\nSpot-check these against the table by hand:")
    for item in qs.items:
        answer = item["answer"] if not isinstance(item["answer"], list) else ", ".join(item["answer"])
        print(f"  {item['id']}  [{item['qtype']:<10}] {item['question'][:78]:<78} -> {answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", default="titanic.parquet", help="path to the cached Titanic parquet file")
    parser.add_argument("--out", default="evaluation/data", help="output folder")
    parser.add_argument("--skip-checks", action="store_true", help="skip the dataset fingerprint check (testing only)")
    args = parser.parse_args()

    df = load_table(args.table)
    if not args.skip_checks:
        check_expected(df)
    qs = build(df)
    write_outputs(qs, Path(args.out))
    summarize(qs)


if __name__ == "__main__":
    main()
