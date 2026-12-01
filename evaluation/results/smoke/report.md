# Evaluation report

Questions: 59 · runs per question: 1


## Overall

| method | questions | accuracy | majority vote | failed | LLM calls/q | prompt tokens/q | output tokens/q | seconds/q |
|---|---|---|---|---|---|---|---|---|
| readschema | 6 | 100.0% | 100.0% | 0.0% | 2.2 | 1398 | 119 | 1.8 |
| readschema-profile | 6 | 100.0% | 100.0% | 0.0% | 2.2 | 1961 | 119 | 2.7 |
| tablerag | 6 | 100.0% | 100.0% | 0.0% | 4.2 | 2189 | 157 | 5.1 |
| textrag | 6 | 33.3% | 33.3% | 0.0% | 1.0 | 1584 | 142 | 2.0 |


`accuracy` is the mean over all runs; `failed` counts errors, step limits and missing answers (all scored wrong).


## Accuracy by question type

| qtype | questions | readschema | readschema-profile | tablerag | textrag |
|---|---|---|---|---|---|
| aggregate | 1 | 100.0% | 100.0% | 100.0% | 0.0% |
| boolean | 1 | 100.0% | 100.0% | 100.0% | 100.0% |
| cell_match | 1 | 100.0% | 100.0% | 100.0% | 0.0% |
| count | 1 | 100.0% | 100.0% | 100.0% | 0.0% |
| family | 1 | 100.0% | 100.0% | 100.0% | 0.0% |
| lookup | 1 | 100.0% | 100.0% | 100.0% | 100.0% |

## Accuracy: questions that name a specific cell value

|  | readschema | readschema-profile | tablerag | textrag |
|---|---|---|---|---|
| no specific cell value | 100.0% | 100.0% | 100.0% | 0.0% |
| names a specific cell value | 100.0% | 100.0% | 100.0% | 50.0% |

## Retrieval quality

| method | col_recall | col_precision | cell_recall |
|---|---|---|---|
| readschema | 100.0% | 11.9% | 0.0% |
| readschema-profile | 100.0% | 11.9% | 0.0% |
| tablerag | 100.0% | 22.9% | 100.0% |
| textrag | n/a | n/a | 75.0% |


Column recall/precision compare retrieved columns with the columns the question needs. Cell recall is the share of named cell values present in the evidence (ReadSchema has none; text RAG counts cells of the retrieved rows).


## Run statuses

- readschema: {'ok': 6}
- readschema-profile: {'ok': 6}
- tablerag: {'ok': 6}
- textrag: {'ok': 6}
