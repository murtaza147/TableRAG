# Evaluation report

Questions: 59 · runs per question: 1


## Overall

| method | questions | accuracy | majority vote | failed | LLM calls/q | prompt tokens/q | output tokens/q | seconds/q |
|---|---|---|---|---|---|---|---|---|
| readschema | 59 | 100.0% | 100.0% | 0.0% | 2.0 | 1306 | 121 | 2.6 |
| readschema-profile | 59 | 100.0% | 100.0% | 0.0% | 2.0 | 1811 | 120 | 2.5 |
| tablerag | 59 | 96.6% | 96.6% | 0.0% | 4.1 | 2167 | 164 | 4.8 |
| textrag | 59 | 30.5% | 30.5% | 0.0% | 1.0 | 1556 | 199 | 3.6 |


`accuracy` is the mean over all runs; `failed` counts errors, step limits and missing answers (all scored wrong).


## Accuracy by question type

| qtype | questions | readschema | readschema-profile | tablerag | textrag |
|---|---|---|---|---|---|
| aggregate | 9 | 100.0% | 100.0% | 100.0% | 0.0% |
| boolean | 6 | 100.0% | 100.0% | 100.0% | 100.0% |
| cell_match | 9 | 100.0% | 100.0% | 77.8% | 22.2% |
| count | 13 | 100.0% | 100.0% | 100.0% | 0.0% |
| extreme | 4 | 100.0% | 100.0% | 100.0% | 0.0% |
| family | 2 | 100.0% | 100.0% | 100.0% | 50.0% |
| groupby | 7 | 100.0% | 100.0% | 100.0% | 28.6% |
| list | 2 | 100.0% | 100.0% | 100.0% | 0.0% |
| lookup | 7 | 100.0% | 100.0% | 100.0% | 100.0% |

## Accuracy: questions that name a specific cell value

|  | readschema | readschema-profile | tablerag | textrag |
|---|---|---|---|---|
| no specific cell value | 100.0% | 100.0% | 100.0% | 6.1% |
| names a specific cell value | 100.0% | 100.0% | 92.3% | 61.5% |

## Retrieval quality

| method | col_recall | col_precision | cell_recall |
|---|---|---|---|
| readschema | 100.0% | 11.4% | 0.0% |
| readschema-profile | 100.0% | 11.4% | 0.0% |
| tablerag | 100.0% | 21.0% | 96.2% |
| textrag | n/a | n/a | 92.3% |


Column recall/precision compare retrieved columns with the columns the question needs. Cell recall is the share of named cell values present in the evidence (ReadSchema has none; text RAG counts cells of the retrieved rows).


## Run statuses

- readschema: {'ok': 59}
- readschema-profile: {'ok': 59}
- tablerag: {'ok': 59}
- textrag: {'ok': 59}
