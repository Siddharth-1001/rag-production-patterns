# RAG failure lab

Five small RAG projects, each broken in ways that happen in real systems. Each one comes with a log of wrong answers, or a low test score, and a wrong theory about the cause. Your job is to find out why each answer is wrong and repair the project.

Everything in them is invented: the companies, the documents, the numbers and the logged answers. They need Python 3.10 or later, and no API key or package.

| Setup | What the owner says | Starting score on hidden questions |
|---|---|---|
| `support-desk` | "Retrieval is bad, we need a stronger embedding model" | 2 of 33 |
| `price-book` | "The model makes up old prices, the temperature is too high" | 14 of 27 |
| `leave-policy` | "It says I don't know, the similarity threshold is too strict" | 19 of 30 |
| `clinic-faq` | "We score 2 out of 12, we need a reranker" | 6 of 20 |
| `bakery-line` | "We need better embeddings, or smaller chunks" | 17 of 67 |

## Try one

```bash
cp -r failure_lab/price-book/project /tmp/price-book
cd /tmp/price-book          # read its README.md, then diagnose and repair it
cd - && python failure_lab/check.py price-book /tmp/price-book -v
```

`check.py` asks questions that aren't in the log. A question passes when the facts it needs reach the final prompt and no outdated or off-limits text does. It also checks the limits set in each project's README.

<details>
<summary>Answers (spoilers)</summary>

| Setup | Faults |
|---|---|
| `support-desk` | The best extract goes last in the prompt, then the prompt is cut from the end. Mesh mode is in no manual. |
| `price-book` | Ingest adds new text but never removes edited or deleted text. Two current pages disagree about refunds, so a person has to decide. |
| `leave-policy` | The region filter runs after the top 4 are picked. Three policies carry a country name where a region code belongs. Jury leave is in no policy. |
| `clinic-faq` | Chunks lose their page title, so every "Fee" section looks the same. Five of the test's own expected answers are wrong or outdated. There is no celiac page. |
| `bakery-line` | Questions and documents are split into words differently, so machine codes never match. Table rows are cut off from their column names. Grease is in no guide. |

`repairs/` has one working repair for each, to apply with `patch -p0` inside the project.
</details>

## What we measured: a diagnosis skill made no difference

We wrote an agent skill with step-by-step RAG diagnosis instructions and a tracing script, and tested it here against the same plain request without the skill. The rule was set before the first run: keep the skill only if it solves at least 3 more of 15 runs per model.

| Model | Plain request | With the skill | Average tokens, plain and skill | Average time, plain and skill |
|---|---|---|---|---|
| Claude Sonnet | 5 of 5 solved | 5 of 5 solved | 63,000 and 67,000 | 67 s and 72 s |
| Claude Haiku | 5 of 5 solved | 5 of 5 solved | 74,000 and 84,500 | 83 s and 138 s |

Solved means that the repaired project passed every hidden question, kept its limits and gave the right cause for every wrong answer. The plain request already solved everything, so we dropped the skill and stopped after one run per setup instead of the planned three.

What this doesn't show:

- These projects are small, and all the code and documents are readable in one folder. A skill might still help on a large system, or where the prompt can't be seen.
- One run per setup can't show small differences.
- The checks stop at the prompt. No model wrote answers, and the retriever is keyword search, not embeddings.
- Claude wrote the setups, the skill and the scoring, and the causes were graded by reading the reports with the setup's label visible.
- In two plain runs on `leave-policy`, the region tags were corrected in the documents instead of in the code. We counted that as a valid repair, although `check.py` reports it under "docs unchanged".
