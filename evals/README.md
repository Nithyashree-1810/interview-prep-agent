# Evaluation

```bash
python -m evals.run_eval --local                           # no account needed; saves JSON to evals/results/
python -m evals.run_eval --upload-dataset                  # create the LangSmith dataset only
python -m evals.run_eval --langsmith --prefix baseline     # upload an experiment
python -m evals.run_eval --langsmith --prefix v2 --llm-judge
python -m evals.run_eval --local --limit 1                 # quick check with one example
```

- `data/examples.json`: 3 **synthetic** candidates (fictional), each with a JD, fixed "interview experience" pages
  and human-labelled reference outputs (expected skill gaps).
- `evaluators.py`: 7 code evaluators + an optional LLM-as-judge. Each is a plain function
  `(inputs, outputs, reference_outputs) -> {"key", "score", "comment"}`, which is also the shape LangSmith expects.
- Pages are injected into the pipeline (`run_workflow(..., pages=...)`), so the web is not involved and scores are
  repeatable.

Each run makes about 13 LLM calls per example, so 3 examples take several minutes on a free tier.

To grow the dataset: add an object to `examples.json` (or add a low-rated trace from LangSmith as a new example),
write its expected gaps, then run `--upload-dataset` with a new `--dataset` name.
