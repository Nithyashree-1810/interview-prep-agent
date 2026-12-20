# LangSmith guide: tracing, feedback and evaluation

## 1. Turn tracing on (2 minutes)

1. Create a free account at https://smith.langchain.com and create an API key (Settings → API Keys).
2. Add to `.env`:
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=lsv2_...
   LANGSMITH_PROJECT=interview-prep-agent
   # EU accounts also need: LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
   ```
3. Restart `uvicorn`. The log prints `LangSmith tracing is ON`, and `GET /health` shows `"tracing": true`.
4. Run an analysis, then open the project in LangSmith.

Nothing in the code switches tracing on or off: LangChain and LangGraph read these variables.

## 2. What you will see in a trace

```
interview_prep_run                      <- root run: tags + metadata (company, role, provider, models)
├── parse_resume                        <- LangGraph node
│   └── parse_resume_chain              <- named LangChain chain (prompt → LLM → parser, with fallback)
├── analyze_jd → jd_gap_chain
├── research_company → web_research     <- @traceable span; logs URLs + sizes, not page text
├── extract_questions → extract_questions_chain (one per uncached chunk)
├── rank_questions → cluster_and_rank_questions   <- @traceable span
└── generate_plan → interview_plan_chain
```

Useful things to try:
- **Filter** by tag `interview-prep` or by metadata `company = ...`.
- Open a slow run and read the **latency per node**: this is how you confirm where the time goes.
- Open a failed `parse_resume_chain` run to see the `tool_use_failed` attempt followed by the JSON fallback.
- Compare token usage between the `main` and `fast` models.

## 3. User feedback on traces

The UI's 👍 / 👎 buttons call `POST /feedback`, which attaches a `user_rating` score to the run's trace id
(`Client.create_feedback`). In LangSmith, open the project → Feedback column, or filter on `user_rating`.
Low-rated runs are the best candidates to add to your evaluation dataset.

## 4. Evaluation

The pipeline is evaluated on **3 synthetic candidates with fixed interview-experience pages** (`evals/data/examples.json`),
so results are repeatable and contain no real personal data.

| Evaluator | Type | What it catches |
|---|---|---|
| `skills_grounded` | code | Skills in the profile that are **not on the resume** (hallucination) |
| `jd_gap_f1` | code | Wrong or missing skill gaps vs the human-labelled gaps |
| `company_questions_grounded` | code | "Reported" questions that are **not supported by the source pages** |
| `duplicates_merged` | code | The ranker failing to merge questions reported by several pages |
| `plan_structure` | code | Missing categories, summary, prep plan, or too few questions |
| `project_questions_personalised` | code | Project questions that never mention the candidate's own projects/tech |
| `plan_generated_ok` | code | The plan call failing and the degraded fallback being used |
| `usefulness_judge` | LLM-as-judge (optional) | Generic or irrelevant questions (1-5 rubric) |

```bash
python -m evals.run_eval --local                              # scores in the terminal, no account needed
python -m evals.run_eval --langsmith --prefix baseline        # uploads dataset + experiment
python -m evals.run_eval --langsmith --prefix gemini --llm-judge
```

### Comparing two versions
Run an experiment, change one thing (the model via `LLM_MODEL`, a prompt, the clustering threshold), run again with a
different `--prefix`. In LangSmith → Datasets & Experiments → `interview-prep-eval-v1`, select both experiments and
compare scores side by side. Each experiment stores the provider and model names as metadata.

## 5. Privacy

Tracing uploads prompts and outputs to LangSmith. This project masks **emails, phone numbers and LinkedIn URLs** before
anything reaches the LLM or the trace; **names are not removed**. To keep inputs/outputs out of LangSmith entirely, set
`LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` (you lose the ability to read them in the UI).
Never trace other people's real resumes without their consent.
