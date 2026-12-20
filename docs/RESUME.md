# Resume pack

Everything here is true of the code in this repository. Items in **[brackets]** are numbers you must measure yourself
(commands are in section 5). **Do not put a number on your resume that you have not measured.**

## 1. Project title and one-liner

**Interview Prep Agent** · LangChain · LangGraph · LangSmith · FastAPI · Streamlit

> An AI agent that analyses a resume against a job description, researches real candidate interview experiences for the
> target company, and generates a personalised, source-cited preparation plan with study notes.

## 2. Resume bullets (pick 3-4)

**Agent architecture (LangGraph)**
- Designed a 6-node **LangGraph** `StateGraph` with parallel resume-analysis and web-research branches joined by a
  fan-in node, typed state with a reducer, and streamed node-level progress to the UI.

**Reliability on free LLMs (LangChain)**
- Built **LangChain** LCEL chains with Pydantic structured output, a `with_fallbacks` JSON-parsing path for
  tool-calling failures, a shared rate limiter, retries and per-chunk caching so the pipeline runs on free-tier models.

**Observability and evaluation (LangSmith)**
- Instrumented the app with **LangSmith**: traced every graph node and chain with run names, tags and metadata, added
  custom `@traceable` spans, and captured user thumbs-up/down feedback on traces.
- Built a LangSmith **evaluation suite** (3-example synthetic dataset, 7 automated evaluators plus an LLM-as-judge) to
  measure hallucinated skills, question grounding, skill-gap F1 and personalisation, and to compare models as experiments.

**Responsible engineering**
- Masked contact details before LLM/trace upload, respected robots.txt, and cited the source of every reported question.

**Measured outcome (fill in after you measure)**
- Cut repeat-run latency from **[A]s** to **[B]s** with caching; achieved **[X]** mean skill-gap F1 and **[Y]**
  question-grounding score on the evaluation set using **[model name]**.

## 3. Skills line

`LangChain · LangGraph · LangSmith · LLM evaluation (LLM-as-judge) · Structured output · Prompt engineering · FastAPI · Pydantic · Streamlit · Embeddings & clustering · pytest · GitHub Actions`

## 4. LinkedIn "Projects" description

> Built an AI interview-preparation agent that reads a resume and job description, researches real interview
> experiences shared online, and produces a personalised plan: questions grouped by round, concepts to study, and detailed
> study notes tied to the candidate's own projects. Orchestrated with LangGraph (parallel branches, streamed progress),
> built on LangChain (structured output with fallbacks), and monitored and evaluated with LangSmith (traces, user feedback,
> dataset-based experiments). Runs on free models (Groq/Gemini/Ollama). Tech: Python, FastAPI, Streamlit.

## 5. Measure these before you claim them

| Claim | How to measure |
|---|---|
| Evaluation scores | `python -m evals.run_eval --local`, then copy the `mean` column (also saved in `evals/results/`) |
| Cache speed-up | Run the same company twice and compare `elapsed_seconds` in the UI footer, or the trace latency in LangSmith |
| Latency per step | Open a trace in LangSmith and read the latency of each node |
| Model comparison | Run `--langsmith` with two different `LLM_MODEL` values and screenshot the experiment comparison |
| Test count | `pytest -q` prints the number of passing tests |

## 6. Screenshots to put in `docs/screenshots/` and the README

1. The Streamlit page while the live progress steps appear.
2. A LangSmith **trace tree** (root run → nodes → chains).
3. The LangSmith **experiment comparison** of two runs.
4. The "By round" tab and one "Concepts to know" note.

## 7. Two-minute pitch (speak it, do not read it)

"I wanted to prepare for interviews at specific companies, so I built an agent for it. You upload a resume and paste a job
description. A LangGraph pipeline runs two branches in parallel: one parses the resume and finds skill gaps against the JD, the
other searches the web for candidates' interview experiences and extracts the questions they were asked. Embeddings cluster
duplicates, so I can say a question was reported by several sources. The two branches join, and a final chain writes a
personalised plan.

The interesting engineering was reliability and measurement. I use free models, which sometimes answer in prose instead of
calling a tool, so every chain falls back to a JSON parser. LangSmith shows me exactly where time and failures go, and I
evaluate changes on a dataset with automated checks: for example, are the skills in the profile really on the resume, and are
the 'reported' questions supported by the source pages. Next I would add human-reviewed examples from low-rated traces."

## 8. Interview questions about this project (with answers grounded in the code)

**Why LangGraph instead of a single chain?**
Two independent branches (resume analysis, web research) can run in parallel and join; each node is its own span in
LangSmith; and I can stream a progress event as each node finishes. A linear chain would run them sequentially, with no
per-step visibility.

**How do you handle a model that does not follow the structured-output format?**
It happened to me: Groq returned `tool_use_failed` because the model wrote prose instead of a tool call, and once the JSON was
truncated at the output limit. `build_structured_chain` tries native structured output first and falls back to asking for
plain JSON and parsing it. For long outputs I stopped asking the LLM to rewrite data I already had: company questions are
added from the ranked data.

**How do you evaluate an LLM application?**
Deterministic evaluators first, because they are free and repeatable: hallucinated skills (are extracted skills on the
resume), grounding (is each reported question supported by the source pages), skill-gap F1 against human labels, ranker
behaviour, structure and personalisation. Then an LLM-as-judge for the subjective part, which I treat as a weaker signal. I
use fixed synthetic pages so a score change comes from my change, not from search results.

**What are the weaknesses of your evaluators?**
They are heuristics: token overlap and string matching can miss paraphrases or accept near-misses, and the dataset has only
three examples. I would add more examples, especially from low-rated traces, and review a sample by hand.

**What did tracing teach you?**
Answer from YOUR traces, not from this text: open a slow run in LangSmith, read the latency of each node, and say what you
actually saw (by design I expect the rate-limited LLM calls to dominate, with web fetching next, but confirm it). Also mention
anything you spotted that the UI hides, such as retries, `tool_use_failed` attempts followed by the JSON fallback, or which chunks
were served from the cache. Then say what you changed because of it.

**Why is a run slow, and what did you do about it?**
About 13 LLM calls at one request every 4 seconds, by design, to stay under free-tier limits, plus search. I kept the limit but
added parallel branches, parallel page fetching, a per-chunk extraction cache (repeat runs skip almost every LLM call) and live
progress. With a paid key I would raise `LLM_REQUESTS_PER_SECOND`.

**How do you reduce hallucination?**
Prompts say to use only facts from the profile; skills are checked against the resume text by an evaluator; company questions
come from the source data with URLs; study-note sample answers carry a reminder to verify them.

**How do you deal with privacy?**
Contact details are masked before the LLM call and before tracing. Names are not removed, and I say so. Tracing can be turned
off or inputs hidden. Only public pages are fetched, robots.txt is respected, and scraping-hostile sites are skipped.

**Why embeddings for the ranker?**
Candidates phrase the same question differently ("PUT vs PATCH"). Agglomerative clustering over sentence embeddings merges them,
and frequency counts distinct sources. It is clustering, not retrieval (this project does not use a vector database yet).

**Why a small model for extraction and a large one for the plan?**
Extraction runs many times on small chunks and a smaller model is enough; the plan and study notes need better writing and
reasoning, so they use the larger model.

**What would you do with more time?**
Larger human-reviewed eval set, prompt versioning compared in LangSmith, retrieval over the candidate's own notes, and a hosted
deployment with authentication.

**Tell me about a bug you fixed.**
Streamlit reran the script when I touched a filter and the results disappeared because they were only rendered inside the
"if button clicked" branch; I moved them into session state. A second one: a slider crashed when there was a single topic
(min equals max); my UI test caught it.
