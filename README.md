# 🎯 Interview Prep Agent

An AI agent that reads your **resume**, compares it with a **job description**, researches **real interview
experiences** shared online for the target company, and produces a personalised, source-cited preparation plan:
questions grouped by interview round, concepts to study, and detailed study notes written around *your own* projects.

Built with **LangChain**, **LangGraph** and **LangSmith**, running on **free LLMs** (Groq, Gemini, or local Ollama),
FastAPI and Streamlit.

> Add a screenshot or GIF of the UI and of a LangSmith trace here (`docs/screenshots/`). Recruiters click on visuals first.

## What it does

| | |
|---|---|
| 📄 **Resume + JD analysis** | Extracts skills, projects and roles; finds matched and missing skills |
| 🌐 **Company research** | Searches the web, fetches public pages (robots.txt respected), extracts the questions candidates say they were asked |
| 🔁 **Dedupe and rank** | Embedding clustering merges the same question reported in different words; ranked by number of sources |
| 🎯 **By round** | Online Assessment / Technical / Managerial / HR, plus a category view |
| 📚 **Concepts to know** | On-demand, detailed study notes tied to your projects, with a sample answer and follow-ups |
| 👀 **Live progress** | Each pipeline step streams to the UI as it finishes |
| 🔬 **Observability and evals** | LangSmith traces, user feedback on traces, dataset-based evaluation |

## Architecture

The diagram below is generated from the code (`build_graph().get_graph().draw_mermaid()`). Full details in
[docs/architecture.md](docs/architecture.md).

```mermaid
graph TD;
	__start__([__start__])
	parse_resume(parse_resume)
	analyze_jd(analyze_jd)
	research_company(research_company)
	extract_questions(extract_questions)
	rank_questions(rank_questions)
	generate_plan(generate_plan)
	__end__([__end__])
	__start__ --> parse_resume;
	__start__ --> research_company;
	parse_resume --> analyze_jd;
	research_company --> extract_questions;
	extract_questions --> rank_questions;
	analyze_jd --> generate_plan;
	rank_questions --> generate_plan;
	generate_plan --> __end__;
```

The resume branch and the research branch run **in parallel**; `generate_plan` joins them.

## LangChain, LangGraph and LangSmith: what this project demonstrates

| Concept | Where |
|---|---|
| **LangGraph** `StateGraph` with typed state | `app/graph/state.py`, `workflow.py` |
| Parallel branches and a **fan-in join** (`add_edge([a, b], c)`) | `app/graph/workflow.py` |
| State **reducer** (`Annotated[list, operator.add]`) so parallel nodes can both add notes | `app/graph/state.py` |
| **Streaming** graph execution (`stream_mode=["updates","values"]`) → live UI progress | `workflow.stream_workflow`, `/analyze/stream` |
| Graph visualisation exported to Mermaid | `docs/architecture.md` |
| **LCEL** chains: `prompt \| llm.with_structured_output(Schema)` | `app/chains/` |
| **Structured output** with Pydantic schemas | `app/schemas/` |
| `with_fallbacks` (JSON-prompt parser when tool calling fails) and `with_retry` | `app/chains/base.py` |
| `batch(..., max_concurrency=, return_exceptions=True)` | `app/graph/nodes.py` |
| Shared `InMemoryRateLimiter` for free-tier limits | `app/config.py` |
| Document loaders and splitters (`PyPDFLoader`, `RecursiveCharacterTextSplitter`) | `app/loaders/`, `nodes.py` |
| Provider-agnostic chat models (Groq / Gemini / Ollama behind one `get_llm`) | `app/config.py` |
| Local HuggingFace embeddings + clustering | `app/research/ranker.py` |
| **LangSmith tracing**: root run name, tags, metadata, named chains | `app/utils/tracing.py`, `chains/base.py` |
| Custom spans with `@traceable` (`process_inputs/outputs` keep traces small) | `research/search.py`, `research/ranker.py` |
| **Feedback on traces** (`create_feedback`) from the UI | `/feedback`, `ui/streamlit_app.py` |
| **LangSmith datasets and experiments** (`evaluate`) | `evals/run_eval.py` |
| Code evaluators and an **LLM-as-judge** | `evals/evaluators.py` |
| Privacy: masking personal data before LLM calls and traces | `app/utils/privacy.py` |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows cmd: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

Edit `.env`: set `GROQ_API_KEY` (free at console.groq.com). Optional: LangSmith keys (see below).

```bash
uvicorn app.main:app --reload          # terminal 1: API on :8000 (docs at /docs)
streamlit run ui/streamlit_app.py      # terminal 2: UI on :8501
pytest                                 # tests need no API keys
```

Using Ollama instead? Run `ollama pull llama3.1:8b` and set `LLM_PROVIDER=ollama`.
Model names change; override with `LLM_MODEL` / `FAST_LLM_MODEL` if a provider retires one.

## Observability and evaluation with LangSmith

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=interview-prep-agent
```

Every run then appears as a trace: `interview_prep_run` → one span per LangGraph node → named chains and LLM calls.
Full walkthrough in [docs/langsmith.md](docs/langsmith.md).

```bash
python -m evals.run_eval --local                          # score the pipeline locally, no account needed
python -m evals.run_eval --langsmith --prefix baseline    # upload an experiment to LangSmith
python -m evals.run_eval --langsmith --prefix v2 --llm-judge
```

Evaluation uses 3 synthetic candidates with fixed interview-experience pages, and 7 automated evaluators
(hallucinated skills, skill-gap F1, question grounding, duplicate merging, plan structure, personalisation,
reliability) plus an optional LLM-as-judge.

### My results

Run `python -m evals.run_eval --local` and paste your own numbers here (do not copy anyone else's):

| Metric | Score |
|---|---|
| skills_grounded | _fill in_ |
| jd_gap_f1 | _fill in_ |
| company_questions_grounded | _fill in_ |
| duplicates_merged | _fill in_ |
| plan_structure | _fill in_ |
| project_questions_personalised | _fill in_ |
| plan_generated_ok | _fill in_ |
| Model / provider | _fill in_ |

## Performance: why a run takes 1-2 minutes

A run makes about 13 LLM calls, and the rate limiter deliberately allows one request every 4 seconds
(`LLM_REQUESTS_PER_SECOND=0.25`) so free tiers do not return HTTP 429. Web search and page fetching add more.
What is done about it: parallel branches, parallel page fetching, a robots.txt cache, per-chunk extraction caching
(a repeat run skips almost every LLM call), and **live step-by-step progress** in the UI. Raise
`LLM_REQUESTS_PER_SECOND` if your plan allows it.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `gemini` or `ollama` |
| `LLM_MODEL` / `FAST_LLM_MODEL` | provider defaults | Model for the plan/notes and for bulk extraction |
| `LLM_REQUESTS_PER_SECOND` | `0.25` | Shared rate limit across all LLM calls |
| `MAX_CHUNKS`, `CHUNK_SIZE` | `10`, `1500` | How much web text is sent to the LLM |
| `MAX_PAGES`, `FETCH_WORKERS` | `8`, `4` | Pages fetched, and in how many threads |
| `LLM_MAX_TOKENS` | `6000` | Output cap for the main model |
| `TAVILY_API_KEY` | empty | Cleaner search results; DuckDuckGo is used without it |
| `CACHE_TTL_DAYS` | `7` | How long cached pages/extractions/notes live |
| `LANGSMITH_*` | off | Tracing (see above) |

## Project structure

```
app/
  api/routes.py        /analyze, /analyze/stream, /concepts/explain, /feedback, /health
  chains/              LangChain chains (+ base.py: structured output with fallback)
  graph/               LangGraph state, nodes, workflow, streaming
  research/            search + parallel fetch, embedding-based ranking
  schemas/  prompts/   Pydantic models and prompt templates
  utils/               cache, tracing helpers, PII masking, round normalisation
ui/streamlit_app.py    live progress, rounds/categories, concept notes, feedback
evals/                 dataset, evaluators, runner (local or LangSmith)
tests/                 offline tests (fake models, no API keys)
docs/                  architecture, LangSmith guide, resume pack
```

## Responsible use

- Only public pages are fetched; `robots.txt` is respected; sites that forbid scraping (Glassdoor, LinkedIn, Indeed,
  Quora) are skipped; every company question shows its source link.
- Candidate-reported questions are unverified: treat them as hints, not guarantees.
- Emails, phone numbers and LinkedIn URLs are masked before text reaches the LLM or LangSmith. **Names are not removed.**
  Use `LANGSMITH_HIDE_INPUTS=true` to keep inputs out of traces entirely.
- Study-note "sample answers" are drafts: edit anything that does not match what you actually did.

## Limitations and roadmap

- Search quality varies by company; small companies may have no public experiences (the app says so and falls back
  to resume + JD).
- Evaluators are heuristics (token overlap, string matching); the LLM judge is subjective.
- Next: add retrieval over the candidate's own notes (RAG), human-reviewed eval examples from low-rated traces,
  a prompt-version comparison dashboard, deployment on a free host.

## License

MIT, see [LICENSE](LICENSE).
