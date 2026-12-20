# Architecture

## 1. The LangGraph (generated from the code)

This diagram is produced by `build_graph().get_graph().draw_mermaid()`, so it always matches
`app/graph/workflow.py`. The resume branch and the research branch run **in parallel**;
`generate_plan` is a fan-in join that waits for both.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	parse_resume(parse_resume)
	analyze_jd(analyze_jd)
	research_company(research_company)
	extract_questions(extract_questions)
	rank_questions(rank_questions)
	generate_plan(generate_plan)
	__end__([<p>__end__</p>]):::last
	__start__ --> parse_resume;
	__start__ --> research_company;
	analyze_jd --> generate_plan;
	extract_questions --> rank_questions;
	parse_resume --> analyze_jd;
	rank_questions --> generate_plan;
	research_company --> extract_questions;
	generate_plan --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 2. System view

```mermaid
flowchart LR
    UI[Streamlit UI] -- "POST /analyze/stream (NDJSON progress)" --> API[FastAPI]
    UI -- "POST /concepts/explain" --> API
    UI -- "POST /feedback (thumbs up/down)" --> API
    API --> PII[Mask email / phone / LinkedIn]
    PII --> G[LangGraph StateGraph]
    G --> LLM[(Free LLM: Groq / Gemini / Ollama)]
    G --> WEB[Search + polite page fetch<br/>robots.txt respected]
    G --> EMB[Local sentence-transformer embeddings]
    G --> CACHE[(Disk cache: pages, extractions, notes)]
    G -. "traces" .-> LS[(LangSmith)]
    API -. "feedback on trace id" .-> LS
    EV[evals/run_eval.py] -- "datasets + experiments" --> LS
    EV --> G
```

## 3. What each node does

| Node | Input | Output | Notes |
|---|---|---|---|
| `parse_resume` | resume text | `ResumeProfile` (skills, projects, roles) | Structured output with fallback parser |
| `analyze_jd` | profile + JD | `JDAnalysis` (matched / missing skills) | Runs after `parse_resume` |
| `research_company` | company + role | list of pages | Search, robots.txt check, **parallel** page fetch, cached |
| `extract_questions` | pages | questions with round + topic | Per-chunk, **cached per chunk**, small/fast model |
| `rank_questions` | questions | ranked unique questions | Embeddings + agglomerative clustering; frequency = number of distinct sources |
| `generate_plan` | everything above | `InterviewPrep` | Company questions are added from data (never rewritten by the LLM); fallback plan if the LLM fails |

## 4. Key design decisions

| Decision | Why |
|---|---|
| LangGraph instead of one long chain | Two independent branches can run in parallel, each step is an inspectable span, and progress can be streamed per node |
| Native structured output **with a JSON-prompt fallback** | Free models sometimes answer in prose instead of calling the tool (`tool_use_failed`); the fallback parses the reply and keeps the run alive |
| Company questions inserted from data, not generated | Exact wording and real source links; no chance of the model inventing a "reported" question |
| Shared `InMemoryRateLimiter` | Keeps both parallel branches under the free-tier request limit instead of hitting 429 storms |
| Small model for bulk extraction, large model for the plan | Cheaper and faster where quality matters less |
| Per-chunk extraction cache | Re-running a company skips almost every LLM call |
| Evals use fixed synthetic pages | Repeatable scores: differences come from the model/prompt/code, not from today's search results |
| Contact details masked before the LLM and before tracing | Traces upload prompts to LangSmith; a resume contains personal data |

## 5. Why a run takes 1-2 minutes (and what is done about it)

1. **Rate limiter (by design):** about 13 LLM calls per run at one request every 4 seconds.
2. **Web research:** several search engines plus page fetching; pages are now fetched in parallel and robots.txt is cached per site.
3. **Reasoning models** think before answering; the plan and study notes are long outputs.
4. **Fan-in join:** the plan waits for the slower (research) branch.

Mitigations: parallel branches, parallel page fetch, per-chunk and per-page caching,
and **live progress** over NDJSON so the user sees each step finish instead of a spinner.
