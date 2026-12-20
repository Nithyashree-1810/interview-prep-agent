"""Evaluate the interview-prep pipeline.

    python -m evals.run_eval --local                      # no LangSmith account needed
    python -m evals.run_eval --langsmith --prefix baseline   # upload an experiment to LangSmith
    python -m evals.run_eval --langsmith --prefix gpt-oss-120b --llm-judge
    python -m evals.run_eval --upload-dataset             # only create/refresh the LangSmith dataset

The pipeline runs on fixed, synthetic example pages instead of the live web, so scores are repeatable
and differences between two experiments come from the model/prompt/code, not from search results.
"""
import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.config import PROVIDER, resolve_model
from app.graph.workflow import run_workflow
from evals.evaluators import CODE_EVALUATORS, make_llm_judge

DATA_FILE = Path(__file__).parent / "data" / "examples.json"
RESULTS_DIR = Path(__file__).parent / "results"
DEFAULT_DATASET = "interview-prep-eval-v1"


def load_examples(limit: Optional[int] = None) -> List[dict]:
    examples = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return examples[:limit] if limit else examples


def target(inputs: dict) -> dict:
    """The system under test: the full LangGraph pipeline, with the web replaced by fixed pages."""
    return run_workflow(
        inputs["resume_text"], inputs["jd_text"], inputs["company"], inputs["role"], pages=inputs["pages"]
    )


def run_local(examples: List[dict], evaluators: List[Callable]) -> List[dict]:
    """Run every example through the pipeline and score it. Returns one row per example."""
    rows = []
    for ex in examples:
        started = time.perf_counter()
        try:
            outputs = target(ex["inputs"])
            error = None
        except Exception as exc:  # a crashed run is a result too: it scores 0 everywhere
            outputs, error = None, str(exc)
        row = {"id": ex["id"], "seconds": round(time.perf_counter() - started, 1), "error": error, "scores": {}, "comments": {}}
        for evaluator in evaluators:
            name = evaluator.__name__
            if outputs is None:
                row["scores"][name], row["comments"][name] = 0.0, "pipeline crashed"
                continue
            try:
                res = evaluator(ex["inputs"], outputs, ex["reference"])
                row["scores"][res["key"]], row["comments"][res["key"]] = res["score"], res.get("comment", "")
            except Exception as exc:
                row["scores"][name], row["comments"][name] = 0.0, f"evaluator error: {exc}"
        rows.append(row)
    return rows


def summarise(rows: List[dict]) -> Dict[str, float]:
    keys = sorted({k for r in rows for k in r["scores"]})
    return {k: round(statistics.mean(r["scores"].get(k, 0.0) for r in rows), 3) for k in keys}


def print_report(rows: List[dict]) -> None:
    keys = sorted({k for r in rows for k in r["scores"]})
    width = max(len(k) for k in keys) + 2
    print("\n" + "metric".ljust(width) + "".join(r["id"][:18].ljust(20) for r in rows) + "mean")
    for k in keys:
        cells = "".join(f"{r['scores'].get(k, 0.0):<20.2f}" for r in rows)
        print(k.ljust(width) + cells + f"{summarise(rows)[k]:.2f}")
    print("\n" + "seconds".ljust(width) + "".join(f"{r['seconds']:<20}" for r in rows))
    for r in rows:
        for k, c in r["comments"].items():
            if r["scores"].get(k, 1) < 1:
                print(f"  - {r['id']} / {k}: {c}")
        if r["error"]:
            print(f"  ! {r['id']} crashed: {r['error']}")


def ensure_dataset(client, name: str, examples: List[dict]):
    """Create the LangSmith dataset once (examples keep their inputs and reference outputs)."""
    if client.has_dataset(dataset_name=name):
        return client.read_dataset(dataset_name=name)
    dataset = client.create_dataset(
        name, description="Synthetic candidates + fixed interview-experience pages for the interview-prep agent."
    )
    client.create_examples(
        dataset_id=dataset.id,
        examples=[{"inputs": ex["inputs"], "outputs": ex["reference"], "metadata": {"id": ex["id"]}} for ex in examples],
    )
    return dataset


def run_langsmith(examples: List[dict], evaluators: List[Callable], dataset: str, prefix: str) -> None:
    from langsmith import Client
    from langsmith.evaluation import evaluate

    client = Client()
    ensure_dataset(client, dataset, examples)
    results = evaluate(
        target,
        data=dataset,
        evaluators=evaluators,
        experiment_prefix=prefix,
        max_concurrency=1,  # free-tier models are rate limited; run examples one at a time
        metadata={"provider": PROVIDER, "main_model": resolve_model("main"), "fast_model": resolve_model("fast")},
    )
    print(f"\nExperiment finished: {results.experiment_name}")
    print("Open LangSmith -> Datasets & Experiments -> " + dataset + " to compare it with earlier experiments.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true", help="score locally, no LangSmith account needed")
    mode.add_argument("--langsmith", action="store_true", help="run as a LangSmith experiment")
    mode.add_argument("--upload-dataset", action="store_true", help="only create the LangSmith dataset")
    parser.add_argument("--prefix", default="baseline", help="experiment name prefix (LangSmith mode)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, help="only run the first N examples")
    parser.add_argument("--llm-judge", action="store_true", help="add the LLM-as-judge usefulness score")
    args = parser.parse_args()

    examples = load_examples(args.limit)
    evaluators = list(CODE_EVALUATORS) + ([make_llm_judge()] if args.llm_judge else [])

    if args.upload_dataset:
        from langsmith import Client

        ensure_dataset(Client(), args.dataset, examples)
        print(f"Dataset '{args.dataset}' is ready in LangSmith.")
    elif args.langsmith:
        run_langsmith(examples, evaluators, args.dataset, args.prefix)
    else:
        rows = run_local(examples, evaluators)
        print_report(rows)
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{resolve_model('main').replace('/', '_')}.json"
        out.write_text(json.dumps({"model": resolve_model("main"), "summary": summarise(rows), "rows": rows}, indent=2))
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
