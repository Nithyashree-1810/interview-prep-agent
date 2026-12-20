"""Cluster near-duplicate questions and rank them by how many sources report them."""
from collections import Counter
from typing import List, Optional

import numpy as np
from langsmith import traceable
from sklearn.cluster import AgglomerativeClustering

from app.config import CLUSTER_DISTANCE_THRESHOLD, get_embeddings
from app.schemas import ExperienceQuestion, RankedQuestion
from app.utils.rounds import normalize_round


def _trace_inputs(inputs: dict) -> dict:
    return {"num_questions": len(inputs.get("questions") or []), "threshold": inputs.get("threshold")}


def _trace_outputs(outputs) -> dict:
    ranked = outputs if isinstance(outputs, list) else []
    return {"num_unique": len(ranked), "top": [r.model_dump() for r in ranked[:5]]}


@traceable(name="cluster_and_rank_questions", run_type="chain",
           process_inputs=_trace_inputs, process_outputs=_trace_outputs)
def rank_questions(
    questions: List[ExperienceQuestion],
    embeddings=None,
    threshold: Optional[float] = None,
) -> List[RankedQuestion]:
    if not questions:
        return []

    threshold = CLUSTER_DISTANCE_THRESHOLD if threshold is None else threshold
    embeddings = embeddings or get_embeddings()

    texts = [q.question.strip() for q in questions]
    vecs = np.array(embeddings.embed_documents(texts), dtype=float)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms

    if len(texts) == 1:
        labels = np.array([0])
    else:
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=threshold,
            metric="cosine",
            linkage="average",
        ).fit_predict(vecs)

    ranked: List[RankedQuestion] = []
    for label in sorted(set(labels)):
        idx = np.where(labels == label)[0]
        centroid = vecs[idx].mean(axis=0)
        best = idx[int(np.argmax(vecs[idx] @ centroid))]  # most representative wording
        rep = questions[best]
        sources = sorted({questions[i].source_url for i in idx if questions[i].source_url})

        # Round: most common specific round reported across the cluster
        rounds = [normalize_round(questions[i].round) for i in idx]
        specific = [r for r in rounds if r != "General"]
        round_ = Counter(specific).most_common(1)[0][0] if specific else "General"

        ranked.append(
            RankedQuestion(
                question=rep.question,
                round=round_,
                topic=rep.topic,
                frequency=len(sources) or len(idx),
                sources=sources,
            )
        )

    ranked.sort(key=lambda r: (-r.frequency, r.question))
    return ranked
