import numpy as np

from app.research.ranker import rank_questions
from app.schemas import ExperienceQuestion


class FakeEmbeddings:
    VECTORS = {
        "What is a Python decorator?": [1.0, 0.0],
        "Explain decorators in Python": [0.98, 0.05],
        "What is a database index?": [0.0, 1.0],
    }

    def embed_documents(self, texts):
        return [self.VECTORS[t] for t in texts]


def _q(text, url):
    return ExperienceQuestion(question=text, source_url=url)


def test_duplicates_are_merged_and_ranked_first():
    qs = [
        _q("What is a Python decorator?", "https://a.example"),
        _q("Explain decorators in Python", "https://b.example"),
        _q("What is a database index?", "https://c.example"),
    ]
    ranked = rank_questions(qs, embeddings=FakeEmbeddings(), threshold=0.2)
    assert len(ranked) == 2
    assert ranked[0].frequency == 2
    assert set(ranked[0].sources) == {"https://a.example", "https://b.example"}
    assert ranked[1].frequency == 1


def test_empty_input():
    assert rank_questions([], embeddings=FakeEmbeddings()) == []
