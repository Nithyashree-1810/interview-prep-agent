"""Central configuration. Switch LLM provider with the LLM_PROVIDER env var."""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()

# "main" = quality model (final plan), "fast" = cheap model (bulk extraction).
# Model names change over time; override with LLM_MODEL / FAST_LLM_MODEL.
DEFAULT_MODELS = {
    "groq": {"main": "openai/gpt-oss-120b", "fast": "openai/gpt-oss-20b"},
    "gemini": {"main": "gemini-2.0-flash", "fast": "gemini-2.0-flash"},
    "ollama": {"main": "llama3.1:8b", "fast": "llama3.1:8b"},
}

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1500"))
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "10"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "8"))
FETCH_WORKERS = int(os.getenv("FETCH_WORKERS", "4"))  # pages fetched in parallel
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "1"))
MAX_PLAN_QUESTIONS = int(os.getenv("MAX_PLAN_QUESTIONS", "15"))
# Max LLM requests per second across the whole app (0.25 = 15 per minute)
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "6000"))  # output cap for the main model
LLM_REQUESTS_PER_SECOND = float(os.getenv("LLM_REQUESTS_PER_SECOND", "0.25"))
CLUSTER_DISTANCE_THRESHOLD = float(os.getenv("CLUSTER_DISTANCE_THRESHOLD", "0.35"))
MAX_RESUME_CHARS = 12000
MAX_JD_CHARS = 6000
CACHE_DIR = os.getenv("CACHE_DIR", "data/cache")
CACHE_TTL_DAYS = int(os.getenv("CACHE_TTL_DAYS", "7"))


@lru_cache(maxsize=1)
def _rate_limiter():
    """One limiter shared by every LLM call, including the two parallel graph branches."""
    from langchain_core.rate_limiters import InMemoryRateLimiter

    return InMemoryRateLimiter(
        requests_per_second=LLM_REQUESTS_PER_SECOND,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )


def resolve_model(kind: str = "main") -> str:
    """Model name actually used for kind 'main' | 'fast' (env override wins)."""
    if PROVIDER not in DEFAULT_MODELS:
        raise ValueError(f"Unknown LLM_PROVIDER '{PROVIDER}'. Use groq, gemini or ollama.")
    env_name = "LLM_MODEL" if kind == "main" else "FAST_LLM_MODEL"
    return os.getenv(env_name) or DEFAULT_MODELS[PROVIDER][kind]


def get_llm(kind: str = "main", temperature: float = 0.2):
    """Return a chat model for the configured provider. kind: 'main' | 'fast'."""
    model = resolve_model(kind)

    if PROVIDER == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            temperature=temperature,
            rate_limiter=_rate_limiter(),
            max_retries=1,  # our own retry layer handles the rest; avoids retry stacking
            max_tokens=LLM_MAX_TOKENS if kind == "main" else None,
        )
    if PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            rate_limiter=_rate_limiter(),
            max_retries=1,
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(model=model, temperature=temperature)


@lru_cache(maxsize=1)
def get_embeddings():
    """Free local embeddings (runs on CPU)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
