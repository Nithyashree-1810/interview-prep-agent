import pytest


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Never read or write the real data/cache during tests."""
    monkeypatch.setattr("app.utils.cache.CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture(autouse=True)
def tracing_off(monkeypatch):
    """Tests must not depend on the developer's .env: no tracing, no keys, no uploads to LangSmith."""
    for var in (
        "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
        "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    # langsmith caches environment lookups, so deleting the variable alone is not enough
    try:
        from langsmith.utils import get_env_var

        get_env_var.cache_clear()
    except Exception:
        pass
    yield
    try:
        from langsmith.utils import get_env_var

        get_env_var.cache_clear()
    except Exception:
        pass