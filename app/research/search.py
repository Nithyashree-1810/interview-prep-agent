"""Find and fetch pages with interview experiences for a company/role."""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from langsmith import traceable

from app.config import FETCH_WORKERS, MAX_PAGES
from app.loaders.web_loader import fetch_page_text
from app.utils.cache import cached
from app.utils.logger import get_logger

log = get_logger(__name__)

# Sites that generally forbid scraping or sit behind logins; we don't fetch them.
BLOCKED_DOMAINS = ("glassdoor.", "linkedin.com", "indeed.com", "quora.com")


def _queries(company: str, role: str) -> List[str]:
    return [
        f"{company} {role} interview experience",
        f"{company} interview questions asked technical round",
        f"{company} {role} interview reddit",
        f"{company} interview process rounds",
    ]


def _search_tavily(query: str, n: int) -> List[str]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    return [r["url"] for r in client.search(query, max_results=n).get("results", [])]


def _search_ddg(query: str, n: int) -> List[str]:
    try:
        from ddgs import DDGS
    except ImportError:  # older package name
        from duckduckgo_search import DDGS
    results = DDGS().text(query, max_results=n) or []
    return [r.get("href") or r.get("url") for r in results if r.get("href") or r.get("url")]


def search_urls(company: str, role: str, per_query: int = 5) -> List[str]:
    use_tavily = bool(os.getenv("TAVILY_API_KEY"))
    urls: List[str] = []
    for query in _queries(company, role):
        try:
            found = _search_tavily(query, per_query) if use_tavily else _search_ddg(query, per_query)
        except Exception as exc:
            log.warning("Search failed for '%s': %s", query, exc)
            found = []
        urls.extend(found)
        time.sleep(0.5)  # be gentle with free search endpoints

    seen, unique = set(), []
    for url in urls:
        if url in seen or any(domain in url for domain in BLOCKED_DOMAINS):
            continue
        seen.add(url)
        unique.append(url)
    return unique[:MAX_PAGES]


def _fetch_pages(company: str, role: str) -> List[Dict[str, str]]:
    urls = search_urls(company, role)
    # Network-bound work: fetch pages in parallel threads instead of one after another
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        texts = list(pool.map(fetch_page_text, urls))
    return [{"url": u, "text": t} for u, t in zip(urls, texts) if t]


def _summarise_pages(pages: List[Dict[str, str]]) -> dict:
    """Keep traces small and free of full page text: only URLs and sizes are logged."""
    return {"pages": [{"url": p["url"], "chars": len(p["text"])} for p in pages or []]}


@traceable(name="web_research", run_type="retriever", process_outputs=_summarise_pages)
def fetch_pages(company: str, role: str) -> List[Dict[str, str]]:
    """Cached: returns [{'url': ..., 'text': ...}, ...]."""
    key = f"{company.strip().lower()}|{role.strip().lower()}"
    return cached("pages", key, lambda: _fetch_pages(company, role))
