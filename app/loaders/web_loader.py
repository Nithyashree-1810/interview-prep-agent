"""Polite web page fetcher: respects robots.txt, uses timeouts, returns clean text."""
from functools import lru_cache
from typing import Optional
from urllib import robotparser
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from app.utils.logger import get_logger

log = get_logger(__name__)

USER_AGENT = "InterviewPrepAgent/1.0 (educational project)"
HEADERS = {"User-Agent": USER_AGENT}


@lru_cache(maxsize=64)
def _robots_for(scheme: str, netloc: str):
    """One robots.txt download per site (cached) instead of one per page."""
    try:
        resp = requests.get(f"{scheme}://{netloc}/robots.txt", headers=HEADERS, timeout=5)
        if resp.status_code != 200:
            return None
        rp = robotparser.RobotFileParser()
        rp.parse(resp.text.splitlines())
        return rp
    except Exception:
        return None


def allowed_by_robots(url: str) -> bool:
    parts = urlparse(url)
    rp = _robots_for(parts.scheme, parts.netloc)
    return True if rp is None else rp.can_fetch(USER_AGENT, url)


def fetch_page_text(url: str, max_chars: int = 30000) -> Optional[str]:
    """Return cleaned page text, or None if blocked / failed."""
    if not allowed_by_robots(url):
        log.info("Skipping (robots.txt disallows): %s", url)
        return None
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except Exception as exc:
        log.info("Fetch failed for %s: %s", url, exc)
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    return cleaned[:max_chars] if cleaned else None
