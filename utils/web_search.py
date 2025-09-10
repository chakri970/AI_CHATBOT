from __future__ import annotations
from ddgs import DDGS   # ✅ use only this
from bs4 import BeautifulSoup
import requests
from typing import List, Dict
from loguru import logger

HEADERS = {"User-Agent": "Mozilla/5.0 (RAGBot)"}


def web_search(query: str, max_results: int = 5) -> List[Dict]:
    """Search DuckDuckGo via ddgs library."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return results
    except Exception as e:
        logger.error(f"web_search error: {e}")
        return []


def fetch_page_text(url: str, timeout: int = 15) -> str:
    """Fetch and clean page text from a URL."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")

        # Remove scripts, styles, etc.
        for s in soup(["script", "style", "noscript"]):
            s.extract()

        text = "\n".join([
            t.get_text(" ", strip=True)
            for t in soup.find_all(["p", "li", "h1", "h2", "h3"])
        ])

        return text[:20000]  # Limit to 20k chars
    except requests.exceptions.Timeout:
        logger.error(f"Timeout fetching {url}")
        return "⚠️ Request timed out."
    except Exception as e:
        logger.error(f"fetch_page_text error: {e}")
        return f"⚠️ Error fetching page: {str(e)}"
