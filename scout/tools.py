"""The jobs API as a LangChain tool. Swap the API by changing this file only."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx
from langchain_core.tools import tool

CACHE_DIR = Path(".cache")
CACHE_HOURS = 24
PAGE_SIZE = 50  # Adzuna maximum


def _get(url: str, params: dict) -> dict:
    """GET with a disk cache (API calls are scarce) and backoff on rate limits and timeouts."""
    key = hashlib.sha256(json.dumps([url, params], sort_keys=True).lower().encode()).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.json"
    if path.exists() and time.time() - path.stat().st_mtime < CACHE_HOURS * 3600:
        return json.loads(path.read_text(encoding="utf-8"))

    auth = {"app_id": os.environ["ADZUNA_APP_ID"], "app_key": os.environ["ADZUNA_APP_KEY"]}
    last_error = "unknown error"
    for attempt in range(3):
        try:
            r = httpx.get(url, params={**params, **auth}, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                last_error = f"HTTP {r.status_code}"
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            data = r.json()
            CACHE_DIR.mkdir(exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
            return data
        except httpx.HTTPStatusError as e:  # 4xx other than 429: retrying will not help
            raise RuntimeError(f"HTTP {e.response.status_code}") from None
        except (httpx.TransportError, ValueError) as e:
            last_error = type(e).__name__
            time.sleep(2 ** attempt)
    raise RuntimeError(last_error)


def _clean(job: dict, country: str) -> dict:
    return {
        "id": str(job.get("id", "")),
        "title": (job.get("title") or "").strip(),
        "company": ((job.get("company") or {}).get("display_name") or "").strip(),
        "location": ((job.get("location") or {}).get("display_name") or "").strip(),
        "created": job.get("created") or "",
        "description": (job.get("description") or "").strip(),
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        # Adzuna fills in an estimate when the ad has no pay. An estimate is not evidence.
        "salary_predicted": str(job.get("salary_is_predicted", "0")) == "1",
        # Adzuna appends our app id as a tracking parameter; keep it out of briefs.
        "url": re.sub(r"[?&]utm_\w+=[^&]*", "", job.get("redirect_url") or ""),
        "country": country,
    }


@tool(response_format="content_and_artifact")
def search_jobs(title: str, location: str, country: str, max_days_old: int = 45, page: int = 1):
    """Search live job postings.

    Args:
        title: one job title to search for, e.g. "Data Analyst". One title per call.
        location: city or region name. Use "" to search the whole country.
        country: two-letter country code, e.g. "in", "us", "gb".
        max_days_old: only postings newer than this many days.
        page: results page, starting at 1. Each page has up to 50 postings.
    """
    country = country.lower().strip()
    params = {"title_only": title, "results_per_page": PAGE_SIZE, "max_days_old": max_days_old}
    if location.strip():
        params["where"] = location
    query = f'"{title}" in {location or "whole country"} ({country}), last {max_days_old} days, page {page}'
    try:
        data = _get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}", params)
    except Exception as e:
        # The model and the run notes both see this; the run carries on.
        return f"Search failed for {query}: {e}", {"query": query, "error": str(e), "postings": [], "count": 0}

    postings = [_clean(j, country) for j in data.get("results", [])]
    count = data.get("count", len(postings))
    sample = "; ".join(p["title"] for p in postings[:5])
    content = f"{query}: {count} total matches, {len(postings)} returned on this page. Sample titles: {sample or 'none'}"
    return content, {"query": query, "postings": postings, "count": count}
