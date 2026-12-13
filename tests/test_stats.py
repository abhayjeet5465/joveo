"""Checks for the numbers. Run: python tests/test_stats.py"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from scout import stats

NOW = datetime(2026, 1, 31, tzinfo=timezone.utc)


def posting(i, lo=None, hi=None, predicted=False, company="Acme", created="2026-01-25T00:00:00Z"):
    return {"id": str(i), "title": "Data Analyst", "company": company, "location": "X", "created": created,
            "description": "", "salary_min": lo, "salary_max": hi, "salary_predicted": predicted,
            "url": f"http://x/{i}", "country": "us"}


def test_pay():
    assert stats.annual_pay(posting(1, 80_000, 100_000)) == (90_000, "annual")
    assert stats.annual_pay(posting(1, 40, 40)) == (40 * 2080, "hourly")
    assert stats.annual_pay(posting(1, 5_000, 5_000)) == (60_000, "monthly")
    assert stats.annual_pay(posting(1, 80_000, 100_000, predicted=True)) is None  # estimates are not evidence
    assert stats.annual_pay(posting(1)) is None


def test_confidence():
    assert [stats.confidence(n) for n in (30, 29, 10, 9)] == ["High", "Medium", "Medium", "Low"]


def test_compute():
    postings = {str(i): posting(i, 100_000 + i * 10_000, 100_000 + i * 10_000, company=f"Co{i}") for i in range(6)}
    postings["6"] = posting(6, company="Co0")            # no pay
    postings["7"] = posting(7, 500_000, 500_000)         # irrelevant: must not affect pay
    ext = [{"id": str(i), "relevant": True, "skills": ["Postgres", "PostgreSQL", "SQL"]} for i in range(6)]
    ext += [{"id": "6", "relevant": True, "skills": ["postgresql"]}, {"id": "7", "relevant": False, "skills": ["SQL"]}]
    s = stats.compute(postings, ext, market_count=120, country="us", now=NOW)

    assert s["n_relevant"] == 7 and s["n_fetched"] == 8
    assert s["salary"]["median"] == 125_000
    assert round(s["pay_share"], 2) == round(6 / 7, 2)
    # Variants merged and counted once per posting.
    assert s["top_skills"][0] == {"skill": "PostgreSQL", "count": 7}
    assert s["top_skills"][1] == {"skill": "SQL", "count": 6}
    facts = {f["key"]: f for f in s["facts"]}
    assert facts["demand"]["confidence"] == "Low" and facts["demand"]["postings_count"] == 7
    assert all(f["evidence"] for f in s["facts"])        # every fact links to postings


def test_empty():
    s = stats.compute({}, [], 0, "us", now=NOW)
    assert s["n_relevant"] == 0 and s["salary"] is None
    assert s["outlook"] == "Not enough evidence" and s["facts"] == []


def test_number_guard():
    assert stats.numbers_in("Pay is 1,20,000 with 45% and 7 ads.") == {"120000", "45", "7"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
