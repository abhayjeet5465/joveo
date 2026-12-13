"""Every number in the brief is computed here, in plain Python. No LLM in this file."""
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

# --- Tunable thresholds, all in one place --------------------------------
HIGH_N, MEDIUM_N = 30, 10          # postings behind an insight: High >= 30, Medium >= 10, else Low
MIN_SALARIES = 5                   # below this, no salary band is given
FRESH_DAYS, STALE_DAYS = 14, 30
HOURS_PER_YEAR = 2080

# country -> (currency, pay below this is hourly, pay below this is monthly)
# ponytail: naive magnitude heuristic; replace with the API's pay-period field if a source provides one.
PAY_RULES = {
    "in": ("INR", 1500, 90_000),
    "us": ("USD", 200, 15_000),
    "gb": ("GBP", 200, 10_000),
}
DEFAULT_PAY_RULE = ("local currency", 200, 10_000)
CURRENCY = {"ca": "CAD", "au": "AUD", "nz": "NZD", "sg": "SGD", "za": "ZAR", "br": "BRL", "pl": "PLN",
            "ch": "CHF", "mx": "MXN", "de": "EUR", "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR",
            "at": "EUR", "be": "EUR"}

# Spelling variants the LLM may still leave unmerged.
SKILL_ALIASES = {"postgres": "postgresql", "js": "javascript", "ts": "typescript", "msexcel": "excel",
                 "microsoftexcel": "excel", "advancedexcel": "excel", "k8s": "kubernetes",
                 "golang": "go", "reactjs": "react", "nodejs": "node", "amazonwebservices": "aws",
                 "ml": "machinelearning", "structuredquerylanguage": "sql", "mssql": "sqlserver"}


def confidence(n: int) -> str:
    return "High" if n >= HIGH_N else "Medium" if n >= MEDIUM_N else "Low"


def annual_pay(posting: dict):
    """Disclosed pay as one annual figure, or None. Returns (amount, how_it_was_converted)."""
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    if posting.get("salary_predicted") or not (lo or hi):
        return None
    value = statistics.mean([v for v in (lo, hi) if v])
    _, hourly_below, monthly_below = PAY_RULES.get(posting.get("country"), DEFAULT_PAY_RULE)
    if value < hourly_below:
        return value * HOURS_PER_YEAR, "hourly"
    if value < monthly_below:
        return value * 12, "monthly"
    return value, "annual"


def skill_key(name: str) -> str:
    key = re.sub(r"[^a-z0-9+#]", "", name.lower())
    return SKILL_ALIASES.get(key, key)


def age_days(posting: dict, now: datetime):
    try:
        return (now - datetime.fromisoformat(posting["created"].replace("Z", "+00:00"))).days
    except (ValueError, KeyError, AttributeError):
        return None


def money(x: float) -> str:
    return f"{round(x, -2):,.0f}"


def compute(postings: dict, extractions: list, market_count: int, country: str, now=None) -> dict:
    """Turn postings + per-posting LLM extractions into stats and a list of traceable facts."""
    now = now or datetime.now(timezone.utc)
    ext = {e["id"]: e for e in extractions if e["id"] in postings}
    # A posting the LLM never returned (failed batch) is kept for demand and pay, but has no skills.
    relevant = [p for pid, p in postings.items() if ext.get(pid, {}).get("relevant", True)]
    n = len(relevant)
    links = lambda ps: [p["url"] for p in ps if p["url"]][:5]
    facts = []

    def fact(key, finding, count, evidence, conf=None):
        facts.append({"key": key, "finding": finding, "postings_count": count,
                      "confidence": conf or confidence(count), "evidence": links(evidence)})

    # --- Demand and volume ---
    fact("demand", f"{n} relevant postings were analysed; the jobs API reports about {market_count} open matches in total.",
         n, relevant)

    ages = [a for a in (age_days(p, now) for p in relevant) if a is not None]
    fresh = sum(a <= FRESH_DAYS for a in ages) / len(ages) if ages else 0.0
    stale = sum(a > STALE_DAYS for a in ages) / len(ages) if ages else 0.0
    if ages:
        fact("recency", f"{fresh:.0%} of postings were posted in the last {FRESH_DAYS} days; "
                        f"the median posting is {statistics.median(ages):.0f} days old.", len(ages), relevant)

    employers = Counter(p["company"] for p in relevant if p["company"])
    if employers:
        top = employers.most_common(5)
        fact("employers", "Top hiring employers: " + ", ".join(f"{c} ({k})" for c, k in top) + ".",
             sum(employers.values()), [p for p in relevant if p["company"] in dict(top)])

    # --- Compensation ---
    currency = PAY_RULES.get(country, (CURRENCY.get(country, "local currency"),))[0]
    paid = [(p, annual_pay(p)) for p in relevant]
    paid = [(p, pay) for p, pay in paid if pay]
    amounts = [pay[0] for _, pay in paid]
    converted = Counter(pay[1] for _, pay in paid)
    share = len(paid) / n if n else 0.0
    salary = None
    if len(amounts) >= MIN_SALARIES:
        q1, med, q3 = statistics.quantiles(amounts, n=4)
        salary = {"currency": currency, "median": med, "q1": q1, "q3": q3, "n": len(amounts)}
        fact("pay", f"Median advertised pay is {currency} {money(med)} a year (middle 50%: {money(q1)} to {money(q3)}); "
                    f"{share:.0%} of postings disclose pay.", len(amounts), [p for p, _ in paid])
    else:
        fact("pay", f"Only {len(amounts)} of {n} postings disclose pay, which is not enough for a reliable salary band.",
             len(amounts), [p for p, _ in paid], conf="Low")

    # --- Skills: counted once per posting, variants merged ---
    holders, spellings = defaultdict(list), defaultdict(Counter)
    for p in relevant:
        for key, name in {skill_key(s): s for s in ext.get(p["id"], {}).get("skills", []) if skill_key(s)}.items():
            holders[key].append(p)
            spellings[key][name.strip()] += 1
    with_skills = sum(1 for p in relevant if ext.get(p["id"], {}).get("skills"))
    ranked = sorted(holders.items(), key=lambda kv: -len(kv[1]))
    top_skills = []
    for key, ps in ranked[:10]:
        name = spellings[key].most_common(1)[0][0]
        top_skills.append({"skill": name, "count": len(ps)})
    # The API returns only the start of each ad, so shares use postings that name at least one skill.
    for (key, ps), s in list(zip(ranked, top_skills))[:5]:
        if len(ps) >= 2:
            fact(f"skill_{key}", f"{s['skill']} is requested in {len(ps)} of the {with_skills} postings that name "
                                 f"any skill ({len(ps) / with_skills:.0%}).", len(ps), ps)

    # --- Hiring outlook: a rule over demand-side signals (supply is not observable from postings) ---
    spread = len(employers) / n if n else 0.0
    points = (2 if market_count >= 2000 else 1 if market_count >= 300 else 0) \
        + (1 if n >= 20 and spread >= 0.7 else 0) \
        + (1 if stale >= 0.3 else 0)
    outlook = "Not enough evidence" if n == 0 else "Hard to fill" if points >= 3 else "Competitive" if points >= 1 else "Favourable"
    signals = (f"{market_count} open matches in the market; {len(employers)} different employers across {n} postings; "
               f"{stale:.0%} of postings older than {STALE_DAYS} days")

    if n == 0:
        facts = []  # nothing was observed, so there is nothing to claim

    return {
        "n_relevant": n, "n_fetched": len(postings), "market_count": market_count,
        "with_skills": with_skills, "salary": salary, "pay_share": share, "pay_converted": dict(converted),
        "top_skills": top_skills, "top_titles": [t for t, _ in Counter(p["title"] for p in relevant).most_common(8)],
        "outlook": outlook, "outlook_signals": signals, "facts": facts,
    }


def numbers_in(text: str) -> set:
    return {m.replace(",", "").rstrip(".") for m in re.findall(r"\d[\d,]*\.?\d*", text)}
