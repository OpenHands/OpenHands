# DRAFT 2: see ../factory-metrics/DRAFTS.md for how the drafts differ.
"""Seed a factory on the PR #901 service and record the reads the sample cards make."""

import json
from datetime import datetime, timedelta, timezone

import httpx

BASE = "http://127.0.0.1:8777/api/automation/v1"
c0 = None
H = {"Authorization": "Bearer devkey"}
NOW = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)
c = httpx.Client(base_url=BASE, headers=H, timeout=30, follow_redirects=True)


def ok(r, code=None):
    if code and r.status_code != code or (not code and r.status_code >= 300):
        raise SystemExit(f"{r.request.method} {r.request.url} -> {r.status_code} {r.text}")
    return r.json() if r.content else None


KEYS = {
    "prs_merged": {"type": "number"},
    "review_cost_usd": {"type": "number"},
    "review_passed": {"type": "boolean"},
    "open_prs": {"type": "number", "kind": "level", "reporting": "periods", "grain": "hour"},
    "merged_daily": {"type": "number", "reporting": "periods", "grain": "day"},
    "queue_depth": {"type": "number", "kind": "level"},
}
factory = ok(c.post("/factories", json={"name": "Metric card sample", "outcome_keys": KEYS}), 201)
fid = factory["id"]
auto = ok(c.post("/", json={
    "name": "code-review", "factory_id": fid,
    "trigger": {"type": "cron", "schedule": "0 0 1 1 *"},
    "tarball_path": "https://qa.invalid/x.tgz", "entrypoint": "bash run.sh",
}), 201)
aid = auto["id"]
second = ok(c.post("/", json={
    "name": "issue-to-pr", "factory_id": fid,
    "trigger": {"type": "cron", "schedule": "0 0 1 1 *"},
    "tarball_path": "https://qa.invalid/x.tgz", "entrypoint": "bash run.sh",
}), 201)["id"]


def submit(automation, **body):
    ok(c.post("/outcomes", params={"automation_id": automation}, json=body), 201)


iso = lambda d: d.isoformat().replace("+00:00", "Z")
# 60 days of merged PRs and review costs, deterministic.
for day in range(60):
    d = NOW - timedelta(days=day)
    n = (day * 7 + 3) % 5 + (1 if day % 7 not in (5, 6) else 0)
    for i in range(n):
        at = d.replace(hour=9 + i, minute=10)
        submit(aid, values=[{"key": "prs_merged", "type": "number", "value": 1}],
               effective_at=iso(at), dedupe_key=f"acme/api#{day}-{i}")
        cost = round(0.4 + ((day * 13 + i * 7) % 17) / 20, 2)
        submit(aid, values=[{"key": "review_cost_usd", "type": "number", "value": cost},
                            {"key": "review_passed", "type": "boolean", "value": (day + i) % 4 != 0}],
               effective_at=iso(at))
    if day >= 1:
        submit(second, values=[{"key": "merged_daily", "type": "number", "value": n + 1}],
               period=d.strftime("%Y-%m-%d"))
# Hourly level: open PRs over the last 48 hours, from two automations.
for h in range(48, 0, -1):
    t = (NOW - timedelta(hours=h)).strftime("%Y-%m-%dT%H")
    submit(aid, values=[{"key": "open_prs", "type": "number", "value": 10 + (h % 6)}], period=t)
    submit(second, values=[{"key": "open_prs", "type": "number", "value": 3 + (h % 3)}], period=t)
# Event level: queue depth readings.
for m in range(10):
    submit(aid, values=[{"key": "queue_depth", "type": "number", "value": 4 + m % 3}],
           effective_at=iso(NOW - timedelta(minutes=50 - m * 5)))


def agg(key, op, since=None, until=None, group_by="none", expect=200):
    params = {"key": key, "operation": op, "group_by": group_by}
    if since:
        params["since"] = iso(since)
    if until:
        params["until"] = iso(until)
    r = c.get(f"/factories/{fid}/outcomes/aggregate", params=params)
    assert r.status_code == expect, (key, op, r.status_code, r.text)
    return r.json()


day0 = NOW.replace(hour=0)
out = {"factory": ok(c.get(f"/factories/{fid}")), "reads": {}}
R = out["reads"]
R["prs_merged.sum.7d"] = agg("prs_merged", "sum", NOW - timedelta(days=7), NOW)
R["prs_merged.sum.prev7d"] = agg("prs_merged", "sum", NOW - timedelta(days=14), NOW - timedelta(days=7))
R["prs_merged.sum.30d.day"] = agg("prs_merged", "sum", NOW - timedelta(days=30), NOW, "day")
R["review_cost_usd.avg.30d"] = agg("review_cost_usd", "avg", NOW - timedelta(days=30), NOW)
R["review_cost_usd.avg.prev30d"] = agg("review_cost_usd", "avg", NOW - timedelta(days=60), NOW - timedelta(days=30))
R["review_passed.count_true.30d"] = agg("review_passed", "count_true", NOW - timedelta(days=30), NOW)
R["review_passed.count.30d"] = agg("review_passed", "count", NOW - timedelta(days=30), NOW)
R["review_passed.count_true.prev30d"] = agg("review_passed", "count_true", NOW - timedelta(days=60), NOW - timedelta(days=30))
R["review_passed.count.prev30d"] = agg("review_passed", "count", NOW - timedelta(days=60), NOW - timedelta(days=30))
R["open_prs.last.all"] = agg("open_prs", "last")
R["open_prs.last.7d.day"] = agg("open_prs", "last", NOW - timedelta(days=7), NOW, "day")
R["queue_depth.last.all"] = agg("queue_depth", "last")
R["merged_daily.sum.7d_whole"] = agg("merged_daily", "sum", day0 - timedelta(days=7), day0)
R["merged_daily.sum.7d_rolling"] = agg("merged_daily", "sum", NOW - timedelta(days=7), NOW)
R["empty.sum"] = agg("prs_merged", "sum", NOW + timedelta(days=-400), NOW - timedelta(days=399))
# Refusals the card descriptor validator must mirror.
R["refuse.open_prs.sum"] = agg("open_prs", "sum", expect=422)
R["refuse.prs_merged.last"] = agg("prs_merged", "last", expect=422)
R["refuse.queue_depth.avg"] = agg("queue_depth", "avg", expect=422)
R["refuse.review_passed.sum"] = agg("review_passed", "sum", expect=422)
R["allow.open_prs.avg"] = agg("open_prs", "avg")
print(json.dumps(out, indent=1))
