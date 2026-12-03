"""Part A, Task 2: pull every ticket from the paginated, rate-limited service. Usage: python part_a_ingest.py"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5


def auth_headers():
    # The token is never printed or logged; demo-key is the public default of the offline stand-in.
    return {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Return (rows, stats). Retries 429 and timeouts with backoff; 400/401 raise at once."""
    headers = auth_headers() if headers is None else headers
    rows, page, fails = [], 1, 0
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}

    def wait(seconds):
        stats["simulated_wait_seconds"] += seconds
        sleep(seconds)

    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            fails += 1
            if fails >= MAX_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, fails))
            wait(2 ** (fails - 1))
            continue
        if resp.status_code in (400, 401):
            raise RuntimeError("HTTP %d from ticket service (not retried)" % resp.status_code)
        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            fails += 1
            if fails >= MAX_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, fails))
            retry_after = resp.headers.get("Retry-After")
            wait(int(retry_after) if retry_after is not None else 2 ** (fails - 1))
            continue
        fails = 0
        data = resp.json()
        if not data:
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1
    return rows, stats


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def main():
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = dedupe(rows)
    api = MockTicketAPI()
    try:
        fetch_all(api, sleep=lambda s: None, headers={})
        status = None
    except RuntimeError as e:
        status = int(str(e).split()[1])
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique), "duplicates_removed": len(rows) - len(unique),
              **stats, "auth_failure_status": status, "auth_failure_retried": api.calls > 1}
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
