import json, os, re, time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    if headers is None:
        headers = {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}
    rows, page = [], 1
    st = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
          "timeouts": 0, "simulated_wait_seconds": 0}
    while True:
        fails = 0
        while True:                                   # attempts for one page
            st["api_calls"] += 1
            wait, failed = None, False
            try:
                r = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                st["timeouts"] += 1
                failed = True
            else:
                if r.status_code in (400, 401):
                    raise RuntimeError("HTTP %d from ticket service, not retrying" % r.status_code)
                if r.status_code == 429:
                    st["rate_limited_429"] += 1
                    failed = True
                    ra = r.headers.get("Retry-After")          # exact key
                    wait = int(ra) if ra is not None else None
                elif not r.ok:
                    failed = True
            if not failed:
                break
            fails += 1
            if fails >= 5:
                raise RuntimeError("5 consecutive failures on page %d" % page)
            if wait is None:
                wait = 2 ** (fails - 1)                        # 1, 2, 4, ...
            sleep(wait)
            st["simulated_wait_seconds"] += wait
        data = r.json()
        if not data:                                           # empty page ends the loop
            break
        st["pages_with_data"] += 1
        rows.extend(data)
        page += 1
    return rows, st


def dedupe_tickets(rows):
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def main():
    rows, st = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = dedupe_tickets(rows)
    probe = MockTicketAPI()
    try:
        fetch_all(probe, sleep=lambda s: None, headers={})     # no Authorization header
        status = None
    except RuntimeError as e:
        status = int(re.search(r"\d{3}", str(e)).group())
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique),
              "duplicates_removed": len(rows) - len(unique), **st,
              "auth_failure_status": status, "auth_failure_retried": probe.calls > 1}
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()