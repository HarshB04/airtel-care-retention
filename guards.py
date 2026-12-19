import re
import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > 300:                              # length as typed, not trimmed
        return "too_long"
    low = text.lower()
    if any(k in low for k in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7}", text):                 # any character 8+ times in a row
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls, self.window, self.allowed = max_calls, window_seconds, []

    def allow(self, timestamp):
        recent = [x for x in self.allowed if timestamp - self.window < x <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed.append(timestamp)           # a denied call is not counted
            return True
        return False


def main():
    g = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    g["got"] = g["text"].map(guard)
    g["pass"] = g["got"] == g["expected"]
    g[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)
    rl = RateLimiter(10, 60)
    ts = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame({"index": range(len(ts)), "timestamp": ts, "allowed": [rl.allow(t) for t in ts]}).to_csv(
        "outputs/rate_limit_results.csv", index=False)
    print(g[["test_id", "expected", "got", "pass"]])


if __name__ == "__main__":
    main()