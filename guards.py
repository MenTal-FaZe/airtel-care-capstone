"""E3: input guard and sliding-window rate limiter. Usage: python guards.py"""
import os
import re

import pandas as pd

MAX_CHARS = 300
BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7,}")      # any character 8 or more times in a row


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    low = text.lower()
    if any(p in low for p in BLOCKED):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls, self.window, self.allowed_at = max_calls, window_seconds, []

    def allow(self, timestamp):
        recent = [t for t in self.allowed_at if timestamp - self.window < t <= timestamp]
        if len(recent) >= self.max_calls:
            return False                  # a denied call is not counted
        self.allowed_at.append(timestamp)
        return True


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = tests["got"] == tests["expected"]
    tests[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)

    rl = RateLimiter()
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([(i, t, rl.allow(t)) for i, t in enumerate(stamps)], columns=["index", "timestamp", "allowed"]).to_csv(
        "outputs/rate_limit_results.csv", index=False)
    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))


if __name__ == "__main__":
    main()
