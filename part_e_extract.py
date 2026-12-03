"""E1: validated ticket extraction with retry-with-feedback. Usage: python part_e_extract.py"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE = 300
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    feedback, prompt_chars = "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError:
            reason = "parse"
            feedback = ("Your previous response was invalid: it was not one bare JSON object "
                        "(no code fence, no prose). Reply with the JSON object only.")
            continue
        problems = check(result)
        if not problems:
            return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                    "prompt_chars": prompt_chars}
        reason = "validation"
        feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": {},
            "prompt_chars": prompt_chars}


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE)
    texts = [clean_for_prompt(t) for t in tickets["text"]]

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        before, after = int(tickets["text"].str.len().sum()), sum(map(len, texts))
        json.dump({"chars_before": before, "chars_after": after, "reduction_pct": round(100 * (before - after) / before, 2)},
                  f, indent=2)

    tradeoff, runs = [], {}
    for max_attempts in (1, 2, 3):
        runs[max_attempts] = [extract(tid, text, max_attempts) for tid, text in zip(tickets["ticket_id"], texts)]
        r = runs[max_attempts]
        accepted = sum(x["status"] == "accepted" for x in r)
        tradeoff.append((max_attempts, accepted, SAMPLE - accepted, round(sum(x["attempts"] for x in r) / SAMPLE, 4),
                         sum(x["prompt_chars"] for x in r)))
    pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]).to_csv(
        "outputs/extraction_tradeoff.csv", index=False)

    results = pd.DataFrame([{"ticket_id": tid, "status": x["status"], "attempts": x["attempts"],
                             "failure_reason": x["failure_reason"], "issue_type": x["result"].get("issue_type", ""),
                             "urgency": x["result"].get("urgency", "")}
                            for tid, x in zip(tickets["ticket_id"], runs[2])])
    results.to_csv("outputs/extraction_results.csv", index=False)

    acc = results[results["status"] == "accepted"].merge(tickets[["ticket_id", "category"]], on="ticket_id")
    agreement = (acc["issue_type"] == acc["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": len(acc), "issue_type_agreement": round(float(agreement), 4)}, f, indent=2)
    print(tradeoff)


if __name__ == "__main__":
    main()
