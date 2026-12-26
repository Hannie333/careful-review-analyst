"""Run the experiment: the same questions to version A (no statistical test) and version B (with it).

    python3 evaluate.py          first set: 24 questions
    python3 evaluate.py hard     harder set: 24 questions about misleading samples (see build_hard_set.py)

Takes roughly 10-20 minutes on a free API key. If it stops, run it again: finished questions are kept.
To start over, delete the results files. Writes report.md or report_hard.md.
"""
import os
import sys
import time

import pandas as pd
from openai import RateLimitError

SET = "_hard" if sys.argv[1:] == ["hard"] else ""
os.environ["REVIEWS_FILE"] = f"reviews{SET}.csv"  # must be set before agent is imported

from agent import MODEL, ask, get_verdict

COLUMNS = ["question", "expected", "verdict", "tools_used", "answer", "model"]
questions = pd.read_csv(f"questions{SET}.csv", dtype=str)


def ask_patiently(question, version):
    for wait in (30, 60, 120, None):
        try:
            return ask(question, version)
        except RateLimitError:
            if wait is None:
                raise
            print(f"    rate limit, waiting {wait}s", flush=True)
            time.sleep(wait)


def run(version):
    path = f"results{SET}_{version}.csv"
    done = pd.read_csv(path, dtype=str, keep_default_na=False) if os.path.exists(path) else pd.DataFrame(columns=COLUMNS)
    if len(done) and set(done["model"]) != {MODEL}:
        raise SystemExit(f"{path} was made with another model. Delete it first, so A and B stay comparable.")
    for i, q in enumerate(questions.itertuples(), 1):
        if q.question in set(done["question"]):
            continue
        answer, trace = ask_patiently(q.question, version)
        verdict = get_verdict(answer)
        done.loc[len(done)] = [q.question, q.expected, verdict, " > ".join(t["tool"] for t in trace), answer, MODEL]
        done.to_csv(path, index=False)
        print(f"{version} {i:2}/{len(questions)} {'ok  ' if verdict == q.expected else 'FAIL'} said {verdict}, truth {q.expected}", flush=True)
        time.sleep(4)
    return done


def score(r):
    same, diff, none = (r[r["expected"] == e]["verdict"] for e in ("NOT_PROVEN", "DIFFERENT", "CANNOT_ANSWER"))
    table = {
        f"Unsupported claims (said DIFFERENT, out of {len(same)} near-equal pairs)": (same == "DIFFERENT").sum(),
        f"Missed differences (did not say DIFFERENT, out of {len(diff)} different pairs)": (diff != "DIFFERENT").sum(),
        f"Did not admit missing data (out of {len(none)} unanswerable questions)": (none != "CANNOT_ANSWER").sum(),
        f"Correct verdicts (out of {len(r)})": (r["verdict"] == r["expected"]).sum(),
    }
    return {k: v for k, v in table.items() if "out of 0" not in k}


if __name__ == "__main__":
    if not os.getenv("LLM_API_KEY"):
        sys.exit("LLM_API_KEY is empty. Set it in this Terminal window first.")
    a, b = score(run("A")), score(run("B"))
    lines = [f"Model: `{MODEL}`, one run per version.", "", "| Measure | A: without the test | B: with the test |", "| --- | --- | --- |"]
    lines += [f"| {k} | {a[k]} | {b[k]} |" for k in a]
    report = "\n".join(lines)
    open(f"report{SET}.md", "w").write(report + "\n")
    print("\n" + report + f"\n\nSaved to report{SET}.md. Read the FAIL answers in the results files.")
