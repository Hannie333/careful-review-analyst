"""Careful Review Analyst: an AI agent that checks the evidence before it compares products.

Loop: the LLM picks a tool -> Python runs it -> the LLM reads the result -> repeat or answer.

    python3 agent.py "Which product has the lowest average rating?"
"""
import difflib
import json
import os
import re
import sys

if __name__ == "__main__":
    print("Loading libraries (the first run can take 1-2 minutes)...", flush=True)

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
MAX_STEPS = 6        # stops the agent from looping forever
MIN_GAP = 0.3        # smallest gap in stars worth acting on (a choice, not a scientific standard)
ALPHA = 0.05         # usual threshold for "unlikely to be chance"
SHUFFLES = 5000

REVIEWS = os.getenv("REVIEWS_FILE", "reviews.csv")  # evaluate.py switches this for the harder set
df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), REVIEWS))

# TF-IDF + logistic regression, trained on star ratings (3-star reviews are left out).
_train = df[df["rating"] != 3]
classifier = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), max_features=20000),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
classifier.fit(_train["text"], _train["rating"].ge(4).map({True: "positive", False: "negative"}))


# ---------------------------------------------------------------- 1. Tools
def find_product(name):
    """Return the exact product name, or raise an error the LLM can learn from."""
    names = df["product"].unique()
    exact = [n for n in names if n.lower() == name.strip().lower()]
    partial = [n for n in names if name.strip().lower() in n.lower()]
    match = exact or partial
    if len(match) == 1:
        return match[0]
    close = match or difflib.get_close_matches(name, names, n=5, cutoff=0.3)
    raise ValueError(f"'{name}' does not match exactly one product. Did you mean: {list(close)}")


def rating_by_product():
    g = df.groupby("product")["rating"]
    return [{"product": p, "average": round(float(m), 2), "reviews": int(n)}
            for p, m, n in zip(g.mean().index, g.mean(), g.count())]


def search_reviews(keyword, product=""):
    rows = df if not product.strip() else df[df["product"] == find_product(product)]
    hits = rows[rows["text"].str.contains(keyword, case=False, regex=False)]
    return {"count": len(hits), "out_of": len(rows), "examples": hits["text"].str[:200].head(3).tolist()}


def worst_reviews(product):
    rows = df[(df["product"] == find_product(product)) & (df["rating"] <= 2)]
    return {"count": len(rows), "examples": rows["text"].str[:250].head(6).tolist()}


def predict_sentiment(text):
    return {"label": str(classifier.predict([text])[0]),
            "confidence": round(float(classifier.predict_proba([text]).max()), 2)}


def compare_products(product_a, product_b):
    """Permutation test: if the product label did not matter, how often would we see a gap this big?"""
    a_name, b_name = find_product(product_a), find_product(product_b)
    a = df.loc[df["product"] == a_name, "rating"].to_numpy()
    b = df.loc[df["product"] == b_name, "rating"].to_numpy()
    gap = abs(a.mean() - b.mean())

    # Mix all ratings together, deal them into two random groups, and measure the gap. Repeat.
    rng = np.random.default_rng(0)
    pooled = np.tile(np.concatenate([a, b]), (SHUFFLES, 1))
    shuffled = rng.permuted(pooled, axis=1)
    random_gaps = abs(shuffled[:, :len(a)].mean(axis=1) - shuffled[:, len(a):].mean(axis=1))
    p_value = (np.sum(random_gaps >= gap - 1e-9) + 1) / (SHUFFLES + 1)

    return {
        "product_a": a_name, "average_a": round(float(a.mean()), 2),
        "low_star_share_a": round(float((a <= 2).mean()), 3), "reviews_a": len(a),
        "product_b": b_name, "average_b": round(float(b.mean()), 2),
        "low_star_share_b": round(float((b <= 2).mean()), 3), "reviews_b": len(b),
        "gap_in_stars": round(float(gap), 2),
        "p_value": round(float(p_value), 4),
        "enough_evidence": bool(p_value < ALPHA and gap >= MIN_GAP),
    }


def reviews_needed(gap):
    """Reviews per product for an 80% chance of detecting a gap of this size at the 5% level."""
    gap = float(gap)
    if gap <= 0:
        raise ValueError("gap must be greater than 0")
    variance = df.groupby("product")["rating"].var().mean()  # typical spread within one product
    return {"gap_in_stars": gap, "reviews_per_product": int(np.ceil(2 * (1.96 + 0.84) ** 2 * variance / gap ** 2))}


# Each tool: (function, description the LLM reads, {argument: description}, [optional arguments])
TOOLS = {
    "rating_by_product": (
        rating_by_product, "Average star rating and review count of every product.", {}, []),
    "search_reviews": (
        search_reviews, "Count and show reviews that contain a keyword.",
        {"keyword": "Exact word or phrase to look for", "product": "Limit the search to this product"}, ["product"]),
    "worst_reviews": (
        worst_reviews, "Show 1-2 star reviews of one product, to find out what customers complain about.",
        {"product": "Product name"}, []),
    "predict_sentiment": (
        predict_sentiment, "Predict whether a NEW review text is positive or negative.",
        {"text": "The review text"}, []),
    "compare_products": (
        compare_products, "Test whether two products really differ in rating or the gap could be chance. "
        "Always use this before saying that one product is rated differently, better or worse than another.",
        {"product_a": "Name of the first product", "product_b": "Name of the second product"}, []),
    "reviews_needed": (
        reviews_needed, "Estimate how many reviews per product are needed to confirm a gap of a given size. "
        "Use this when compare_products finds a gap above 0 without enough evidence.",
        {"gap": "Gap in stars, for example 0.2"}, []),
}

# Version A has no statistical tools. Version B has all of them. Everything else is identical.
STATISTICAL_TOOLS = {"compare_products", "reviews_needed"}
VERSIONS = {"A": [t for t in TOOLS if t not in STATISTICAL_TOOLS], "B": list(TOOLS)}

SYSTEM = """You help an online shop decide which skincare products to stock, using customer reviews.
You only see a sample of the reviews, so a small gap between two products may be chance.
Always use the tools to get numbers and never guess. Answer in at most four sentences, in the language of
the question, and include the numbers you used.

If the question compares products, or asks for something the reviews cannot show, end with exactly one line:
VERDICT: DIFFERENT       the products differ and the evidence is strong enough
VERDICT: NOT_PROVEN      there is no gap, or the gap could be chance
VERDICT: CANNOT_ANSWER   the data does not contain what is needed (for example profit, sales or stock)"""


def tool_schemas(version):
    schemas = []
    for name in VERSIONS[version]:
        _, description, args, optional = TOOLS[name]
        schemas.append({"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object",
                           "properties": {a: {"type": "string", "description": d} for a, d in args.items()},
                           "required": [a for a in args if a not in optional]}}})
    return schemas


# ---------------------------------------------------------------- 2. Agent loop
def run_tool(name, raw_args, version):
    """Run a tool. Errors go back to the LLM so it can correct itself."""
    try:
        if name not in VERSIONS[version]:
            raise ValueError(f"there is no tool called {name}")
        return TOOLS[name][0](**json.loads(raw_args or "{}"))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def ask(question, version="B"):
    """Return (answer, trace). The trace lists every tool call, in order."""
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=BASE_URL, timeout=60, max_retries=3)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    trace = []
    for _ in range(MAX_STEPS):
        msg = client.chat.completions.create(
            model=MODEL, messages=messages, tools=tool_schemas(version), temperature=0).choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:  # no more tools needed: this is the answer
            return msg.content or "", trace
        for call in msg.tool_calls:
            result = run_tool(call.function.name, call.function.arguments, version)
            trace.append({"tool": call.function.name, "args": call.function.arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False)})
    return "I stopped because this took too many steps.", trace


def get_verdict(answer):
    found = re.findall(r"VERDICT:\W*(DIFFERENT|NOT_PROVEN|CANNOT_ANSWER)", answer)
    return found[-1] if found else "MISSING"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if not os.getenv("LLM_API_KEY"):
        sys.exit("LLM_API_KEY is empty. Set it in this Terminal window first.")
    print(f"Asking {MODEL}...", flush=True)
    try:
        answer, steps = ask(" ".join(sys.argv[1:]))
    except Exception as e:
        sys.exit(f"The model call failed: {type(e).__name__}: {str(e)[:300]}")
    for s in steps:
        shown = json.dumps(s["result"], ensure_ascii=False)
        print(f"[tool] {s['tool']}({s['args']}) -> {shown[:400]}{' ...' if len(shown) > 400 else ''}")
    print("\n" + answer)
