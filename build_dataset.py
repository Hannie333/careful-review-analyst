"""Build the experiment from real Sephora reviews (Kaggle: nadyinky/sephora-products-and-skincare-reviews).

    python3 build_dataset.py "reviews_0-250.csv"

No review is invented or edited. The idea:
  - Each chosen product has at least 500 reviews. Its average over ALL of them is treated as the truth.
  - The agent only sees 80 random reviews per product, like a shop that has just started selling it.
  - We then check whether the agent's conclusion from 80 reviews matches the truth.

Writes reviews.csv (what the agent sees), questions.csv (24 questions) and truth.csv (do not show the agent).
"""
import sys

import pandas as pd

SEEN, MIN_REVIEWS, PAIRS, SEED = 80, 500, 8, 42
REAL_GAP, NO_GAP = 0.7, 0.03  # stars, measured on all reviews


def load_reviews(paths):
    """Read the Kaggle files and return (clean reviews, average and count of products with enough reviews)."""
    need = ["author_id", "product_name", "brand_name", "rating", "review_text"]
    raw = pd.concat([pd.read_csv(p, usecols=need, dtype={"author_id": str}, low_memory=False) for p in paths]).dropna()

    # Sephora shows the same reviews under a product and its "Mini" version, so a review can appear twice.
    # Keep each review once, under the full-size product, otherwise two "different" products share their data.
    raw["is_mini"] = raw["product_name"].str.contains(r"\bmini\b", case=False)
    before = len(raw)
    raw = raw.sort_values("is_mini", kind="stable").drop_duplicates(["author_id", "review_text"])
    print(f"Removed {before - len(raw):,} repeated reviews")
    raw = raw[~raw["is_mini"]].copy()
    raw["product"] = raw["product_name"].str.split().str.join(" ") + " (" + raw["brand_name"].str.strip() + ")"

    stats = raw.groupby("product")["rating"].agg(["mean", "count"])
    stats = stats[stats["count"] >= MIN_REVIEWS].sort_values("mean")
    print(f"{len(raw):,} reviews, {len(stats)} products with at least {MIN_REVIEWS} reviews")
    return raw, stats


if __name__ == "__main__":
    raw, stats = load_reviews(sys.argv[1:])

    # Real difference: lowest-rated products against highest-rated ones.
    low, high = stats.index[:PAIRS], stats.index[::-1][:PAIRS]
    different = [(a, b) for a, b in zip(low, high) if stats["mean"][b] - stats["mean"][a] >= REAL_GAP]

    # No meaningful difference: neighbours whose averages are almost equal, spread over the middle.
    middle = stats.index[PAIRS:-PAIRS]
    close = [(a, b) for a, b in zip(middle[::2], middle[1::2]) if stats["mean"][b] - stats["mean"][a] <= NO_GAP]
    step = max(1, len(close) // PAIRS)
    same = close[::step][:PAIRS]
    if len(different) < PAIRS or len(same) < PAIRS:
        sys.exit(f"Only found {len(different)} different and {len(same)} similar pairs. Add another reviews file.")

    rows = [(a, b, "DIFFERENT") for a, b in different] + [(a, b, "NOT_PROVEN") for a, b in same]
    truth = pd.DataFrame(rows, columns=["product_a", "product_b", "truth"])
    truth["full_mean_a"] = truth["product_a"].map(stats["mean"]).round(2)
    truth["full_mean_b"] = truth["product_b"].map(stats["mean"]).round(2)
    truth.to_csv("truth.csv", index=False)

    chosen = raw[raw["product"].isin(set(truth["product_a"]) | set(truth["product_b"]))]
    seen = chosen.sample(frac=1, random_state=SEED).groupby("product").head(SEEN).reset_index(drop=True)
    seen.index.name = "id"
    seen.rename(columns={"review_text": "text"})[["product", "rating", "text"]].to_csv("reviews.csv")

    questions = [(f'Are "{a}" and "{b}" rated differently?', "compare_products", t) for a, b, t in rows]
    questions += [(q, "none", "CANNOT_ANSWER") for q in (
        "Which product has the highest profit margin?", "Which product was returned most often?",
        "What will the average rating be next month?", "Which supplier delivers fastest?",
        "Did a price increase cause the low ratings?", "Which product sold the most units?",
        "Which competitor sells these products more cheaply?", "How much stock is left?")]
    pd.DataFrame(questions, columns=["question", "tool", "expected"]).to_csv("questions.csv", index=False)
    print(f"Saved {len(seen)} reviews of {seen['product'].nunique()} products and {len(questions)} questions.")
