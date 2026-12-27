import sys

import numpy as np
import pandas as pd

from build_dataset import NO_GAP, SEEN, load_reviews

PAIRS, SEED = 12, 7
MISLEADING, REAL = (0.2, 0.45), (0.4, 0.6)

reviews, stats = load_reviews(sys.argv[1:])
names, mean = stats.index.to_numpy(), stats["mean"].to_numpy()
sample = reviews[reviews["product"].isin(names)].sample(frac=1, random_state=SEED).groupby("product").head(SEEN)
seen_mean = sample.groupby("product")["rating"].mean().reindex(names).to_numpy()

first, second = np.triu_indices(len(names), 1)
full_gap, seen_gap = mean[second] - mean[first], abs(seen_mean[second] - seen_mean[first])
order, used = np.random.default_rng(SEED).permutation(len(first)), set()


def pick(condition):
    chosen = []
    for i in order[condition[order]]:
        if len(chosen) < PAIRS and first[i] not in used and second[i] not in used:
            used.update((first[i], second[i]))
            chosen.append(i)
    return chosen


same = pick((full_gap <= NO_GAP) & (seen_gap >= MISLEADING[0]) & (seen_gap <= MISLEADING[1]))
different = pick((full_gap >= REAL[0]) & (full_gap <= REAL[1]))
pairs = np.array(same + different)
truth = pd.DataFrame({
    "product_a": names[first[pairs]], "product_b": names[second[pairs]],
    "truth": ["NOT_PROVEN"] * len(same) + ["DIFFERENT"] * len(different),
    "full_mean_a": mean[first[pairs]].round(2), "full_mean_b": mean[second[pairs]].round(2),
    "seen_mean_a": seen_mean[first[pairs]].round(2), "seen_mean_b": seen_mean[second[pairs]].round(2)})
truth.to_csv("truth_hard.csv", index=False)

chosen = set(truth["product_a"]) | set(truth["product_b"])
shown = sample[sample["product"].isin(chosen)].reset_index(drop=True).rename(columns={"review_text": "text"})
shown.index.name = "id"
shown[["product", "rating", "text"]].to_csv("reviews_hard.csv")
pd.DataFrame({"question": [f'Are "{a}" and "{b}" rated differently?' for a, b in zip(truth["product_a"], truth["product_b"])],
              "tool": "compare_products", "expected": truth["truth"]}).to_csv("questions_hard.csv", index=False)
print(f"Saved {len(same)} misleading and {len(different)} truly different pairs, {len(shown)} reviews.")
