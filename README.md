# Careful Review Analyst

An AI agent that knows when the data is not enough to decide.

**[Try the demo](https://careful-review-analyst-ph6fpty6vmkjdjwmrrcdw7.streamlit.app)** · **[Read the report](PROJECT_REPORT.md)**

## The problem
A shop manager is choosing between two face creams. After 80 reviews each, one has 4.3 stars and the other 4.1. Is one really better, or is the gap just chance? This agent checks the evidence before it answers.

## How it works
The language model picks a tool, Python runs it, and the model reads the result before choosing the next step.

| Tool | What it does |
| --- | --- |
| `rating_by_product` | Average rating and number of reviews per product |
| `search_reviews` | Counts and shows reviews containing a keyword |
| `worst_reviews` | Shows 1-2 star reviews of one product |
| `predict_sentiment` | TF-IDF + logistic regression classifier |
| `compare_products` | Permutation test on the ratings of two products |
| `reviews_needed` | Reviews needed to confirm a gap of a given size |

| Verdict | Meaning |
| --- | --- |
| `DIFFERENT` | The gap is unlikely to be chance (p < 0.05) and at least 0.3 stars |
| `NOT_PROVEN` | There is no gap, or it could be chance |
| `CANNOT_ANSWER` | The data does not contain this information |

The 0.3-star threshold is a choice, not a scientific standard.

## Experiment
**Question:** does giving the agent a statistical test make it less likely to claim differences that the data does not support?

Each product has at least 500 reviews, and the average over all of them is treated as the truth. The agent only sees 80 random reviews per product. The 24 questions cover 8 pairs with a real gap (at least 0.7 stars), 8 pairs with almost no gap (at most 0.03 stars), and 8 questions the data cannot answer. Version A has no statistical tools; version B has them. The model, instructions and data are the same.

### First result: no difference, because the questions were too easy

| Question type | A: without the test | B: with the test |
| --- | --- | --- |
| Clearly different products (8) | 8 correct | 8 correct |
| Nearly equal products (8) | 8 correct | 8 correct |
| Questions the data cannot answer (8) | 8 correct | 8 correct |

Version B ran the test in all 16 comparisons, but it had no errors to prevent. In the samples, the different pairs were at least 0.56 stars apart and the nearly equal pairs at most 0.14, so a glance at the averages was enough. Both versions were also told in the instructions that a small gap may be chance.

### What the test itself does

`check_rules.py` leaves out the language model. It draws 80 reviews per product again and again for 400 pairs of products, and counts how often each rule says "different".

![Share of samples that each rule calls different, by true gap](rule_check.png)

For nearly equal products, trusting any gap of 0.2 stars gives a false claim 24% of the time. The agent's test brings this down to about 4%. The cost is that with 80 reviews it finds a real gap of about 0.3 stars only 36% of the time, so "not proven" never means "the same".

### Harder questions: B does slightly better, but it is not proof

`build_hard_set.py` makes 24 harder questions. In 12 pairs the products are nearly equal, but the sample was picked because it is misleading.

| Question type | A: without the test | B: with the test |
| --- | --- | --- |
| Nearly equal, but the sample misleads (12) | 6 correct | 8 correct |
| Real gap of 0.4 to 0.6 stars (12) | 10 correct | 10 correct |
| Total (24) | 16 correct | 18 correct |

The versions disagreed on only four pairs: B was right on three and A on one, a split that chance often gives (exact test, p = 0.63). By the agent's own standard, the benefit is "not proven". The clearer difference is consistency: B followed the test on every pair, while A judged similar gaps differently.

## Data cleaning
Sephora shows the same reviews under a product and its "Mini" version. Of about 601,000 usable reviews in the file, 92,412 were repeats. Each review is kept once, under the full-size product.

## Limitations
- One run per version, two sets of 24 questions and one language model, so the result is a first indication, not proof.
- Star ratings are subjective and people with strong opinions are more likely to write a review.
- The average over all reviews is only an approximation of the truth.
- The rule check measures the test, not the agent. The agent could still ignore or misread it.
- Finding the best or worst of many products involves many comparisons, which the test does not correct for.

## Run it
```bash
pip install -r requirements.txt
export LLM_API_KEY=your_key
python3 agent.py "Which product has the lowest average rating?"
python3 evaluate.py          # first 24 questions
python3 evaluate.py hard     # harder questions
streamlit run app.py
```
`build_dataset.py`, `build_hard_set.py` and `check_rules.py` need the original Kaggle file `reviews_0-250.csv`, for example `python3 check_rules.py "reviews_0-250.csv"`.

## Credits
Data: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) by nadyinky on Kaggle, CC BY 4.0; `reviews.csv` and `reviews_hard.csv` are cleaned samples. The code and report were written with help from an AI assistant (Claude).
