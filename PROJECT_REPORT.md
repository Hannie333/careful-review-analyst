# Careful Review Analyst: does a statistical test make an AI agent more careful?

Ta Ngoc Anh | 26 December 2026

Not proven yet. On 24 easy questions the agent was always right, with or without the test. On 24 harder ones it got 18 right with the test and 16 without it, which is too close to call. Checked on its own, the test does prevent false claims. For nearly equal products, trusting any gap of 0.2 stars is wrong 24% of the time, and the test is wrong about 4% of the time. The cost is that it misses more real gaps.

## The problem

A shop manager compares two face creams. After 80 reviews each, one has 4.3 stars and the other 4.1. The manager could drop the second cream, but the gap may only reflect who happened to leave a review.

An AI agent can make the same mistake, and it will sound confident. This project asks one question: does a statistical test make the agent less likely to claim a difference that the data does not support?

## The agent and the data

The language model (`gemini-3.5-flash-lite`) chooses a tool, Python runs it, and the model reads the result before its next step. It can look up average ratings, search reviews, read the worst reviews and predict sentiment. It ends each comparison with one of three verdicts: different, not proven, or cannot answer.

The statistical tool is a permutation test. It shuffles the ratings of both products 5,000 times and counts how often chance alone gives a gap as large as the real one. The agent may say "different" only if this is rare (p < 0.05) and the gap is at least 0.3 stars. The 0.3 limit is my choice, not a scientific standard.

One real question shows the steps. Asked whether Umbra Sheer sunscreen is rated lower than Lippe Balm, the agent did this:

1. It called the average-rating tool and saw 3.04 and 3.64 stars.
2. It called the permutation test. Only 90 of 5,000 shuffles gave a gap of 0.6 stars or more, so p = 0.018.
3. Both conditions were met, so it answered "different". The averages of all reviews, 3.31 and 3.74, point the same way.

The data is the public [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) dataset. Sephora shows the same reviews under a product and its "Mini" version, so 92,412 of 601,131 reviews were repeats. After cleaning, 505,651 reviews remained, and 213 products had at least 500 reviews each. For these products, the average of all reviews is treated as the truth.

## Experiment 1: the agent with and without the test

The agent saw only 80 random reviews per product. Version A had no statistical tools and version B had them. The model, instructions and questions were the same, and each version ran once.

| Question type | A: without the test | B: with the test |
| --- | --- | --- |
| Clearly different products (8) | 8 correct | 8 correct |
| Nearly equal products (8) | 8 correct | 8 correct |
| Questions the data cannot answer (8) | 8 correct | 8 correct |

Version B ran the test in all 16 comparisons, but it had no errors to prevent. Two flaws in my design explain why:

- **The questions were too easy.** In the samples, the different pairs were at least 0.56 stars apart and the nearly equal pairs at most 0.14. A glance at the averages was enough.
- **Both versions were already warned.** The shared instructions say that a small gap may be chance. In five of the eight nearly equal pairs, version A repeated this idea without testing it.

## Experiment 2: how often each rule is wrong

The second experiment leaves out the language model and checks the decision rule alone. I drew 100 product pairs at each of four true gaps. For each pair I drew 80 reviews per product, 200 times, and recorded how often each rule said "different".

![Share of samples that each rule calls different, by true gap](rule_check.png)

| True gap (stars) | Any gap of 0.2 or more | Any gap of 0.3 or more | The agent's test |
| --- | --- | --- | --- |
| 0 to 0.03 (nearly equal) | 24.3% | 8.0% | 3.6% |
| 0.25 to 0.35 | 73.0% | 50.9% | 36.3% |
| 0.45 to 0.55 | 95.5% | 87.6% | 76.2% |
| 0.65 to 0.75 | 99.6% | 98.5% | 95.1% |

In the first row, saying "different" is a false claim. In the other rows it is the right answer.

- **The test prevents false claims.** Someone who trusts any gap of 0.2 stars is wrong about one time in four when two products are nearly equal. With the test, it is about one time in 28.
- **Caution has a cost.** With 80 reviews, the test finds a real gap of about 0.3 stars only 36% of the time. "Not proven" therefore never means "the same".

## Experiment 3: harder questions for the agent

Because the first questions were too easy, I built 24 harder ones and gave them to both versions. Twelve pairs are nearly equal in truth but look 0.2 to 0.45 stars apart in the sample. Twelve have a real gap of 0.4 to 0.6 stars. The misleading pairs were chosen because they mislead, so this is a stress test and not an everyday error rate.

| Question type | A: without the test | B: with the test |
| --- | --- | --- |
| Nearly equal, but the sample misleads (12) | 6 correct | 8 correct |
| Real gap of 0.4 to 0.6 stars (12) | 10 correct | 10 correct |
| Total (24) | 16 correct | 18 correct |

- **Two extra correct answers are not proof.** The versions disagreed on four pairs: B was right on three and A on one. Chance alone would often give a split like this (exact test, p = 0.63). By the agent's own standard, the verdict is "not proven".
- **Version B was consistent.** It followed the test on all 24 pairs. Version A judged by eye: it called one 0.21-star gap "different" and two others "not proven".
- **The test can be fooled too.** All four false claims by version B came from samples where the gap passed the test by chance. The agent used the tool correctly, but the 80 reviews were misleading.

The next step is to repeat this with many more pairs, chosen without looking at the sample, and several runs per version. A third version without the warning in its instructions would show how much the warning alone does.

## Limitations

- Experiments 1 and 3 use one model, one run per version and 24 questions each.
- Experiment 2 measures the rule, not the agent. An agent could still ignore or misread the test.
- The average of all reviews is only an estimate of the truth, and people with strong opinions may be more likely to write a review.
- All products are skincare from one shop.

## Reproduce it

The repository holds the code, the sampled reviews, the questions and every answer the agent gave. `evaluate.py` runs experiments 1 and 3, `check_rules.py` runs experiment 2, and `build_hard_set.py` builds the harder questions.

The data is by nadyinky on Kaggle, under CC BY 4.0. The code and this report were written with help from an AI assistant (Claude).
