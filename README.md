# Email Campaign A/B Test: Which Email Should We Send?

An online retailer randomly split 64,000 recent customers into three groups: one got an email
featuring **men's** merchandise, one got an email featuring **women's** merchandise, and one got
**no email**. Over the next two weeks it recorded who visited the site, who bought and how much
they spent. This repo checks whether the experiment can be trusted, measures what each email did,
and recommends which one to send.

**Answer: send the men's email.** It more than doubled the purchase rate (0.57% to 1.25%) and
brought in about **$770 more revenue per 1,000 emails** (95% interval $491 to $1,054). It beat the
women's email head to head (+42% purchase rate, p = 0.0002), and it worked for every type of
customer, while the women's email did nothing measurable for customers who had only bought men's
items.

![Purchase rate by group](docs/conversion_by_arm.png)

## Can the experiment be trusted?

Before reading any result, two checks that randomization worked:

| Check | Result | Verdict |
|---|---|---|
| Sample ratio: are the groups the sizes a random 1/3 split would give? | 21,307 / 21,387 / 21,306; chi-square p = 0.90 | Pass |
| Balance: do the groups look alike before the email? (recency, past spend, men's/women's buyer, new customer) | Largest standardized difference 0.009 (the bar is 0.1) | Pass |
| Power: what is the smallest lift this test could reliably detect? | A 39% relative lift in purchase rate, at 80% power | Both emails cleared it |

## Results (each email vs no email)

| Metric | No email | Men's email | Women's email |
|---|---|---|---|
| Visited the site | 10.6% | 18.3% (+72%) | 15.1% (+43%) |
| Bought | 0.57% | 1.25% (+119%) | 0.88% (+54%) |
| Purchase-rate change, 95% CI | | +0.50 to +0.86 pts | +0.15 to +0.47 pts |
| Spend per customer | $0.65 | $1.42 | $1.08 |
| Extra revenue per 1,000 emails, 95% CI | | $770 ($491 to $1,054) | $424 ($173 to $674) |

All six differences stay significant after a Holm correction for comparing two emails to one
control. Among customers who bought, the average order was the same with or without the email
(about $114, p = 0.97): **the email works by getting more people to buy, not by making orders bigger.**

## Who responds to which email?

![Lift by past purchases](docs/lift_by_past_purchase.png)

- **Men's email:** lifted all three groups, including customers who had only bought women's items.
- **Women's email:** lifted women's-only buyers (+0.51 pts) but not men's-only buyers (+0.06 pts,
  95% CI -0.15 to +0.28, p = 0.56).

The test that the email's effect really differs by group is borderline (likelihood-ratio p = 0.0498),
and this split was chosen after looking at the data, so treat it as a lead to test, not a proven fact.

## Recommendation

1. **Default to the men's email** for this customer base. On these numbers it is worth sending as long
   as each email costs less than about $0.77 to send and fulfill.
2. **Don't send the women's email to men's-only buyers**; it showed no effect there.
3. **Next test:** a targeted campaign (men's email to everyone vs women's email to women's buyers and
   men's email to the rest) to confirm the group difference before building on it.

## Limitations

- One campaign, a two-week window: it says nothing about long-term value, unsubscribes or repeat emails.
- Spend looks capped at $499 (12 of 578 purchases sit exactly there), which slightly understates big orders.
- Email cost is not in the data, so the break-even above is per email, not a full ROI.

## How it works

- [`analysis/abtest.py`](analysis/abtest.py): sample-ratio check, covariate balance (standardized mean
  differences), two-proportion tests with Newcombe confidence intervals, Welch t-test with a bootstrap
  interval for spend, Holm correction and minimum detectable effect
- [`analysis/run.py`](analysis/run.py): runs every comparison, a logistic-regression interaction test
  and the charts; writes [`outputs/`](outputs/)
- [`tests/`](tests/): 8 pytest tests on synthetic data with known answers, plus a check of the published
  results, run in GitHub Actions

```
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
# download the CSV (link below) to data/raw/hillstrom.csv
python -m analysis.run
pytest
```

## Data

Kevin Hillstrom's MineThatData E-Mail Analytics and Data Mining Challenge (2008):
[the CSV](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv),
[the challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html).
The raw file is not copied into this repo; the scripts read it from `data/raw/`.
