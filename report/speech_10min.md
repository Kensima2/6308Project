# Defense speech: 10 minutes

Fifteen slides (eleven content, four navy section dividers), 1,179 spoken
words, ending at 9:26 at about 125 words a minute — a short buffer once slide
transitions are counted. Every figure below comes from `artifacts/` or `bakeoff_artifacts/`; if the pipeline is rebuilt with a
different seed or imputation rule, re-check the numbers before delivering.

| Slide | Content | Clock |
|---|---|---|
| 1 | Title | 0:00 |
| 2 | Part 1 divider | 0:22 |
| 3 | Data and protocol | 0:24 |
| 4 | Churn rates by service | 1:27 |
| 5 | Part 2 divider | 2:20 |
| 6 | Model choice and fit | 2:22 |
| 7 | Imbalance and calibration | 3:12 |
| 8 | What drives churn | 4:18 |
| 9 | Part 3 divider | 4:57 |
| 10 | The cost matrix sets the threshold | 5:00 |
| 11 | What the threshold is worth | 6:01 |
| 12 | The threshold follows the assumptions | 7:09 |
| 13 | Part 4 divider | 8:25 |
| 14 | Putting it together | 8:26 |
| 15 | Thank you and questions | 9:18 |

---

## 1. Title (0:00)

Thanks for being here. I'm Kensima.

In ten minutes I want to show how this dataset becomes a retention decision: which customers get an offer, and what the offer earns. The classifier is the easy part. Most of the work sits in one number, the threshold.

## 2. Part 1 divider (0:22)

Starting with the data.

## 3. Data and evaluation protocol (0:24)

The data is 7,043 customers and 21 columns. Churn is 26.5 percent: mild, but real.

Two things were settled before any model ran. Eleven rows have a blank TotalCharges, all with tenure zero. I fill them with 2,283 dollars, the mean of the billed training rows; no evaluation row enters that mean. Eighteen groups of rows, 42 in all, are identical on every feature and disagree on churn. I drop the 38 in the training pool and keep the four in the holdout, because deleting rows from an evaluation set is how you flatter yourself.

That leaves 6,705 rows for five-fold out-of-fold scoring, and 300 rows scored once, after the threshold is frozen. Row order correlates 0.010 with churn and the ID prefix minus 0.017, so there is no leakage channel.

## 4. Churn rates by service (1:27)

Before modelling, the raw rates say most of it.

Month-to-month customers churn at 42.7 percent; two-year contracts at 2.8. That is a factor of fifteen, the strongest single signal in the data. Fiber sits at 41.9, DSL at 19.0, customers with no internet at 7.4. The add-ons protect: 41.8 without OnlineSecurity against 14.6 with it, and TechSupport tells the same story.

One caveat. A bare 90 percent accuracy is not available on this data. A gradient-boosted tree with native categoricals scores below the linear model on the same folds, and those 18 duplicate groups put a ceiling on what any model can extract. The limit is the labels, not the capacity.

## 5. Part 2 divider (2:20)

Now the model.

## 6. Model choice and fit (2:22)

Three families on identical rows and folds. HGB 0.8375 ROC-AUC, random forest 0.8276, elastic-net logistic regression 0.8480, and the linear model also wins balanced accuracy, 0.7686. HGB is better calibrated out of the box, 0.4734 log-loss against 0.4859, and Platt closes that gap.

The pipeline is 19 raw columns, 40 engineered, 64 encoded. The engineered part is service counts, contract and internet indicators, charge gaps, and month-to-month times tenure, which matters because a month-to-month customer has no exit cost. C is 0.1 and l1_ratio 0.5: strong regularisation, because this data rewards a simpler model. Every encoder, scaler and model is fitted inside its fold.

## 7. Imbalance and calibration (3:12)

The brief asks for the imbalance handled explicitly, so I ran three arms. AUC is flat: 0.8485 untreated, 0.8480 balanced, 0.8482 SMOTE. Reweighting does not change who ranks above whom. What it changes is the scale. Balanced weights lift balanced accuracy at 0.5 from 0.719 to 0.769, cost ordinary accuracy, and push ECE from 0.010 to 0.148: the model now says churn more often than the base rate justifies.

The figure is that damage on the left and the fix on the right. Platt fits a two-parameter sigmoid on the out-of-fold scores: a equals 1.0023, b minus 1.0182, a slope of one and a pure intercept shift. Log-loss 0.486 to 0.413, Brier 0.162 to 0.134, ECE 0.148 to 0.013. Isotonic overfits the scores, so I rejected it. The threshold formula assumes calibrated probabilities, so this step is not cosmetic.

## 8. What drives churn (4:18)

Two views, and they agree.

The coefficients are standardised log-odds: month-to-month plus 0.62, two-year minus 0.41, fiber plus 0.38, no internet minus 0.38, OnlineSecurity minus 0.37. Streaming and multiple lines come out positive because they travel with fiber, not because streaming churns people.

Permutation importance on the holdout says the same in different units: Contract 0.074 AUC when shuffled, tenure 0.072, InternetService 0.065, then a cliff to 0.008. The error bars are wide on 300 rows, so trust the ordering.

## 9. Part 3 divider (4:57)

This next part sets the threshold.

## 10. The cost matrix sets the threshold (5:00)

Every payoff here is measured against making no offer, which is why the no-offer column is zero.

A customer who stays and gets an offer costs 30 dollars. A customer who churns and gets an offer returns 600 times the save rate, 180 at 0.30, minus the 30, so plus 150.

With that matrix the threshold is 30 over 0.30 times 600: 0.1667. In words, 30 dollars to protect 600, discounted by a 30 percent save rate, so the offer pays once the odds clear one in six. That is Elkan's closed form, and the expected-profit curve peaks there. The realised curve peaks at 0.176, nine thousandths away and worth about 570 dollars over 6,705 rows. I ship 0.167, the grid optimum; the two differ by three ten-thousandths.

## 11. What the threshold is worth (6:01)

On the 300 holdout customers, scored once.

No offer earns zero. The default 0.5 makes 49 offers and 5,550 dollars. The shipped threshold makes 152 offers and 8,760. Offering to everybody makes 5,400. So the threshold beats the default by 3,210 and blanket by 3,360.

The decomposition is worth saying out loud: the 103 extra offers cost 3,090 dollars, and the 35 extra churners they catch return 6,300 at a 30 percent save rate. Net, plus 3,210.

Accuracy falls from 0.83 to 0.72, and that is the point: at 0.5 the model catches 39 of the 80 churners, at 0.167 it catches 74, and 78 of the 152 offers go to customers who were going to stay anyway. Recall 0.925, precision 0.487. Those 80 churners still cost 48,000 dollars of lifetime value; that is the baseline, not a row in the table.

## 12. The threshold follows the assumptions (7:09)

The matrix is hypothetical, so I swept fifteen combinations. The threshold runs from 0.033 to 0.833, and profit at Elkan from roughly zero to 21,600 dollars. The threshold is a property of the cost assumptions, not of the model; the model supplies the ranking, and the ranking holds across the sweep. That is why the sweep is the deliverable, not a single optimum.

That makes one number load-bearing. 0.30 is the conditional save rate among customers who actually receive an offer, not the campaign's intent-to-treat effect. The peer-reviewed anchor moved likely churners from 17.2 to 15.3 percent, with 34 percent of them offered, which puts the conditional rate between 0.11 and 0.32. At 0.11 the rule offers to 58 customers and nets 1,032 dollars; at 0.26, 141 offers and 7,158; at 0.30, 153 and 8,730. Because a lower save rate raises the threshold, the rule withdraws rather than funding negative-value offers, so there is no break-even to point at.

## 13. Part 4 divider (8:25)

Last part.

## 14. Putting it together (8:26)

Putting it together: 7,043 rows to 6,705 out-of-fold, elastic net on 64 features with balanced weights, Platt with those two parameters, and the 30, 600, 0.30 matrix giving 0.167.

Holdout ROC-AUC is 0.8777. On the 297 customers the Jev baseline also scored, 0.8762 against 0.8071: a paired bootstrap gap of 0.068, between 0.030 and 0.106, positive in 99.95 percent of resamples. Everything on these slides rebuilds from the raw CSV in about two minutes. The caveat is the save rate. Nobody can identify it from this dataset; only a randomised offer test on this customer base can, and until then 0.30 stays an assumption with a range.

## 15. Thank you and questions (9:18)

The references are on the slide, with the paper and the pipeline. Happy to take questions.

---

## If you are running long

Drop slide 6's table to HGB and EN-LR and say only that the linear model leads while the tree is better calibrated. On slide 12, keep the 0.11 and 0.30 pair and drop 0.26. Never drop slide 12's definition: 0.30 without its range invites the wrong question.

## Likely questions

If someone asks why the tree was not tuned: the comparison is at defaults, and the slide says so. Tuning would close the 0.0105 AUC gap rather than widen it, but it cannot break the label ceiling, because 18 groups of rows are identical on every feature and disagree on the outcome.

On why 0.167 rather than 0.5: 0.5 is a convention with no cost argument behind it. At 30 dollars an offer and 600 at risk, expected gain turns positive at 0.1667, and on the holdout that is worth 3,210 dollars more than the default.

If 0.30 sounds optimistic, that is a fair reading: it sits at the top of the peer-reviewed range. The slide puts 0.11 and 0.26 beside it. At 0.11 the rule still clears 1,032 dollars, but it offers to 58 customers instead of 153.

If asked why accuracy is only 0.72, the answer is that the threshold is a cost decision, not an accuracy decision. Recall at 0.167 is 0.925 against 0.487 at 0.5, and a missed churner costs 600 dollars against 30 for an unnecessary offer.
