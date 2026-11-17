# Defense speech: 15 minutes

Nineteen slides, 1939 spoken words, ending at 15:00 at about 135 words a minute. Every figure below comes from `artifacts/` or `bakeoff_artifacts/`; if the pipeline is rebuilt with a different seed or imputation rule, re-check the numbers before delivering.

| Slide | Content | Clock |
|---|---|---|
| 1 | Title | 0:00 |
| 2 | Agenda | 0:37 |
| 3 | Part 1 divider | 0:59 |
| 4 | Data and protocol | 1:03 |
| 5 | Churn rates by service | 2:32 |
| 6 | Part 2 divider | 4:04 |
| 7 | Why logistic regression | 4:08 |
| 8 | How the regression is fitted | 5:14 |
| 9 | Class weighting | 6:11 |
| 10 | Platt calibration | 7:26 |
| 11 | What drives churn | 8:35 |
| 12 | Part 3 divider | 9:30 |
| 13 | The cost matrix sets the threshold | 9:35 |
| 14 | What the threshold is worth | 10:38 |
| 15 | The threshold follows the cost assumptions | 11:31 |
| 16 | What 0.30 means | 12:26 |
| 17 | Part 4 divider | 13:55 |
| 18 | Putting the two models together | 13:58 |
| 19 | References and questions | 14:50 |

---

## 1. Title (0:00)

Thanks for being here. I'm Kensima.

Over the next fifteen minutes I want to show how the IBM Telco churn data becomes an actual retention decision: which customers get an offer, and what that offer earns. The classifier is the easy part. Most of the work sits in one number, the threshold, and I'll spend the second half getting there. Everything you see comes from a single pipeline, and it rebuilds from the raw CSV in about two minutes.

## 2. Agenda (0:37)

Four parts. First the data, and how I split it. Then the model, an elastic-net logistic regression, with the class weighting and the calibration. Then the cost model that sets the threshold. And finally what that threshold earns on 300 customers the model never saw.

## 3. Part 1 divider (0:59)

Starting with the data.

## 4. Data and protocol (1:03)

The dataset is 7,043 customers and 21 columns. Churn is 1,869 of them, 26.5 percent, so the imbalance is mild but real.

Two things had to be settled before any model ran.

First, eleven rows have a blank TotalCharges, and all eleven have tenure zero. Ten of those blanks sit in the training pool, so the reference is the mean of the 6,733 billed training rows, 2,283 dollars and nine cents. No evaluation row enters that mean.

Second, eighteen groups of customers, 42 rows, carry identical feature vectors but disagree on churn. No model can separate those rows. Thirty-eight of them sit in the training pool, and I drop them there. The four in the holdout stay, because deleting rows from an evaluation set is how you flatter yourself.

That leaves 6,705 rows for five-fold out-of-fold scoring, and 300 rows I score once, after the threshold is frozen. The fixed holdout is deliberate: a fresh split each run would let the final number move with the seed, and I need it comparable with an external baseline later. Row order correlates 0.010 with churn and the customerID prefix minus 0.017, so there is no ordering leak to exploit.

## 5. Churn rates by service (2:32)

Before any modelling, the raw rates already say most of it.

Month-to-month customers churn at 42.7 percent. Two-year contracts, 2.8. That is a factor of fifteen, and it is the strongest single signal in the data.

Fiber optic sits at 41.9, DSL at 19.0, and customers with no internet at 7.4. Fiber is expensive, and expensive plus month-to-month is the worst combination in the data.

The add-ons behave the way you would hope. Customers without OnlineSecurity churn at 41.8, against 14.6 for those who have it. TechSupport tells the same story, 41.6 against 15.2. Both are protective, though I would not call that causal yet.

Payment method is the other strong signal: electronic check customers churn at 45.3 percent, while the two automatic methods sit at 15 and 17. People who set up autopay are also more committed, so part of that gap is the contract mix rather than the payment method itself.

One caveat on this slide. A plain 90 percent accuracy is not available here. A gradient boosted tree with native categorical handling scores below the linear model on the same folds, and those 18 conflicting groups put a ceiling on what any model can pull out of these features.

## 6. Part 2 divider (4:04)

Now the model.

## 7. Why logistic regression (4:08)

Three families on identical rows and folds, all with balanced class weights.

Histogram gradient boosting gets 0.8375 ROC-AUC. Random forest, 0.8276. Elastic-net logistic regression, 0.8480, and it also wins balanced accuracy: 0.7686 against 0.7515 and 0.7351.

HGB is better calibrated out of the box, log-loss 0.4734 against the linear model's 0.4859, and I will come back to why that gap exists.

The honest caveat is that these are default hyperparameters. I did not tune HGB, so this comparison says the linear model leads on first contact. I stopped at three families rather than searching wider, because the question that mattered was whether a nonlinear model could extract more from these features, and one tree family answers it.

It settles one thing. If a tree with native categorical handling cannot beat a linear model on these features, the limit is the labels, not the capacity.

## 8. How the regression is fitted (5:14)

The pipeline is 19 raw columns, 40 engineered, 64 after encoding.

The engineered part is service counts, contract and internet indicators, a charge gap, average charge, and a few interactions. The one that matters most is month-to-month times tenure, because a month-to-month customer has no exit cost, so their churn rate falls with tenure in a way an additive model cannot fit on its own.

The penalty is elastic net, C of 0.1 and l1_ratio 0.5. L1 drops weak service levels and L2 keeps the rest stable. Strong regularisation is deliberate, because this data rewards a simpler model.

Everything fits inside each fold. The encoder, the scaler and the model see training rows only. The 300 holdout customers touch nothing until the threshold is fixed.

## 9. Class weighting (6:11)

The brief asks for the imbalance handled explicitly, so I ran three arms: untreated, balanced class weights, and SMOTE at a 0.5 ratio.

AUC barely moves. 0.8485, 0.8480, 0.8482. Reweighting does not change who ranks above whom, which is expected, since it reweights the same loss.

What it does change is the scale. Balanced weights lift balanced accuracy at 0.5 from 0.719 to 0.769, cost ordinary accuracy, and push ECE from 0.010 to 0.148. The model now says churn more often than the base rate justifies.

SMOTE lands between the two and buys no ranking power. It synthesises churners by interpolating between existing ones, and with 18 groups of duplicate rows already disagreeing on the label, inventing more rows in that space seemed like the wrong move. The numbers agree: 0.0002 AUC for the trouble.

After Platt calibration the two arms come back level: accuracy 0.8088 against 0.8094, and ECE 0.0128 for both. So the weighting choice mostly decides how much recalibration you owe afterwards.

## 10. Platt calibration (7:26)

The left panel is the problem. Raw balanced scores sit below the diagonal across the whole range. When the model says 40 percent, the observed rate is closer to 20. That is the class weighting showing up in the probabilities.

Platt scaling fits a two-parameter sigmoid on the out-of-fold scores. The fit gives a of 1.0023 and b of minus 1.0182, so a slope of one and a pure intercept shift, which is exactly what reweighting does to a logistic model.

Log-loss goes from 0.486 to 0.413, Brier from 0.162 to 0.134, and ECE from 0.148 to 0.013.

This matters beyond the metric. The threshold formula assumes calibrated probabilities, so a uniformly inflated score pushes the computed threshold away from the true cost optimum.

I tried isotonic as well and rejected it. It overfits the out-of-fold scores: AUC drops from 0.848 to 0.844 and log-loss gets worse rather than better.

## 11. What drives churn (8:35)

Two views, and they agree.

The coefficients are standardised log-odds: month-to-month plus 0.62, two-year minus 0.41, fiber plus 0.38, no internet minus 0.38, OnlineSecurity minus 0.37, TechSupport minus 0.28.

Streaming and multiple lines come out positive, which looks wrong until you notice they travel with fiber. Customers who stream are fiber customers, so the coefficient picks up that overlap rather than a streaming effect.

Permutation importance on the holdout tells the same story in different units. Contract costs 0.074 AUC when you shuffle it, tenure 0.072, InternetService 0.065, and then it falls off a cliff: the next feature is worth 0.008.

The error bars are wide because there are only 300 rows. Trust the ordering, not the small gaps.

## 12. Part 3 divider (9:30)

This next part decides the threshold.

## 13. The cost matrix sets the threshold (9:35)

Every number here is measured against doing nothing, which is why the no-offer column is zero.

A customer who stays and gets an offer costs 30 dollars. A customer who churns and gets an offer returns 600 times the save rate, 180 at 0.30, minus the 30, so plus 150.

With that matrix the threshold is 30 over 0.30 times 600, which is 0.1667. That is Elkan's closed form, and the expected-profit curve on the left peaks right there.

The realised curve peaks at 0.176, nine thousandths away. The difference is worth about 570 dollars across 6,705 rows. That near-agreement is what calibrated probabilities buy you: the curve you optimise against and the curve you actually get peak in the same place.

I ship 0.167, the out-of-fold grid optimum, rather than Elkan's exact value. They differ by three ten-thousandths.

## 14. What the threshold is worth (10:38)

On the 300 holdout customers, scored once.

No offer earns zero. The default 0.5 makes 49 offers and earns 5,550 dollars. The shipped 0.167 makes 152 offers and earns 8,760. Offering to all 300 earns 5,400.

So the threshold beats the default by 3,210 and blanket by 3,360.

Accuracy drops from 0.83 to 0.72, and the extra offers are the reason. At 0.5 the model catches 39 of the 80 churners. At 0.167 it catches 74, and it pays for 78 offers to customers who were going to stay anyway. Recall 0.925, precision 0.487.

Those 80 churners still cost 48,000 dollars of lifetime value. That is the baseline, not a row in the table.

## 15. The threshold follows the cost assumptions (11:31)

The matrix is hypothetical, so I swept it. Fifteen combinations of offer cost, churn value and save rate.

The threshold runs from 0.033 to 0.833. At 10 dollar offers against 1,000 dollar customers it lands on 0.033. At 50 against 200 it lands on 0.833, and only five customers clear that bar.

That spread is the answer: the threshold is a property of your cost assumptions, not of the model. What the model supplies is the ranking, and the ranking holds across all fifteen scenarios.

Net profit at the Elkan threshold runs from just under zero to 21,630 dollars. The sweep is cheap to run and expensive to skip, and the five rows on the slide bracket the plausible range.

## 16. What 0.30 means (12:26)

This is the number the whole result depends on, so it needs a definition.

0.30 is the conditional save rate among at-risk customers who actually receive an offer. It is not the campaign's intent-to-treat effect, which is smaller.

The peer-reviewed anchor is Godinho de Matos and colleagues in Marketing Science. Likely churners went from 17.2 percent to 15.3, a 1.9 point drop, and 34 percent of the listed customers received an offer. Spread the effect across everyone and the conditional rate is 0.11. Concentrate it in the offered group and it is closer to 0.32. I use 0.30, at the top of that range.

Industry numbers sit nearby. Ultra Mobile went from 68 to 50 percent churn, about 0.265 conditional.

The sensitivity is real. At 0.11 the rule offers to 58 customers and nets 1,032 dollars. At 0.30 it offers to 153 and nets 8,730. The threshold moves with the rate, so there is no linear break-even to point at.

One warning from Ascarza's work: a badly targeted retention campaign can raise churn rather than lower it. That is another reason to measure the save rate on a randomised sample before rolling the rule out.

## 17. Part 4 divider (13:55)

Last part.

## 18. Putting the two models together (13:58)

Putting it together: 7,043 rows reduced to 6,705 out-of-fold, an elastic-net logistic regression on 64 features with balanced weights, Platt scaling with those two parameters, and the 30, 600, 0.30 matrix giving a threshold of 0.167.

Holdout ROC-AUC is 0.8777 on all 300. On the 297 customers the Jev baseline also scored, we get 0.8762 against its 0.8071, and a paired bootstrap puts the gap at 0.068, between 0.030 and 0.106, positive in 99.95 percent of resamples.

The caveat is the save rate. Nobody can identify it from this dataset. Only a randomised offer test on this customer base can, and until somebody runs one, 0.30 stays an assumption with a range attached.

## 19. References and questions (14:50)

The references are on the slide, with the paper and the pipeline. I'm happy to take questions.

---

## If you are running long

Drop slide 15 to one sentence: the threshold moves with the cost assumptions, from 0.033 to 0.833. Reduce slide 8 to the fold discipline alone, skipping the engineered features. Reduce slide 11 to the permutation list, dropping the coefficients.

Leave slide 16 intact. The save rate is what an examiner will press on, and 0.30 without its range invites the wrong question.

## Likely questions

If someone asks why the tree was not tuned: the comparison is at defaults, and I say so on slide 7. Tuning HGB would likely close the 0.0105 AUC gap rather than widen it, but it cannot break the label ceiling, because 18 groups of rows are identical on every feature and disagree on the outcome.

On why 0.167 rather than 0.5: 0.5 is a convention with no cost argument behind it. At 30 dollars an offer and 600 at risk, expected gain turns positive at 0.1667, and on the holdout that is worth 3,210 dollars more than the default.

If 0.30 sounds optimistic, that is a fair reading, and it sits at the top of the peer-reviewed range. Slide 16 puts 0.11 and 0.26 beside it for that reason. At 0.11 the rule still clears 1,032 dollars, but it offers to 58 customers instead of 153.

Accuracy at 0.72 looks low next to 0.83, but the threshold is a cost decision, not an accuracy decision. Recall at 0.167 is 0.925 against 0.487 at 0.5. Extra false positives cost 30 dollars each and missed churners cost 600.
