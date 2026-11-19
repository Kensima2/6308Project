# Save-rate evidence for `p_save = 0.30`

## What the parameter means

`p_save` is the **conditional** probability that an at-risk customer who would
churn stays after receiving a retention offer. It is not:

- the **ITT** campaign effect (which includes customers who were never reached
  or never offered), and
- the raw **acceptance rate** (which includes customers who would have stayed
  anyway).

Keeping that denominator explicit is what makes 0.30 defensible. The report
must say "conditional save rate among offered at-risk customers", never
"the campaign saves 30% of customers".

## Why 0.30, and where it sits

| Source | Design | Reported number | What it implies for `p_save` |
|---|---|---|---|
| Godinho de Matos, Ferreira & Belo (2018), *Marketing Science* 37(5), DOI 10.1287/mksc.2018.1099 | Randomized field experiment, major telecom provider | Likely churners 17.2% → 15.3% (−1.9 pp, ~11% relative); 34% of listed customers received an offer; the paper's break-even is 8.5% of contacted households recovered | **~0.11** if read as the ITT-relative effect; **~0.32** if the whole effect is concentrated in the 34% offered. 0.30 is the upper end of this peer-reviewed range. |
| Ultra Mobile / Exacaster (2019) case study | Vendor case study, high-risk prepaid subscribers | Churn 68% → 50% (−18 pp) | **~0.265** conditional. Closest vendor anchor to 0.30; not peer-reviewed. |
| Verizon Business Group / The Drum (2023) | Vendor case study, inbound save desk | 33% offer acceptance | **~0.33** acceptance, inbound cancellation context. Not incremental retention. |
| Arbo.ai regional-telecom case study | Vendor case study, proactive predictive retention | Retention accept 12% → 38.4% | **~0.384** acceptance, vendor-reported. |
| Simon-Kucher Global Telecom Study 2026 (35 markets, 18,000 consumers) | Consumer survey, stated preference | 47% of at-risk customers would stay for a lower price; 39% for additional services; 34% for loyalty; 4% base churn-risk reduction | **0.47 is an upper bound** (stated preference, not causal). The 4% is the overall base effect, not the conditional rate. |
| Ascarza, Iyengar & Schleicher (2016), *Journal of Marketing Research*, DOI 10.1509/jmr.13.0483 | Randomized field experiment, 65,000 wireless customers | Plan recommendation increased churn 6.4% → 10.0% | Cautionary: a badly targeted retention campaign can backfire. |
| Ascarza (2018), *Journal of Marketing Research*, "Retention Futility", DOI 10.1509/jmr.16.0163 | Two field experiments | High-risk targeting is often ineffective; target response heterogeneity | 0.30 is an average conditional value; per-customer heterogeneity is large. |

## Sensitivity under the shipped cost matrix ($30 offer / $600 churn)

The table uses the shipped no-offer baseline: every profit is incremental to
making no offer, and each row is evaluated at its own Elkan threshold
`t* = C_o/(p_save V)`. A lower save rate therefore raises the threshold and
narrows the campaign; it does not turn the programme negative.

| `p_save` | Elkan `t*` | Offers | Holdout profit at `t*` | Reading |
|---:|---:|---:|---:|---|
| 0.10 | 0.5000 | 49 | +$870 | ITT neighbourhood |
| **0.11** | **0.4545** | **58** | **+$1,032** | Peer-reviewed ITT lower bound |
| 0.20 | 0.2500 | 110 | +$4,260 | Conservative midpoint |
| **0.26** | **0.1923** | **141** | **+$7,158** | Ultra Mobile conditional anchor |
| **0.30** | **0.1667** | **153** | **+$8,730** | Base case at Elkan |
| 0.40 | 0.1250 | 166 | +$13,740 | Optimistic |
| 0.50 | 0.1000 | 177 | +$18,090 | Upper end of the grid |

At the 0.30 base, the exact Elkan threshold is 0.1667 (153 offers, +$8,730);
the shipped 0.001-grid threshold is 0.167 (152 offers, +$8,760). The one-row
difference is explained in the paper's holdout section.

There is no linear break-even under this convention: the rule withdraws
instead of paying for a negative-EV offer. The programme stays profitable at
the peer-reviewed lower bound (0.11 → +$1,032) and at the industry anchor
(0.26 → +$7,158); the 0.30 base is the top of the peer-reviewed range. The
honest caveat is customer-level heterogeneity: a single global threshold
assumes the save rate does not vary with the score. Only a randomised offer
experiment on this customer base can identify the conditional rate.

## Suggested wording for the report

> The base case uses `p_save = 0.30`, the conditional save rate among at-risk
> customers who actually receive an offer. The only peer-reviewed telecom
> field experiment with a discount menu reports an ITT churn reduction of
> 1.9 pp on a 17.2% baseline (Godinho de Matos et al. 2018); with 34% of listed
> customers receiving an offer, the implied conditional rate is roughly
> 0.11–0.32. Industry case studies put the conditional rate at 0.26–0.38
> (Ultra Mobile 2019; Verizon 2023; Arbo), while a 2026 survey reports 47%
> stated willingness to stay for a lower price (an upper bound, not causal).
> Under the shipped incremental convention the threshold is `C_o/(p_save V)`,
> so a lower save rate raises the bar and narrows the campaign rather than
> turning it negative: at 0.11 the rule offers to 58 customers and earns
> +$1,032; at 0.26, 141 offers and +$7,158; at 0.30, 153 offers and +$8,730.
> The remaining risk is customer-level heterogeneity in the save rate, not a
> negative-EV campaign; a randomised offer experiment is the only way to
> identify the true conditional rate.

## References

1. Godinho de Matos, M., Ferreira, P., & Belo, R. (2018). Target the Ego or
   Target the Group: Evidence from a Randomized Experiment in Proactive Churn
   Management. *Marketing Science*, 37(5). https://doi.org/10.1287/mksc.2018.1099
2. Ascarza, E., Iyengar, R., & Schleicher, M. (2016). The Perils of Proactive
   Churn Prevention Using Plan Recommendations: Evidence from a Field
   Experiment. *Journal of Marketing Research*.
   https://doi.org/10.1509/jmr.13.0483
3. Ascarza, E. (2018). Retention Futility: Targeting High-Risk Customers Might
   Be Ineffective. *Journal of Marketing Research*.
   https://doi.org/10.1509/jmr.16.0163
4. Ultra Mobile / Exacaster (2019). Customer Retention Solution case study.
5. Simon-Kucher (2026). The retention battle: Why telcos struggle to lock in
   high-value customers. Global Telecom Study 2026 (35 markets, 18,000
   consumers).
6. Verizon Business Group / The Drum (2023). AI-powered centralized
   decisioning hub case study.
