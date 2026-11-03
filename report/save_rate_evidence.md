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
| Ascarza, Iyengar & Schleicher (2015), *Journal of Marketing Research*, DOI 10.1509/jmr.13.0483 | Randomized field experiment, 65,000 wireless customers | Plan recommendation increased churn 6.4% → 10.0% | Cautionary: a badly targeted retention campaign can backfire. |
| Ascarza (2018), *Journal of Marketing Research*, "Retention Futility", DOI 10.1509/jmr.16.0163 | Two field experiments | High-risk targeting is often ineffective; target response heterogeneity | 0.30 is an average conditional value; per-customer heterogeneity is large. |

## Sensitivity under the default cost matrix ($30 offer / $600 churn)

| `p_save` | Holdout profit at Elkan | Reading |
|---:|---:|---|
| 0.10 | −$2,370 | ITT-relative neighbourhood; program loses money |
| **0.11** | **−$1,896** | Peer-reviewed ITT lower bound |
| 0.20 | +$2,940 | Conservative midpoint |
| **0.26** | **+$5,670** | Ultra Mobile conditional anchor |
| **0.30** | **+$7,530** | Shipped base case |
| 0.40 | +$12,240 | Optimistic |
| 0.50 | +$16,890 | Upper end of the existing sweep |

The linear break-even is **`p_save ≈ 0.145`**. The program is profitable under
the industry-conditional range (0.26–0.33) but **not** under the peer-reviewed
ITT-relative lower bound (0.11). This is the honest conclusion; the report
should quote the 0.11/0.26 pair, not the 0.30 point alone.

## Suggested wording for the report

> The base case uses `p_save = 0.30`, the conditional save rate among at-risk
> customers who actually receive an offer. The only peer-reviewed telecom
> field experiment with a discount menu reports an ITT churn reduction of
> 1.9 pp on a 17.2% baseline (Godinho de Matos et al. 2018); with 34% of listed
> customers receiving an offer, the implied conditional rate is roughly
> 0.11–0.32. Industry case studies put the conditional rate at 0.26–0.38
> (Ultra Mobile 2019; Verizon 2023; Arbo), while a 2026 survey reports 47%
> stated willingness to stay for a lower price (an upper bound, not causal).
> At the default $30/$600 matrix the break-even is `p_save ≈ 0.145`: the
> program is profitable at 0.26–0.30 (+$5.7k to +$7.5k on the 300-row
> holdout) and roughly break-even-to-negative at the ITT lower bound of 0.11
> (−$1.9k). The scenario table reports both anchors.

## References

1. Godinho de Matos, M., Ferreira, P., & Belo, R. (2018). Target the Ego or
   Target the Group: Evidence from a Randomized Experiment in Proactive Churn
   Management. *Marketing Science*, 37(5). https://doi.org/10.1287/mksc.2018.1099
2. Ascarza, E., Iyengar, R., & Schleicher, M. (2015). The Perils of Proactive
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
