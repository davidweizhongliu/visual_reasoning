# Result: does text help more where the model's own vision fails? (2026-12-07)

Pre-registered in `docs/preregistration/preregistration_vision_20261207.locked.md`, which was locked at commit 245e8ff
before the analysis script existed. The analysis was run once (`scripts/analysis/vision_split.py`, also part of
`scripts/reproduce_tables.sh`). Every result is reported.

**Answer: no.** The hypothesis is not supported. In all three models the difference goes the other way: among the
questions a model got wrong in Bare, Text wins a smaller share of the Text-vs-Overlay disagreements than among the
questions it got right.

## Primary and secondary (all 444, exact correctness)

Text's share of the discordant pairs (one of Text and Overlay right, the other wrong):

| Model | Bare-wrong questions | Bare-right questions | Difference | Fisher p (Holm) |
|---|---|---|---|---|
| DeepSeek | 55.6% (35/63) | 59.1% (26/44) | −3.5 pts | 0.843 (1.000) |
| Sol | 54.2% (13/24) | 57.9% (11/19) | −3.7 pts | 1.000 (1.000) |
| Argon | 25.0% (11/44) | 48.1% (26/54) | −23.1 pts | 0.022 (0.067) |

- **Primary test** (pooled, stratified by model): Mantel-Haenszel common odds ratio 0.62. An odds ratio above 1 would
  have favoured the hypothesis. The exact conditional permutation p is 0.090 (two-sided). The pre-registered rule is
  p < 0.05 and odds ratio > 1, so **H is not supported**.
- **Direction:** against H in all three models, including Argon. Argon was named in advance as the informative case.
- **Argon:** on the questions it got wrong without tools, Overlay was the arm that got it right in 33 of 44
  disagreements. On the questions it got right without tools, the split was even (26 Text, 28 Overlay). This difference
  is the largest of the three. It is significant before correction (Fisher p = 0.022) but not after Holm (0.067).

## Descriptive (no tests, as pre-registered)

| Split | DeepSeek | Sol | Argon |
|---|---|---|---|
| VSTAT only | −2.2 pts | −3.3 pts | −17.4 pts |
| VI only | −6.0 pts | −2.8 pts | −37.1 pts |
| All 444, winner by MRA on numeric | −7.5 pts | +2.8 pts | −18.2 pts |

Each cell is Text's share among Bare-wrong questions minus its share among Bare-right questions. Of the 12 descriptive
and secondary differences, 11 go against H; the exception is Sol by MRA, at +2.8 points.

## What this means for the paper

- The cross-model pattern (Text − Overlay of +3.5, +0.9 and −4.2 pts, following Bare perception accuracy) cannot be
  explained as "text helps more where the model's vision fails". Within each model, the evidence points the other way.
  It is weak for DeepSeek and Sol and strongest for Argon.
- So, as the pre-registration states, the paper describes the model dependence of Text vs Overlay (Argon's Overlay >
  Text is significant, p = 0.020) without attributing it to vision strength.
- Exploratory, not tested: for Argon, overlays did most of their work on the questions Argon could not answer without
  tools. One reading is that drawing the measurements on frames helps a model whose vision is strong repair its own
  perception failures, while text does not. This would need a test of its own.
- Limits: Bare-wrong is a proxy for "vision fails", and Bare errors also come from reasoning. The per-model discordant
  counts are small (43 to 107 pairs).
