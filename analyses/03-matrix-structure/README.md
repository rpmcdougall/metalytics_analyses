# 03 · Is the matchup matrix just one strength number per deck?

**Question.** Do matchups carry information beyond overall deck strength? The sleeper idea
depends on it: a fringe deck can only be well placed if it beats specific popular decks by more
than its overall strength predicts.

**Method.** Four models scored on log-loss for whole held-out tournaments (seeded 70/15/15 split,
as in 02):
- deck only (Bradley-Terry),
- the pipeline's D22 estimator (per-pair rate shrunk toward 50% by `prior_k`, refit on the
  training matches only),
- deck strength plus a shrunk antisymmetric pair term `g_AB ~ N(0, σg²)` (rock-paper-scissors
  structure), with σg chosen on validation,
- the same plus pilot skill (σp = 0.3 from 02).

Also a chi-square goodness-of-fit test of the deck-only model on every pair cell. Unknown decks
excluded, as in `marts.matchup_matrix`.

**Reads.** `intermediate.int_archetype_matches` (player keys in memory only),
`marts.matchup_matrix` (`prior_k` only).

**Finding (local cache-only DB, 2026-12-17; hypothesis until re-run on MotherDuck).**
- **Matchups are real, and about as big as pilot skill.** Validation picks **σg = 0.3**, with or
  without pilots. Test log-loss on 41k matches between known archetypes:

  | model | test log-loss |
  |---|---|
  | coin flip | 0.6931 |
  | deck only | 0.6914 |
  | pipeline, shrink to 50% (k = 26.7) | 0.6866 |
  | deck + pairs | 0.6864 |
  | deck + pairs + pilots | **0.6814** |

- **The pipeline's matrix estimator holds up.** Shrinking each pair toward 50% performs as well
  as the structured model with pair terms, so this gives no reason to change D22. What it
  doesn't capture is pilot skill.
- The deck-only model fails goodness of fit: chi-square / cells = 2.0 over all 638 cells, 3.3
  for cells with ≥ 30 matches, and 4.7 for ≥ 100. The ratio grows with sample size, as it
  should when there's real structure under the noise (pilot clustering also contributes).
- The biggest departures from deck strength (≥ 100 matches) match common knowledge:
  - Azorius Control vs Ruby Storm: +19 pts observed, +5 predicted by strength alone.
  - Devoted Druid vs Izzet Prowess: −16 observed, +2 predicted.
  - **Eldrazi Tron vs Izzet Prowess: +16 observed, −1 predicted.** Eldrazi Tron is on the
    sleeper watchlist, and this is the kind of targeted edge that makes a sleeper.

**Caveats.** Pair effects are shrunk, so the "with pair" column understates the extremes on
purpose. Pilot clustering makes the chi-square test anti-conservative; the held-out test is the
stronger evidence. No intervals yet.

**Learned.** Interaction terms as random effects, model comparison on held-out data,
goodness-of-fit and overdispersion, and evaluating a production estimator against a model.
