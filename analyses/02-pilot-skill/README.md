# 02 · Deck or pilot? How much of a win rate is player skill?

**Question.** How much do results depend on who's playing rather than what they're playing, and
are any decks' win rates propped up by strong regulars?

**Method.** Paired-comparison (Bradley-Terry) logistic regression with a Gaussian random effect
per pilot and an effect per deck: `logit P(i beats j) = (s_i − s_j) + (d_a − d_b)`. Fitted by MAP,
which is ridge regression (`mla.paired`, tested on simulated data with known effects). The
pilot SD σp is chosen on validation log-loss. Whole tournaments are held out at random
(70/15/15, seeded), and the test set is scored once. Pilots who switch decks are what separate
deck from pilot: 17% of pilots, holding 30% of seats.

**Reads.** `intermediate.int_archetype_matches` (one row per match: `player_key < opponent_key`).
Player keys are used in memory only (`q_private`); nothing per pilot is displayed.

**Finding (local cache-only DB: Melee + MTGO, 2026-05-31 to 2026-12-13; 44.6k matches, 9.2k
pilots; run 2026-12-17). A hypothesis until re-run on MotherDuck with TopDeck.**
- Pilot skill is real and generalises to unseen events. Validation picks **σp = 0.3**. On held-out
  tournaments, log-loss falls from 0.6899 (deck only) to 0.6847, and from 0.6951 to 0.6845 on
  matches between two pilots seen in training (coin flip = 0.6931).
- **Who plays matters about twice as much as what they play.** A pilot one SD above average
  gains about **+7.4 pts** against an average pilot on an equal deck. One SD of deck strength
  (seat-weighted) is worth about **+3.5 pts**.
- **But pilot skill barely reorders decks.** Adjusting for pilots moves every archetype with
  ≥ 1,000 seats by less than 0.7 pts, because good and weak pilots spread fairly evenly across
  decks. Biggest moves: Rakdos Moonshadow +0.7 (its pilots are slightly below average, so the
  deck is a bit better than its results), Neobrand −0.6, Eldrazi Tron −0.3. Eldrazi Tron is on
  the sleeper watchlist, so its weak showing isn't explained by its pilots.
- The average **seat** is about 1.1 pts above the average **pilot**: winners play more rounds,
  and MTGO publishes only the top 32. Deck lifts are measured against the average seat.

**Caveats.** A pilot is a TopDeck id or a display name, so one person on Melee and MTGO counts as
two pilots. Skill is one static number over about six months. No intervals yet; next step is a
bootstrap by tournament. Two big paper weekends hold over 40% of the matches.

**Learned.** Random effects as shrinkage (ridge = Gaussian prior), paired-comparison models,
choosing a hyperparameter on validation and scoring the test set once, grouped splits to avoid
leakage within an event, and why a seat-weighted average isn't a population average.
