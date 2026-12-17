# 01 · How many matches does it take to tell a 52% deck from a 50% deck?

**Question.** How much of the matchup matrix is signal and how much is sampling noise?

**Method.** Power analysis for a binomial win rate (normal approximation), checked by
simulation; Wilson 95% intervals and minimum detectable effect (MDE) for every archetype pair.

**Reads.** `marts.matchup_matrix` (one row per unordered pair: `archetype < opponent_archetype`).

**Finding (local cache-only DB, 2026-12-17; re-run on MotherDuck before publishing).**
- Detecting a 52% edge with 80% power takes about **4,900 matches**. The simulation gives
  80.4% power at that n.
- The median pair has **14 matches**, enough only to detect an edge of about ±37 points. The
  busiest pair has 1,098, and no pair reaches 4,900.
- 16% of pairs have an interval that excludes 50%, against the 5% expected by chance. There is
  some signal, but very little of it sits in any single cell.

**Caveats.** Draws count as half a win (the binomial is slightly conservative). Matches aren't
independent: pilots play several rounds, so the real uncertainty is wider (see #2).

**Learned.** Power and MDE, Wilson intervals, why shrinkage (D22) and averaging over the top 6
are needed.
