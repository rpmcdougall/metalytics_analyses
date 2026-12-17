# 04 · What's the game-theory-optimal deck choice against today's field?

**Question.** Against the decks people bring today, what's the best choice? What mix of decks
can't be exploited (Nash equilibrium)? And which decks would grow if players kept copying what
beats the field?

**Method.** A symmetric zero-sum game on the pipeline's shrunk matchup matrix
(`win_rate_shrunk`, D22). Best response = expected win rate against the paper field. Nash
equilibrium solved by linear programming (`mla.games.nash`). Replicator dynamics from today's
shares. Every answer is recomputed on 500 posterior draws of the matrix: each pair is
Beta(wins + k/2, losses + k/2) with the pipeline's `prior_k`, so its mean is the shrunk rate.
Field: paper shares over 60 days, no Unknown, no decks killed by the ban, decks ≥ 1%,
renormalised.

**Reads.** `marts.meta_share_by_platform`, `marts.matchup_matrix`,
`intermediate.int_archetype_status`.

**Finding (local cache-only DB, 2026-12-17; hypothesis until re-run on MotherDuck).**
- **No deck is clearly the best response.** Izzet Affinity has the best expected win rate
  against the field (52.6%), but it comes out on top in only 29% of posterior draws. Creativity
  (22%), Rakdos Moonshadow (20%) and Living End (18%) are close behind.
- **The point-estimate equilibrium is fragile.** At the point estimate, Creativity gets 44% of
  the Nash mix on just 247 matches. Averaged over draws its weight is 10%, and the robust mix is
  spread out: Izzet Affinity 18%, Rakdos Moonshadow 16%, Creativity 10%, Devoted Druid 8%,
  Living End 8%, Azorius Control 7%. Lesson: don't solve a game on a noisy matrix and trust the
  vertex the solver lands on.
- **Replicator dynamics** move share toward Creativity and Izzet Affinity and away from
  Izzet Prowess, Esper Blink and Boros Energy (today's most-played decks), Prowess most of all.
- **Sleeper angle.** Creativity (1.3% share) and Living End (4.1%, on the watchlist) are
  low-share decks that the game-theory view rates highly, but their matrices are thin. Neither
  passes the pipeline's `is_sleeper` bar (lower bound > 50%). The two views agree that they're
  worth watching and that there isn't enough evidence yet.

**Caveats.** The matrix pools 180 days and ignores pilot skill (03 shows that matters). Nash
equilibria aren't unique. Replicator dynamics are a toy model of players copying winners.
Pairs with no matches stay at 50% in every draw.

**Learned.** Zero-sum games as linear programs, best response vs equilibrium, replicator
dynamics, and propagating estimation uncertainty through an optimisation.
