# 06 · Do decklist clusters agree with the archetype rules?

**Question.** Do the hand-written archetype rules match how decks actually group by their
cards? Which labels hide different decks, and do the Unknown decks form archetypes of their own?

**Method.** Mainboard copies (capped at 4) → TF-IDF → truncated SVD (50 dims) → unit rows →
k-means (`mla.cluster`, tested on a toy card pool). Agreement with the rule labels is measured
on labelled decks (adjusted Rand index, normalised mutual information). Per-archetype purity,
and signature cards (play rate in a cluster minus overall) for clusters led by Unknown. Deck ids
are hashed in SQL, so player keys never leave the database.

**Reads.** `intermediate.int_deck_archetypes`, `intermediate.int_decklists`.

**Finding (local cache-only DB, 36,958 decks, run 2026-12-17).**
- **The rules hold up.** At k = 25, ARI is 0.84 and NMI 0.91. More clusters split archetypes
  into variants (ARI 0.67 at k = 80) while NMI barely moves.
- **Labels that cover more than one deck** (purity at k = 40): Azorius Control 0.57, Eldrazi
  Ramp 0.58, Domain Aggro 0.61, Eldrazi Bloodchief 0.66, Esper Blink 0.67 (split three ways).
  Azorius Control splitting fits the open question of whether part of it is really
  "Prison" (Erode).
- **Unknown decks form three coherent groups**, each about half Unknown. Candidate archetypes,
  named by signature cards only (unconfirmed):
  - Counterspell, Spell Snare, Snapcaster Mage, Field of Ruin: generic **blue control**,
    the gap MEMORY.md already notes (the rules can't express DoesNotContain).
  - Flare of Malice, Orcish Bowmasters, Stitcher's Supplier, Phyrexian Tower, Spymaster's
    Vault: a **black sacrifice** deck.
  - Wrenn and Six, Stomping Ground, Commercial District, Dwarven Mine, Fable of the
    Mirror-Breaker: a **Gruul Wrenn and Six** deck.
- Unknown decks sitting in clusters led by a named archetype are probably near-misses of
  existing rules. The notebook lists where they go.

**Follow-up.** The three groups became `likely` rules in mtg_metalytics #42 (Dimir Control,
Golgari Graveyard, Gruul Valakut): Unknown fell from 4.3% to 3.2% of decks.

**Caveats.** k-means prefers round, equal-sized clusters, so big archetypes split and small
ones merge. Mainboard only. Turning a cluster into a rule still means profiling real decks in
mtg_metalytics (CLAUDE.md recipe), with `name_status = likely` until confirmed.

**Learned.** Text-style features for decklists (TF-IDF, LSA), cluster validation against a
reference labelling (ARI vs NMI and what each rewards), and reproducibility: k-means and
randomised SVD depend on row order, so the query sorts its output.
