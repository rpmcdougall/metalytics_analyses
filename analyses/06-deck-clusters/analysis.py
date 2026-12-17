import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from mla import cluster, db, viz

    viz.use_theme()
    con = db.connect()
    return (
        KMeans,
        adjusted_rand_score,
        alt,
        cluster,
        con,
        db,
        mo,
        normalized_mutual_info_score,
        np,
        pl,
        viz,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Do decklist clusters agree with the archetype rules?

    The pipeline labels decks with hand-written rules (`seeds/archetype_rules.csv`): "plays
    these cards → this archetype". Unsupervised clustering ignores the labels and groups decks
    only by the cards they play. Where the two agree, the rules are sound. Where they disagree,
    either a rule lumps together decks that play differently, or decks the rules can't place
    (Unknown) form a coherent group of their own: a missing archetype.

    **Method.** Mainboard copies (capped at 4) → TF-IDF → truncated SVD (50 dimensions) →
    unit-length rows → k-means. Agreement is measured on labelled decks with the adjusted Rand
    index (ARI: 0 = chance, 1 = identical partitions) and normalised mutual information (NMI).
    """)
    return


@app.cell
def _(cluster, con, db):
    # The deck id is hashed in SQL, so player keys never leave the database.
    long = db.q(
        con,
        """
        with decks as (
            select
                tournament_id,
                player_key,
                archetype,
                md5(tournament_id || '|' || player_key) as deck_id
            from intermediate.int_deck_archetypes
        )
        select d.deck_id, d.archetype, l.card_key, sum(l.copies)::int as copies
        from decks as d
        join intermediate.int_decklists as l using (tournament_id, player_key)
        where l.board = 'main'
        group by all
        -- fixed row order: SVD and k-means results depend on it
        order by d.deck_id, l.card_key
        """,
    )
    m = cluster.deck_matrix(long)
    z = cluster.embed(m)
    labels = m.decks["archetype"].to_numpy()
    known = labels != "Unknown"
    return known, labels, m, z


@app.cell
def _(
    KMeans,
    adjusted_rand_score,
    known,
    m,
    normalized_mutual_info_score,
    pl,
    z,
):
    n_decks = m.counts.shape[0]
    n_archetypes = int(m.decks["archetype"].n_unique())
    ks = sorted({min(k, n_decks) for k in (25, 40, 60, 80)})
    fits = {k: KMeans(k, n_init=4, random_state=0).fit_predict(z) for k in ks}
    sweep = pl.DataFrame(
        [
            {
                "k": k,
                "ari": adjusted_rand_score(m.decks["archetype"].to_numpy()[known], fits[k][known]),
                "nmi": normalized_mutual_info_score(
                    m.decks["archetype"].to_numpy()[known], fits[k][known]
                ),
            }
            for k in ks
        ]
    )
    K = min(40, n_decks)  # about the number of archetypes in the rules
    assigned = pl.DataFrame({"archetype": m.decks["archetype"], "cluster": fits[K]})
    return K, assigned, n_archetypes, n_decks, sweep


@app.cell
def _(K, mo, n_archetypes, n_decks, sweep):
    mo.vstack(
        [
            mo.md(f"""
    ## Agreement

    {n_decks:,} decks, {n_archetypes} labels (Unknown included). The rest of the notebook uses
    k = {K}, close to the number of archetypes. More clusters split archetypes into variants,
    which lowers ARI but barely moves NMI.
    """),
            sweep,
        ]
    )
    return


@app.cell
def _(assigned, cluster, mo, pl):
    pur = cluster.purity(assigned).filter(pl.col("archetype") != "Unknown")
    mo.vstack(
        [
            mo.md(
                "### Archetypes the clusters split\n\nLowest purity first: the share of an "
                "archetype's decks in its largest cluster. A low value means one label covers "
                "decks that play quite different cards."
            ),
            pur.head(8),
        ]
    )
    return


@app.cell
def _(assigned, cluster, m, mo, pl, viz):
    mix = cluster.cluster_mix(assigned)
    unknown_clusters = mix.filter(pl.col("top_archetype") == "Unknown")
    cluster_ids = assigned["cluster"].to_numpy()
    sections = []
    for row in unknown_clusters.iter_rows(named=True):
        sig = cluster.signature_cards(m, cluster_ids == row["cluster"], n=8)
        sections.append(
            mo.md(
                f"**Cluster {row['cluster']}**: {row['size']:,} decks, "
                f"{row['unknown_share']:.0%} Unknown"
            )
        )
        sections.append(sig)
    unknown_elsewhere = (
        assigned.filter(pl.col("archetype") == "Unknown")
        .join(mix.select("cluster", "top_archetype"), on="cluster")
        .filter(pl.col("top_archetype") != "Unknown")
        .group_by("top_archetype")
        .len()
        .sort("len", descending=True)
        .head(8)
    )
    n_unknown = int((assigned["archetype"] == "Unknown").sum())
    mo.vstack(
        [
            mo.md(f"""
    ## Where the Unknown decks go

    {n_unknown:,} decks match no rule. Clusters where Unknown is the largest label are candidate
    missing archetypes; their signature cards (play rate in the cluster vs overall) are below.
    Unknown decks sitting in clusters led by a named archetype are probably variants that a rule
    narrowly misses. The top destinations are listed last.
    """),
            *sections,
            mo.md("**Unknown decks in clusters led by a named archetype** (top 8)"),
            unknown_elsewhere,
            mo.md(viz.ATTRIBUTION_MD),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Caveats

    - k-means assumes roughly round, similar-sized clusters; archetypes aren't. Big archetypes
      get split, and small ones get merged with their nearest neighbour.
    - Mainboard only. Sideboards carry most of the metagame response, but little of the identity.
    - Signature cards are descriptive. Turning a cluster into an archetype rule still means
      profiling real decks first (the Recipes in mtg_metalytics CLAUDE.md), with
      `name_status = likely` until confirmed.
    """)
    return


if __name__ == "__main__":
    app.run()
