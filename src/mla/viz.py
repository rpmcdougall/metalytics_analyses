"""One chart style for every analysis, and the attribution every published output needs."""

from __future__ import annotations

import altair as alt

# Required wherever this data, or anything derived from it, is shown (mtg_metalytics README).
ATTRIBUTION = (
    "Data provided by TopDeck.gg (https://topdeck.gg). Paper events from Melee.gg and online "
    "events from MTGO via MTGODecklistCache. Aggregates only."
)

ATTRIBUTION_MD = (
    "_Data provided by [TopDeck.gg](https://topdeck.gg). Paper events from "
    "[Melee.gg](https://melee.gg) and online events from [MTGO](https://www.mtgo.com/decklists) "
    "via [MTGODecklistCache](https://github.com/Jiliac/MTGODecklistCache). Aggregates only._"
)

# Neutral accent and a muted reference colour; one accent per chart keeps the story obvious.
ACCENT = "#2f6db5"
MUTED = "#9aa3ad"
WIDTH = 560


def theme() -> dict:
    """Altair theme: quiet axes, no chart border, readable on a phone-width page."""
    return {
        "config": {
            "view": {"stroke": None, "continuousWidth": WIDTH, "continuousHeight": 320},
            "axis": {"grid": True, "gridColor": "#eceff2", "domain": False, "labelFontSize": 12},
            "title": {"anchor": "start", "fontSize": 15, "subtitleColor": "#5b6670"},
            "mark": {"color": ACCENT},
        }
    }


def use_theme() -> None:
    """Register and enable the theme. Call once at the top of a notebook."""
    alt.theme.register("metalytics", enable=True)(theme)
