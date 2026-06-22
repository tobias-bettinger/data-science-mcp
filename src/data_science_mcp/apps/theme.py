"""Shared SHS-branded theme for all MCP visualization apps.

Forces light mode with explicit SHS brand colors (petrol/teal palette from
stahl-holding-saar.de) plus a complementary 5-color chart palette. Without
an explicit theme, some MCP hosts apply dark-mode styling while text
variables stay on light defaults — producing black-on-black output.

Some MCP hosts (notably Claude consumer chat) ignore the theme wire field
and inject their own CSS, overriding `--chart-N` variables. To survive
that, we additionally pass explicit hex colors on every ChartSeries via
`series_palette()` rather than relying on CSS variables alone.
"""

from prefab_ui.components.charts import ChartSeries
from prefab_ui.themes import Theme

SHS_PRIMARY = "#00759B"
SHS_PRIMARY_DARK = "#003b4e"
SHS_AMBER = "#d58512"
SHS_GREEN = "#5cb85c"
SHS_RED = "#c9302c"

SHS_PALETTE: list[str] = [
    SHS_PRIMARY,
    SHS_AMBER,
    SHS_PRIMARY_DARK,
    SHS_GREEN,
    SHS_RED,
    "#5bc0de",
    "#777777",
    "#8a6d3b",
]


def series_palette(keys: list[str], labels: list[str] | None = None) -> list[ChartSeries]:
    """Build ChartSeries with explicit SHS palette colors cycled by index.

    Use this instead of constructing `ChartSeries(dataKey=...)` directly
    so charts render correctly even when the host strips the theme.
    """
    labels = labels or keys
    return [
        ChartSeries(
            dataKey=key,
            label=label,
            color=SHS_PALETTE[i % len(SHS_PALETTE)],
        )
        for i, (key, label) in enumerate(zip(keys, labels))
    ]


def scatter_fill(rows: list[dict], color: str | None = None) -> list[dict]:
    """Inject `fill` per row so scatter dots pick up an explicit color.

    Recharts' Scatter merges per-row data props onto each symbol path. Setting
    a `fill` on the row therefore overrides the chart's `fill: var(--color-…)`
    binding — which is necessary because the host CSP can drop the inline
    `<style>` tag that defines those variables, leaving scatter symbols
    invisible. Bar/line/area charts work fine via cascading variables but
    scatter does not, so we set the fill on the data itself.
    """
    color = color or SHS_PRIMARY
    return [{**row, "fill": color} for row in rows]


def chart_color_vars(keys: list[str]) -> dict[str, str]:
    """Inline-style dict that defines `--color-<dataKey>` for each series.

    Recharts inside the prefab renderer resolves line/bar/area colors via
    `var(--color-<dataKey>)`. Those variables are normally injected into a
    `<style>` tag via `dangerouslySetInnerHTML` — but Claude Desktop's
    sandbox CSP appears to drop those style tags, so the variables stay
    undefined and lines render with `currentColor` (often invisible).

    Wrapping the chart in `Div(style=chart_color_vars([...]))` defines the
    variables as inline styles on a parent element. Inline styles survive
    the CSP and cascade into the chart, so lines get their proper color.
    """
    return {
        f"--color-{key}": SHS_PALETTE[i % len(SHS_PALETTE)]
        for i, key in enumerate(keys)
    }


_SHS_VARS = (
    "--background: #ffffff;"
    " --foreground: #333333;"
    " --card: #ffffff;"
    " --card-foreground: #333333;"
    " --popover: #ffffff;"
    " --popover-foreground: #333333;"
    " --secondary: #f5f5f5;"
    " --secondary-foreground: #333333;"
    " --muted: #f5f5f5;"
    " --muted-foreground: #777777;"
    " --accent: #e8f1f5;"
    " --accent-foreground: #003b4e;"
    " --border: #dddddd;"
    " --input: #dddddd;"
    " --primary: #00759B;"
    " --primary-foreground: #ffffff;"
    " --ring: #00759B;"
    " --destructive: #c9302c;"
    " --success: #5cb85c;"
    " --warning: #d58512;"
    " --info: #00759B;"
    " --chart-1: #00759B;"
    " --chart-2: #d58512;"
    " --chart-3: #003b4e;"
    " --chart-4: #5cb85c;"
    " --chart-5: #c9302c;"
)

APP_THEME = Theme(
    light_css=_SHS_VARS,
    dark_css=_SHS_VARS,
    mode="light",
)


def _series_rules(prop: str, prefix: str, suffix: str = "") -> str:
    """Build rules that color the Nth recharts-line/area sibling.

    Adjacent-sibling selectors (`+`) cumulatively gain specificity, so each
    rule overrides the previous one. We can't use `:nth-of-type` because it
    counts all `<g>` siblings (axes, grid) — not just chart series.
    """
    rules = [f"{prefix} {suffix}".strip() + f" {{ {prop}: {SHS_PALETTE[0]}; }}"]
    chain = prefix
    for i in range(1, len(SHS_PALETTE)):
        chain = f"{chain} + {prefix}"
        rules.append(f"{chain} {suffix}".strip() + f" {{ {prop}: {SHS_PALETTE[i]}; }}")
    return "\n".join(rules)


CHART_FALLBACK_CSS = (
    # Line charts: stroke the curve path. Default Recharts stroke="var(--color-...)"
    # fails to resolve in some hosts (Claude Desktop), leaving lines invisible.
    f"{_series_rules('stroke', '.recharts-line', '.recharts-curve')}\n"
    # Area charts: both filled body and outline curve.
    f"{_series_rules('fill', '.recharts-area', '.recharts-area-area')}\n"
    f"{_series_rules('stroke', '.recharts-area', '.recharts-area-curve')}\n"
    ".recharts-area .recharts-area-area { fill-opacity: 0.4; }\n"
    # Bars: same problem occasionally.
    f"{_series_rules('fill', '.recharts-bar', '.recharts-rectangle')}\n"
)
