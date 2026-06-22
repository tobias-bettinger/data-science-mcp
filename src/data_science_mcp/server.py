"""MCP server for data science workflows."""

import hashlib
import os

import redis.asyncio as redis
from fastmcp import Context, FastMCP
from fastmcp.server.dependencies import get_access_token

from data_science_mcp.session import SessionManager
from data_science_mcp.store import Store
from data_science_mcp.apps.explorer import explorer_app
from data_science_mcp.apps.shap_app import shap_app
from data_science_mcp.apps.visualize import visualize_app
from data_science_mcp.tools import exploration, loading, preparation, shap_analysis, sql, training

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")


def _build_auth():
    """Build a JWT auth provider from env vars, or None for local/dev runs.

    Set ``MCP_JWKS_URI`` (and optionally ``MCP_JWT_ISSUER`` / ``MCP_JWT_AUDIENCE``)
    to enable token verification. When unset, the server runs unauthenticated and
    all requests fall back to a shared ``local-dev`` scope.
    """
    jwks_uri = os.environ.get("MCP_JWKS_URI")
    if not jwks_uri:
        return None
    from fastmcp.server.auth.providers.jwt import JWTVerifier

    return JWTVerifier(
        jwks_uri=jwks_uri,
        issuer=os.environ.get("MCP_JWT_ISSUER"),
        audience=os.environ.get("MCP_JWT_AUDIENCE"),
    )


_auth = _build_auth()
_AUTH_ENABLED = _auth is not None

mcp = FastMCP(
    name="data-science-mcp",
    auth=_auth,
    instructions=(
        "Use this server to perform data science tasks. Start by loading a dataset, "
        "then explore it, train a model, and analyze results with SHAP. "
        "A session is created automatically on first use. All data is scoped to the session.\n\n"
        "IMPORTANT — Visual tools:\n"
        "- `explore_dataset`: Full interactive dashboard (metrics, columns, distributions, "
        "missing values, correlations). Use for initial exploration.\n"
        "- `visualize`: Flexible single chart. YOU choose the best chart_type and columns "
        "based on the user's question. Supported types: bar, histogram, pie, scatter, "
        "line, area, table, metric. Both tools accept a `file_path` to auto-load data.\n"
        "- `shap_dashboard`: Interactive SHAP analysis after training a model. Shows feature "
        "importance, per-feature effect scatter plots, waterfall instance explanations, "
        "and interaction analysis. Use instead of text-based shap_summary/shap_feature_detail.\n"
        "Prefer these visual tools over text-based equivalents unless the user explicitly "
        "asks for raw text output."
    ),
)

# ── Interactive UI Apps ────────────────────────────────────────────
mcp.add_provider(explorer_app)
mcp.add_provider(shap_app)
mcp.add_provider(visualize_app)

# --- Shared, stateless singletons (no per-user state lives here) ---
_redis_client: redis.Redis | None = None
_session_mgr: SessionManager | None = None
_store: Store | None = None


async def _get_store() -> Store:
    """Lazily initialize the shared Redis connection, session manager, and store.

    These are stateless connection holders shared across all users. Per-user data
    isolation is provided entirely by the scope key (see ``_resolve_scope``).
    """
    global _redis_client, _session_mgr, _store
    if _store is None:
        _redis_client = redis.from_url(REDIS_URL, decode_responses=False)
        _session_mgr = SessionManager(_redis_client)
        _store = Store(_session_mgr)
    return _store


def _resolve_scope() -> str:
    """Derive the per-user data-isolation key from the authenticated token.

    The returned key scopes every Redis entry (``session:{scope}:...``), so two
    different users never share datasets or models. Falls back to a shared
    ``local-dev`` scope only when no auth provider is configured, or when
    ``DEV_NO_AUTH=1`` is set explicitly.
    """
    if os.environ.get("DEV_NO_AUTH") == "1":
        return "local-dev"
    token = get_access_token()
    if token is None:
        if not _AUTH_ENABLED:
            return "local-dev"
        raise PermissionError("Unauthenticated request — a valid access token is required")
    claims = token.claims or {}
    # Stable end-user identity. Entra/Azure AD: oid (+ tid for tenant isolation).
    user_id = claims.get("oid") or claims.get("sub")
    if not user_id:
        raise PermissionError("Access token is missing a user identity claim (oid/sub)")
    tenant = claims.get("tid", "")
    return hashlib.sha256(f"{tenant}:{user_id}".encode()).hexdigest()[:32]


async def _get_deps() -> tuple[Store, str]:
    """Return the shared store plus the current request's per-user scope key."""
    return await _get_store(), _resolve_scope()


# ── Data Loading Tools ──────────────────────────────────────────────


@mcp.tool
async def load_csv(
    name: str,
    file_path: str,
    ctx: Context,
    separator: str = "auto",
    encoding: str = "utf-8",
) -> str:
    """Load a CSV file as a named dataset. Auto-detects separator and header rows.
    Asks for confirmation if structural issues are found.

    Args:
        name: Name to assign to the dataset (used to reference it later).
        file_path: Path to the CSV file on disk.
        separator: Column separator character (default: auto-detect).
        encoding: File encoding (default: utf-8).
    """
    store, session_id = await _get_deps()
    return await loading.load_csv(store, session_id, name, file_path, separator, encoding, ctx)


@mcp.tool
async def load_json(
    name: str,
    file_path: str,
    ctx: Context,
    orient: str = "records",
) -> str:
    """Load a JSON file as a named dataset.

    Args:
        name: Name to assign to the dataset.
        file_path: Path to the JSON file on disk.
        orient: pandas JSON orientation (records, columns, index, split, values).
    """
    store, session_id = await _get_deps()
    return await loading.load_json(store, session_id, name, file_path, orient, ctx)


@mcp.tool
async def load_excel(
    name: str,
    file_path: str,
    ctx: Context,
    sheet: str = "0",
) -> str:
    """Load an Excel file as a named dataset.

    Args:
        name: Name to assign to the dataset.
        file_path: Path to the Excel file on disk.
        sheet: Sheet name or index (default: first sheet). Use a number for index.
    """
    store, session_id = await _get_deps()
    # Try to parse sheet as integer index
    try:
        sheet_parsed: str | int = int(sheet)
    except ValueError:
        sheet_parsed = sheet
    return await loading.load_excel(store, session_id, name, file_path, sheet_parsed, ctx)


@mcp.tool
async def list_excel_sheets(file_path: str) -> str:
    """List the sheets in an Excel workbook with their column headers, without loading.

    Use this first for unfamiliar/multi-sheet Excel files to decide which sheet to load.

    Args:
        file_path: Path to the Excel file on disk.
    """
    await _get_deps()  # enforce auth / scope resolution
    return await loading.list_excel_sheets(file_path)


@mcp.tool
async def list_datasets() -> str:
    """List all datasets currently loaded in the session."""
    store, session_id = await _get_deps()
    return await loading.list_datasets(store, session_id)


@mcp.tool
async def drop_dataset(name: str) -> str:
    """Remove a dataset from the session.

    Args:
        name: Name of the dataset to remove.
    """
    store, session_id = await _get_deps()
    return await loading.drop_dataset(store, session_id, name)


# ── Data Preparation Tools ─────────────────────────────────────────


@mcp.tool
async def prepare_dataset(dataset: str, ctx: Context) -> str:
    """Interactively clean and prepare a dataset. Detects issues and asks for
    confirmation before applying fixes: NA marker replacement, type conversion,
    empty column/row removal.

    Args:
        dataset: Name of the loaded dataset to prepare.
    """
    store, session_id = await _get_deps()
    return await preparation.prepare_dataset(store, session_id, dataset, ctx)


# ── Data Exploration Tools ──────────────────────────────────────────


@mcp.tool
async def describe_dataset(dataset: str) -> str:
    """Get summary statistics for a dataset: shape, dtypes, per-column stats.

    Args:
        dataset: Name of the loaded dataset.
    """
    store, session_id = await _get_deps()
    return await exploration.describe(store, session_id, dataset)


@mcp.tool
async def missing_values(dataset: str) -> str:
    """Analyze missing/NaN values: counts, percentages, co-occurrence patterns.

    Args:
        dataset: Name of the loaded dataset.
    """
    store, session_id = await _get_deps()
    return await exploration.missing_values(store, session_id, dataset)


@mcp.tool
async def detect_outliers(
    dataset: str,
    method: str = "iqr",
    columns: str = "",
    threshold: float = 1.5,
) -> str:
    """Detect outliers in numeric columns using IQR or z-score method.

    Args:
        dataset: Name of the loaded dataset.
        method: Detection method — 'iqr' (default) or 'zscore'.
        columns: Comma-separated column names to analyze (empty = all numeric columns).
        threshold: Sensitivity threshold (IQR: default 1.5, z-score: default 3.0).
    """
    store, session_id = await _get_deps()
    col_list = [c.strip() for c in columns.split(",") if c.strip()] or None
    return await exploration.detect_outliers(store, session_id, dataset, method, col_list, threshold)


@mcp.tool
async def correlations(
    dataset: str,
    method: str = "pearson",
    min_abs_correlation: float = 0.3,
) -> str:
    """Compute correlation matrix and highlight strong feature pairs.

    Args:
        dataset: Name of the loaded dataset.
        method: Correlation method — 'pearson' (default) or 'spearman'.
        min_abs_correlation: Minimum absolute correlation to include in results (default: 0.3).
    """
    store, session_id = await _get_deps()
    return await exploration.correlations(store, session_id, dataset, method, min_abs_correlation)


@mcp.tool
async def value_counts(dataset: str, column: str, top_n: int = 30) -> str:
    """Show the distribution of values in a column.

    Args:
        dataset: Name of the loaded dataset.
        column: Column name to analyze.
        top_n: Maximum number of values to return (default: 30).
    """
    store, session_id = await _get_deps()
    return await exploration.value_counts(store, session_id, dataset, column, top_n)


@mcp.tool
async def sql_query(query: str = "", save_as: str = "", limit: int = 100) -> str:
    """Run a read-only SQL query across ALL loaded datasets — the most flexible way
    to filter, aggregate, group, and JOIN across sheets/datasets in one step.

    Each loaded dataset is exposed as a table named after the dataset. Only
    read-only SELECT queries are permitted. Call with an empty query to list the
    available tables and their schema first.

    Args:
        query: SQL SELECT statement, e.g.
               "SELECT Region, AVG(Umsatz) AS avg_umsatz FROM firma GROUP BY Region".
               Quote table/column names containing spaces with double quotes.
               Empty query returns the schema of all available tables.
        save_as: Optional name to store the query result as a new dataset
                 (chain into explore_dataset/visualize).
        limit: Max rows in the returned preview (default: 100). The full result is
               saved when save_as is set.
    """
    store, session_id = await _get_deps()
    return await sql.sql_query(store, session_id, query, save_as=save_as, limit=limit)


@mcp.tool
async def detect_patterns(dataset: str) -> str:
    """Auto-detect data quality issues: constant columns, high-cardinality categoricals,
    potential date/numeric columns stored as strings, duplicate rows, class imbalance.

    Args:
        dataset: Name of the loaded dataset.
    """
    store, session_id = await _get_deps()
    return await exploration.detect_patterns(store, session_id, dataset)


# ── Model Training Tools ───────────────────────────────────────────


@mcp.tool
async def train_xgboost(
    dataset: str,
    target_column: str,
    task: str = "auto",
    test_size: float = 0.2,
    model_name: str = "",
) -> str:
    """Train an XGBoost model on a dataset. Auto-preprocesses categorical and missing values.

    Args:
        dataset: Name of the loaded dataset.
        target_column: Column to predict (excluded from features).
        task: 'auto' (detect from target), 'classification', or 'regression'.
        test_size: Fraction of data for testing (default: 0.2).
        model_name: Custom name for the model (default: dataset__target_column).
    """
    store, session_id = await _get_deps()
    return await training.train_xgboost(
        store, session_id, dataset, target_column, task, test_size,
        model_name=model_name or None,
    )


@mcp.tool
async def list_models() -> str:
    """List all trained models in the current session."""
    store, session_id = await _get_deps()
    return await training.list_models(store, session_id)


@mcp.tool
async def predict(model_name: str, dataset: str) -> str:
    """Run predictions on a dataset using a trained model.

    Args:
        model_name: Name of the trained model.
        dataset: Name of the dataset to predict on.
    """
    store, session_id = await _get_deps()
    return await training.predict(store, session_id, model_name, dataset)


# ── SHAP Analysis Tools ────────────────────────────────────────────


@mcp.tool
async def shap_summary(model_name: str) -> str:
    """Global feature importance via mean absolute SHAP values with direction of effect.

    Args:
        model_name: Name of the trained model.
    """
    store, session_id = await _get_deps()
    return await shap_analysis.shap_summary(store, session_id, model_name)


@mcp.tool
async def shap_feature_detail(model_name: str, feature: str) -> str:
    """Deep dive on one feature: value-SHAP relationship, percentile effects, correlation.

    Args:
        model_name: Name of the trained model.
        feature: Feature name to analyze.
    """
    store, session_id = await _get_deps()
    return await shap_analysis.shap_feature_detail(store, session_id, model_name, feature)


@mcp.tool
async def shap_interactions(model_name: str, top_n: int = 10) -> str:
    """Find top feature interaction pairs based on SHAP interaction values.

    Args:
        model_name: Name of the trained model.
        top_n: Number of top interaction pairs to return (default: 10).
    """
    store, session_id = await _get_deps()
    return await shap_analysis.shap_interactions(store, session_id, model_name, top_n)


@mcp.tool
async def shap_explain_instance(model_name: str, row_index: int) -> str:
    """Explain a single prediction with a waterfall-style SHAP breakdown.

    Args:
        model_name: Name of the trained model.
        row_index: Index of the row in the test set to explain (0-based).
    """
    store, session_id = await _get_deps()
    return await shap_analysis.shap_explain_instance(store, session_id, model_name, row_index)


@mcp.tool
async def root_cause_analysis(
    model_name: str,
    mode: str = "condition",
    condition: str = "",
    group_column: str = "",
    group_a: str = "",
    group_b: str = "",
    top_n: int = 10,
) -> str:
    """Analyze root causes driving predictions using SHAP values.

    Two modes:
    - condition: Find features driving predictions that match a condition (e.g. '> 100', '== 1').
    - subgroup: Compare two subgroups to find features explaining their prediction differences.

    Args:
        model_name: Name of the trained model.
        mode: 'condition' or 'subgroup'.
        condition: For condition mode — comparison expression applied to predictions (e.g. '> 100', '== 1', '< 50').
        group_column: For subgroup mode — column name to split groups on.
        group_a: For subgroup mode — value defining group A.
        group_b: For subgroup mode — value defining group B.
        top_n: Number of top drivers to return (default: 10).
    """
    store, session_id = await _get_deps()
    return await shap_analysis.root_cause_analysis(
        store, session_id, model_name, mode,
        condition=condition or None,
        group_column=group_column or None,
        group_a=group_a or None,
        group_b=group_b or None,
        top_n=top_n,
    )


# ── Session Management ─────────────────────────────────────────────


@mcp.tool
async def refresh_session() -> str:
    """Extend the session TTL by 2 hours. Call this to prevent session expiration."""
    store, session_id = await _get_deps()
    count = await store._sm.refresh(session_id)
    from data_science_mcp.utils.formatting import format_result
    return format_result({
        "status": "refreshed",
        "session_id": session_id,
        "keys_refreshed": count,
    })


# ── Prompts ─────────────────────────────────────────────────────────


@mcp.prompt
def full_analysis(
    file_path: str,
    file_format: str = "csv",
    target_column: str = "",
    dataset_name: str = "data",
) -> str:
    """End-to-end data science workflow: load, explore, train, and explain."""
    load_tool = f"load_{file_format}"
    steps = f"""Perform a complete data science analysis on the dataset.

## Step 1 — Load
Use `{load_tool}` to load the file at `{file_path}` as `{dataset_name}`.

## Step 2 — Data Quality
Run these tools and summarize findings after each:
- `describe_dataset` — understand shape, types, and basic statistics
- `missing_values` — check for nulls and co-occurrence patterns
- `detect_outliers` — find anomalous values
- `detect_patterns` — spot structural issues (constant columns, type mismatches, duplicates, class imbalance)

Flag any issues that need attention before modeling.
"""
    if target_column:
        steps += f"""
## Step 3 — Model Training
Train an XGBoost model using `train_xgboost` with target column `{target_column}`.
Report the metrics and top feature importances.

## Step 4 — SHAP Analysis
- Run `shap_summary` to get global feature importance
- For the top 3 most important features, run `shap_feature_detail` to understand their effect
- Run `shap_interactions` to find the strongest feature interactions

## Step 5 — Root Cause Analysis
Use `root_cause_analysis` in condition mode to understand what drives high and low predictions.
For example, analyze predictions above the 75th percentile and below the 25th percentile.

## Step 6 — Summary
Provide a final summary covering:
- Dataset quality and any issues found
- Model performance and its strengths/limitations
- The most important features and how they influence predictions
- Actionable insights based on the SHAP analysis
"""
    else:
        steps += """
## Step 3 — Summary
Provide a final summary covering:
- Dataset quality and any issues found
- Key statistical properties of each feature
- Potential target columns for modeling based on the data structure
- Recommendations for data cleaning or feature engineering
"""
    return steps


@mcp.prompt
def data_quality_report(
    file_path: str,
    file_format: str = "csv",
    dataset_name: str = "data",
) -> str:
    """Comprehensive data quality assessment without model training."""
    load_tool = f"load_{file_format}"
    return f"""Perform a thorough data quality assessment.

## Step 1 — Load
Use `{load_tool}` to load the file at `{file_path}` as `{dataset_name}`.

## Step 2 — Statistical Profile
Run `describe_dataset` on `{dataset_name}`. Summarize:
- Overall shape and memory usage
- Data type distribution
- For numeric columns: ranges, central tendency, spread
- For categorical columns: cardinality and top values

## Step 3 — Missing Data Analysis
Run `missing_values` on `{dataset_name}`. Report:
- Which columns have missing values and what percentage
- Whether missing values co-occur (are certain columns always null together?)
- Impact assessment: are the missing values likely random or systematic?

## Step 4 — Outlier Detection
Run `detect_outliers` with both IQR and z-score methods. Compare results:
- Which columns have outliers under each method?
- Are outliers consistent across methods or method-specific?
- Severity: how extreme are the outliers?

## Step 5 — Pattern Detection
Run `detect_patterns` on `{dataset_name}`. Flag:
- Constant or near-constant columns (candidates for removal)
- Type mismatches (numbers stored as strings, dates as strings)
- Duplicate rows
- Class imbalance in low-cardinality columns

## Step 6 — Correlation Analysis
Run `correlations` with both Pearson and Spearman methods. Report:
- Strongly correlated feature pairs (potential multicollinearity)
- Differences between Pearson and Spearman (non-linear relationships)

## Step 7 — Report
Compile a final data quality report with:
- A quality score (high / medium / low) with justification
- Critical issues that must be fixed before modeling
- Warnings that may affect model quality
- Recommendations for data cleaning and preprocessing
"""


@mcp.prompt
def root_cause_investigation(
    file_path: str,
    target_column: str,
    condition: str,
    file_format: str = "csv",
    dataset_name: str = "data",
) -> str:
    """Investigate why certain predictions meet a condition using SHAP analysis."""
    load_tool = f"load_{file_format}"
    return f"""Investigate the root causes for predictions where target `{target_column}` meets the condition `{condition}`.

## Step 1 — Load and Explore
Use `{load_tool}` to load `{file_path}` as `{dataset_name}`.
Run `describe_dataset` for a quick overview.

## Step 2 — Train Model
Train an XGBoost model with `train_xgboost` on target column `{target_column}`.
Report the model's performance metrics.

## Step 3 — Global Feature Importance
Run `shap_summary` to understand which features matter most overall.

## Step 4 — Root Cause Analysis
Run `root_cause_analysis` with:
- mode: `condition`
- condition: `{condition}`

This identifies which features push predictions toward the condition.

## Step 5 — Deep Dive
For the top 3 root cause drivers:
- Run `shap_feature_detail` to understand the feature's effect across its range
- Explain at which feature values the effect is strongest

## Step 6 — Instance Examples
Use `shap_explain_instance` on 2-3 individual predictions that match the condition.
Show the waterfall breakdown to illustrate how features combine for specific cases.

## Step 7 — Findings
Present findings as:
- **Primary drivers**: the 2-3 features with the strongest influence
- **Mechanism**: how each driver affects the outcome (direction, thresholds, interactions)
- **Actionable recommendations**: what could be changed to influence the outcome
"""


@mcp.prompt
def subgroup_comparison(
    file_path: str,
    target_column: str,
    group_column: str,
    group_a: str,
    group_b: str,
    file_format: str = "csv",
    dataset_name: str = "data",
) -> str:
    """Compare two subgroups to understand what drives their differences."""
    load_tool = f"load_{file_format}"
    return f"""Analyze why group `{group_a}` and group `{group_b}` (split on `{group_column}`) differ in their `{target_column}` outcomes.

## Step 1 — Load and Explore
Use `{load_tool}` to load `{file_path}` as `{dataset_name}`.
Run `describe_dataset` and `value_counts` on `{group_column}` to understand group sizes.

## Step 2 — Train Model
Train an XGBoost model with `train_xgboost` on target column `{target_column}`.

## Step 3 — Global Context
Run `shap_summary` to understand overall feature importance.

## Step 4 — Subgroup Comparison
Run `root_cause_analysis` with:
- mode: `subgroup`
- group_column: `{group_column}`
- group_a: `{group_a}`
- group_b: `{group_b}`

This reveals which features explain the prediction difference between the two groups.

## Step 5 — Feature Deep Dive
For the top 3 differentiating features, run `shap_feature_detail` to understand:
- How the feature's effect varies across its range
- At what values the group difference is most pronounced

## Step 6 — Interaction Effects
Run `shap_interactions` to check whether the differentiating features interact with `{group_column}` or with each other.

## Step 7 — Comparison Report
Present a structured comparison:
- **Outcome difference**: how much do the groups differ in `{target_column}`?
- **Key differentiators**: which features explain the gap, ranked by impact
- **Feature profiles**: how do the groups differ on each key feature (values and effects)
- **Interactions**: do any features amplify or dampen each other's effects?
- **Recommendations**: what actions could reduce or increase the gap between groups
"""


@mcp.prompt
def feature_deep_dive(
    file_path: str,
    target_column: str,
    feature: str,
    file_format: str = "csv",
    dataset_name: str = "data",
) -> str:
    """Comprehensive analysis of a single feature's role in predictions."""
    load_tool = f"load_{file_format}"
    return f"""Perform a deep analysis of the feature `{feature}` and its influence on `{target_column}`.

## Step 1 — Load
Use `{load_tool}` to load `{file_path}` as `{dataset_name}`.

## Step 2 — Feature Profile
- Run `describe_dataset` for overall context
- Run `value_counts` on `{feature}` (if categorical) or `detect_outliers` on `{feature}` (if numeric)
- Run `missing_values` to check if `{feature}` has nulls

## Step 3 — Correlations
Run `correlations` and report which other features `{feature}` is correlated with.

## Step 4 — Train Model
Train an XGBoost model with `train_xgboost` on target column `{target_column}`.

## Step 5 — SHAP Analysis
- Run `shap_summary` to see where `{feature}` ranks globally
- Run `shap_feature_detail` on `{feature}` for the full picture:
  - Value-SHAP correlation direction
  - Percentile effects (how does the feature's impact change from low to high values?)
  - Non-linear effects or thresholds

## Step 6 — Interactions
Run `shap_interactions` and filter for pairs involving `{feature}`.
For the strongest interaction partner, explain how the two features work together.

## Step 7 — Instance Examples
Use `shap_explain_instance` on 2-3 rows where `{feature}` has extreme values.
Show how `{feature}` contributes differently at its extremes.

## Step 8 — Feature Report
Summarize:
- **Importance rank**: where `{feature}` stands among all features
- **Effect direction**: does increasing `{feature}` increase or decrease `{target_column}`?
- **Key thresholds**: are there breakpoints where the effect changes?
- **Interactions**: which features modify `{feature}`'s effect?
- **Recommendations**: how could `{feature}` be used for decision-making?
"""


@mcp.prompt
def quick_profile(
    file_path: str,
    file_format: str = "csv",
    dataset_name: str = "data",
) -> str:
    """Fast dataset overview — load and summarize in under a minute."""
    load_tool = f"load_{file_format}"
    return f"""Quick-profile the dataset at `{file_path}`.

Use `{load_tool}` to load it as `{dataset_name}`, then run in sequence:
1. `describe_dataset` — shape, types, basic stats
2. `missing_values` — null overview
3. `detect_patterns` — auto-detected issues

Present results as a concise bullet-point summary:
- Rows / columns / memory
- Data types breakdown
- Columns with missing values (if any)
- Any detected issues or warnings
- Suggested next steps (model training, cleaning, deeper exploration)

Keep it brief — this is a first look, not a full analysis.
"""


@mcp.prompt
def model_iteration(
    dataset_name: str,
    target_column: str,
    previous_model_name: str = "",
) -> str:
    """Iterate on model performance by analyzing errors and refining."""
    context = ""
    if previous_model_name:
        context = f"""
## Step 1 — Review Previous Model
Run `list_models` and check the metrics of `{previous_model_name}`.
Run `shap_summary` on `{previous_model_name}` to understand current feature contributions.
"""
    else:
        context = f"""
## Step 1 — Baseline Model
Train an initial XGBoost model with `train_xgboost` on `{dataset_name}` targeting `{target_column}`.
This serves as the baseline. Record its metrics.
"""
    return f"""Iterate on model quality for predicting `{target_column}` in `{dataset_name}`.
{context}
## Step 2 — Error Analysis
Run `root_cause_analysis` in condition mode to find drivers for:
- The worst predictions (where residual error is highest)
- Use condition `> <75th percentile>` and `< <25th percentile>` to compare what drives extremes

## Step 3 — Feature Assessment
For each of the top 5 features from `shap_summary`:
- Is the SHAP direction consistent with domain expectations?
- Could the feature be leaking target information?
- Are there features with high importance but low data quality (many nulls, outliers)?

## Step 4 — Interaction Check
Run `shap_interactions` to find the top interaction pairs.
Do any interactions suggest that a derived feature (e.g., ratio or product) might help?

## Step 5 — Recommendations
Based on the analysis, suggest concrete improvements:
- Features to remove (leakage, noise, redundancy)
- Features to engineer (interactions, binning, transformations)
- Preprocessing changes (outlier treatment, imputation strategy)
- Hyperparameter adjustments

Present as a prioritized action list with expected impact (high / medium / low).
"""


def main():
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(
            transport=transport,
            host=os.environ.get("MCP_HOST", "127.0.0.1"),
            port=int(os.environ.get("MCP_PORT", "8000")),
        )


if __name__ == "__main__":
    main()
