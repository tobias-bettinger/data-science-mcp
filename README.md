# Data Science MCP Server

An MCP server that exposes data science workflows as tools for LLMs. Built on [FastMCP](https://github.com/prefecthq/fastmcp), it enables an LLM to load CSV/JSON/Excel files, explore them with SQL and interactive dashboards, clean and prepare data, train XGBoost models, and perform SHAP-based root cause analysis — all through natural language.

## Architecture

```
                  +-----------+
  LLM Client ---->| MCP Server|----> Redis (session state)
  (Claude, etc.)  | (FastMCP) |      - Datasets (parquet)
   auth token --->|  + auth   |      - Models (pickle)
                  +-----------+      - SHAP values (pickle)
                   26 tools          - Metadata (JSON)
                   + UI apps         scoped per user
```

**Per-user isolation:** All artifacts (datasets, models, SHAP results) are stored in Redis, scoped to a key derived from the authenticated user's identity, with a 2-hour TTL. Two users never share data. When the server runs unauthenticated (local/dev), everything falls back to a shared `local-dev` scope. The TTL can be extended via the `refresh_session` tool. See [Deployment](#deployment) for hosted vs. local modes.

**Dataset size limit:** 500 MB per dataset (serialized).

## Prerequisites

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/) (package manager)
- Docker (for Redis)

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. Start Redis
docker compose up -d redis

# 3. Run the MCP server (stdio transport, local/dev — no auth)
DEV_NO_AUTH=1 uv run data-science-mcp
```

## Deployment

The server supports two modes:

**Local / dev (stdio, no auth)** — one process per client; all requests use a shared `local-dev` scope. Set `DEV_NO_AUTH=1` (or simply leave the auth variables unset).

**Hosted (HTTP, multi-user)** — one process serves many authenticated users. Configure a JWT verifier; each request is scoped to the token's user identity (`oid`/`sub`, plus `tid` for tenant isolation). Requests without a valid token are rejected.

```bash
MCP_TRANSPORT=http MCP_HOST=0.0.0.0 MCP_PORT=8000 \
MCP_JWKS_URI=https://login.microsoftonline.com/<tenant>/discovery/v2.0/keys \
MCP_JWT_ISSUER=https://login.microsoftonline.com/<tenant>/v2.0 \
MCP_JWT_AUDIENCE=api://<your-app-id> \
uv run data-science-mcp
```

### Configuration

| Environment variable | Default                    | Description                                        |
|----------------------|----------------------------|----------------------------------------------------|
| `REDIS_URL`          | `redis://localhost:6379/0` | Redis connection URL                               |
| `MCP_TRANSPORT`      | `stdio`                    | Transport: `stdio` or `http`                       |
| `MCP_HOST`           | `127.0.0.1`                | Bind host (HTTP transport)                          |
| `MCP_PORT`           | `8000`                     | Bind port (HTTP transport)                          |
| `MCP_JWKS_URI`       | _(unset)_                  | JWKS URL of the identity provider; enables auth     |
| `MCP_JWT_ISSUER`     | _(unset)_                  | Expected token issuer                               |
| `MCP_JWT_AUDIENCE`   | _(unset)_                  | Expected token audience                             |
| `DEV_NO_AUTH`        | _(unset)_                  | Set to `1` to force the shared `local-dev` scope    |

## Tools Reference

### Data Loading

| Tool           | Description                                      | Key parameters                              |
|----------------|--------------------------------------------------|---------------------------------------------|
| `load_csv`     | Load a CSV file as a named dataset               | `name`, `file_path`, `separator`, `encoding` |
| `load_json`    | Load a JSON file as a named dataset              | `name`, `file_path`, `orient`                |
| `load_excel`   | Load an Excel file as a named dataset (reports other sheets) | `name`, `file_path`, `sheet`      |
| `list_excel_sheets` | List the sheets in an Excel workbook with their columns, without loading | `file_path`             |
| `list_datasets`| List all loaded datasets in the session          | —                                            |
| `drop_dataset` | Remove a dataset from the session                | `name`                                       |

### Data Preparation

| Tool              | Description                                                                 | Key parameters |
|-------------------|-----------------------------------------------------------------------------|----------------|
| `prepare_dataset` | Interactively clean a dataset: replace NA markers, convert numeric-looking text, drop empty/unnamed columns and excessively-null rows. Asks for confirmation via elicitation (auto-accepts sensible defaults when the client doesn't support it). | `dataset` |

### Data Exploration

| Tool              | Description                                                                 | Key parameters                      |
|-------------------|-----------------------------------------------------------------------------|-------------------------------------|
| `describe_dataset`| Summary statistics: shape, dtypes, memory, per-column stats                 | `dataset`                           |
| `missing_values`  | NaN counts, percentages, co-occurrence patterns between null columns        | `dataset`                           |
| `detect_outliers` | Flag outliers using IQR or z-score                                          | `dataset`, `method`, `threshold`    |
| `correlations`    | Correlation matrix, strong pairs above a threshold                          | `dataset`, `method`, `min_abs_correlation` |
| `value_counts`    | Value distribution for a single column                                      | `dataset`, `column`, `top_n`        |
| `detect_patterns` | Auto-detect: constant columns, high-cardinality categoricals, potential date/numeric strings, duplicates, class imbalance | `dataset`   |
| `sql_query`       | Run a **read-only** SQL query across all loaded datasets (each dataset is a table). Filter, aggregate, group, and JOIN across sheets in one statement; optionally save the result as a new dataset. Empty query returns the schema. | `query`, `save_as`, `limit` |

`sql_query` is the most flexible exploration tool: every loaded dataset is registered as a table in a per-request in-memory SQLite database (built from the user's Redis-scoped data, never persisted). The connection is locked to read-only via a SQLite authorizer — `INSERT`/`UPDATE`/`DROP`/`ATTACH` are denied.

### Model Training

| Tool            | Description                                                    | Key parameters                                     |
|-----------------|----------------------------------------------------------------|-----------------------------------------------------|
| `train_xgboost` | Train an XGBoost model with auto-preprocessing                 | `dataset`, `target_column`, `task`, `test_size`     |
| `list_models`   | List all trained models in the session                         | —                                                    |
| `predict`       | Run predictions on a dataset using a trained model             | `model_name`, `dataset`                              |

**Auto-preprocessing** handles:
- Categorical columns: ordinal encoding (unknown categories mapped to -1)
- Missing values: median imputation (numeric), constant fill (categorical)
- Task detection: automatically infers classification vs. regression from the target column

### SHAP Analysis

| Tool                  | Description                                                          | Key parameters                          |
|-----------------------|----------------------------------------------------------------------|-----------------------------------------|
| `shap_summary`        | Global feature importance via mean |SHAP| with direction of effect   | `model_name`                            |
| `shap_feature_detail` | Deep dive on one feature: percentile effects, value-SHAP correlation | `model_name`, `feature`                 |
| `shap_interactions`   | Top feature interaction pairs                                        | `model_name`, `top_n`                   |
| `shap_explain_instance`| Waterfall breakdown for a single prediction                         | `model_name`, `row_index`               |
| `root_cause_analysis` | Find features driving a specific outcome (see below)                 | `model_name`, `mode`, + mode params     |

#### Root Cause Analysis

Supports two modes:

**Condition mode** — filter predictions by a condition and find what drives them:
```
mode: "condition"
condition: "> 100"    # or "== 1", "< 50", ">= 0.5", "!= 0"
```

**Subgroup mode** — compare two groups and find what explains their difference:
```
mode: "subgroup"
group_column: "region"
group_a: "EU"
group_b: "US"
```

Both modes return a ranked list of features with SHAP differences and feature value comparisons between groups.

### Visual / Interactive Apps

These return interactive UI dashboards (FastMCP apps) instead of plain text. Each can auto-load and prepare a file via an optional `file_path`. Prefer them over the text-based equivalents for exploration.

| Tool              | Description                                                                          | Key parameters                         |
|-------------------|-------------------------------------------------------------------------------------|----------------------------------------|
| `explore_dataset` | Full dashboard: metrics, column table, distributions, missing values, correlations  | `dataset`, `file_path`                 |
| `visualize`       | Single flexible chart — the LLM picks the type and columns                            | `dataset`, `chart_type`, `columns`, `group_by`, `aggregation` |
| `shap_dashboard`  | Interactive SHAP analysis: importance, per-feature effects, waterfall, interactions  | `model_name`                           |

`visualize` supports: `bar`, `histogram`, `pie`, `scatter`, `line`, `area`, `table`, `metric`.

### Session Management

| Tool              | Description                                |
|-------------------|--------------------------------------------|
| `refresh_session` | Extend the session TTL by 2 hours          |

## Prompts

Prompts are reusable workflow templates that an LLM agent can request to guide its analysis. They define step-by-step instructions using the available tools.

| Prompt                    | Description                                                      | Key parameters                                               |
|---------------------------|------------------------------------------------------------------|--------------------------------------------------------------|
| `full_analysis`           | End-to-end workflow: load, explore, train, explain               | `file_path`, `target_column` (optional), `file_format`       |
| `data_quality_report`     | Comprehensive data quality assessment (no model training)        | `file_path`, `file_format`                                   |
| `root_cause_investigation`| Investigate what drives a specific outcome                       | `file_path`, `target_column`, `condition`, `file_format`     |
| `subgroup_comparison`     | Compare two groups to understand prediction differences          | `file_path`, `target_column`, `group_column`, `group_a`, `group_b` |
| `feature_deep_dive`       | Comprehensive analysis of a single feature's influence           | `file_path`, `target_column`, `feature`, `file_format`       |
| `quick_profile`           | Fast dataset overview (shape, nulls, issues) in under a minute   | `file_path`, `file_format`                                   |
| `model_iteration`         | Analyze model errors and suggest improvements                    | `dataset_name`, `target_column`, `previous_model_name`       |

### Example: Using a Prompt

An LLM agent can request a prompt to get structured instructions:

```python
# Agent requests the prompt
prompt = await client.get_prompt("root_cause_investigation", {
    "file_path": "/data/sales.csv",
    "target_column": "churn",
    "condition": "== 1",
})
# → Returns a multi-step investigation plan that the agent follows
```

### When to Use Which Prompt

| Scenario                                          | Prompt                     |
|---------------------------------------------------|----------------------------|
| "Analyze this dataset for me"                     | `full_analysis`            |
| "Is this data clean enough for modeling?"          | `data_quality_report`      |
| "Why are some customers churning?"                 | `root_cause_investigation` |
| "Why does region A perform differently than B?"    | `subgroup_comparison`      |
| "How important is feature X?"                      | `feature_deep_dive`        |
| "Give me a quick overview of this file"            | `quick_profile`            |
| "The model isn't good enough, what can we improve?"| `model_iteration`          |

## Typical Workflow

```
1. load_csv          Load raw data
       |
2. describe_dataset  Understand shape, types, basic stats
   missing_values    Check data quality
   detect_outliers   Find anomalies
   detect_patterns   Spot structural issues
       |
3. train_xgboost    Train model on target column
       |
4. shap_summary     Which features matter most?
   shap_feature_detail   How does feature X affect predictions?
   shap_interactions     Which features interact?
       |
5. root_cause_analysis   Why are certain predictions high/low?
                         How do group A and B differ?
```

## Integration

### Claude Desktop

Add to your Claude Desktop config (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "data-science": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/data_science_mcp", "data-science-mcp"],
      "env": {
        "REDIS_URL": "redis://localhost:6379/0",
        "DEV_NO_AUTH": "1"
      }
    }
  }
}
```

### Claude Code

Add to your Claude Code settings (`.claude/settings.json`):

```json
{
  "mcpServers": {
    "data-science": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/data_science_mcp", "data-science-mcp"],
      "env": {
        "REDIS_URL": "redis://localhost:6379/0",
        "DEV_NO_AUTH": "1"
      }
    }
  }
}
```

### Docker

Run both Redis and the MCP server together:

```bash
docker compose up
```

The `data/` directory is mounted into the container at `/data` for file access.

## Testing

### In-Memory (no Redis required)

```python
import asyncio
from fastmcp import Client
from data_science_mcp.server import mcp

async def main():
    async with Client(mcp) as client:
        tools = await client.list_tools()
        print(f"{len(tools)} tools available")

        result = await client.call_tool("load_csv", {
            "name": "mydata",
            "file_path": "/path/to/data.csv",
        })
        print(result.data)

asyncio.run(main())
```

### With Redis

```bash
docker compose up -d redis
uv run python test_script.py
```

### Interactive (FastMCP CLI)

```bash
uv run fastmcp run src/data_science_mcp/server.py:mcp
```

## Project Structure

```
src/data_science_mcp/
    server.py              MCP server, tool registration, auth + scope resolution
    session.py             Redis key scoping, TTL
    store.py               Redis-backed storage for datasets, models, SHAP
    tools/
        loading.py         load_csv/json/excel, list_excel_sheets, list/drop
        preparation.py     Interactive dataset cleaning (elicitations)
        exploration.py     describe, missing_values, outliers, correlations, patterns
        sql.py             Read-only SQL across datasets (in-memory SQLite)
        training.py        XGBoost training, prediction, auto-preprocessing
        shap_analysis.py   SHAP summary, detail, interactions, root cause
    apps/
        explorer.py        explore_dataset dashboard
        visualize.py       visualize flexible-chart app
        shap_app.py        shap_dashboard app
        theme.py           Shared chart theme/palette
    utils/
        serialization.py   Parquet/pickle/JSON serialization helpers
        dtypes.py          Dtype detection, task type inference
        diagnosis.py       CSV structure + DataFrame quality diagnosis
        elicitation.py     Elicitation helper with graceful fallback
        formatting.py      JSON formatting for LLM-readable output
docker-compose.yml         Redis sidecar + MCP server container
Dockerfile                 Container build for the MCP server
```

## License

MIT
