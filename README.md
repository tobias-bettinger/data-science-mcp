# Data Science MCP Server

An MCP server that exposes data science workflows as tools for LLMs. Built on [FastMCP](https://github.com/prefecthq/fastmcp), it enables an LLM to load datasets, explore data quality, train XGBoost models, and perform SHAP-based root cause analysis — all through natural language.

## Architecture

```
                  +-----------+
  LLM Client ---->| MCP Server|----> Redis (session state)
  (Claude, etc.)  | (FastMCP) |      - Datasets (parquet)
                  +-----------+      - Models (pickle)
                   20 tools          - SHAP values (pickle)
                   4 tool groups     - Metadata (JSON)
```

**Session management:** Each server instance creates a session on first use. All artifacts (datasets, models, SHAP results) are stored in Redis, scoped to the session with a 2-hour TTL. Sessions can be extended via the `refresh_session` tool.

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

# 3. Run the MCP server (stdio transport)
uv run data-science-mcp
```

### Configuration

| Environment variable | Default                    | Description              |
|----------------------|----------------------------|--------------------------|
| `REDIS_URL`          | `redis://localhost:6379/0` | Redis connection URL     |

## Tools Reference

### Data Loading

| Tool           | Description                                      | Key parameters                              |
|----------------|--------------------------------------------------|---------------------------------------------|
| `load_csv`     | Load a CSV file as a named dataset               | `name`, `file_path`, `separator`, `encoding` |
| `load_json`    | Load a JSON file as a named dataset              | `name`, `file_path`, `orient`                |
| `load_excel`   | Load an Excel file as a named dataset            | `name`, `file_path`, `sheet`                 |
| `list_datasets`| List all loaded datasets in the session          | —                                            |
| `drop_dataset` | Remove a dataset from the session                | `name`                                       |

### Data Exploration

| Tool              | Description                                                                 | Key parameters                      |
|-------------------|-----------------------------------------------------------------------------|-------------------------------------|
| `describe_dataset`| Summary statistics: shape, dtypes, memory, per-column stats                 | `dataset`                           |
| `missing_values`  | NaN counts, percentages, co-occurrence patterns between null columns        | `dataset`                           |
| `detect_outliers` | Flag outliers using IQR or z-score                                          | `dataset`, `method`, `threshold`    |
| `correlations`    | Correlation matrix, strong pairs above a threshold                          | `dataset`, `method`, `min_abs_correlation` |
| `value_counts`    | Value distribution for a single column                                      | `dataset`, `column`, `top_n`        |
| `detect_patterns` | Auto-detect: constant columns, high-cardinality categoricals, potential date/numeric strings, duplicates, class imbalance | `dataset`   |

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

### Session Management

| Tool              | Description                                |
|-------------------|--------------------------------------------|
| `refresh_session` | Extend session TTL by 2 hours              |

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
        "REDIS_URL": "redis://localhost:6379/0"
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
        "REDIS_URL": "redis://localhost:6379/0"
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
    server.py              MCP server, tool registration (FastMCP)
    session.py             Session lifecycle, Redis key scoping, TTL
    store.py               Redis-backed storage for datasets, models, SHAP
    tools/
        loading.py         load_csv, load_json, load_excel, list/drop
        exploration.py     describe, missing_values, outliers, correlations, patterns
        training.py        XGBoost training, prediction, auto-preprocessing
        shap_analysis.py   SHAP summary, detail, interactions, root cause
    utils/
        serialization.py   Parquet/pickle/JSON serialization helpers
        dtypes.py          Dtype detection, task type inference
        formatting.py      JSON formatting for LLM-readable output
docker-compose.yml         Redis sidecar + MCP server container
Dockerfile                 Container build for the MCP server
```

## License

MIT
