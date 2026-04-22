# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MCP (Model Context Protocol) server that exposes data science workflows as tools for LLMs. Enables data loading, exploration, XGBoost model training, and SHAP-based root cause analysis.

## Architecture

- **MCP server** (async, Python) with a **Redis sidecar** for session state
- All datasets, models, and SHAP artifacts are stored in Redis, scoped per session with 2-hour TTL
- Serialization: parquet for DataFrames, XGBoost native format for models, pickle for SHAP objects, JSON for metadata
- 500MB max dataset size (S3 tier planned for later)

### Tool Groups

1. **Data Loading** — load CSV/JSON/Excel from file paths, list/drop datasets
2. **Data Exploration** — describe, missing values, outlier detection (IQR/z-score), correlations, value counts, pattern detection
3. **Model Training** — XGBoost with auto-preprocessing (categorical encoding, missing value imputation), auto-detects classification vs regression, prediction
4. **SHAP Analysis** — global summary, per-feature detail, interaction pairs, single-instance explanation, root cause analysis (supports both condition filtering and subgroup comparison)

### Module Layout

```
server.py              — MCP server setup, tool registration
store.py               — Redis-backed store (serialize/deserialize)
session.py             — Session lifecycle, key prefixing, TTL (2h default)
tools/loading.py       — Data ingestion tools
tools/exploration.py   — EDA tools
tools/training.py      — XGBoost training + prediction
tools/shap_analysis.py — SHAP-based analysis tools
utils/dtypes.py        — Smart dtype detection/coercion
utils/formatting.py    — Format results for LLM consumption
utils/serialization.py — parquet/pickle/JSON helpers
```

## Build & Run

```bash
uv sync                        # install dependencies
docker compose up -d redis     # start Redis sidecar
uv run python -m data_science_mcp.server  # run the MCP server
```

## Key Dependencies

- `fastmcp` — FastMCP framework (prefecthq/fastmcp)
- `redis[async]` — async Redis client
- `pandas`, `openpyxl` — data handling
- `xgboost` — model training
- `shap` — SHAP analysis
- `scikit-learn` — preprocessing, train/test split, metrics

## Design Decisions

- File paths only for data input (no inline content); ingestion layer is swappable
- Auto-preprocessing during training: categorical encoding + missing value imputation, transparent to user
- Multi-class SHAP: per-class analysis available, defaults to overall importance
- All tool outputs are structured text/JSON optimized for LLM readability
