"""End-to-end test: load the energie CSV, prepare, and train."""

import asyncio
import json

from fastmcp import Client

from data_science_mcp.server import mcp


async def main():
    async with Client(mcp) as client:
        csv_path = "/Users/tobiasbettinger/Downloads/43531-0002_de.csv"

        # 1. Load CSV
        print("=" * 60)
        print("STEP 1: Loading CSV...")
        print("=" * 60)
        result = await client.call_tool(
            "load_csv",
            {"name": "energie", "file_path": csv_path},
        )
        print(result.data)
        print()

        # 2. Describe
        print("=" * 60)
        print("STEP 2: Describe dataset...")
        print("=" * 60)
        result = await client.call_tool("describe_dataset", {"dataset": "energie"})
        print(result.data)
        print()

        # 3. Prepare dataset
        print("=" * 60)
        print("STEP 3: Prepare dataset...")
        print("=" * 60)
        result = await client.call_tool("prepare_dataset", {"dataset": "energie"})
        print(result.data)
        print()

        # 4. Describe again after preparation
        print("=" * 60)
        print("STEP 4: Describe after preparation...")
        print("=" * 60)
        result = await client.call_tool("describe_dataset", {"dataset": "energie"})
        print(result.data)
        print()

        # 5. Train (pick a numeric target column if available)
        print("=" * 60)
        print("STEP 5: Train XGBoost...")
        print("=" * 60)
        try:
            result = await client.call_tool(
                "train_xgboost",
                {"dataset": "energie", "target_column": "Stromverbrauch"},
            )
            print(result.data)
        except Exception as e:
            print(f"Training error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
