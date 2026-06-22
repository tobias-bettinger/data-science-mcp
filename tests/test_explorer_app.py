"""Test the dataset explorer app."""

import asyncio
import json

from fastmcp import Client

from data_science_mcp.server import mcp


async def main():
    async with Client(mcp) as client:
        csv_path = "/Users/tobiasbettinger/Downloads/43531-0002_de.csv"

        # 1. Load + prepare dataset
        print("Loading dataset...")
        await client.call_tool("load_csv", {"name": "energie", "file_path": csv_path})
        print("Preparing dataset...")
        await client.call_tool("prepare_dataset", {"dataset": "energie"})
        print("Dataset ready.\n")

        # 2. Call the explorer UI tool
        print("=" * 60)
        print("Calling explore_dataset...")
        print("=" * 60)
        result = await client.call_tool("explore_dataset", {"dataset": "energie"})

        # Check what comes back
        print(f"Result type: {type(result)}")
        print(f"Result data type: {type(result.data)}")

        # Print text content if any
        for item in result.content:
            print(f"  Content type: {type(item).__name__}")
            if hasattr(item, "text"):
                print(f"  Text: {item.text[:200]}...")
            if hasattr(item, "resource"):
                print(f"  Resource URI: {item.resource.uri}")
            if hasattr(item, "structured_content"):
                print(f"  Has structured_content")

        print("\nExplorer app test passed!")


if __name__ == "__main__":
    asyncio.run(main())
