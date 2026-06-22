"""Test that the explorer app renders valid Prefab JSON."""

import asyncio
import json

from fastmcp import Client

from data_science_mcp.server import mcp


async def main():
    async with Client(mcp) as client:
        csv_path = "/Users/tobiasbettinger/Downloads/43531-0002_de.csv"

        await client.call_tool("load_csv", {"name": "energie", "file_path": csv_path})
        await client.call_tool("prepare_dataset", {"dataset": "energie"})

        result = await client.call_tool("explore_dataset", {"dataset": "energie"})

        # Check all content items
        for item in result.content:
            ct = type(item).__name__
            if ct == "TextContent":
                print(f"TextContent: {item.text}")
            elif ct == "EmbeddedResource":
                res = item.resource
                print(f"EmbeddedResource: uri={res.uri}, mime={res.mimeType}")
                if hasattr(res, "text") and res.text:
                    data = json.loads(res.text)
                    print(f"  JSON keys: {list(data.keys())}")
                    # Print component tree structure (top level)
                    if "view" in data:
                        view = data["view"]
                        print(f"  View type: {view.get('type')}")
                        if "children" in view:
                            for i, child in enumerate(view["children"][:5]):
                                print(f"    child[{i}]: type={child.get('type')}, props={list(child.get('props', {}).keys())[:5]}")
                    print(f"  Full JSON size: {len(res.text)} bytes")

        print("\nDone!")


if __name__ == "__main__":
    asyncio.run(main())
