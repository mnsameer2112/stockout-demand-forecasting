"""Ask about a saved forecast through MCP, with or without a chat model."""

import argparse
import asyncio
import csv
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from benchmark_tools import run_folder

SERVER = Path(__file__).with_name("grocery_server.py").resolve()
TOOLS = {"inspect_reference_day", "inspect_missed_sales", "get_demand_forecast", "benchmark_scores"}


async def invoke(session, name, arguments):
    result = await session.call_tool(name, arguments)
    return {"error" if result.isError else "result": json.loads(result.content[0].text)
            if not result.isError else result.content[0].text}


def chat_request(messages, schemas):
    base = os.environ.get("GROCERY_API_BASE", "https://api.openai.com/v1").rstrip("/")
    body = {"model": os.environ["GROCERY_MODEL"], "messages": messages, "tools": schemas}
    headers = {"Content-Type": "application/json"}
    if os.environ.get("GROCERY_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["GROCERY_API_KEY"]
    request = Request(base + "/chat/completions", json.dumps(body).encode(), headers)
    with urlopen(request, timeout=90) as response:
        return json.load(response)["choices"][0]["message"]


async def chat(session, question, example):
    catalog = await session.list_tools()
    schemas = [{"type": "function", "function": {"name": t.name, "description": t.description,
                "parameters": t.inputSchema}} for t in catalog.tools if t.name in TOOLS]
    messages = [{"role": "system", "content": (
        "You help a grocery planner explore historical test-week forecasts. Use MCP tools for all numbers. "
        "Inspect the reference day's stock history for a forecast question. If there was a stockout, "
        "check estimated missed sales before fetching the saved demand forecast. Explain scaled units "
        "and uncertainty. An order quantity also needs inventory and cost inputs. For a missing key, "
        "ask for clarification. If asked for a demo, use this example: " + str(example))},
        {"role": "user", "content": question}]
    for _ in range(8):
        reply = await asyncio.to_thread(chat_request, messages, schemas)
        calls = reply.get("tool_calls", [])
        if not calls:
            print(reply.get("content", ""))
            return
        messages.append({"role": "assistant", "content": reply.get("content"), "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            if name not in TOOLS:
                raise ValueError(f"Unknown tool {name}")
            result = await invoke(session, name, json.loads(call["function"]["arguments"]))
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    raise RuntimeError("The chat model reached the eight-turn tool-call limit.")


async def main(question):
    with (run_folder() / "predictions.csv").open(newline="") as file:
        rows = csv.DictReader(file)
        first = next(rows)
        example = first if int(first["reference_stockout_hours"]) else next(
            (r for r in rows if int(r["reference_stockout_hours"])), first)
    args = {"store": int(example["store"]), "product": int(example["product"]), "day": example["date"]}
    env = {k: os.environ[k] for k in ("GROCERY_CONFIG", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE") if k in os.environ}
    params = StdioServerParameters(command=sys.executable, args=["-B", str(SERVER)], env=env)
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        if question:
            await chat(session, question, args)
            return
        print("Example:", args)
        history = await invoke(session, "inspect_reference_day", args)
        print("Reference day:", history)
        if history["result"]["stockout_hours"]:
            print("Missed sales:", await invoke(session, "inspect_missed_sales", args))
        print("Forecast:", await invoke(session, "get_demand_forecast", args))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", help="Use your configured chat model to choose MCP tools.")
    asyncio.run(main(parser.parse_args().ask))
