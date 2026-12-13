"""Expose the worked grocery example to an MCP client over standard input/output."""

from mcp.server.fastmcp import FastMCP

from grocery import check_stock_history, estimate_missed_sales, forecast_next_day
from benchmark_tools import benchmark_scores, get_demand_forecast, inspect_missed_sales, inspect_reference_day

server = FastMCP("Grocery demand forecasts and benchmark")
server.tool()(check_stock_history)
server.tool()(estimate_missed_sales)
server.tool()(forecast_next_day)
server.tool()(inspect_reference_day)
server.tool()(inspect_missed_sales)
server.tool()(get_demand_forecast)
server.tool()(benchmark_scores)

if __name__ == "__main__":
    server.run(transport="stdio")
