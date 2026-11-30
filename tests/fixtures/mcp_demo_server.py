"""Small stdio MCP server used by the integration test."""

from mcp.server.mcpserver import MCPServer

server = MCPServer("agentic-demo")


@server.tool()
def echo(text: str) -> str:
    return f"echo:{text}"


if __name__ == "__main__":
    server.run(transport="stdio")
