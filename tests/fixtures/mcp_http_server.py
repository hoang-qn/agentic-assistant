"""Loopback Streamable HTTP MCP server for manual integration smoke tests."""

import sys

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

port = int(sys.argv[1])
server = MCPServer("agentic-http-demo")


@server.tool()
def echo(text: str) -> str:
    return f"remote:{text}"


app = server.streamable_http_app(
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(allowed_hosts=[f"127.0.0.1:{port}"]),
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
