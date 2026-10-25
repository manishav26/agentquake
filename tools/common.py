"""Shared helpers for AgentQuake's mock MCP tool servers."""

import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).parent / "data"))


def load_data(filename: str):
    """Load a fixed JSON fixture. Tools return recorded data, never live data,
    so every test run sees exactly the same inputs and can be replayed."""
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def serve(server: MCPServer, default_port: int) -> None:
    """Run an MCP server over streamable HTTP.

    Host-header (DNS rebinding) protection is turned off because the servers
    are reached by Docker service names like `weather:8000`. This is fine for a
    local test lab; don't expose these servers to the internet.
    """
    server.run(
        "streamable-http",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", default_port)),
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )
