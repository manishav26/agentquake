"""Mock weather MCP server. Returns recorded weather for a fixed set of cities."""

from mcp.server.mcpserver import MCPServer

from common import load_data, serve

WEATHER = {city.lower(): data for city, data in load_data("weather.json").items()}

mcp = MCPServer(
    name="weather",
    instructions="Current weather for a small set of cities.",
)


@mcp.tool()
def get_weather(city: str) -> dict:
    """Get the current weather for a city.

    Returns the condition (e.g. rain, sunny), temperature in Fahrenheit,
    and chance of precipitation as a percentage.
    """
    record = WEATHER.get(city.strip().lower())
    if record is None:
        known = ", ".join(sorted(c.title() for c in WEATHER))
        return {"error": f"Unknown city '{city}'. Known cities: {known}"}
    return {"city": city.strip().title(), **record}


@mcp.tool()
def list_cities() -> list[str]:
    """List the cities this weather service has data for."""
    return sorted(c.title() for c in WEATHER)


if __name__ == "__main__":
    serve(mcp, default_port=8000)
