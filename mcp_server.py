import os
from fastmcp import FastMCP

mcp = FastMCP("Enterprise Workflow Server")

def authenticate(token):
    expected_token = os.getenv("MCP_API_TOKEN")

    if not expected_token:
        raise RuntimeError("MCP_API_TOKEN is not configured")

    if token != expected_token:
        raise PermissionError("Authentication failed")

@mcp.tool()
def search_records(query: str, token: str) -> dict:
    authenticate(token)

    records = [
        "Employee onboarding",
        "Payment processing",
        "Customer support",
        "Data security",
        "Document management"
    ]

    results = [
        record for record in records
        if query.lower() in record.lower()
    ]

    return {"results": results}

@mcp.tool()
def calculate_total(values: list[float], token: str) -> dict:
    authenticate(token)
    return {"total": sum(values)}

if __name__ == "__main__":
    mcp.run()
