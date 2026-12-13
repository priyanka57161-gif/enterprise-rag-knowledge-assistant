import pytest

from mcp_server import authenticate, search_records, calculate_total


def test_valid_token(monkeypatch):
    monkeypatch.setenv("MCP_API_TOKEN", "secret123")
    assert authenticate("secret123") is None


def test_invalid_token(monkeypatch):
    monkeypatch.setenv("MCP_API_TOKEN", "secret123")
    with pytest.raises(PermissionError):
        authenticate("wrong-token")


def test_missing_token_configuration(monkeypatch):
    monkeypatch.delenv("MCP_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        authenticate("secret123")


def test_search_records(monkeypatch):
    monkeypatch.setenv("MCP_API_TOKEN", "secret123")
    result = search_records("payment", "secret123")
    assert "Payment processing" in result["results"]


def test_calculate_total(monkeypatch):
    monkeypatch.setenv("MCP_API_TOKEN", "secret123")
    result = calculate_total([10, 20, 30], "secret123")
    assert result["total"] == 60
