"""Small MCP 2025-06-18 stdio server implementing only log counting."""
import json
import sys


def handle(message, ready):
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params", {})
    base = {"jsonrpc": "2.0", "id": request_id}
    if method == "initialize" and ready == "new":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "log-counter", "version": "1.0"}}
        ready = "negotiated"
    elif method == "notifications/initialized" and ready == "negotiated":
        return None, "ready"
    elif method == "ping":
        result = {}
    elif ready != "ready":
        return {**base, "error": {"code": -32600, "message": "Initialize first"}}, ready
    elif method == "tools/list":
        result = {"tools": [{"name": "count_errors", "description": "统计含 ERROR 的行数",
                            "inputSchema": {"type": "object", "required": ["log"],
                                            "properties": {"log": {"type": "string"}}}}]}
    elif method == "tools/call" and params.get("name") == "count_errors":
        log = params.get("arguments", {}).get("log")
        if not isinstance(log, str):
            return {**base, "error": {"code": -32602, "message": "Invalid log"}}, ready
        count = sum("ERROR" in line for line in log.splitlines())
        result = {"content": [{"type": "text", "text": str(count)}]}
    else:
        return {**base, "error": {"code": -32601, "message": "Unknown method"}}, ready
    return {**base, "result": result}, ready


if __name__ == "__main__":
    state = "new"
    for line in sys.stdin:
        response, state = handle(json.loads(line), state)
        if response is not None:
            print(json.dumps(response), flush=True)
