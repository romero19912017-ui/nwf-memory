#!/usr/bin/env python3
"""Minimal stdio MCP server (stdlib only) that proxies to the NWF Memory HTTP API."""
import json
import os
import sys
import urllib.request

API = os.environ.get("NWF_API_URL", "")

TOOLS = [
    {"name": "remember", "description": "Save a memory (text) into NWF memory under a namespace.",
     "inputSchema": {"type": "object", "properties": {
         "text": {"type": "string"}, "namespace": {"type": "string", "default": "default"},
         "modality": {"type": "string", "default": "text"}, "tags": {"type": "array", "items": {"type": "string"}}},
         "required": ["text"]}},
    {"name": "recall", "description": "Recall top-k memories relevant to a query.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"}, "k": {"type": "integer", "default": 5},
         "namespace": {"type": "string"}}, "required": ["query"]}},
    {"name": "hybrid_recall", "description": "Recall with dense+sparse fusion.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"}, "k": {"type": "integer", "default": 5},
         "namespace": {"type": "string"}}, "required": ["query"]}},
    {"name": "consolidate", "description": "Merge near-duplicate memories.",
     "inputSchema": {"type": "object", "properties": {"namespace": {"type": "string"}}}},
    {"name": "stats", "description": "NWF memory statistics.", "inputSchema": {"type": "object", "properties": {}}},
]


def http_post(path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def http_get(path):
    with urllib.request.urlopen(API + path, timeout=30) as r:
        return json.loads(r.read().decode())


def call_tool(name, args):
    if name == "remember":
        return http_post("/remember", {"text": args["text"], "namespace": args.get("namespace", "default"),
                                       "modality": args.get("modality", "text"), "tags": args.get("tags")})
    if name == "recall":
        return http_post("/recall", {"query": args["query"], "k": args.get("k", 5), "namespace": args.get("namespace")})
    if name == "hybrid_recall":
        return http_post("/hybrid_recall", {"query": args["query"], "k": args.get("k", 5), "namespace": args.get("namespace")})
    if name == "consolidate":
        return http_post("/consolidate", {"namespace": args.get("namespace")})
    if name == "stats":
        return http_get("/stats")
    raise ValueError("unknown tool: " + name)


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = msg.get("method")
        mid = msg.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "nwf-memory", "version": "0.1.0"}}})
        elif method in ("notifications/initialized", "initialized"):
            continue
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            params = msg.get("params", {})
            name = params.get("name")
            args = params.get("arguments", {}) or {}
            try:
                result = call_tool(name, args)
                send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}], "isError": False}})
            except Exception as ex:
                send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": f"error: {ex}"}], "isError": True}})
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown method"}})


if __name__ == "__main__":
    main()
