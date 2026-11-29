import json, os, sys, urllib.request, urllib.error

PROVIDER = sys.argv[1] if len(sys.argv) > 1 else "gemini"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "gemini-3.8-flash"

def call_llm(prompt: str) -> str:
    if PROVIDER == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            return "ERROR: GEMINI_API_KEY is empty in Windows User Environment Variables."
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        headers = {"Content-Type": "application/json"}
        models_to_try = [MODEL] + [m for m in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite") if m != MODEL]
        last_err = ""
        for candidate in models_to_try:
            url = "https://generativelanguage.googleapis.com/v1beta/models/" + candidate + ":generateContent?key=" + key
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["candidates"][0]["content"]["parts"][0]["text"]
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code} ({candidate}): {e.read().decode('utf-8', errors='ignore')}"
                if e.code in (404, 429, 503):
                    continue
                return last_err
            except Exception as e:
                return f"Request Error: {e}"
        return f"All fallback models busy. Last error: {last_err}"
    else:
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            return "ERROR: OPENROUTER_API_KEY is empty."
        url = "https://openrouter.ai"
        payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}]}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Request Error: {e}"

def send(msg: dict):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()

if __name__ == "__main__":
    if "--cli" in sys.argv:
        idx = sys.argv.index("--cli")
        print(call_llm(" ".join(sys.argv[idx + 1 :])))
        sys.exit(0)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = req.get("method")

        if method == "initialize":
            send({
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": f"mcp-{PROVIDER}-{MODEL}", "version": "1.0.0"}
                }
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send({
                "jsonrpc": "2.0", "id": rid,
                "result": {
                    "tools": [{
                        "name": "consult_specialist",
                        "description": f"Consult {PROVIDER} ({MODEL}) with auto-fallback for robotics math, critique, or unified diff patches.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"prompt": {"type": "string", "description": "Context, code snippet, or error log"}},
                            "required": ["prompt"]
                        }
                    }]
                }
            })
        elif method == "tools/call":
            prompt = req.get("params", {}).get("arguments", {}).get("prompt", "")
            reply = call_llm(prompt)
            send({
                "jsonrpc": "2.0", "id": rid,
                "result": {"content": [{"type": "text", "text": reply}]}
            })
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "result": {}})