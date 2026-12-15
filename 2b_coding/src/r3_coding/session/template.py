"""Tool schema shared by the diagnostic and proposal editors."""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "python",
        "description": "Run Python code in the persistent session and return what it printed.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to run."}},
            "required": ["code"],
        },
    },
}]
