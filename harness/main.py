"""
My Coding Harness - Python starter (Phase 0)
============================================

This file makes ONE call to an LLM and prints the answer. That's all.
Your job over the day is to grow it into a full coding agent.

Run it:
    python main.py

Before running, set three environment variables (or put them in a .env file
in the folder you run from - see .env.example in the repo root):
    LLM_BASE_URL   e.g. https://api.groq.com/openai/v1
    LLM_API_KEY    your key from the provider's website
    LLM_MODEL      a model name from the provider, e.g. openai/gpt-oss-120b

Only the Python standard library is used, so there is nothing to install.
(You may switch to the `requests` or `openai` package later if you prefer -
 but doing it by hand first teaches you what those libraries hide.)
"""

import json
import os
import platform
import sys
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    """Raised when an LLM API call fails due to HTTP, network, or response errors."""


MAX_STEPS = 20
MAX_TOOL_OUTPUT_CHARS = 10000

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the project and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file, relative to the project folder",
                    }
                },
                "required": ["path"],
            },
        },
    }
]


def read_file(path):
    """Read a UTF-8 text file and return its contents, or an Error string on failure."""
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read()
    except OSError as e:
        return f"Error: {e}"

    if len(content) > MAX_TOOL_OUTPUT_CHARS:
        return content[:MAX_TOOL_OUTPUT_CHARS] + "\n... (truncated)"
    return content


TOOL_FUNCTIONS = {
    "read_file": read_file,
}


def execute_tool(name, arguments_json):
    """Parse tool arguments from JSON, run the named tool, and return a string result."""
    print(f"  -> {name}({arguments_json})", file=sys.stderr)

    if name not in TOOL_FUNCTIONS:
        return f"Error: unknown tool {name}"

    try:
        args = json.loads(arguments_json)
    except (json.JSONDecodeError, TypeError) as e:
        return f"Error: invalid arguments JSON: {e}"

    if not isinstance(args, dict):
        return "Error: tool arguments must be a JSON object"

    try:
        return str(TOOL_FUNCTIONS[name](**args))
    except Exception as e:
        return f"Error: {e}"


def load_dotenv(path):
    """
    Tiny .env loader: reads KEY=VALUE lines into os.environ.

    IMPORTANT: it never overwrites a variable that is already set. The test
    runner sets LLM_BASE_URL etc. to point at a fake server, and your .env
    must not override that.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_prompt(argv):
    """Return the prompt passed after -p, or None if -p is omitted (chat mode)."""
    args = argv[1:]
    if "-p" not in args:
        return None
    index = args.index("-p")
    if index + 1 >= len(args):
        raise ValueError("Missing prompt value after -p.")
    return args[index + 1]


def build_system_prompt():
    """Build the initial system prompt with working directory and OS context."""
    cwd = os.getcwd()
    os_name = platform.system()
    return (
        "You are a coding assistant running in the user's terminal.\n"
        f"The current working directory is {cwd}. The operating system is {os_name}.\n"
        "You can use tools to read files. Use them instead of guessing.\n"
        "Keep your answers short."
    )


def call_llm(base_url, api_key, model, messages, tools=None):
    """
    Send a Chat Completions request and return the parsed JSON response.

    The request is a plain HTTP POST:
        URL:     <base_url>/chat/completions
        Headers: Content-Type: application/json
                 Authorization: Bearer <api_key>
        Body:    {"model": "...", "messages": [...], "tools": [...]}
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
    }
    if tools is not None:
        body["tools"] = tools

    payload = json.dumps(body).encode("utf-8")  # Python dict -> JSON text -> bytes
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key,
        # Some providers block Python's default User-Agent, so send our own.
        "User-Agent": "my-coding-harness/0.1",
    }

    max_attempts = 3
    for attempt in range(max_attempts):
        request = urllib.request.Request(
            url,
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))  # bytes -> JSON text -> dict
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace").strip()
            if e.code == 429 and attempt < max_attempts - 1:
                # Wait briefly on rate limits (total wait <= 5s per contract).
                time.sleep(1)
                continue
            raise LLMError(f"API error {e.code}: {error_body or e.reason}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise LLMError(f"Could not reach the server: {e}") from e
        except json.JSONDecodeError as e:
            raise LLMError(f"Invalid JSON response from server: {e}") from e


def print_usage(data):
    """Print token usage from an API response to stderr if present."""
    usage = data.get("usage")
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens", "?")
        completion_tokens = usage.get("completion_tokens", "?")
        total_tokens = usage.get("total_tokens", "?")
        print(
            f"[tokens: {prompt_tokens} in, {completion_tokens} out, {total_tokens} total]",
            file=sys.stderr,
        )


def agent_loop(base_url, api_key, model, messages):
    """Run the LLM -> tool execution loop until the model replies with text or MAX_STEPS is reached."""
    for _ in range(MAX_STEPS):
        data = call_llm(base_url, api_key, model, messages, tools=TOOLS)
        print_usage(data)
        message = data["choices"][0]["message"]

        assistant_msg = {
            "role": message["role"],
            "content": message.get("content"),
        }
        tool_calls = message.get("tool_calls")
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        messages.append(assistant_msg)

        if not tool_calls:
            return message.get("content") or ""

        for call in tool_calls:
            func = call["function"]
            result = execute_tool(func["name"], func["arguments"])
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })

    return "Stopped: reached the step limit."


def handle_input(line, base_url, api_key, model, messages):
    """Handle a slash command or send a user prompt through the agent loop."""
    if line.startswith("/"):
        if line == "/exit":
            return "QUIT"
        if line == "/clear":
            del messages[1:]
            print("Conversation cleared.")
            return None
        if line == "/help":
            print("Commands: /help, /clear, /exit")
            return None
        print(f"Unknown command: {line}")
        return None

    messages.append({"role": "user", "content": line})
    reply = agent_loop(base_url, api_key, model, messages)
    print(reply)
    return None


def main():
    # Look for .env in the current folder, then in the folder above this file
    # (the repo root), so it is found even when you run the harness elsewhere.
    load_dotenv(".env")
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
    base_url = os.environ.get("LLM_BASE_URL", "")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")

    if not base_url or not model:
        print("Error: please set LLM_BASE_URL and LLM_MODEL (see .env.example).", file=sys.stderr)
        return 1

    try:
        prompt = parse_prompt(sys.argv)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Conversation history lives in this list, starting with the system prompt.
    messages = [
        {"role": "system", "content": build_system_prompt()},
    ]

    if prompt is not None:
        try:
            handle_input(prompt, base_url, api_key, model, messages)
        except LLMError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        except (KeyError, IndexError, TypeError) as e:
            print(f"Error: unexpected response format: {e}", file=sys.stderr)
            return 1
        return 0

    while True:
        try:
            line = input("> ")
        except EOFError:
            break

        line = line.strip()
        if not line:
            continue

        try:
            action = handle_input(line, base_url, api_key, model, messages)
        except LLMError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        except (KeyError, IndexError, TypeError) as e:
            print(f"Error: unexpected response format: {e}", file=sys.stderr)
            return 1

        if action == "QUIT":
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
