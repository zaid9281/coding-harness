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
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    """Raised when an LLM API call fails due to HTTP, network, or response errors."""


MAX_STEPS = 20
MAX_TOOL_OUTPUT_CHARS = 10000
DEFAULT_CONTEXT_LIMIT = 100000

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
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file in the project with the given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file, relative to the project folder",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete content to write to the file",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside the project folder and return its exit code and output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_skill",
            "description": "Load the full instructions for a named skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the skill to load",
                    }
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_subagent",
            "description": "Delegate a self-contained subtask (such as searching many files) to a subagent with a fresh history and get back a concise summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Complete description of the task for the subagent to perform",
                    }
                },
                "required": ["task"],
            },
        },
    },
]

SUBAGENT_TOOLS = [t for t in TOOLS if t["function"]["name"] != "run_subagent"]


def truncate(text, limit=MAX_TOOL_OUTPUT_CHARS):
    """Cut text to at most limit characters with a truncation note."""
    if len(text) <= limit:
        return text
    extra = len(text) - limit
    return text[:limit] + f"\n[output truncated: {extra} more characters]"


def resolve_workspace_path(path):
    """Resolve path inside the current working directory, or raise ValueError if outside."""
    workspace_root = os.path.realpath(os.getcwd())
    target_path = os.path.realpath(os.path.abspath(path))
    if os.path.commonpath([workspace_root, target_path]) != workspace_root:
        raise ValueError(f"path is outside the workspace: {path}")
    return target_path


def ask_permission(question, auto_yes=False):
    """Ask the user for y/yes approval on stdin unless --yes was passed."""
    if auto_yes:
        return True
    try:
        answer = input(f"{question} [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def read_file(path):
    """Read a UTF-8 text file inside the workspace and return its contents."""
    try:
        target_path = resolve_workspace_path(path)
        with open(target_path, encoding="utf-8") as f:
            content = f.read()
    except (OSError, ValueError) as e:
        return f"Error: {e}"
    return truncate(content)


def write_file(path, content, auto_yes=False):
    """Write content to a file inside the workspace after user approval."""
    try:
        target_path = resolve_workspace_path(path)
    except ValueError as e:
        return f"Error: {e}"

    if not ask_permission(f"Allow write_file to {path} ({len(content)} characters)?", auto_yes):
        return "Denied: the user did not allow this write."

    try:
        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        return f"Error: {e}"

    return f"Wrote {len(content)} characters to {path}"


def run_command(command, auto_yes=False):
    """Run a shell command in the workspace after user approval, with timeout and output limits."""
    if not ask_permission(f"Allow run_command: {command} ?", auto_yes):
        return "Denied: the user did not allow this command."

    try:
        timeout = float(os.environ.get("LLM_COMMAND_TIMEOUT", "30"))
    except ValueError:
        timeout = 30.0

    proc = None
    try:
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out_f, \
             tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err_f:
            popen_kwargs = {
                "shell": True,
                "stdin": subprocess.DEVNULL,
                "stdout": out_f,
                "stderr": err_f,
                "cwd": os.getcwd(),
            }
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True

            proc = subprocess.Popen(command, **popen_kwargs)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                proc.kill()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
                seconds = int(timeout) if timeout.is_integer() else timeout
                return f"Error: command timed out after {seconds} seconds"

            out_f.seek(0)
            err_f.seek(0)
            stdout = out_f.read()
            stderr = err_f.read()
    except OSError as e:
        return f"Error: {e}"

    output = f"exit code: {proc.returncode}\n{stdout}{stderr}"
    return truncate(output)


def split_frontmatter(text):
    """Split optional --- frontmatter header from Markdown instructions."""
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---"):
        return {}, normalized
    parts = normalized.split("---", 2)
    if len(parts) < 3:
        return {}, normalized
    header_text = parts[1]
    instructions = parts[2].lstrip("\n")
    header = {}
    for line in header_text.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        header[key.strip()] = value.strip()
    return header, instructions


def load_skills(skills_dir="skills"):
    """Discover and load valid skills/*/SKILL.md files in the working directory."""
    skills = {}
    if not os.path.isdir(skills_dir):
        return skills

    try:
        entries = sorted(os.listdir(skills_dir))
    except OSError:
        return skills

    for entry in entries:
        folder_fs = os.path.join(skills_dir, entry)
        skill_file = os.path.join(folder_fs, "SKILL.md")
        if not os.path.isdir(folder_fs) or not os.path.isfile(skill_file):
            continue
        try:
            with open(skill_file, encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError):
            continue

        header, instructions = split_frontmatter(text)
        name = header.get("name") or entry
        description = header.get("description", "")
        skills[name] = {
            "name": name,
            "description": description,
            "instructions": instructions,
            "folder": f"skills/{entry}",
        }
    return skills


def render_skill(skill, arguments=""):
    """Format a skill's folder path and instructions with $ARGUMENTS substituted."""
    text = skill["instructions"]
    if "$ARGUMENTS" in text:
        text = text.replace("$ARGUMENTS", arguments)
    elif arguments:
        text = text + f"\n\nARGUMENTS: {arguments}"
    return f"Skill folder: {skill['folder']}\n\n{text}"


def use_skill(name, skills=None):
    """Return the rendered instructions for a skill, or an error listing available skills."""
    skills = skills or {}
    if name not in skills:
        available = ", ".join(sorted(skills.keys())) or "none"
        return f"Error: unknown skill {name}. Available skills: {available}"
    return render_skill(skills[name], "")


def run_subagent(task, base_url, api_key, model, auto_yes=False, skills=None):
    """Run an isolated subagent loop with a fresh history and no run_subagent tool."""
    sub_system = (
        build_system_prompt(skills=skills, include_subagent_hint=False)
        + "\nYou are a subagent. Do the task, then reply with a short summary of the result."
    )
    sub_messages = [
        {"role": "system", "content": sub_system},
        {"role": "user", "content": task},
    ]
    return agent_loop(
        base_url,
        api_key,
        model,
        sub_messages,
        tools=SUBAGENT_TOOLS,
        auto_yes=auto_yes,
        skills=skills,
    )


TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_command": run_command,
    "use_skill": use_skill,
    "run_subagent": run_subagent,
}


def execute_tool(name, arguments_json, auto_yes=False, skills=None, llm_config=None):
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
        if name in ("write_file", "run_command"):
            return str(TOOL_FUNCTIONS[name](**args, auto_yes=auto_yes))
        if name == "use_skill":
            return str(TOOL_FUNCTIONS[name](**args, skills=skills))
        if name == "run_subagent":
            cfg = llm_config or {}
            return str(
                TOOL_FUNCTIONS[name](
                    **args,
                    base_url=cfg["base_url"],
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    auto_yes=auto_yes,
                    skills=skills,
                )
            )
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


def parse_args(argv):
    """Parse --yes and -p <prompt> in any order from argv."""
    args = argv[1:]
    auto_yes = False
    prompt = None
    i = 0
    while i < len(args):
        if args[i] == "--yes":
            auto_yes = True
            i += 1
        elif args[i] == "-p":
            if i + 1 >= len(args):
                raise ValueError("Missing prompt value after -p.")
            prompt = args[i + 1]
            i += 2
        else:
            i += 1
    return prompt, auto_yes


def load_agents_md(path="AGENTS.md"):
    """Read AGENTS.md from the working directory if present, returning empty string otherwise."""
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def build_system_prompt(skills=None, include_subagent_hint=True):
    """Build the initial system prompt with working directory, OS, tools, skills, and AGENTS.md."""
    cwd = os.getcwd()
    os_name = platform.system()
    tools_desc = "read_file, write_file, run_command, use_skill, and run_subagent" if include_subagent_hint else "read_file, write_file, run_command, and use_skill"
    prompt = (
        "You are a coding assistant running in the user's terminal.\n"
        f"The current working directory is {cwd}. The operating system is {os_name}.\n"
        f"You have tools: {tools_desc}. Use them instead of guessing.\n"
        "- To change a file, write its complete new content with write_file.\n"
        "- After you write code, run it or its tests with run_command to check that it works.\n"
        f"- Commands run in {cwd} on {os_name}. Use commands that work there.\n"
    )
    if include_subagent_hint:
        prompt += (
            "- Use run_subagent for large searches or self-contained subtasks so the main conversation stays small.\n"
        )
    prompt += "Keep your answers short."

    if skills:
        skill_lines = "\n".join(
            f"- {s['name']}: {s['description']}" for s in skills.values()
        )
        prompt += (
            "\n\nAvailable skills (call use_skill with the skill name to load full instructions):\n"
            f"{skill_lines}"
        )

    agents_text = load_agents_md()
    if agents_text:
        prompt += f"\n\nProject instructions (from AGENTS.md):\n{agents_text}"

    return prompt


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


def estimate_tokens(messages):
    """Rough token estimate based on JSON character length divided by 4."""
    return len(json.dumps(messages)) // 4


def get_context_limit():
    """Return LLM_CONTEXT_LIMIT from the environment, or DEFAULT_CONTEXT_LIMIT."""
    try:
        limit = int(os.environ.get("LLM_CONTEXT_LIMIT", str(DEFAULT_CONTEXT_LIMIT)))
        return limit if limit > 0 else DEFAULT_CONTEXT_LIMIT
    except ValueError:
        return DEFAULT_CONTEXT_LIMIT


def compact_history(base_url, api_key, model, messages):
    """Summarize older messages when history exceeds LLM_CONTEXT_LIMIT."""
    if len(messages) < 3:
        return
    if estimate_tokens(messages) <= get_context_limit():
        return

    older = messages[1:-1]
    if not older:
        return

    summary_prompt = (
        "Summarise this conversation. Keep the important facts, decisions and file names.\n\n"
        + json.dumps(older)
    )
    data = call_llm(
        base_url,
        api_key,
        model,
        [{"role": "user", "content": summary_prompt}],
        tools=None,
    )
    print_usage(data)
    summary = data["choices"][0]["message"].get("content") or ""

    newest = messages[-1]
    messages[:] = [
        messages[0],
        {"role": "user", "content": f"Summary of the earlier conversation:\n{summary}"},
        {"role": "assistant", "content": "Understood."},
        newest,
    ]


def agent_loop(base_url, api_key, model, messages, tools=None, auto_yes=False, skills=None):
    """Run the LLM -> tool execution loop until the model replies with text or MAX_STEPS is reached."""
    active_tools = TOOLS if tools is None else tools
    llm_config = {"base_url": base_url, "api_key": api_key, "model": model}

    for _ in range(MAX_STEPS):
        data = call_llm(base_url, api_key, model, messages, tools=active_tools)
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
            result = execute_tool(
                func["name"],
                func["arguments"],
                auto_yes=auto_yes,
                skills=skills,
                llm_config=llm_config,
            )
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })

    return "Stopped: reached the step limit."


def handle_input(line, base_url, api_key, model, messages, auto_yes=False, skills=None):
    """Handle a slash command, skill invocation, or user prompt through the agent loop."""
    skills = skills or {}
    if line.startswith("/"):
        cmd, _, rest = line.partition(" ")
        if cmd == "/exit":
            return "QUIT"
        if cmd == "/clear":
            del messages[1:]
            print("Conversation cleared.")
            return None
        if cmd == "/help":
            print("Commands: /help, /clear, /exit")
            if skills:
                print("Skills:")
                for skill in skills.values():
                    print(f"  /{skill['name']:<14} - {skill['description']}")
            return None
        skill_name = cmd[1:]
        if skill_name in skills:
            line = render_skill(skills[skill_name], rest.strip())
        else:
            print(f"Unknown command: {cmd}")
            return None

    messages.append({"role": "user", "content": line})
    compact_history(base_url, api_key, model, messages)
    reply = agent_loop(base_url, api_key, model, messages, tools=TOOLS, auto_yes=auto_yes, skills=skills)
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
        prompt, auto_yes = parse_args(sys.argv)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    skills = load_skills()

    # Conversation history lives in this list, starting with the system prompt.
    messages = [
        {"role": "system", "content": build_system_prompt(skills)},
    ]

    if prompt is not None:
        try:
            handle_input(prompt, base_url, api_key, model, messages, auto_yes=auto_yes, skills=skills)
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
            action = handle_input(line, base_url, api_key, model, messages, auto_yes=auto_yes, skills=skills)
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
