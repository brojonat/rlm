import json
import sys
import textwrap

import requests

from rlm.core.types import REPLResult
from rlm.environments.local_repl import LocalREPL


class MarimoREPL(LocalREPL):
    """LocalREPL with live display in a running marimo notebook.

    Execution semantics are identical to LocalREPL — code runs via exec() in a
    dict namespace. After each execute_code() call, a display cell is created in
    the connected marimo notebook so the user can watch the LLM reason in
    real-time.

    Requires a running marimo server started with ``--no-token``.

    Args:
        marimo_url: Base URL of the running marimo server (e.g. "http://localhost:2718").
        **kwargs: All other kwargs are forwarded to LocalREPL.
    """

    def __init__(self, marimo_url: str = "http://localhost:2718", **kwargs):
        self.marimo_url = marimo_url.rstrip("/")
        self._marimo_session_id: str | None = None
        self._iteration_count = 0
        self._display_enabled = False
        super().__init__(**kwargs)
        # Enable display after init (load_context/setup_code calls are internal)
        self._display_enabled = True

    def setup(self):
        super().setup()
        self._marimo_session_id = self._discover_session()

    def execute_code(self, code: str) -> REPLResult:
        result = super().execute_code(code)
        if self._display_enabled:
            self._iteration_count += 1
            self._create_display_cell(code, result)
        return result

    # -- marimo HTTP helpers --------------------------------------------------

    def _discover_session(self) -> str:
        """Find the first active session on the marimo server."""
        try:
            resp = requests.get(f"{self.marimo_url}/api/sessions", timeout=5)
            resp.raise_for_status()
            sessions = resp.json()
            if not sessions:
                print(
                    "MarimoREPL: no active sessions — open the notebook in a browser first.",
                    file=sys.stderr,
                )
                return ""
            return next(iter(sessions))
        except Exception as e:
            print(f"MarimoREPL: session discovery failed ({e}), display disabled.", file=sys.stderr)
            return ""

    def _post_to_kernel(self, code: str) -> str:
        """Execute code in the marimo kernel scratchpad via SSE.

        Returns captured stdout from the execution.
        """
        if not self._marimo_session_id:
            return ""

        try:
            resp = requests.post(
                f"{self.marimo_url}/api/kernel/execute",
                headers={
                    "Content-Type": "application/json",
                    "Marimo-Session-Id": self._marimo_session_id,
                },
                json={"code": code},
                stream=True,
                timeout=30,
            )
            resp.raise_for_status()
        except Exception as e:
            print(f"MarimoREPL: kernel POST failed ({e})", file=sys.stderr)
            return ""

        stdout_parts: list[str] = []
        current_event = ""
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                payload = line[len("data:") :].strip()
                if current_event == "stdout":
                    try:
                        stdout_parts.append(json.loads(payload)["data"])
                    except (json.JSONDecodeError, KeyError):
                        pass
                elif current_event == "done":
                    try:
                        data = json.loads(payload)
                        output = data.get("output", {}).get("data", "")
                        if output:
                            stdout_parts.append(output)
                    except (json.JSONDecodeError, KeyError):
                        pass
                    break
        return "".join(stdout_parts)

    def _create_display_cell(self, code: str, result: REPLResult):
        """Create a markdown display cell in the marimo notebook."""
        if not self._marimo_session_id:
            return

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()

        # Build the markdown content for the display cell
        parts = [f"### Iteration {self._iteration_count}"]
        parts.append(f"````python\n{code}\n````")
        if stdout:
            parts.append(f"**stdout:**\n```\n{stdout}\n```")
        if stderr:
            parts.append(f"**stderr:**\n```\n{stderr}\n```")
        if result.final_answer is not None:
            parts.append(f"**Final answer:** `{result.final_answer}`")

        md_content = "\n\n".join(parts)

        # Build the cell code — use _mo to avoid conflicting with existing `mo`
        cell_code = f"import marimo as _mo\n_mo.md({md_content!r})"

        # Transport cell_code safely via JSON to avoid escaping nightmares
        payload = json.dumps(cell_code)

        kernel_script = textwrap.dedent(f"""\
            import json
            import marimo._code_mode as cm

            _cell_code = json.loads({payload!r})
            async with cm.get_context(skip_validation=True) as ctx:
                _cid = ctx.create_cell(_cell_code, hide_code=True)
                ctx.run_cell(_cid)""")

        self._post_to_kernel(kernel_script)
