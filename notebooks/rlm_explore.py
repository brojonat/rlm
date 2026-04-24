# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "python-dotenv>=1.2.1",
#     "rlms",
# ]
# ///

import marimo

__generated_with = "0.23.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # RLM Explorer

        Interactive notebook for exploring Recursive Language Models.
        Configure parameters, run completions, and inspect results.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import os

    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

    backend = mo.ui.dropdown(
        options=["openai", "anthropic", "gemini"],
        value="openai",
        label="Backend",
    )
    model_name = mo.ui.text(
        value="gpt-5-nano",
        label="Model",
    )
    max_iterations = mo.ui.slider(
        start=1,
        stop=30,
        value=10,
        label="Max Iterations",
    )
    max_depth = mo.ui.slider(
        start=0,
        stop=5,
        value=1,
        label="Max Depth",
    )
    verbose = mo.ui.checkbox(value=True, label="Verbose")

    mo.md("## Configuration")
    mo.hstack(
        [
            mo.vstack([backend, model_name]),
            mo.vstack([max_iterations, max_depth]),
            verbose,
        ],
        justify="start",
        gap=2,
    )
    return backend, max_depth, max_iterations, model_name, os, verbose


@app.cell
def _(backend, max_depth, max_iterations, mo, model_name, os, verbose):
    from rlm import RLM
    from rlm.logger import RLMLogger

    _api_key_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    _key_env = _api_key_map.get(backend.value, "OPENAI_API_KEY")
    _api_key = os.getenv(_key_env)

    _backend_kwargs = {
        "model_name": model_name.value,
        "api_key": _api_key,
    }

    rlm = RLM(
        backend=backend.value,
        backend_kwargs=_backend_kwargs,
        environment="local",
        max_iterations=max_iterations.value,
        max_depth=max_depth.value,
        logger=RLMLogger(),
        verbose=verbose.value,
    )

    _status = "ready" if _api_key else f"missing {_key_env}"
    mo.md(f"**RLM status:** `{_status}` | backend=`{backend.value}` model=`{model_name.value}`")
    return (rlm,)


@app.cell
def _(mo):
    prompt_input = mo.ui.text_area(
        value="What is 7 * 8 + 3?",
        label="Prompt",
        full_width=True,
        rows=5,
    )
    run_button = mo.ui.run_button(label="Run RLM")

    mo.md("## Prompt")
    mo.vstack([prompt_input, run_button])
    return prompt_input, run_button


@app.cell
def _(mo, prompt_input, rlm, run_button):
    mo.stop(not run_button.value, mo.md("*Click 'Run RLM' to execute.*"))

    result = rlm.completion(prompt_input.value)

    mo.md(
        f"""
    ## Result

    **Response:** `{result.response}`

    | Metric | Value |
    |--------|-------|
    | Execution time | {result.execution_time:.2f}s |
    | Input tokens | {result.usage_summary.total_input_tokens:,} |
    | Output tokens | {result.usage_summary.total_output_tokens:,} |
    | Total cost | ${result.usage_summary.total_cost or 0:.4f} |
    """
    )
    return (result,)


@app.cell
def _(mo, result):
    import json

    if result.metadata:
        _meta_json = json.dumps(result.metadata, indent=2, default=str)
        _out = mo.md(f"## Metadata\n\n```json\n{_meta_json[:5000]}\n```")
    else:
        _out = mo.md("*No metadata captured.*")
    _out
    return


@app.cell(hide_code=True)
def _():
    import marimo as _mo

    _mo.md(
        '### Iteration 1\n\n````python\n# Inspect the provided context\nctx = context\nprint("Context repr:", repr(ctx))\nprint("Context length:", len(ctx))\nprint("Context content:", ctx)\n````\n\n**stdout:**\n```\nContext repr: \'What is 7 * 8 + 3? Compute the answer step by step.\'\nContext length: 51\nContext content: What is 7 * 8 + 3? Compute the answer step by step.\n```'
    )
    return


@app.cell(hide_code=True)
def _():
    import marimo as _mo

    _mo.md(
        '### Iteration 2\n\n````python\nstep1 = 7 * 8\nstep2 = step1 + 3\nsteps = [f"Step 1: 7 * 8 = {step1}", f"Step 2: {step1} + 3 = {step2}"]\nfinal_answer = step2\nprint("Steps:")\nfor s in steps:\n    print(s)\nprint("Final result:", final_answer)\n````\n\n**stdout:**\n```\nSteps:\nStep 1: 7 * 8 = 56\nStep 2: 56 + 3 = 59\nFinal result: 59\n```'
    )
    return


if __name__ == "__main__":
    app.run()
