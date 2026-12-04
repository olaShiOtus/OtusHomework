"""Generate JSONPlaceholder API tests with a locally running Ollama model."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "qwen2.5-coder:3b"


def remove_markdown_fence(source: str) -> str:
    source = source.strip()
    if source.startswith("```"):
        source = re.sub(r"\A```(?:python)?\s*", "", source, count=1)
        source = re.sub(r"\s*```\Z", "", source, count=1)
    return source.strip() + "\n"


def generate_tests(model: str, ollama_url: str, output: Path) -> None:
    prompt_path = ROOT / "prompts" / "api_tests.prompt.txt"
    spec_path = ROOT / "openapi" / "jsonplaceholder.yaml"
    prompt = (
        prompt_path.read_text(encoding="utf-8")
        + "\n"
        + spec_path.read_text(encoding="utf-8")
    )
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")
    request = Request(
        f"{ollama_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(f"Could not generate tests using Ollama: {error}") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Ollama returned an invalid JSON response: {error}") from error

    source = result.get("response")
    if not isinstance(source, str) or not source.strip():
        raise RuntimeError("Ollama returned an empty or invalid response.")

    source = remove_markdown_fence(source)
    try:
        syntax_tree = ast.parse(source)
    except SyntaxError as error:
        raise RuntimeError(f"Ollama generated invalid Python: {error}") from error

    test_functions = [
        node
        for node in syntax_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]
    if len(test_functions) != 3:
        raise RuntimeError(
            f"Expected exactly 3 top-level test functions, got {len(test_functions)}."
        )

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="test_generated_candidate_",
            suffix=".py",
            dir=output.parent,
            delete=False,
        ) as candidate:
            candidate.write(source)
            candidate_path = Path(candidate.name)

        try:
            test_run = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(candidate_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"Could not validate generated tests with pytest: {error}") from error

        if test_run.returncode != 0:
            details = "\n".join(
                part for part in (test_run.stdout, test_run.stderr) if part
            ).strip()
            raise RuntimeError(
                f"Generated tests did not pass (pytest exit code "
                f"{test_run.returncode}):\n{details}"
            )

        candidate_path.replace(output)
    finally:
        if candidate_path is not None:
            candidate_path.unlink(missing_ok=True)

    print(f"Generated and validated {len(test_functions)} tests: {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tests" / "test_jsonplaceholder_api.py",
    )
    args = parser.parse_args()

    try:
        generate_tests(args.model, args.ollama_url, args.output)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
