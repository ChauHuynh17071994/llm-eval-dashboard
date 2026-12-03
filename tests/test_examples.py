from pathlib import Path

import pytest

from llm_eval.cli import main
from llm_eval.config import load_suite

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.yaml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_suites_validate(path):
    suite = load_suite(path)
    assert any(m.provider == "mock" for m in suite.models), "examples must run offline"


def test_support_tickets_offline_models_run(tmp_path, capsys):
    rc = main(
        [
            "run",
            "examples/support_tickets.yaml",
            "--model",
            "keyword-baseline",
            "--model",
            "majority",
            "--db",
            str(tmp_path / "e.db"),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "keyword-baseline" in out and "claude" not in out


def test_unknown_model_filter_is_rejected(tmp_path, capsys):
    rc = main(
        ["run", "examples/support_tickets.yaml", "--model", "gpt-9", "--db", str(tmp_path / "e.db")]
    )
    assert rc == 2
    assert "gpt-9" in capsys.readouterr().err


def test_github_action_example_uses_real_cli_commands():
    import shlex

    import yaml

    from llm_eval.cli import build_parser

    workflow = yaml.safe_load((EXAMPLES[0].parent / "github" / "llm-eval.yml").read_text())
    steps = workflow["jobs"]["eval"]["steps"]
    commands = [s["run"] for s in steps if "run" in s and s["run"].startswith("llm-eval")]
    assert len(commands) == 2
    parser = build_parser()
    for command in commands:
        args = parser.parse_args(shlex.split(command)[1:])  # raises SystemExit on unknown flags
        assert args.command in {"run", "gate"}
