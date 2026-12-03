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
