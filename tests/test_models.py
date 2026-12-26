"""Smoke test for the command-line entry point."""

import pytest

from mini_agent.main import main


def test_main_prints_a_message(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify that the entry point runs and tells the user something."""
    main()
    assert "mini_agent" in capsys.readouterr().out
