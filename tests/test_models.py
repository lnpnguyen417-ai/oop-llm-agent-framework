"""Initial smoke tests for mini_agent."""

from mini_agent.main import main


def test_main_is_callable() -> None:
    """Verify package import and main entry point."""
    assert callable(main)
