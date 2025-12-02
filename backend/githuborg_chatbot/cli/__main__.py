"""Entry point for `python -m githuborg_chatbot.cli`."""
from __future__ import annotations

from githuborg_chatbot.cli.main import app


def main() -> None:
    app()


if __name__ == "__main__":
    main()
