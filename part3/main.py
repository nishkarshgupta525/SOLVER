"""CLI entry point for the Part 3 support agent, MOCK_LLM mode (default, zero API
keys, zero network calls -- this is the only mode implemented/graded in this repo).

Usage:
    python -m part3.main "How many days do I have to return apparel?"
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from part3.agent import Conversation


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m part3.main "your question"')
        sys.exit(1)
    query = " ".join(sys.argv[1:])
    conv = Conversation()
    result = conv.send(query)
    print(json.dumps(result["response"], indent=2))


if __name__ == "__main__":
    main()
