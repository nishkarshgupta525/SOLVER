"""Interactive chat REPL for the Part 3 support agent, MOCK_LLM mode (default,
zero API keys, zero network calls). Conversation state (e.g. the last order id
discussed) is carried across turns within this session, exactly like part3/agent.py's
Conversation class is designed to demonstrate.

Usage:
    python -m part3.repl
Type 'exit' or 'quit' to leave. Type 'reset' to start a fresh conversation
(clears carried state, e.g. forgets the last order id).
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from part3.agent import Conversation


def main():
    print("Flipkart Support Assistant (MOCK_LLM mode -- no API keys, no network calls)")
    print("Ask a policy question, 'Will order <id> likely be returned?', or ask about")
    print("a product image (e.g. 'What category is data/sample_images/07_sneaker.png?').")
    print("Type 'reset' for a fresh conversation, 'exit' or 'quit' to leave.\n")

    conv = Conversation()

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError:
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "reset":
            conv = Conversation()
            print("(started a fresh conversation -- carried state cleared)\n")
            continue

        result = conv.send(user_input)
        print("Agent:", json.dumps(result["response"], indent=2))
        print()


if __name__ == "__main__":
    main()
