from pprint import pprint

from app.agent import ProductionAgent


def print_section(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main():
    print_section("AGENT INITIALIZATION")

    agent = ProductionAgent()

    print("✓ Agent created")
    print(f"✓ Max retries: {agent.max_retries}")
    print(f"✓ Graph compiled: {agent.graph is not None}")

    print_section("SIMPLE QUERY")

    result = agent.invoke("What is Python?")

    pprint(result)

    print("\nChecks:")
    print("Response exists:", bool(result["response"]))
    print("Model used:", result["model_used"])
    print("Error:", result["error"])

    print_section("MULTI-TURN STYLE QUESTIONS")

    questions = [
        "What is FastAPI?",
        "What is LangGraph?",
        "Explain vector databases.",
        "What is RAG?",
    ]

    for i, question in enumerate(questions, start=1):
        print(f"\nRequest #{i}")
        print(f"Question: {question}")

        result = agent.invoke(question)

        print("Model:", result["model_used"])
        print("Error:", result["error"])
        print("Response Preview:")
        print(result["response"][:200])

    print_section("EDGE CASES")

    edge_cases = [
        "",
        " ",
        "A" * 1000,
        "Tell me a joke",
        "Summarize quantum computing in one sentence",
    ]

    for case in edge_cases:
        print("\nInput:")
        print(repr(case))

        result = agent.invoke(case)

        print("Model:", result["model_used"])
        print("Error:", result["error"])
        print("Response Length:", len(result["response"]))

    print_section("RESULT STRUCTURE VALIDATION")

    result = agent.invoke("Hello")

    required_keys = {
        "response",
        "model_used",
        "error",
    }

    actual_keys = set(result.keys())

    print("Required Keys:", required_keys)
    print("Actual Keys:", actual_keys)
    print("Valid Structure:", required_keys.issubset(actual_keys))

    print_section("DONE")


if __name__ == "__main__":
    main()