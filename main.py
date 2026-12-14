from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from src.graph import build_scout_graph

load_dotenv()


def run_interactive_cli(request: str, auto_answer: str | None = None, save_prefix: str | None = None) -> None:
    graph = build_scout_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "max_concurrency": 3}

    print(f"\n[Run ID: {thread_id}] Starting Talent Market Scout for: '{request}'\n")
    result = graph.invoke({"run_id": thread_id, "raw_request": request}, config=config)

    # Check if graph paused at clarify_node via interrupt()
    snapshot = graph.get_state(config)
    questions_asked: list[str] = []
    answer_given = ""

    if snapshot.next and "clarify_node" in snapshot.next:
        interrupt_payload = snapshot.tasks[0].interrupts[0].value
        questions_asked = interrupt_payload.get("questions", [])
        print("=== CLARIFICATION NEEDED ===")
        for idx, q in enumerate(questions_asked, 1):
            print(f"  {idx}. {q}")

        if auto_answer is not None:
            answer_given = auto_answer
            print(f"\n[Simulated User Reply]: {answer_given}\n")
        else:
            answer_given = input("\nYour answer: ").strip()

        result = graph.invoke(Command(resume=answer_given), config=config)

    brief_md = result.get("market_brief_markdown", "")
    brief_json = result.get("market_brief_json", {})

    print("\n" + "=" * 60)
    print(brief_md)
    print("=" * 60 + "\n")

    if save_prefix:
        out_dir = Path("samples")
        out_dir.mkdir(parents=True, exist_ok=True)
        md_path = out_dir / f"{save_prefix}.md"
        json_path = out_dir / f"{save_prefix}.json"

        md_path.write_text(brief_md, encoding="utf-8")
        json_path.write_text(json.dumps(brief_json, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved sample deliverables to:\n  - {md_path}\n  - {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--request", type=str, help="Hiring request (e.g. 'Data Analyst, Bangalore')")
    parser.add_argument("--generate-samples", action="store_true", help="Generate both required sample runs in samples/")
    args = parser.parse_args()

    if args.generate_samples:
        # 1. Clear request (skips clarification pause)
        run_interactive_cli(
            request="Data Analyst, Bangalore",
            save_prefix="clear_run_data_analyst_bangalore",
        )
        # 2. Ambiguous request (triggers clarification pause & resumes)
        run_interactive_cli(
            request="Engineer, Texas",
            auto_answer="Senior Backend Software Engineer, hybrid in Austin, TX",
            save_prefix="ambiguous_run_engineer_texas",
        )
    elif args.request:
        run_interactive_cli(request=args.request)
    else:
        user_req = input("Enter hiring request (e.g., 'Data Analyst, Bangalore'): ").strip()
        if user_req:
            run_interactive_cli(request=user_req)