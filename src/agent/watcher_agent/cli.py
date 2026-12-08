"""CLI entry point for the Watcher agent.

Usage:
    watcher-agent "Triage alarm ALR-CH6-001"
    watcher-agent --provider mock "Triage alarm ALR-CH6-001"
"""

from __future__ import annotations

import argparse

from agent._cli_common import add_common_args, print_result, run_sdk_cli

_DEFAULT_MODEL = "jev"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="watcher-agent",
        description="Triage industrial alarms using a typed decision model (Jev/Laya/Kev).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
provider choices:
  kev       Local Kev decision model (self-hosted)
  jev       TypeSafe Jev API (zero-shot, requires JEV_API_KEY)
  mock      Deterministic mock backend for testing
  openai    OpenAI LLM baseline, probabilities from logprobs (OPENAI_API_KEY)
  openai-verbal / openai-direct   OpenAI with / without stated confidence
  openai-decisions   OpenAI Decisions API (gpt-6-luna), typed decision model
  bert      Plain fine-tuned ModernBERT baseline (BERT_CHECKPOINT)
  jevos     Open-source CPU decision model (run ./jev serve first)
  logreg / gboost   Classical baselines (python -m classical_baseline.train)

environment variables:
  KEV_BASE_URL      Kev API endpoint (default: http://127.0.0.1:8009)
  KEV_MODEL         Kev model name (default: kev-latest)
  JEV_API_KEY       Jev API key (for --provider jev)
  JEV_BASE_URL      Jev API endpoint (default: https://api.typesafe.ai)
  STRANDS_BASE_URL  Strands Decider endpoint (default: http://localhost:8000)
  COUCHDB_URL       CouchDB connection (default: http://localhost:5984)

examples:
  watcher-agent "Triage alarm ALR-CH6-001"
  watcher-agent --provider mock "Triage alarm ALR-CH6-001"
  watcher-agent --provider jev --show-trajectory "Triage alarm ALR-P3-001"
""",
    )
    add_common_args(parser, default_model=_DEFAULT_MODEL)
    parser.add_argument(
        "--provider",
        default="jev",
        choices=[
            "jev", "jev-fewshot", "jev-stateful",
            "strands", "strands-fewshot", "strands-stateful",
            "mock", "laya", "laya-fewshot",
            "kev",
            "openai", "openai-verbal", "openai-direct",
            "openai-decisions", "openai-decisions-rules",
            "bert", "jevos", "logreg", "gboost",
        ],
        help="Decision backend provider (default: jev).",
    )
    return parser


async def _run(args: argparse.Namespace) -> None:
    from jev import make_decision_backend

    from agent.watcher_agent.runner import WatcherAgentRunner

    backend = make_decision_backend(args.provider)
    runner = WatcherAgentRunner(decision_backend=backend)
    result = await runner.run(args.question)

    print_result(
        result,
        show_trajectory=args.show_trajectory,
        output_json=args.output_json,
    )


def main() -> None:
    run_sdk_cli("watcher-agent", _build_parser, _run)


if __name__ == "__main__":
    main()
