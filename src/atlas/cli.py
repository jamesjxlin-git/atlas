"""The same discovery, reading, and evaluation services used by the web app."""

import argparse
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from .config import AtlasConfig, config_from_env
from .generation import GenerationError, credentials_hint
from .metadata import MetadataClient, MetadataError

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Atlas end-to-end research assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    discover = commands.add_parser("discover", help="Shortlist scholarly papers from public metadata")
    discover.add_argument("topic")
    discover.add_argument("--count", type=int, default=5)
    discover.add_argument("--preference", choices=["balanced", "foundational", "recent"], default="balanced")
    discover.add_argument("--since-year", type=int)
    discover.add_argument("--open-access", action="store_true")
    ask = commands.add_parser("ask", help="Ask a question about uploaded/local documents")
    ask.add_argument("question")
    ask.add_argument("--documents", type=Path, required=True)
    ask.add_argument("--retrieve-only", action="store_true")
    ask.add_argument("--graph", action="store_true",
                     help="Run through the LangGraph version of the pipeline (requirements-graph.txt)")
    overview = commands.add_parser("overview", help="Generate four cited overview sections")
    overview.add_argument("--documents", type=Path, required=True)
    evaluation = commands.add_parser("evaluate", help="Evaluate retrieval; generation is opt-in")
    evaluation.add_argument("--documents", type=Path)
    evaluation.add_argument("--cases", type=Path)
    evaluation.add_argument("--generate", action="store_true")
    evaluation.add_argument("--ragas", action="store_true",
                            help="Score faithfulness and answer relevancy with RAGAS (implies --generate; paid judge calls)")
    evaluation.add_argument("--judge-model", default=None,
                            help="RAGAS judge model (default ATLAS_JUDGE_MODEL, else a model from the other provider)")
    evaluation.add_argument("--limit", type=int, help="Evaluate only the first N cases (smoke runs)")
    evaluation.add_argument("--split", choices=["dev", "test"],
                            help="Only cases with this split label (tune on dev, report test)")
    compare = commands.add_parser("compare", help="Compare saved `evaluate --output` reports side by side")
    compare.add_argument("reports", nargs="+", type=Path)
    experiment = commands.add_parser(
        "experiment", help="Run the eval cases as a LangSmith experiment (needs LANGSMITH_API_KEY)")
    experiment.add_argument("--documents", type=Path, default=ROOT / "data/pubmedqa/corpus")
    experiment.add_argument("--cases", type=Path, default=ROOT / "data/pubmedqa/cases.json")
    experiment.add_argument("--split", choices=["dev", "test"], default="dev")
    experiment.add_argument("--limit", type=int)
    experiment.add_argument("--dataset", default=None,
                            help="LangSmith dataset name (default atlas-pubmedqa-<split>)")
    experiment.add_argument("--prefix", default=None,
                            help="Experiment name prefix (default: the generation model)")
    for command in [discover, ask, overview, evaluation]:
        command.add_argument("--output", type=Path, help="Export JSON with provenance and evidence")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=False)
    if args.command == "compare":
        from .experiments import compare_reports, format_comparison, load_report
        reports = {path.stem: load_report(path) for path in args.reports}
        print(format_comparison(compare_reports(reports)))
        return 0
    if args.command == "evaluate" and args.ragas:
        args.generate = True
    requires_key = args.command in {"overview", "experiment"} or (args.command == "ask" and not args.retrieve_only) or (
        args.command == "evaluate" and args.generate
    )
    if requires_key:
        env_config = config_from_env()
        hint = credentials_hint(env_config.generation_model, env_config.generation_provider or None)
        if hint:
            parser.error(hint + " Discovery and retrieval need no key.")
    if args.command == "experiment" and not os.getenv("LANGSMITH_API_KEY"):
        parser.error("Set LANGSMITH_API_KEY (and LANGSMITH_TRACING=true) to run LangSmith experiments.")
    if args.command == "evaluate" and bool(args.documents) != bool(args.cases):
        parser.error("Supply both --documents and --cases, or neither for the graded synthetic demo.")
    from .reranking import Reranker
    if args.command == "discover":
        from .discovery import PaperDiscovery
        metadata = MetadataClient(cache_dir=ROOT / ".cache/metadata",
                                  openalex_key=os.getenv("OPENALEX_API_KEY") or None,
                                  contact_email=os.getenv("CROSSREF_CONTACT_EMAIL") or None)
        try:
            payload = PaperDiscovery(metadata, Reranker()).recommend(
                args.topic, count=args.count, preference=args.preference,
                since_year=args.since_year, open_access=args.open_access
            )
        finally:
            metadata.close()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        from .pipeline import Atlas
        from .evaluation import evaluate, load_cases
        config = config_from_env()
        # Local reading indexes are session-scoped; only model weights and public metadata are cached.
        atlas = Atlas(config)
        atlas.index_path(args.documents or ROOT / "data/graded_demo")
        if args.command == "experiment":
            from .experiments import run_langsmith_experiment
            cases = [case for case in load_cases(args.cases) if case.get("split") == args.split]
            if args.limit:
                cases = cases[:args.limit]
            results = run_langsmith_experiment(
                atlas, cases, dataset_name=args.dataset or (f"atlas-pubmedqa-{args.split}"
                                                 + (f"-first{args.limit}" if args.limit else "")),
                experiment_prefix=args.prefix or config.generation_model)
            print(f"Experiment: {getattr(results, 'experiment_name', results)}")
            return 0
        if args.command == "ask":
            if args.retrieve_only:
                result = atlas.search(args.question)
            elif args.graph:
                from .graph import ask_with_graph
                result = ask_with_graph(atlas, args.question)
            else:
                result = atlas.ask(args.question)
            from .demo import show_answer
            show_answer(result)
            payload = result.to_dict()
        elif args.command == "overview":
            from .overview import build_overview
            payload = build_overview(atlas)
            for section in payload["sections"]:
                print(section["heading"] + "\n" + section["result"]["generation"]["answer"] + "\n")
        else:
            cases = load_cases(args.cases or ROOT / "data/evaluation/graded_cases.json")
            if args.split:
                cases = [case for case in cases if case.get("split") == args.split]
                if not cases:
                    parser.error(f"No cases have split={args.split}.")
            if args.limit:
                cases = cases[:args.limit]
            payload = evaluate(atlas, cases, generate=args.generate)
            if args.ragas:
                from .faithfulness import score_report
                from .generation import provider_for
                # Default to a judge from the other provider to limit self-preference.
                default_judge = ("gpt-5-mini" if provider_for(config.generation_model,
                                 config.generation_provider or None) == "anthropic"
                                 else "claude-sonnet-5-5")
                score_report(payload, judge_model=args.judge_model or os.getenv("ATLAS_JUDGE_MODEL")
                             or default_judge)
            print(json.dumps(payload["summary"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (GenerationError, MetadataError, ValueError, OSError, RuntimeError) as error:
        print(f"Atlas: {error}", file=sys.stderr)
        sys.exit(1)
