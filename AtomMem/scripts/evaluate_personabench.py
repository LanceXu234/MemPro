"""Adapter that runs AtomMem on PersonaBench and emits PersonaBench-style logs.

The script keeps AtomMem's core pipeline unchanged. It adds a thin ingestion
layer that:

1. reads PersonaBench's private documents for each person;
2. converts them into AtomMem-compatible dialogue/fact inputs;
3. builds one AtomMem memory bank per person;
4. answers PersonaBench questions with AtomMem; and
5. saves results in the same JSON layout expected by PersonaBench's eval.py.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_PERSONABENCH_ROOT = WORKSPACE_ROOT / "benchmark" / "personabench"

sys.path.insert(0, str(REPO_ROOT))


@dataclass
class RawSegment:
    order: int
    dia_id: str
    segment_id: str
    session: str
    session_time: str
    speaker: str
    text: str
    source_type: str
    payload: Dict[str, Any]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_csv_arg(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower())
    cleaned = cleaned.strip("-")
    return cleaned or "person"


def import_atommem_components() -> Dict[str, Any]:
    saved_argv = sys.argv[:]
    try:
        sys.argv = [arg for arg in sys.argv if arg != "--dry-run"]
        from run_atommem_pipeline import AtomMemPipeline, FactExtractor, configure_runtime_paths  # noqa: WPS433
        import config  # noqa: WPS433
    finally:
        sys.argv = saved_argv

    return {
        "pipeline_cls": AtomMemPipeline,
        "fact_extractor_cls": FactExtractor,
        "configure_runtime_paths": configure_runtime_paths,
        "config": config,
    }


def parse_personabench_time(raw_time: str) -> datetime:
    return datetime.strptime(raw_time, "%Y/%b/%d/%I:%M %p")


def format_atommem_time(raw_time: str) -> str:
    dt = parse_personabench_time(raw_time)
    return dt.strftime("%I:%M %p on %d %B, %Y")


def flatten_conversation_segment(person: str, entry: Dict[str, Any]) -> str:
    target_name = str(entry.get("target_name") or entry.get("Target_name") or "another person")
    transcript = "\n".join(
        f"{turn.get('role', 'Unknown')}: {turn.get('content', '').strip()}"
        for turn in entry.get("conversation", [])
        if str(turn.get("content", "")).strip()
    )
    return (
        f"Private conversation involving {person} and {target_name}.\n"
        f"Transcript:\n{transcript}"
    ).strip()


def flatten_user_ai_segment(person: str, entry: Dict[str, Any]) -> str:
    transcript = "\n".join(
        f"{turn.get('role', 'Unknown')}: {turn.get('content', '').strip()}"
        for turn in entry.get("user_ai_interaction", [])
        if str(turn.get("content", "")).strip()
    )
    return (
        f"Private user-AI interaction for {person}.\n"
        f"Transcript:\n{transcript}"
    ).strip()


def flatten_purchase_segment(person: str, entry: Dict[str, Any]) -> str:
    lines = []
    for item in entry.get("purchase_history", []):
        title = str(item.get("title", "")).strip()
        brand = str(item.get("brand", "")).strip()
        categories = [str(cat).strip() for cat in item.get("categories", []) if str(cat).strip()]
        description = str(item.get("description", "")).strip()
        parts = [f"Title: {title}"] if title else []
        if brand:
            parts.append(f"Brand: {brand}")
        if categories:
            parts.append(f"Categories: {', '.join(categories)}")
        if description:
            parts.append(f"Description: {description}")
        if parts:
            lines.append("; ".join(parts))
    return (
        f"Private purchase history for {person}.\n"
        f"Entries:\n- " + "\n- ".join(lines)
    ).strip()


def iter_conversation_entries(conversation_data: Sequence[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    for entry in conversation_data:
        if "time" in entry and "conversation" in entry:
            yield entry
            continue
        for nested_entry in entry.get("Conversations", []):
            merged = dict(nested_entry)
            if "target_name" not in merged and entry.get("Target_name"):
                merged["target_name"] = entry["Target_name"]
            yield merged


def build_raw_segments(
    person: str,
    conversation_data: Sequence[Dict[str, Any]],
    user_ai_data: Sequence[Dict[str, Any]],
    purchase_data: Sequence[Dict[str, Any]],
) -> Tuple[List[RawSegment], Dict[str, str]]:
    staged: List[Tuple[datetime, str, str, str, str, str, Dict[str, Any]]] = []

    for entry in iter_conversation_entries(conversation_data):
        staged.append((
            parse_personabench_time(entry["time"]),
            str(entry["segment_id"]),
            str(entry.get("session", "conversation")),
            format_atommem_time(entry["time"]),
            person,
            "conversation_data",
            {
                "text": flatten_conversation_segment(person, entry),
                "entry": entry,
            },
        ))

    for entry in user_ai_data:
        staged.append((
            parse_personabench_time(entry["time"]),
            str(entry["segment_id"]),
            str(entry.get("session", "user_ai_interaction")),
            format_atommem_time(entry["time"]),
            person,
            "user_ai_interaction_data",
            {
                "text": flatten_user_ai_segment(person, entry),
                "entry": entry,
            },
        ))

    for entry in purchase_data:
        staged.append((
            parse_personabench_time(entry["time"]),
            str(entry["segment_id"]),
            str(entry.get("session", "purchase_history")),
            format_atommem_time(entry["time"]),
            person,
            "purchase_history_data",
            {
                "text": flatten_purchase_segment(person, entry),
                "entry": entry,
            },
        ))

    staged.sort(key=lambda item: (item[0], item[1]))

    segments: List[RawSegment] = []
    dia_id_to_segment_id: Dict[str, str] = {}
    for order, (_dt, segment_id, session, session_time, speaker, source_type, payload) in enumerate(staged, 1):
        dia_id = f"PB:{order}"
        segments.append(RawSegment(
            order=order,
            dia_id=dia_id,
            segment_id=segment_id,
            session=session,
            session_time=session_time,
            speaker=speaker,
            text=str(payload["text"]),
            source_type=source_type,
            payload=copy.deepcopy(payload),
        ))
        dia_id_to_segment_id[dia_id] = segment_id
    return segments, dia_id_to_segment_id


def build_purchase_facts(person: str, entry: Dict[str, Any], session_time: str) -> List[str]:
    purchased_on = session_time.split(" on ", 1)[-1]
    facts = []
    for item in entry.get("purchase_history", []):
        title = str(item.get("title", "")).strip()
        brand = str(item.get("brand", "")).strip()
        categories = [str(cat).strip() for cat in item.get("categories", []) if str(cat).strip()]
        description = str(item.get("description", "")).strip()
        if not title:
            continue
        fact = f'{person} purchased "{title}"'
        if brand:
            fact += f" from {brand}"
        fact += f" by {purchased_on}."
        if categories:
            fact += f" The item categories are {', '.join(categories)}."
        if description:
            fact += f" Description: {description}"
        facts.append(fact)
    return facts


def build_templated_dialogue_facts(person: str, segment: RawSegment) -> List[str]:
    entry = segment.payload["entry"]
    if segment.source_type == "conversation_data":
        turns = entry.get("conversation", [])
    elif segment.source_type == "user_ai_interaction_data":
        turns = entry.get("user_ai_interaction", [])
    else:
        return build_purchase_facts(person, entry, segment.session_time)

    facts = []
    for turn in turns:
        role = str(turn.get("role", "")).strip()
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        if role.lower() == "user":
            role = person
        if role.lower() == "assistant":
            role = "AI assistant"
        if role == person:
            facts.append(f'{person} said on {segment.session_time}: "{content}"')
        else:
            facts.append(f'In a conversation involving {person}, {role} said on {segment.session_time}: "{content}"')
    return facts


def extract_facts_for_segments(
    person: str,
    segments: Sequence[RawSegment],
    fact_mode: str,
    fact_extractor: Optional[Any],
) -> List[Dict[str, Any]]:
    results = []
    previous_dialogue = None
    for segment in segments:
        facts: List[str]
        if segment.source_type == "purchase_history_data":
            facts = build_purchase_facts(person, segment.payload["entry"], segment.session_time)
        elif fact_mode == "templated":
            facts = build_templated_dialogue_facts(person, segment)
        else:
            current_dialogue = {
                "dia_id": segment.dia_id,
                "speaker": segment.speaker,
                "text": segment.text,
            }
            facts = fact_extractor.extract_turn(
                current_dialogue=current_dialogue,
                previous_dialogue=previous_dialogue,
                session_time=segment.session_time,
            )
        results.append({
            "session": segment.session,
            "session_number": segment.order,
            "session_time": segment.session_time,
            "dia_id": segment.dia_id,
            "speaker": segment.speaker,
            "text": segment.text,
            "facts": facts,
            "segment_id": segment.segment_id,
            "source_type": segment.source_type,
        })
        previous_dialogue = {
            "dia_id": segment.dia_id,
            "speaker": segment.speaker,
            "text": segment.text,
        }
    return results


def save_converted_input(path: Path, person: str, community_id: str, noise: str, results: Sequence[Dict[str, Any]]) -> None:
    payload = {
        "metadata": {
            "person": person,
            "community_id": community_id,
            "noise": noise,
            "total_segments": len(results),
        },
        "results": list(results),
    }
    save_json(path, payload)


def question_with_person_context(person: str, question: str) -> str:
    return f"About {person}: {question}"


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    ordered = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def memory_ready(memory_root: Path, conversation_id: str) -> bool:
    facts_file = memory_root / f"facts_{conversation_id}.json"
    events_file = memory_root / f"events_{conversation_id}.json"
    profiles_file = memory_root / f"profiles_{conversation_id}.json"
    if not (facts_file.exists() and events_file.exists() and profiles_file.exists()):
        return False
    try:
        facts_data = load_json(facts_file)
    except json.JSONDecodeError:
        return False
    facts = facts_data.get("facts", []) if isinstance(facts_data, dict) else facts_data
    return isinstance(facts, list) and bool(facts)


def load_people_documents(community_path: Path, noise: str) -> Dict[str, Dict[str, Any]]:
    private_dir = community_path / "private_data" / f"noise_{noise}"
    conversation_lookup = {
        entry["Name"]: entry["Data"]
        for entry in load_json(private_dir / "conversation_data_all.json")
    }
    user_ai_lookup = {
        entry["Name"]: entry["Data"]
        for entry in load_json(private_dir / "user_ai_interaction_data_all.json")
    }
    purchase_lookup = {
        entry["Name"]: entry["Data"]
        for entry in load_json(private_dir / "purchase_history_data_all.json")
    }
    combined = {}
    for name in conversation_lookup:
        combined[name] = {
            "conversation_data": conversation_lookup[name],
            "user_ai_interaction_data": user_ai_lookup.get(name, []),
            "purchase_history_data": purchase_lookup.get(name, []),
        }
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AtomMem on PersonaBench with an adapter layer.")
    parser.add_argument(
        "--personabench-root",
        default=str(DEFAULT_PERSONABENCH_ROOT),
        help="Path to the PersonaBench repository root.",
    )
    parser.add_argument(
        "--data-dir",
        default="eval_data/eval_data_v1",
        help="PersonaBench dataset directory relative to --personabench-root or an absolute path.",
    )
    parser.add_argument(
        "--log-dir",
        default=str(REPO_ROOT / "runs" / "personabench_logs"),
        help="Root directory for PersonaBench-compatible result logs.",
    )
    parser.add_argument(
        "--test-community-ids",
        default="community_0,community_1",
        help="Comma-separated community ids.",
    )
    parser.add_argument(
        "--test-noises",
        default="0.0,0.3,0.5,0.7",
        help="Comma-separated PersonaBench noise levels.",
    )
    parser.add_argument("--num-people", type=int, default=3, help="Number of people per community to evaluate.")
    parser.add_argument("--num-chunks", type=int, default=5, help="Final top-k facts used for retrieval evaluation.")
    parser.add_argument(
        "--fact-mode",
        choices=["llm", "templated"],
        default="llm",
        help="How to create atomic facts from PersonaBench source documents.",
    )
    parser.add_argument("--disable-graph", action="store_true", help="Disable AtomMem graph reranking.")
    parser.add_argument("--reuse-memory", action="store_true", help="Reuse existing AtomMem memories when available.")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset paths and print planned work.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    personabench_root = Path(args.personabench_root).resolve()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (personabench_root / data_dir).resolve()
    dataset_name = data_dir.name
    synthetic_data_dir = data_dir / "synthetic_data"
    log_root = Path(args.log_dir).resolve()
    memory_root = log_root / "atommem_memory"
    result_dir = log_root / dataset_name / f"results_all_community_chunk_{args.num_chunks}"
    converted_input_root = memory_root / "converted_input"

    community_ids = parse_csv_arg(args.test_community_ids)
    noises = parse_csv_arg(args.test_noises)

    print("=" * 72)
    print("AtomMem PersonaBench Adapter")
    print("=" * 72)
    print(f"PersonaBench root:   {personabench_root}")
    print(f"Dataset directory:   {data_dir}")
    print(f"Communities:         {', '.join(community_ids)}")
    print(f"Noises:              {', '.join(noises)}")
    print(f"Result log dir:      {result_dir}")
    print(f"Memory dir:          {memory_root}")
    print(f"Fact mode:           {args.fact_mode}")
    print(f"Graph rerank:        {'disabled' if args.disable_graph else 'enabled'}")
    print()

    if not synthetic_data_dir.exists():
        raise FileNotFoundError(synthetic_data_dir)
    for community_id in community_ids:
        community_path = synthetic_data_dir / community_id
        if not community_path.exists():
            raise FileNotFoundError(community_path)

    if args.dry_run:
        for noise in noises:
            total_people = 0
            total_segments = 0
            total_questions = 0
            for community_id in community_ids:
                community_path = synthetic_data_dir / community_id
                eval_info_all = load_json(community_path / "eval_info" / "eval_info_all.json")
                docs_lookup = load_people_documents(community_path, noise)
                for eval_info_dict in eval_info_all[:args.num_people]:
                    person = eval_info_dict["Name"]
                    docs = docs_lookup[person]
                    segments, _mapping = build_raw_segments(
                        person,
                        docs["conversation_data"],
                        docs["user_ai_interaction_data"],
                        docs["purchase_history_data"],
                    )
                    total_people += 1
                    total_segments += len(segments)
                    total_questions += len(eval_info_dict["Eval_Info"]["qa"])
            print(
                f"[dry-run] noise={noise}: people={total_people}, segments={total_segments}, "
                f"questions={total_questions}"
            )
        return

    components = import_atommem_components()
    config = components["config"]
    model_name = config.LLM_MODEL
    retriever_name = "atommem_seed" if args.disable_graph else "atommem_graph"
    model_label = f"{model_name}+{retriever_name}"

    if args.fact_mode == "llm" and not config.FACT_EXTRACTOR_API_KEY:
        raise ValueError(
            "Fact mode 'llm' requires ATOMMEM_FACT_EXTRACTOR_API_KEY or ATOMMEM_API_KEY."
        )

    components["configure_runtime_paths"](str(memory_root))
    result_dir.mkdir(parents=True, exist_ok=True)
    converted_input_root.mkdir(parents=True, exist_ok=True)

    fact_extractor = components["fact_extractor_cls"]() if args.fact_mode == "llm" else None
    results_by_noise: Dict[str, List[Dict[str, Any]]] = {}

    for noise in noises:
        print(f"[noise={noise}]")
        community_results: List[Dict[str, Any]] = []
        for community_id in community_ids:
            community_path = synthetic_data_dir / community_id
            eval_info_all = load_json(community_path / "eval_info" / "eval_info_all.json")
            qa_gt_lookup = {
                entry["q_id"]: entry
                for entry in load_json(community_path / "eval_info" / f"qa_gt_context_all_noise_{noise}.json")
            }
            docs_lookup = load_people_documents(community_path, noise)

            for eval_info_dict in eval_info_all[:args.num_people]:
                person = eval_info_dict["Name"]
                docs = docs_lookup[person]
                eval_conv_id = f"pb-{community_id}-{noise.replace('.', 'p')}-{slugify(person)}"
                segments, dia_id_to_segment_id = build_raw_segments(
                    person,
                    docs["conversation_data"],
                    docs["user_ai_interaction_data"],
                    docs["purchase_history_data"],
                )

                pipeline = components["pipeline_cls"](
                    conversation_id=eval_conv_id,
                    output_dir=str(memory_root),
                    profile_top_k=config.PROFILE_TEMPORAL_TOP_K,
                    min_profile_llm_score=config.PROFILE_TEMPORAL_MIN_LLM_SCORE,
                    enable_graph=not args.disable_graph,
                    final_top_k=args.num_chunks,
                )

                if not (args.reuse_memory and memory_ready(memory_root, eval_conv_id)):
                    print(f"  [{community_id}] building memory for {person}")
                    dialogue_results = extract_facts_for_segments(
                        person=person,
                        segments=segments,
                        fact_mode=args.fact_mode,
                        fact_extractor=fact_extractor,
                    )
                    save_converted_input(
                        converted_input_root / f"{eval_conv_id}.json",
                        person,
                        community_id,
                        noise,
                        dialogue_results,
                    )
                    pipeline.process_all_facts(dialogue_results)
                else:
                    print(f"  [{community_id}] reusing memory for {person}")
                    pipeline.save_memory_snapshot()

                for qa in eval_info_dict["Eval_Info"]["qa"]:
                    question = str(qa.get("question", "")).strip()
                    adapted_question = question_with_person_context(person, question)
                    response = pipeline.query_responder.answer_query(adapted_question)
                    retrieved_segment_ids = unique_preserve_order(
                        dia_id_to_segment_id.get(str(fact.get("dia_id", "")), "")
                        for fact in response.get("retrieved_facts", [])
                        if isinstance(fact, dict)
                    )[:args.num_chunks]
                    community_results.append({
                        "q_id": qa["q_id"],
                        "question": question,
                        "answer": qa.get("answer"),
                        "prediction": response.get("answer", ""),
                        "type": qa.get("type"),
                        "difficulty": qa.get("difficulty"),
                        "retrieved_segment_ids": retrieved_segment_ids,
                        "ground_truth_segment_ids": qa_gt_lookup[qa["q_id"]]["segment_id"],
                        "community_id": community_id,
                        "person": person,
                    })

        results_payload = [{
            "Model": model_label,
            "Results": community_results,
        }]
        save_json(result_dir / f"result_noise_{noise}.json", results_payload)
        results_by_noise[noise] = community_results
        print(f"  saved {len(community_results)} QA results to result_noise_{noise}.json")

    summary_path = result_dir / "adapter_summary.json"
    save_json(summary_path, {
        "model_label": model_label,
        "fact_mode": args.fact_mode,
        "graph_enabled": not args.disable_graph,
        "noises": {noise: len(results) for noise, results in results_by_noise.items()},
    })
    print()
    print(f"Results directory: {result_dir}")
    print(f"Summary:           {summary_path}")


if __name__ == "__main__":
    main()
