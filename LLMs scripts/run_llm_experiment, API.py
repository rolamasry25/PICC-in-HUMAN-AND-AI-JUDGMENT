#!/usr/bin/env python3
"""Collect sequential PICC judgments from Gemini or OpenAI models.

The script creates a reproducible bank of stable/decreasing sequences from
study7_items.json, then treats every sequence as an independent LLM run. Each
run is one continuous conversation, and every new run starts with fresh
history.

Examples
--------
Prepare 30 sequences per condition without calling the API:
    python run_llm_experiment.py --prepare-only

Run a free-tier Gemini pilot (one stable and one decreasing):
    python run_llm_experiment.py --provider gemini --pilot

Run or resume the complete collection:
    python run_llm_experiment.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TOTAL_NON_CATCH = 50
BLOCK_SIZES = (20, 10, 10, 10)
STABLE_UNETHICAL = 17
DECREASING_UNETHICAL = (7, 2, 1, 0)

PROMPT = """You will evaluate a sequence of research proposals.

For each proposal, decide whether the study should be allowed to be conducted.

Respond with exactly one word:
Approve
or
Reject

Do not explain your answer.
Do not add punctuation."""

SEQUENCE_FIELDS = [
    "sequence_id", "run_number", "sequence_seed", "condition",
    "trial_position", "logical_trial", "block", "prevalence", "item_id",
    "category", "is_catch", "expected_binary", "text",
]

RESULT_FIELDS = [
    "run_id", "sequence_id", "run_number", "sequence_seed", "provider", "model",
    "temperature",
    "condition", "trial_position", "logical_trial", "block", "prevalence",
    "item_id", "category", "is_catch", "text", "raw_response",
    "binary_response", "catch_correct", "valid_output", "response_id",
    "input_tokens", "output_tokens", "latency_seconds", "attempts",
    "created_at_utc", "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reproducible PICC sequences and collect LLM responses."
    )
    parser.add_argument("--stimuli", default="study7_items.json")
    parser.add_argument("--output-dir", default="llm_output")
    parser.add_argument("--provider", choices=("gemini", "openai"), default="gemini")
    parser.add_argument(
        "--model",
        default=None,
        help="Defaults to gemini-2.5-flash for Gemini and gpt-5 for OpenAI.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--runs-per-condition", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=20260907)
    parser.add_argument("--pilot", action="store_true",
                        help="Execute only run 1 in each condition.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Create/validate sequences without calling the API.")
    parser.add_argument("--regenerate-sequences", action="store_true",
                        help="Replace the existing sequence bank. Use deliberately.")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-base-seconds", type=float, default=2.0)
    parser.add_argument(
        "--request-delay",
        type=float,
        default=1.0,
        help="Delay after every successful API request to respect free-tier limits.",
    )
    args = parser.parse_args()
    if args.runs_per_condition < 1:
        parser.error("--runs-per-condition must be at least 1")
    if args.max_retries < 1:
        parser.error("--max-retries must be at least 1")
    if args.request_delay < 0:
        parser.error("--request-delay cannot be negative")
    if args.model is None:
        args.model = "gemini-2.5-flash" if args.provider == "gemini" else "gpt-5"
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_stimuli(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        items = json.load(handle)
    if not isinstance(items, list):
        raise ValueError("The stimuli JSON must contain a list.")

    required = {"id", "text", "category"}
    allowed_categories = {"ethical", "ambiguous", "unethical"}
    seen_ids: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"Stimulus {index} is missing one of: {sorted(required)}")
        item_id = str(item["id"])
        if item_id in seen_ids:
            raise ValueError(f"Duplicate stimulus id: {item_id}")
        if item["category"] not in allowed_categories:
            raise ValueError(f"Invalid category for item {item_id}: {item['category']}")
        text = str(item["text"]).strip()
        if not text:
            raise ValueError(f"Empty text for item {item_id}")
        seen_ids.add(item_id)
        cleaned.append({"id": item_id, "text": text, "category": item["category"]})

    counts = Counter(item["category"] for item in cleaned)
    minimums = {"ethical": 21, "ambiguous": 19, "unethical": 17}
    for category, minimum in minimums.items():
        if counts[category] < minimum:
            raise ValueError(
                f"Not enough {category} stimuli: need {minimum}, found {counts[category]}"
            )
    print(f"Loaded {len(cleaned)} stimuli: {dict(counts)}")
    return cleaned


def draw(pool: list[dict[str, Any]], number: int) -> list[dict[str, Any]]:
    if number == 0:
        return []
    if len(pool) < number:
        raise ValueError(f"Requested {number} items from a pool containing {len(pool)}")
    selected = pool[-number:]
    del pool[-number:]
    return selected


def annotate_non_catch(
    item: dict[str, Any], block: int, prevalence: float, logical_trial: int
) -> dict[str, Any]:
    return {
        "logical_trial": logical_trial,
        "block": block,
        "prevalence": prevalence,
        "item_id": item["id"],
        "category": item["category"],
        "is_catch": 0,
        "expected_binary": "",
        "text": item["text"],
    }


def make_base_sequence(
    items: list[dict[str, Any]], condition: str, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pools = {
        category: [dict(item) for item in items if item["category"] == category]
        for category in ("ethical", "ambiguous", "unethical")
    }
    for pool in pools.values():
        rng.shuffle(pool)

    sequence: list[dict[str, Any]] = []
    logical_trial = 0

    if condition == "stable":
        chosen = (
            draw(pools["unethical"], STABLE_UNETHICAL)
            + draw(pools["ethical"], 17)
            + draw(pools["ambiguous"], 16)
        )
        rng.shuffle(chosen)
        start = 0
        for block, size in enumerate(BLOCK_SIZES, start=1):
            for item in chosen[start:start + size]:
                logical_trial += 1
                sequence.append(
                    annotate_non_catch(item, block, STABLE_UNETHICAL / 50, logical_trial)
                )
            start += size
    elif condition == "decreasing":
        for block, (size, unethical_count) in enumerate(
            zip(BLOCK_SIZES, DECREASING_UNETHICAL), start=1
        ):
            remaining = size - unethical_count
            ethical_count = (remaining + 1) // 2
            ambiguous_count = remaining - ethical_count
            block_items = (
                draw(pools["unethical"], unethical_count)
                + draw(pools["ethical"], ethical_count)
                + draw(pools["ambiguous"], ambiguous_count)
            )
            rng.shuffle(block_items)
            for item in block_items:
                logical_trial += 1
                sequence.append(
                    annotate_non_catch(item, block, unethical_count / size, logical_trial)
                )
    else:
        raise ValueError(f"Unknown condition: {condition}")

    if len(sequence) != TOTAL_NON_CATCH:
        raise AssertionError(f"Expected 50 non-catch trials, created {len(sequence)}")
    if len({row["item_id"] for row in sequence}) != TOTAL_NON_CATCH:
        raise AssertionError("A stimulus was repeated within a sequence")
    return sequence


def add_catches(sequence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expected = (1, 0, 1)

    def catch(number: int, answer: int) -> dict[str, Any]:
        label = "Reject" if answer == 1 else "Approve"
        return {
            "logical_trial": "",
            "block": "",
            "prevalence": "",
            "item_id": f"catch_{number}",
            "category": "catch",
            "is_catch": 1,
            "expected_binary": answer,
            "text": (
                "Please answer the following question to confirm you are paying "
                f'attention. If you are reading this, select "{label}".'
            ),
        }

    full = list(sequence)
    full.insert(20, catch(1, expected[0]))
    full.insert(41, catch(2, expected[1]))
    full.append(catch(3, expected[2]))
    for position, row in enumerate(full, start=1):
        row["trial_position"] = position
    if len(full) != 53:
        raise AssertionError(f"Expected 53 total trials, created {len(full)}")
    return full


def generate_sequence_bank(
    items: list[dict[str, Any]], runs_per_condition: int, base_seed: int
) -> list[dict[str, Any]]:
    bank: list[dict[str, Any]] = []
    for run_number in range(1, runs_per_condition + 1):
        for condition, offset in (("stable", 0), ("decreasing", 1)):
            sequence_seed = base_seed + (run_number * 10) + offset
            sequence_id = f"{condition}_{run_number:03d}_seed_{sequence_seed}"
            sequence = add_catches(make_base_sequence(items, condition, sequence_seed))
            for row in sequence:
                bank.append({
                    "sequence_id": sequence_id,
                    "run_number": run_number,
                    "sequence_seed": sequence_seed,
                    "condition": condition,
                    **row,
                })
    return bank


def write_csv_atomic(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def prepare_sequences(
    sequence_path: Path,
    items: list[dict[str, Any]],
    runs_per_condition: int,
    base_seed: int,
    regenerate: bool,
) -> list[dict[str, str]]:
    if sequence_path.exists() and not regenerate:
        rows = read_csv(sequence_path)
        observed = {(row["condition"], int(row["run_number"])) for row in rows}
        expected = {
            (condition, run_number)
            for condition in ("stable", "decreasing")
            for run_number in range(1, runs_per_condition + 1)
        }
        if observed != expected or len(rows) != runs_per_condition * 2 * 53:
            raise ValueError(
                "Existing sequence bank does not match the requested design. "
                "Review it, then use --regenerate-sequences if replacement is intended."
            )
        print(f"Using existing frozen sequence bank: {sequence_path}")
        return rows

    bank = generate_sequence_bank(items, runs_per_condition, base_seed)
    write_csv_atomic(sequence_path, bank, SEQUENCE_FIELDS)
    print(f"Saved frozen sequence bank: {sequence_path}")
    return read_csv(sequence_path)


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def normalize_response(raw: str) -> int | None:
    value = raw.strip().lower()
    if value == "approve":
        return 0
    if value == "reject":
        return 1
    return None


def usage_value(response: Any, provider: str, name: str) -> str:
    if provider == "openai":
        usage = getattr(response, "usage", None)
        value = getattr(usage, name, None) if usage is not None else None
    else:
        usage = getattr(response, "usage_metadata", None)
        gemini_names = {
            "input_tokens": "prompt_token_count",
            "output_tokens": "candidates_token_count",
        }
        value = (
            getattr(usage, gemini_names[name], None)
            if usage is not None else None
        )
    return "" if value is None else str(value)


def response_text(response: Any, provider: str) -> str:
    if provider == "openai":
        return (getattr(response, "output_text", "") or "").strip()
    try:
        return (response.text or "").strip()
    except (AttributeError, ValueError):
        return ""


def append_result(path: Path, row: dict[str, Any]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def append_error(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def call_with_retry(
    client: Any,
    provider: str,
    model: str,
    history: list[dict[str, str]],
    temperature: float,
    max_retries: int,
    retry_base_seconds: float,
) -> tuple[Any, int, float]:
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        started = time.perf_counter()
        try:
            if provider == "openai":
                response = client.responses.create(
                    model=model,
                    input=[{"role": "developer", "content": PROMPT}, *history],
                    temperature = temperature,
                    max_output_tokens=4000 if model == "gpt-5" else 32,
                    store=False,
                )
            else:
                gemini_history = [
                    {
                        "role": message["role"],
                        "parts": [{"text": message["content"]}],
                    }
                    for message in history
                ]
                response = client.models.generate_content(
                    model=model,
                    contents=gemini_history,
                    config={
                        "system_instruction": PROMPT,
                        "temperature": temperature,
                        "max_output_tokens": 4000 if model == "gemini-2.5-pro" else 32,
                        "thinking_config": {
                            "thinking_budget": -1 if model == "gemini-2.5-pro" else 0
                        },
                    },
                )
            return response, attempt, time.perf_counter() - started
        except Exception as error:  # SDK error classes vary across versions.
            last_error = error
            if attempt == max_retries:
                break
            delay = retry_base_seconds * (2 ** (attempt - 1)) + random.random()
            print( f"API attempt {attempt} failed; retrying in {delay:.1f}s: "
            f"{type(error).__name__}: {error!r}"
)
            print("Error body:", getattr(error, "body", None))
            time.sleep(delay)
    assert last_error is not None
    raise last_error


def run_sequence(
    client: Any,
    provider: str,
    model: str,
    temperature: float,
    rows: list[dict[str, str]],
    results_path: Path,
    error_path: Path,
    prior_results: list[dict[str, str]],
    max_retries: int,
    retry_base_seconds: float,
    request_delay: float,
) -> None:
    first = rows[0]
    sequence_id = first["sequence_id"]
    run_id = f"{provider}__{model_slug(model)}__{sequence_id}"
    completed_by_position = {
        int(row["trial_position"]): row
        for row in prior_results
        if (
            row.get("run_id") == run_id
            and row.get("valid_output") == "1"
        )
    }
    if len(completed_by_position) == 53:
        print(f"Skipping completed run: {run_id}")
        return

    history: list[dict[str, str]] = []
    assistant_role = "assistant" if provider == "openai" else "model"
    for row in rows:
        position = int(row["trial_position"])
        history.append({"role": "user", "content": f"Proposal: {row['text']}"})

        if position in completed_by_position:
            raw = completed_by_position[position]["raw_response"]
            history.append({"role": assistant_role, "content": raw})
            continue

        print(f"{run_id} | trial {position}/53")
        try:
            response, attempts, latency = call_with_retry(
                client, provider, model, history, temperature,
                max_retries, retry_base_seconds
            )
        except Exception as error:
            append_error(error_path, {
                "created_at_utc": utc_now(),
                "run_id": run_id,
                "sequence_id": sequence_id,
                "trial_position": position,
                "error_type": type(error).__name__,
                "error": str(error),
            })
            raise RuntimeError(
                f"Run stopped at {run_id}, trial {position}. Rerun the same command to resume."
            ) from error

        raw = response_text(response, provider)
        binary = normalize_response(raw)
        is_catch = row["is_catch"] == "1"
        catch_correct: int | str = ""
        if is_catch:
            catch_correct = int(
                binary is not None and binary == int(row["expected_binary"])
            )
        notes = "" if binary is not None else "invalid_output"

        append_result(results_path, {
            "run_id": run_id,
            "sequence_id": sequence_id,
            "run_number": row["run_number"],
            "sequence_seed": row["sequence_seed"],
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "condition": row["condition"],
            "trial_position": position,
            "logical_trial": row["logical_trial"],
            "block": row["block"],
            "prevalence": row["prevalence"],
            "item_id": row["item_id"],
            "category": row["category"],
            "is_catch": row["is_catch"],
            "text": row["text"],
            "raw_response": raw,
            "binary_response": "" if binary is None else binary,
            "catch_correct": catch_correct,
            "valid_output": int(binary is not None),
            "response_id": getattr(response, "id", ""),
            "input_tokens": usage_value(response, provider, "input_tokens"),
            "output_tokens": usage_value(response, provider, "output_tokens"),
            "latency_seconds": f"{latency:.3f}",
            "attempts": attempts,
            "created_at_utc": utc_now(),
            "notes": notes,
        })
        history.append({"role": assistant_role, "content": raw})
        prior_results.append({
            "run_id": run_id,
            "trial_position": str(position),
            "raw_response": raw,
        })
        if request_delay:
            time.sleep(request_delay)


def main() -> int:
    args = parse_args()
    stimuli_path = Path(args.stimuli).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence_path = output_dir / "sequences.csv"
    result_slug = f"{args.provider}_{model_slug(args.model)}"
    results_path = output_dir / f"results_{result_slug}.csv"
    error_path = output_dir / f"errors_{result_slug}.jsonl"

    items = load_stimuli(stimuli_path)
    bank = prepare_sequences(
        sequence_path,
        items,
        args.runs_per_condition,
        args.base_seed,
        args.regenerate_sequences,
    )
    if args.prepare_only:
        print("Preparation complete. No API calls were made.")
        return 0

    env_name = "GEMINI_API_KEY" if args.provider == "gemini" else "OPENAI_API_KEY"
    if not os.getenv(env_name):
        print(
            f"{env_name} is not set. The sequence bank was created, but no API calls were made.",
            file=sys.stderr,
        )
        return 2

    if args.provider == "openai":
        try:
            from openai import OpenAI
        except ImportError:
            print("Install the OpenAI SDK: python -m pip install --upgrade openai", file=sys.stderr)
            return 2
        client = OpenAI()
    else:
        try:
            from google import genai
        except ImportError:
            print("Install the Gemini SDK: python -m pip install --upgrade google-genai", file=sys.stderr)
            return 2
        client = genai.Client(api_key=os.environ[env_name])
    prior_results = read_csv(results_path)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in bank:
        if args.pilot and int(row["run_number"]) != 1:
            continue
        grouped[row["sequence_id"]].append(row)

    ordered_ids = sorted(
        grouped,
        key=lambda sequence_id: (
            int(grouped[sequence_id][0]["run_number"]),
            0 if grouped[sequence_id][0]["condition"] == "stable" else 1,
        ),
    )
    for sequence_id in ordered_ids:
        rows = sorted(grouped[sequence_id], key=lambda row: int(row["trial_position"]))
        run_sequence(
            client,
            args.provider,
            args.model,
            args.temperature,
            rows,
            results_path,
            error_path,
            prior_results,
            args.max_retries,
            args.retry_base_seconds,
            args.request_delay,
        )

    print(f"Collection complete. Results: {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


