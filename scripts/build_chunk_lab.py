#!/usr/bin/env python3
"""Generate the controlled Romeo and Juliet chunk-size experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import langextract as lx
from langextract import chunking
from langextract import tokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from chunk_lab import (  # noqa: E402
    BUFFER_SIZES,
    RUNS_PER_SIZE,
    ChunkRecord,
    _merge_records,
)
from depth_lab import records_from_langextract  # noqa: E402
from scripts.build_depth_lab import (  # noqa: E402
    BATCH_LENGTH,
    EXAMPLES,
    MAX_WORKERS,
    MODEL_ID,
    PROMPT,
    SOURCE_URL,
    TEMPERATURE,
    _download_source,
    _load_raw_pass,
    _raw_source_matches,
)


EXTRACTION_PASSES = 1
EXCERPT_ANCHOR = "But soft, what light through yonder window breaks?"
EXCERPT_BEFORE = 1_200
EXCERPT_AFTER = 4_500


def _raw_run_path(
    raw_dir: Path,
    buffer_size: int,
    run_number: int,
) -> Path:
    return raw_dir / f"buffer_{buffer_size}_run_{run_number}.jsonl"


def _meta_path(raw_path: Path) -> Path:
    return raw_path.with_suffix(".meta.json")


def _run_missing_experiments(source: str, raw_dir: Path) -> None:
    api_key = os.environ.get("LANGEXTRACT_API_KEY")
    if not api_key:
        raise ValueError("LANGEXTRACT_API_KEY is required unless --rebuild-only is used.")
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Interleave window sizes so provider conditions over time are less likely
    # to favor every repeat of one setting.
    for run_number in range(1, RUNS_PER_SIZE + 1):
        for buffer_size in BUFFER_SIZES:
            output_path = _raw_run_path(raw_dir, buffer_size, run_number)
            metadata_path = _meta_path(output_path)
            if output_path.exists() and metadata_path.exists():
                print(
                    f"Chunk {buffer_size} run {run_number}: reusing "
                    f"{output_path}"
                )
                continue
            result = None
            started_at = time.monotonic()
            for attempt in range(1, 5):
                print(
                    f"Chunk {buffer_size} run {run_number}/{RUNS_PER_SIZE}: "
                    f"extracting full play (attempt {attempt}/4)"
                )
                try:
                    result = lx.extract(
                        text_or_documents=source,
                        prompt_description=PROMPT,
                        examples=EXAMPLES,
                        model_id=MODEL_ID,
                        api_key=api_key,
                        temperature=TEMPERATURE,
                        extraction_passes=EXTRACTION_PASSES,
                        max_char_buffer=buffer_size,
                        max_workers=MAX_WORKERS,
                        batch_length=BATCH_LENGTH,
                        language_model_params={
                            "max_retries": 8,
                            "retry_delay": 2,
                            "max_retry_delay": 30,
                        },
                        show_progress=True,
                    )
                    break
                except Exception as error:  # Preserve completed runs.
                    if attempt == 4:
                        raise
                    delay = min(20 * attempt, 45)
                    print(
                        f"Chunk {buffer_size} run {run_number}: provider attempt "
                        f"{attempt} failed ({type(error).__name__}); retrying in "
                        f"{delay}s"
                    )
                    time.sleep(delay)
            if result is None:
                raise RuntimeError(
                    f"Chunk {buffer_size} run {run_number} produced no result."
                )
            temporary_path = output_path.with_suffix(".tmp.jsonl")
            lx.io.save_annotated_documents(
                [result],
                output_dir=temporary_path.parent,
                output_name=temporary_path.name,
                show_progress=False,
            )
            temporary_path.replace(output_path)
            metadata_path.write_text(
                json.dumps(
                    {"duration_seconds": time.monotonic() - started_at},
                    indent=2,
                )
                + "\n"
            )
            print(
                f"Chunk {buffer_size} run {run_number}: raw result persisted"
            )


def _chunk_count(source: str, buffer_size: int) -> int:
    chunks = chunking.ChunkIterator(
        text=source,
        max_char_buffer=buffer_size,
        tokenizer_impl=tokenizer.RegexTokenizer(),
    )
    return sum(1 for _ in chunks)


def _public_record(record: Any) -> dict[str, Any]:
    return {
        "extraction_class": record.extraction_class,
        "extraction_text": record.extraction_text,
        "attributes": record.attributes,
        "start": record.start,
        "end": record.end,
    }


def _as_chunk_record(record: Any) -> ChunkRecord:
    return ChunkRecord(
        extraction_class=record.extraction_class,
        extraction_text=record.extraction_text,
        attributes=record.attributes,
        start=record.start,
        end=record.end,
    )


def _parse_run_metadata(
    build_log: Path | None,
) -> tuple[dict[tuple[int, int], int], int]:
    warnings = {
        (buffer_size, run_number): 0
        for buffer_size in BUFFER_SIZES
        for run_number in range(1, RUNS_PER_SIZE + 1)
    }
    if build_log is None or not build_log.exists():
        return warnings, 0
    current_run: tuple[int, int] | None = None
    provider_retries = 0
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    for line in build_log.read_text(errors="replace").replace("\r", "\n").splitlines():
        clean = ansi.sub("", line)
        run_match = re.search(
            rf"Chunk (\d+) run (\d+)/{RUNS_PER_SIZE}: extracting",
            clean,
        )
        if run_match:
            candidate = (int(run_match.group(1)), int(run_match.group(2)))
            current_run = candidate if candidate in warnings else None
        if current_run and "Skipping chunk: parse error" in clean:
            warnings[current_run] += 1
        if "provider attempt" in clean and "retrying in" in clean:
            provider_retries += 1
        if "InferenceRuntimeError: Parallel inference error" in clean:
            provider_retries += 1
    return warnings, provider_retries


def _build_public_artifacts(
    source: str,
    output_dir: Path,
    raw_dir: Path,
    build_log: Path | None,
) -> None:
    variant_payloads: dict[str, dict[str, Any]] = {}
    union_keys_by_buffer: dict[int, set[tuple[int, int, str, str]]] = {}
    parse_warnings, provider_retries = _parse_run_metadata(build_log)

    for buffer_size in BUFFER_SIZES:
        runs = []
        run_counts = []
        durations = []
        run_record_groups: list[list[ChunkRecord]] = []
        for run_number in range(1, RUNS_PER_SIZE + 1):
            raw_path = _raw_run_path(raw_dir, buffer_size, run_number)
            document = _load_raw_pass(raw_path)
            if not _raw_source_matches(source, document.text):
                raise ValueError(
                    f"Chunk {buffer_size} run {run_number} source does not match."
                )
            depth_records = records_from_langextract(
                source,
                document.extractions or [],
                discovery_pass=1,
            )
            chunk_records = [_as_chunk_record(record) for record in depth_records]
            run_record_groups.append(chunk_records)
            run_counts.append(len(chunk_records))
            metadata = json.loads(_meta_path(raw_path).read_text())
            duration = float(metadata["duration_seconds"])
            durations.append(duration)
            records_path = (
                output_dir
                / f"buffer_{buffer_size}_run_{run_number}.records.json"
            )
            records_path.write_text(
                json.dumps(
                    [_public_record(record) for record in chunk_records],
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            runs.append(
                {
                    "run": run_number,
                    "records": records_path.name,
                    "sha256": sha256(records_path.read_bytes()).hexdigest(),
                    "count": len(chunk_records),
                    "duration_seconds": duration,
                    "parse_warnings": parse_warnings[(buffer_size, run_number)],
                }
            )

        union_records = _merge_records(run_record_groups)
        union_keys = {record.identity for record in union_records}
        union_keys_by_buffer[buffer_size] = union_keys
        chunks_per_run = _chunk_count(source, buffer_size)
        variant_payloads[str(buffer_size)] = {
            "chunks_per_run": chunks_per_run,
            "total_chunk_calls": chunks_per_run * RUNS_PER_SIZE,
            "run_counts": run_counts,
            "mean_count": sum(run_counts) / RUNS_PER_SIZE,
            "min_count": min(run_counts),
            "max_count": max(run_counts),
            "mean_duration_seconds": sum(durations) / RUNS_PER_SIZE,
            "union_count": len(union_records),
            "unique_to_buffer_count": 0,
            "runs": runs,
        }

    for buffer_size, union_keys in union_keys_by_buffer.items():
        other_keys = set().union(
            *(
                keys
                for other_size, keys in union_keys_by_buffer.items()
                if other_size != buffer_size
            )
        )
        variant_payloads[str(buffer_size)]["unique_to_buffer_count"] = len(
            union_keys - other_keys
        )

    anchor_position = source.index(EXCERPT_ANCHOR)
    manifest = {
        "title": "Romeo and Juliet",
        "source_file": "romeo_and_juliet.txt",
        "source_url": SOURCE_URL,
        "source_sha256": sha256(source.encode()).hexdigest(),
        "model_id": MODEL_ID,
        "langextract_version": version("langextract"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt": PROMPT,
        "settings": {
            "temperature": TEMPERATURE,
            "extraction_passes": EXTRACTION_PASSES,
            "runs_per_size": RUNS_PER_SIZE,
            "max_char_buffers": list(BUFFER_SIZES),
            "run_order": "interleaved_by_repeat",
            "collection_protocol": "fresh_interleaved_matrix",
            "max_workers": MAX_WORKERS,
            "batch_length": BATCH_LENGTH,
        },
        "excerpt": {
            "start": max(0, anchor_position - EXCERPT_BEFORE),
            "end": min(len(source), anchor_position + EXCERPT_AFTER),
            "anchor": EXCERPT_ANCHOR,
        },
        "workload": {
            "source_characters": len(source),
            "source_words": len(source.split()),
            "total_parse_warnings": sum(parse_warnings.values()),
            "provider_retry_count": provider_retries,
        },
        "variants": variant_payloads,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        "Run counts by buffer:",
        {
            buffer_size: variant_payloads[str(buffer_size)]["run_counts"]
            for buffer_size in BUFFER_SIZES
        },
    )
    print("Public artifacts rebuilt:", output_dir)


def _load_or_copy_source(output_dir: Path) -> str:
    destination = output_dir / "romeo_and_juliet.txt"
    depth_source = REPO_ROOT / "data" / "depth_lab" / "romeo_and_juliet.txt"
    if not destination.exists() and depth_source.is_file():
        destination.write_text(depth_source.read_text())
    return _download_source(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "chunk_lab",
    )
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Never call the model; rebuild from persisted raw runs.",
    )
    parser.add_argument(
        "--build-log",
        type=Path,
        help="Optional captured log used to disclose warning and retry counts.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help=(
            "Raw-run directory. Use a new directory for every clean "
            "interleaved campaign so historical runs cannot be mixed."
        ),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = _load_or_copy_source(args.output_dir)
    raw_dir = args.raw_dir
    if not args.rebuild_only:
        _run_missing_experiments(source, raw_dir)
    _build_public_artifacts(source, args.output_dir, raw_dir, args.build_log)


if __name__ == "__main__":
    main()
