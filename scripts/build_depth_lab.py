#!/usr/bin/env python3
"""Generate or rebuild the Romeo and Juliet Depth Lab artifacts.

Inference is resumable: each raw pass is persisted before any public artifact
is derived. Use --rebuild-only to regenerate records, JSONL, HTML, and the
manifest without making model requests.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import textwrap
import time
from urllib.request import urlopen

import langextract as lx
from langextract import chunking
from langextract import tokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from depth_lab import (  # noqa: E402
    MILESTONES,
    TOTAL_PASSES,
    DepthRecord,
    merge_pass_records,
    records_from_langextract,
)


SOURCE_URL = "https://www.gutenberg.org/files/1513/1513-0.txt"
START_MARKER = "*** START OF THE PROJECT GUTENBERG EBOOK 1513 ***"
END_MARKER = "*** END OF THE PROJECT GUTENBERG EBOOK 1513 ***"
MODEL_ID = os.environ.get("MODEL_ID", "gemini-3.5-flash")
PASS_COUNT = TOTAL_PASSES
TEMPERATURE = 0.5
MAX_CHAR_BUFFER = 1_000
MAX_WORKERS = 20
BATCH_LENGTH = 20

PROMPT = textwrap.dedent(
    """\
    Extract characters, emotions, and relationships from the given text.

    Provide meaningful attributes for every entity to add context and depth.

    Important: Use exact text from the input for extraction_text. Do not paraphrase.
    Extract entities in order of appearance with no overlapping text spans.

    Note: In play scripts, speaker names appear in ALL-CAPS followed by a period."""
)

EXAMPLES = [
    lx.data.ExampleData(
        text=textwrap.dedent(
            """\
            ROMEO. But soft! What light through yonder window breaks?
            It is the east, and Juliet is the sun.
            JULIET. O Romeo, Romeo! Wherefore art thou Romeo?"""
        ),
        extractions=[
            lx.data.Extraction(
                extraction_class="character",
                extraction_text="ROMEO",
                attributes={"emotional_state": "wonder"},
            ),
            lx.data.Extraction(
                extraction_class="emotion",
                extraction_text="But soft!",
                attributes={"feeling": "gentle awe", "character": "Romeo"},
            ),
            lx.data.Extraction(
                extraction_class="relationship",
                extraction_text="Juliet is the sun",
                attributes={
                    "type": "metaphor",
                    "character_1": "Romeo",
                    "character_2": "Juliet",
                },
            ),
            lx.data.Extraction(
                extraction_class="character",
                extraction_text="JULIET",
                attributes={"emotional_state": "yearning"},
            ),
            lx.data.Extraction(
                extraction_class="emotion",
                extraction_text="Wherefore art thou Romeo?",
                attributes={"feeling": "longing question", "character": "Juliet"},
            ),
        ],
    )
]


def _normalize_gutenberg_source(downloaded: str) -> str:
    """Returns the bare public-domain work without Gutenberg trademark markers."""
    start = downloaded.find(START_MARKER)
    end = downloaded.find(END_MARKER, start)
    if start < 0 or end < 0:
        raise ValueError("Downloaded source is missing Gutenberg boundary markers.")
    stop = end + len(END_MARKER)
    if downloaded[stop : stop + 2] == "\r\n":
        stop += 2
    elif downloaded[stop : stop + 1] in {"\r", "\n"}:
        stop += 1
    marked_work = downloaded[start:stop]
    return _strip_gutenberg_markers(marked_work)


def _strip_gutenberg_markers(source: str) -> str:
    """Removes trademark text with spaces so existing extraction offsets stay valid."""
    return source.replace(START_MARKER, " " * len(START_MARKER)).replace(
        END_MARKER,
        " " * len(END_MARKER),
    )


def _download_source(path: Path) -> str:
    if path.exists():
        existing = path.read_text()
        if (
            START_MARKER not in existing
            and END_MARKER not in existing
            and "THE TRAGEDY OF ROMEO AND JULIET" in existing
        ):
            return existing
        print("Refreshing source to remove Project Gutenberg trademark markers")
    else:
        print(f"Downloading public-domain source from {SOURCE_URL}")
    with urlopen(SOURCE_URL, timeout=60) as response:
        source = _normalize_gutenberg_source(response.read().decode("utf-8-sig"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return source


def _raw_source_matches(source: str, raw_source: str) -> bool:
    """Allows raw passes made before Gutenberg markers were stripped."""
    if raw_source == source:
        return True
    sanitized_raw = _strip_gutenberg_markers(raw_source)
    return sanitized_raw == source or sanitized_raw.rstrip("\r\n") == source.rstrip(
        "\r\n"
    )


def _load_raw_pass(path: Path) -> lx.data.AnnotatedDocument:
    documents = list(
        lx.io.load_annotated_documents_jsonl(path, show_progress=False)
    )
    if len(documents) != 1:
        raise ValueError(f"{path} must contain exactly one annotated document.")
    return documents[0]


def _run_missing_passes(source: str, raw_dir: Path) -> None:
    api_key = os.environ.get("LANGEXTRACT_API_KEY")
    if not api_key:
        raise ValueError("LANGEXTRACT_API_KEY is required unless --rebuild-only is used.")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for pass_number in range(1, PASS_COUNT + 1):
        output_path = raw_dir / f"pass_{pass_number}.jsonl"
        if output_path.exists():
            print(f"Pass {pass_number}: reusing {output_path}")
            continue
        result = None
        for attempt in range(1, 5):
            print(
                f"Pass {pass_number}/{PASS_COUNT}: extracting full play "
                f"(attempt {attempt}/4)"
            )
            try:
                result = lx.extract(
                    text_or_documents=source,
                    prompt_description=PROMPT,
                    examples=EXAMPLES,
                    model_id=MODEL_ID,
                    api_key=api_key,
                    temperature=TEMPERATURE,
                    extraction_passes=1,
                    max_char_buffer=MAX_CHAR_BUFFER,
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
            except Exception as error:  # Preserve completed passes; retry provider spikes.
                if attempt == 4:
                    raise
                delay = min(20 * attempt, 45)
                print(
                    f"Pass {pass_number}: provider attempt {attempt} failed "
                    f"({type(error).__name__}); retrying in {delay}s"
                )
                time.sleep(delay)
        if result is None:
            raise RuntimeError(f"Pass {pass_number} produced no result.")
        temporary_path = output_path.with_suffix(".tmp.jsonl")
        lx.io.save_annotated_documents(
            [result],
            output_dir=temporary_path.parent,
            output_name=temporary_path.name,
            show_progress=False,
        )
        temporary_path.replace(output_path)
        print(f"Pass {pass_number}: raw result persisted")


def _to_langextract_document(
    source: str,
    records: list[DepthRecord],
) -> lx.data.AnnotatedDocument:
    extractions = [
        lx.data.Extraction(
            extraction_class=record.extraction_class,
            extraction_text=record.extraction_text,
            attributes=record.attributes,
            char_interval=lx.data.CharInterval(
                start_pos=record.start,
                end_pos=record.end,
            ),
            alignment_status=lx.data.AlignmentStatus.MATCH_EXACT,
        )
        for record in records
    ]
    return lx.data.AnnotatedDocument(
        document_id="romeo-and-juliet",
        text=source,
        extractions=extractions,
    )


def _write_snapshot(
    output_dir: Path,
    source: str,
    milestone: int,
    records: list[DepthRecord],
) -> dict[str, str]:
    records_path = output_dir / f"depth_pass_{milestone}.records.json"
    jsonl_path = output_dir / f"depth_pass_{milestone}.jsonl"
    html_path = output_dir / f"depth_pass_{milestone}.html"
    records_path.write_text(
        json.dumps(
            [asdict(record) for record in records],
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    document = _to_langextract_document(source, records)
    lx.io.save_annotated_documents(
        [document],
        output_dir=output_dir,
        output_name=jsonl_path.name,
        show_progress=False,
    )
    visualization = lx.visualize(jsonl_path)
    html_path.write_text(
        visualization.data if hasattr(visualization, "data") else str(visualization)
    )
    return {
        "records": records_path.name,
        "jsonl": jsonl_path.name,
        "html": html_path.name,
        "sha256": {
            "records": sha256(records_path.read_bytes()).hexdigest(),
            "jsonl": sha256(jsonl_path.read_bytes()).hexdigest(),
            "html": sha256(html_path.read_bytes()).hexdigest(),
        },
    }


def _chunk_count(source: str) -> int:
    chunks = chunking.ChunkIterator(
        text=source,
        max_char_buffer=MAX_CHAR_BUFFER,
        tokenizer_impl=tokenizer.RegexTokenizer(),
    )
    return sum(1 for _ in chunks)


def _parse_run_metadata(build_log: Path | None) -> tuple[list[int], int]:
    counts = [0] * PASS_COUNT
    if build_log is None or not build_log.exists():
        return counts, 0
    current_pass: int | None = None
    provider_retries = 0
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    for line in build_log.read_text(errors="replace").replace("\r", "\n").splitlines():
        clean = ansi.sub("", line)
        pass_match = re.search(r"Pass (\d+)/(\d+): extracting", clean)
        if pass_match:
            pass_number = int(pass_match.group(1))
            current_pass = pass_number if 1 <= pass_number <= PASS_COUNT else None
        if current_pass and "Skipping chunk: parse error" in clean:
            counts[current_pass - 1] += 1
        if "provider attempt" in clean and "retrying in" in clean:
            provider_retries += 1
        if "InferenceRuntimeError: Parallel inference error" in clean:
            provider_retries += 1
    return counts, provider_retries


def _build_public_artifacts(
    source: str,
    output_dir: Path,
    raw_dir: Path,
    build_log: Path | None = None,
) -> None:
    pass_records: list[list[DepthRecord]] = []
    cumulative_by_pass: list[list[DepthRecord]] = []
    for pass_number in range(1, PASS_COUNT + 1):
        document = _load_raw_pass(raw_dir / f"pass_{pass_number}.jsonl")
        if not _raw_source_matches(source, document.text):
            raise ValueError(f"Raw pass {pass_number} source does not match.")
        records = records_from_langextract(
            source,
            document.extractions or [],
            pass_number,
        )
        pass_records.append(records)
        cumulative_by_pass.append(merge_pass_records(pass_records))

    milestone_files = {
        str(milestone): _write_snapshot(
            output_dir,
            source,
            milestone,
            cumulative_by_pass[milestone - 1],
        )
        for milestone in MILESTONES
    }
    source_chunks = _chunk_count(source)
    parse_warnings, provider_retries = _parse_run_metadata(build_log)
    manifest = {
        "title": "Romeo and Juliet",
        "source_file": "romeo_and_juliet.txt",
        "source_url": SOURCE_URL,
        "source_sha256": sha256(source.encode()).hexdigest(),
        "model_id": MODEL_ID,
        "langextract_version": version("langextract"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts_by_pass": [len(records) for records in cumulative_by_pass],
        "milestones": milestone_files,
        "prompt": PROMPT,
        "settings": {
            "max_char_buffer": MAX_CHAR_BUFFER,
            "max_workers": MAX_WORKERS,
            "batch_length": BATCH_LENGTH,
            "temperature": TEMPERATURE,
            "extraction_passes": PASS_COUNT,
            "overlap_policy": "first-listed and first-pass wins",
        },
        "workload": {
            "source_characters": len(source),
            "source_words": len(source.split()),
            "source_chunks_per_pass": source_chunks,
            "total_chunk_passes": source_chunks * PASS_COUNT,
            "parse_warnings_by_pass": parse_warnings,
            "total_parse_warnings": sum(parse_warnings),
            "provider_retry_count": provider_retries,
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print("Counts by pass:", manifest["counts_by_pass"])
    print("Public artifacts rebuilt:", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "depth_lab",
    )
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Never call the model; rebuild from persisted raw passes.",
    )
    parser.add_argument(
        "--build-log",
        type=Path,
        help="Optional captured run log used to disclose parse-warning counts.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = _download_source(args.output_dir / "romeo_and_juliet.txt")
    raw_dir = args.output_dir / "raw"
    if not args.rebuild_only:
        _run_missing_passes(source, raw_dir)
    _build_public_artifacts(source, args.output_dir, raw_dir, args.build_log)


if __name__ == "__main__":
    main()
