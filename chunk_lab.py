"""Validated, presentation-only support for the Romeo and Juliet Chunk Lab."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from depth_lab import build_grounded_reader_shell


BUFFER_SIZES = (200, 500, 1000, 3000)
RUNS_PER_SIZE = 3
DEFAULT_CHUNK_ROOT = Path(__file__).with_name("data") / "chunk_lab"
CLASS_TONES = {
    "character": 0,
    "emotion": 1,
    "relationship": 2,
}


@dataclass(frozen=True)
class ChunkRecord:
    """One exact source-grounded extraction from a chunk-size run."""

    extraction_class: str
    extraction_text: str
    attributes: dict[str, Any]
    start: int
    end: int
    run_count: int = 1

    @property
    def identity(self) -> tuple[int, int, str, str]:
        return (
            self.start,
            self.end,
            self.extraction_class,
            self.extraction_text,
        )


@dataclass(frozen=True)
class ChunkVariant:
    """Validated results for one maximum chunk size."""

    max_char_buffer: int
    chunks_per_run: int
    total_chunk_calls: int
    run_counts: tuple[int, ...]
    run_durations: tuple[float, ...]
    mean_count: float
    min_count: int
    max_count: int
    mean_duration_seconds: float
    union_count: int
    unique_to_buffer_count: int
    union_records: tuple[ChunkRecord, ...]
    excerpt_records: tuple[ChunkRecord, ...]


@dataclass(frozen=True)
class ChunkLab:
    """All immutable artifacts required to render the Chunk Lab."""

    root: Path
    title: str
    source: str
    model_id: str
    generated_at: str
    prompt: str
    settings: dict[str, Any]
    workload: dict[str, Any]
    excerpt_start: int
    excerpt_end: int
    variants: dict[int, ChunkVariant]
    langextract_version: str = "unknown"

    def variant(self, max_char_buffer: int) -> ChunkVariant:
        if max_char_buffer not in self.variants:
            raise ValueError(
                f"Unsupported Chunk Lab buffer size: {max_char_buffer}."
            )
        return self.variants[max_char_buffer]


def _required_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Chunk Lab manifest field {name!r} must be an object.")
    return value


def _record_from_dict(item: Any, source: str) -> ChunkRecord:
    if not isinstance(item, Mapping):
        raise ValueError("Chunk Lab run contains a non-object record.")
    try:
        attributes = item.get("attributes") or {}
        if not isinstance(attributes, Mapping):
            raise TypeError
        record = ChunkRecord(
            extraction_class=str(item["extraction_class"]),
            extraction_text=str(item["extraction_text"]),
            attributes=dict(attributes),
            start=int(item["start"]),
            end=int(item["end"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Chunk Lab run contains an invalid record.") from error
    if (
        record.start < 0
        or record.end <= record.start
        or record.end > len(source)
        or source[record.start : record.end] != record.extraction_text
    ):
        raise ValueError("Chunk Lab record does not match its exact source span.")
    return record


def _merge_records(
    record_groups: Iterable[Iterable[ChunkRecord]],
) -> list[ChunkRecord]:
    merged: list[ChunkRecord] = []
    starts: list[int] = []
    ends: list[int] = []
    for records in record_groups:
        for record in records:
            if record.start < 0 or record.end <= record.start:
                continue
            index = bisect_left(starts, record.start)
            if index > 0 and ends[index - 1] > record.start:
                continue
            if index < len(starts) and starts[index] < record.end:
                continue
            starts.insert(index, record.start)
            ends.insert(index, record.end)
            merged.insert(index, record)
    return merged


def load_chunk_lab(root: Path | str = DEFAULT_CHUNK_ROOT) -> ChunkLab:
    """Loads and integrity-checks the controlled chunk-size experiment."""
    root = Path(root)
    try:
        manifest = json.loads((root / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Chunk Lab manifest is unavailable or invalid.") from error
    if not isinstance(manifest, Mapping):
        raise ValueError("Chunk Lab manifest must be a JSON object.")

    try:
        source = (root / str(manifest["source_file"])).read_text()
    except (KeyError, OSError) as error:
        raise ValueError("Chunk Lab source text is unavailable.") from error
    if sha256(source.encode()).hexdigest() != manifest.get("source_sha256"):
        raise ValueError("Chunk Lab source checksum does not match the manifest.")

    settings = dict(_required_mapping(manifest.get("settings"), "settings"))
    if (
        settings.get("extraction_passes") != 1
        or settings.get("runs_per_size") != RUNS_PER_SIZE
        or tuple(settings.get("max_char_buffers", ())) != BUFFER_SIZES
        or settings.get("run_order") != "interleaved_by_repeat"
        or settings.get("collection_protocol") != "fresh_interleaved_matrix"
    ):
        raise ValueError("Chunk Lab settings do not describe the controlled design.")

    excerpt = _required_mapping(manifest.get("excerpt"), "excerpt")
    try:
        excerpt_start = int(excerpt["start"])
        excerpt_end = int(excerpt["end"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Chunk Lab excerpt bounds are invalid.") from error
    if (
        excerpt_start < 0
        or excerpt_end <= excerpt_start
        or excerpt_end > len(source)
    ):
        raise ValueError("Chunk Lab excerpt bounds are outside the source.")

    raw_variants = _required_mapping(manifest.get("variants"), "variants")
    loaded: dict[int, tuple[ChunkVariant, set[tuple[int, int, str, str]]]] = {}
    for buffer_size in BUFFER_SIZES:
        raw_variant = _required_mapping(
            raw_variants.get(str(buffer_size)),
            f"variant {buffer_size}",
        )
        raw_runs = raw_variant.get("runs")
        if not isinstance(raw_runs, list) or len(raw_runs) != RUNS_PER_SIZE:
            raise ValueError(
                f"Chunk Lab variant {buffer_size} must contain three runs."
            )
        run_records: list[list[ChunkRecord]] = []
        run_counts: list[int] = []
        durations: list[float] = []
        seen_runs: set[int] = set()
        for raw_run in raw_runs:
            run = _required_mapping(raw_run, f"variant {buffer_size} run")
            try:
                run_number = int(run["run"])
                records_path = root / str(run["records"])
                expected_checksum = str(run["sha256"])
                raw_records = json.loads(records_path.read_text())
                duration = float(run["duration_seconds"])
                expected_count = int(run["count"])
            except (
                KeyError,
                OSError,
                TypeError,
                ValueError,
                json.JSONDecodeError,
            ) as error:
                raise ValueError(
                    f"Chunk Lab variant {buffer_size} run is invalid."
                ) from error
            if (
                run_number not in range(1, RUNS_PER_SIZE + 1)
                or run_number in seen_runs
                or duration < 0
                or sha256(records_path.read_bytes()).hexdigest()
                != expected_checksum
            ):
                raise ValueError(
                    f"Chunk Lab variant {buffer_size} run checksum or metadata "
                    "is invalid."
                )
            if not isinstance(raw_records, list):
                raise ValueError("Chunk Lab run records must be a JSON array.")
            records = [_record_from_dict(item, source) for item in raw_records]
            if len(_merge_records([records])) != len(records):
                raise ValueError("Chunk Lab run contains overlapping records.")
            if len(records) != expected_count:
                raise ValueError("Chunk Lab run count contradicts its records.")
            seen_runs.add(run_number)
            run_records.append(records)
            run_counts.append(len(records))
            durations.append(duration)

        try:
            expected_counts = tuple(
                int(count) for count in raw_variant["run_counts"]
            )
            chunks_per_run = int(raw_variant["chunks_per_run"])
            total_chunk_calls = int(raw_variant["total_chunk_calls"])
            expected_min = int(raw_variant["min_count"])
            expected_max = int(raw_variant["max_count"])
            expected_mean = float(raw_variant["mean_count"])
            expected_duration = float(raw_variant["mean_duration_seconds"])
            expected_union = int(raw_variant["union_count"])
            unique_to_buffer_count = int(
                raw_variant["unique_to_buffer_count"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Chunk Lab variant {buffer_size} summary is invalid."
            ) from error
        if tuple(run_counts) != expected_counts:
            raise ValueError(
                f"Chunk Lab variant {buffer_size} run counts are inconsistent."
            )
        mean_count = sum(run_counts) / RUNS_PER_SIZE
        mean_duration = sum(durations) / RUNS_PER_SIZE
        union_records = _merge_records(run_records)
        membership_counts = Counter(
            record.identity
            for records in run_records
            for record in records
        )
        union_records = [
            ChunkRecord(
                extraction_class=record.extraction_class,
                extraction_text=record.extraction_text,
                attributes=record.attributes,
                start=record.start,
                end=record.end,
                run_count=membership_counts[record.identity],
            )
            for record in union_records
        ]
        union_keys = {record.identity for record in union_records}
        if (
            chunks_per_run <= 0
            or total_chunk_calls != chunks_per_run * RUNS_PER_SIZE
            or expected_min != min(run_counts)
            or expected_max != max(run_counts)
            or not math.isclose(
                expected_mean,
                mean_count,
                rel_tol=0,
                abs_tol=1e-9,
            )
            or not math.isclose(
                expected_duration,
                mean_duration,
                rel_tol=0,
                abs_tol=1e-9,
            )
            or expected_union != len(union_records)
            or unique_to_buffer_count < 0
        ):
            raise ValueError(
                f"Chunk Lab variant {buffer_size} summary is inconsistent."
            )
        excerpt_records = tuple(
            record
            for record in union_records
            if record.start >= excerpt_start and record.end <= excerpt_end
        )
        variant = ChunkVariant(
            max_char_buffer=buffer_size,
            chunks_per_run=chunks_per_run,
            total_chunk_calls=total_chunk_calls,
            run_counts=tuple(run_counts),
            run_durations=tuple(durations),
            mean_count=mean_count,
            min_count=min(run_counts),
            max_count=max(run_counts),
            mean_duration_seconds=mean_duration,
            union_count=len(union_records),
            unique_to_buffer_count=unique_to_buffer_count,
            union_records=tuple(union_records),
            excerpt_records=excerpt_records,
        )
        loaded[buffer_size] = (variant, union_keys)

    variants: dict[int, ChunkVariant] = {}
    for buffer_size, (variant, union_keys) in loaded.items():
        other_keys = set().union(
            *(
                keys
                for other_size, (_, keys) in loaded.items()
                if other_size != buffer_size
            )
        )
        if variant.unique_to_buffer_count != len(union_keys - other_keys):
            raise ValueError(
                f"Chunk Lab variant {buffer_size} unique count is inconsistent."
            )
        variants[buffer_size] = variant

    workload = dict(_required_mapping(manifest.get("workload"), "workload"))
    try:
        source_characters = int(workload["source_characters"])
        source_words = int(workload["source_words"])
        total_parse_warnings = int(workload["total_parse_warnings"])
        provider_retry_count = int(workload["provider_retry_count"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Chunk Lab workload metadata is invalid.") from error
    if (
        source_characters != len(source)
        or source_words != len(source.split())
        or total_parse_warnings < 0
        or provider_retry_count < 0
    ):
        raise ValueError("Chunk Lab workload metadata is inconsistent.")

    return ChunkLab(
        root=root,
        title=str(manifest.get("title", "Romeo and Juliet")),
        source=source,
        model_id=str(manifest.get("model_id", "unknown model")),
        generated_at=str(manifest.get("generated_at", "unknown")),
        prompt=str(manifest.get("prompt", "")),
        settings=settings,
        workload=workload,
        excerpt_start=excerpt_start,
        excerpt_end=excerpt_end,
        variants=variants,
        langextract_version=str(
            manifest.get("langextract_version", "unknown")
        ),
    )


def _class_tone(extraction_class: str) -> int:
    normalized = extraction_class.strip().lower()
    return CLASS_TONES.get(
        normalized,
        sum(ord(character) for character in normalized) % 6,
    )


def _build_full_play_html(lab: ChunkLab, variant: ChunkVariant) -> str:
    source = lab.source
    records = list(variant.union_records)
    padding = len(source) - len(source.lstrip())
    if padding:
        source = source[padding:]
        records = [
            ChunkRecord(
                extraction_class=record.extraction_class,
                extraction_text=record.extraction_text,
                attributes=record.attributes,
                start=record.start - padding,
                end=record.end - padding,
                run_count=record.run_count,
            )
            for record in records
            if record.start >= padding
        ]
    parts: list[str] = []
    cursor = 0
    for record in records:
        parts.append(escape(source[cursor : record.start]))
        normalized_class = record.extraction_class.strip().lower()
        detail = (
            f"{escape(record.extraction_class)}: "
            f"{escape(record.extraction_text)} · Found in "
            f"{record.run_count} of {RUNS_PER_SIZE} runs"
        )
        parts.append(
            f'<mark class="lx-depth-mark lx-tone-'
            f'{_class_tone(record.extraction_class)}" '
            f'data-class="{escape(normalized_class)}" '
            f'tabindex="-1" aria-label="{detail}">'
            f"{escape(source[record.start : record.end])}</mark>"
        )
        cursor = record.end
    parts.append(escape(source[cursor:]))
    single_run_range = f"{variant.min_count:,}–{variant.max_count:,}"
    return build_grounded_reader_shell(
        "".join(parts),
        records,
        anchor_prefix=f"lx-c{variant.max_char_buffer}",
        kicker="Complete annotated play",
        heading="Non-overlapping union across three runs",
        reader_help=(
            "This view combines three repeated runs. Any single run finds fewer "
            f"highlights (this setting: {single_run_range}). Every highlight "
            "matches exact source words. Overlapping candidates resolve to the "
            "first grounded span so highlights never stack; hover or tap for "
            "its extraction type and run provenance."
        ),
        comparison_legend=(
            '<span class="lx-depth-legend-new">Combined view · three '
            "repeated runs</span>"
        ),
        aria_label=(
            "Complete source-grounded Romeo and Juliet chunk-size extraction "
            "report"
        ),
        header_meta=(
            '<p class="lx-chunk-union-meta">'
            f"<strong>{variant.union_count:,} highlights</strong> · "
            "non-overlapping union of three runs "
            f"<span>Single runs: {single_run_range}</span></p>"
        ),
        extra_class="lx-chunk-reader",
    )


def _build_pipeline_html(lab: ChunkLab, variant: ChunkVariant) -> str:
    """Builds an honest, decorative view of one measured extraction flow."""
    return (
        '<section class="lx-pipeline" '
        'aria-label="How one run processes the input: chunking, parallel '
        'requests, grounded merge">'
        '<div class="lx-pipeline-heading"><div>'
        '<p class="lx-depth-kicker">How one run processes the input</p>'
        "<h3>Split, extract in parallel, then ground</h3></div>"
        '<span>Measured configuration</span></div>'
        '<div class="lx-pipeline-flow">'
        '<div class="lx-pipeline-stage"><div class="lx-pipeline-document" '
        'aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>'
        "<strong>Complete input</strong>"
        f"<small>{len(lab.source):,} characters</small></div>"
        '<div class="lx-pipeline-connector" aria-hidden="true">'
        '<i class="lx-pipeline-dot"></i><span>→</span></div>'
        '<div class="lx-pipeline-stage"><div class="lx-pipeline-chunks" '
        'aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i></div>'
        "<strong>Chunks</strong>"
        f"<small>×{variant.chunks_per_run:,} per run · "
        f"≤{variant.max_char_buffer:,} characters each</small></div>"
        '<div class="lx-pipeline-connector" aria-hidden="true">'
        '<i class="lx-pipeline-dot"></i><span>→</span></div>'
        '<div class="lx-pipeline-stage"><div class="lx-pipeline-workers" '
        'aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><b>…</b></div>'
        "<strong>Parallel extraction</strong>"
        "<small>chunks run concurrently across the document</small></div>"
        '<div class="lx-pipeline-connector" aria-hidden="true">'
        '<i class="lx-pipeline-dot"></i><span>→</span></div>'
        '<div class="lx-pipeline-stage lx-pipeline-result">'
        '<div class="lx-pipeline-merge" aria-hidden="true">'
        '<i></i><i></i><i></i><i></i></div>'
        "<strong>Grounded mentions</strong>"
        f"<small>≈{variant.mean_count:,.0f} per run · mean of "
        f"{RUNS_PER_SIZE}</small></div></div>"
        '<p class="lx-pipeline-note">Each result aligns to exact source '
        "text.</p></section>"
    )


def _build_summary_table(lab: ChunkLab, selected_buffer: int) -> str:
    rows = []
    for buffer_size in BUFFER_SIZES:
        variant = lab.variant(buffer_size)
        selected = str(buffer_size == selected_buffer).lower()
        current = (
            '<span class="lx-sr-only"> (currently shown)</span>'
            if buffer_size == selected_buffer
            else ""
        )
        run_counts = " · ".join(f"{count:,}" for count in variant.run_counts)
        rows.append(
            f'<tr data-selected="{selected}"><th>{buffer_size:,} characters'
            f'{current}</th><td data-label="Run counts (3 runs)">'
            f'{run_counts}</td><td data-label="Mean grounded mentions">'
            f'{variant.mean_count:,.1f}</td><td data-label="Non-overlapping union">'
            f'{variant.union_count:,}</td><td data-label="Requests per run">'
            f'{variant.chunks_per_run:,}</td><td data-label="Mean runtime">'
            f"{variant.mean_duration_seconds:,.1f}s</td></tr>"
        )
    return (
        '<div class="lx-chunk-summary-wrap"><table class="lx-chunk-summary">'
        "<caption>Measured context-size trade-offs</caption><thead><tr>"
        "<th>Context cap</th><th>Run counts (3 runs)</th>"
        "<th>Mean grounded mentions</th><th>Non-overlapping union</th>"
        "<th>Requests per run</th>"
        f'<th>Mean runtime</th></tr></thead><tbody>{"".join(rows)}'
        "</tbody></table></div>"
    )


def _build_bar_list_html(lab: ChunkLab, selected_buffer: int) -> str:
    """Builds the phone-native comparison without shrinking the desktop SVG."""
    variants = [lab.variant(buffer_size) for buffer_size in BUFFER_SIZES]
    largest_mean = max(variant.mean_count for variant in variants)
    rows = []
    for buffer_size, variant in zip(BUFFER_SIZES, variants):
        selected = buffer_size == selected_buffer
        selected_attributes = (
            ' data-selected="true" aria-current="true"'
            if selected
            else ' data-selected="false"'
        )
        current = (
            '<span class="lx-sr-only"> (currently shown)</span>'
            if selected
            else ""
        )
        run_counts = " · ".join(f"{count:,}" for count in variant.run_counts)
        request_noun = "request" if variant.chunks_per_run == 1 else "requests"
        relative_width = variant.mean_count / largest_mean * 100
        rows.append(
            f'<li class="lx-bar-row" data-size="{buffer_size}"'
            f'{selected_attributes} style="--lx-bar:{relative_width:.1f}%">'
            '<p class="lx-bar-head">'
            f'<span class="lx-bar-size">{buffer_size:,} characters{current}'
            f'</span><b class="lx-bar-mean">{variant.mean_count:,.1f}</b></p>'
            f'<p class="lx-bar-meta">Runs {run_counts}</p>'
            f'<p class="lx-bar-meta">Union {variant.union_count:,} · '
            f'{variant.chunks_per_run:,} {request_noun}/run · '
            f'{variant.mean_duration_seconds:,.1f}s</p></li>'
        )
    return (
        '<figure class="lx-chunk-bars">'
        "<figcaption>Mean grounded mentions per run</figcaption>"
        '<p>Bar length compares each mean with the largest measured result.</p>'
        f'<ol class="lx-bar-list">{"".join(rows)}</ol>'
        "<p>Four measured settings only; sizes in between were not measured.</p>"
        "</figure>"
    )


def _build_comparison_html(
    lab: ChunkLab,
    selected_buffer: int,
) -> str:
    variants = [lab.variant(buffer_size) for buffer_size in BUFFER_SIZES]
    domain_max = max(variant.max_count for variant in variants)
    if domain_max >= 2_500:
        tick_step = 1_000
    elif domain_max >= 1_200:
        tick_step = 500
    else:
        tick_step = max(1, math.ceil(domain_max / 3))
    scale_max = max(
        float(tick_step * 3),
        float(math.ceil((domain_max * 1.14) / tick_step) * tick_step),
    )

    def chart_svg(
        *,
        width: int,
        height: int,
        figure_class: str,
    ) -> str:
        left = 80
        right = 50
        top = 40
        bottom = 88
        plot_width = width - left - right
        plot_height = height - top - bottom
        baseline_y = top + plot_height

        def y_position(value: float) -> float:
            return top + plot_height * (1 - value / scale_max)

        horizontal_inset = 45
        data_width = plot_width - horizontal_inset * 2
        x_positions = [
            left
            + horizontal_inset
            + data_width * index / (len(BUFFER_SIZES) - 1)
            for index in range(len(BUFFER_SIZES))
        ]
        mean_points = [
            (x, y_position(variant.mean_count))
            for x, variant in zip(x_positions, variants)
        ]
        mean_path = " ".join(
            f"{'M' if index == 0 else 'L'} {x:.1f} {y:.1f}"
            for index, (x, y) in enumerate(mean_points)
        )
        plot_rows = []
        for x, buffer_size, variant in zip(
            x_positions,
            BUFFER_SIZES,
            variants,
        ):
            actual_minimum_y = y_position(variant.min_count)
            actual_maximum_y = y_position(variant.max_count)
            mean_y = y_position(variant.mean_count)
            visible_top = min(actual_maximum_y, mean_y - 2)
            visible_bottom = max(actual_minimum_y, mean_y + 2)
            selected = str(buffer_size == selected_buffer).lower()
            title = (
                f"{buffer_size:,}-character contexts: mean "
                f"{variant.mean_count:,.1f}, runs {variant.min_count:,}–"
                f"{variant.max_count:,}, {variant.chunks_per_run:,} "
                "requests per run"
            )
            axis_label = f"{buffer_size:,} chars"
            call_label = f"{variant.chunks_per_run:,} req/run"
            plot_rows.append(
                f'<g class="lx-chunk-range-row" data-size="{buffer_size}" '
                f'data-selected="{selected}"><title>{escape(title)}</title>'
                f'<line class="lx-chunk-range" x1="{x:.1f}" '
                f'y1="{visible_bottom:.1f}" x2="{x:.1f}" '
                f'y2="{visible_top:.1f}" />'
                f'<line class="lx-chunk-mean-tick" x1="{x - 9:.1f}" '
                f'y1="{mean_y:.1f}" x2="{x + 9:.1f}" y2="{mean_y:.1f}" />'
                f'<circle cx="{x:.1f}" cy="{mean_y:.1f}" r="7" />'
                f'<text class="lx-chunk-mean-label" x="{x:.1f}" '
                f'y="{max(mean_y - 17, 20):.1f}" text-anchor="middle">'
                f"{variant.mean_count:,.1f}</text>"
                f'<text class="lx-chunk-range-label" x="{x:.1f}" '
                f'y="{min(mean_y + 24, baseline_y - 3):.1f}" '
                f'text-anchor="middle">{variant.min_count:,}–'
                f"{variant.max_count:,}</text>"
                f'<text class="lx-chunk-axis-label" x="{x:.1f}" '
                f'y="{baseline_y + 24:.1f}" text-anchor="middle">'
                f"{axis_label}</text>"
                f'<text class="lx-chunk-call-label" x="{x:.1f}" '
                f'y="{baseline_y + 44:.1f}" text-anchor="middle">'
                f"{call_label}</text></g>"
            )
        gridlines = []
        tick = 0
        while tick <= scale_max:
            y = y_position(tick)
            gridlines.append(
                f'<line class="lx-chunk-gridline" x1="{left}" y1="{y:.1f}" '
                f'x2="{width - right}" y2="{y:.1f}" />'
                f'<text class="lx-chunk-y-tick" x="{left - 10}" '
                f'y="{y + 4:.1f}" text-anchor="end">{tick:,}</text>'
            )
            tick += tick_step
        return (
            f'<figure class="lx-chunk-chart {figure_class}">'
            "<figcaption>Grounded mentions recovered per run</figcaption>"
            '<p class="lx-chart-subtitle">By context size per request · '
            "four measured settings</p>"
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Grounded mentions per run by context size; the line '
            'connects the mean of three runs and each range label gives the '
            'lowest to highest run.">'
            f'{"".join(gridlines)}'
            f'<line class="lx-chunk-y-axis" x1="{left}" y1="{top}" '
            f'x2="{left}" y2="{baseline_y}" />'
            f'<path class="lx-chunk-mean-line" d="{mean_path}" />'
            f'<text class="lx-chunk-y-title" x="18" '
            f'y="{top + plot_height / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 18 {top + plot_height / 2:.1f})">'
            "Grounded mentions per run</text>"
            f'{"".join(plot_rows)}'
            f'<text class="lx-chunk-x-title" '
            f'x="{left + plot_width / 2:.1f}" y="{height - 8}" '
            'text-anchor="middle">Context cap per request</text></svg>'
            "<p>Mean of three runs · range = lowest to highest run</p>"
            "<p class=\"lx-chunk-spread-note\">The connecting line shows the "
            "direction across measured settings; it does not estimate "
            "unmeasured sizes.</p></figure>"
        )

    chart = chart_svg(
        width=720,
        height=350,
        figure_class="lx-chunk-chart-wide",
    )
    return (
        '<section class="lx-chunk-comparison" '
        'aria-label="Context size comparison">'
        '<p class="lx-depth-kicker">All settings</p>'
        "<h3>Smaller contexts recovered more grounded mentions here</h3>"
        f"{chart}{_build_bar_list_html(lab, selected_buffer)}"
        f"{_build_summary_table(lab, selected_buffer)}</section>"
    )


def build_chunk_lab_html(
    lab: ChunkLab,
    selected_buffer: int,
    *,
    depth_first_pass_count: int | None = None,
) -> str:
    """Builds one complete cached chunk-size comparison panel."""
    variant = lab.variant(selected_buffer)
    run_counts = " · ".join(f"{count:,}" for count in variant.run_counts)
    total_requests = sum(
        item.total_chunk_calls for item in lab.variants.values()
    )
    parse_warnings = int(lab.workload["total_parse_warnings"])
    provider_retries = int(lab.workload["provider_retry_count"])
    parse_noun = "result" if parse_warnings == 1 else "results"
    retry_copy = (
        "no run needed a provider-level restart"
        if provider_retries == 0
        else (
            f"{provider_retries:,} provider-level "
            f"{'restart was' if provider_retries == 1 else 'restarts were'} "
            "needed"
        )
    )
    baseline_copy = ""
    if depth_first_pass_count is not None:
        reference = lab.variant(1000)
        if reference.min_count <= depth_first_pass_count <= reference.max_count:
            baseline_copy = (
                "<p><strong>Cross-lab consistency.</strong> The Multi-pass lab "
                "uses the 1,000-character setting; its first pass found "
                f"{depth_first_pass_count:,} grounded mentions, inside the "
                f"{reference.min_count:,}–{reference.max_count:,} range "
                "measured here.</p>"
            )
        else:
            baseline_copy = (
                "<p><strong>Cross-lab comparison.</strong> The Multi-pass lab "
                "uses the 1,000-character setting; its first pass found "
                f"{depth_first_pass_count:,} grounded mentions. For comparison, "
                "three independent runs here measured "
                f"{reference.min_count:,}–{reference.max_count:,} grounded "
                "mentions.</p>"
            )
    return (
        f'<section id="lx-chunk-{selected_buffer}-panel" class="lx-chunk-panel">'
        '<div class="lx-depth-overview lx-chunk-overview">'
        '<div class="lx-depth-stat lx-depth-stat-primary">'
        f"<strong>{variant.mean_count:,.1f}</strong>"
        "<span>Mean grounded mentions</span></div>"
        '<div class="lx-depth-stat">'
        f"<strong>{variant.min_count:,}–{variant.max_count:,}</strong>"
        "<span>Range across runs</span></div>"
        '<div class="lx-depth-stat">'
        f"<strong>{variant.chunks_per_run:,}</strong>"
        "<span>Requests per run</span></div>"
        '<div class="lx-depth-stat">'
        f"<strong>{variant.mean_duration_seconds:,.1f}s</strong>"
        "<span>Mean runtime</span></div></div>"
        '<div class="lx-chunk-grid">'
        '<div class="lx-chunk-main">'
        f'<p class="lx-depth-kicker">{selected_buffer:,}-character contexts</p>'
        "<h2>Three repeated runs over the complete input</h2>"
        f"<p>Run counts: {escape(run_counts)}. "
        "Everything except context size stays fixed.</p>"
        f"{_build_comparison_html(lab, selected_buffer)}"
        f"{_build_pipeline_html(lab, variant)}"
        f"{_build_full_play_html(lab, variant)}</div>"
        '<aside class="lx-chunk-side">'
        '<section><p class="lx-depth-kicker">Operational profile</p>'
        f"<h3>{variant.total_chunk_calls:,} total requests</h3>"
        f"<p>{variant.chunks_per_run:,} requests/run × {RUNS_PER_SIZE}. "
        f"Non-overlapping union: {variant.union_count:,} grounded mentions; "
        f"{variant.unique_to_buffer_count:,} appeared only at this context "
        "size.</p></section>"
        '<details class="lx-method"><summary>Method &amp; limitations</summary>'
        '<ul class="lx-method-list">'
        "<li>All four settings were collected in one fresh campaign; three "
        "interleaved runs reduce timing bias.</li>"
        "<li>Every mention matches exact source words.</li>"
        "<li>When candidate spans overlap, the first grounded span is kept so "
        "highlights never stack; union and unique counts use this "
        "non-overlapping view.</li>"
        f"<li>{parse_warnings:,} of {total_requests:,} request {parse_noun} "
        f"could not be parsed and were excluded; {retry_copy}.</li>"
        "<li>This measures grounded coverage and request cost; it does not "
        "determine which setting is more accurate.</li>"
        "<li>Multi-pass extraction at 200, 500, or 3,000 characters was not "
        "measured.</li></ul>"
        f"{baseline_copy}"
        f"<dl><div><dt>Model</dt><dd>{escape(lab.model_id)}</dd></div>"
        f"<div><dt>LangExtract</dt><dd>"
        f"{escape(lab.langextract_version)}</dd></div>"
        f"<div><dt>Temperature</dt><dd>"
        f"{escape(str(lab.settings.get('temperature', 'Not available')))}</dd></div>"
        "<div><dt>Passes per run</dt><dd>1</dd></div>"
        "<div><dt>Runs per size</dt><dd>3</dd></div></dl></details>"
        "</aside></div></section>"
    )
