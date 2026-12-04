"""Validated, presentation-only support for the Romeo and Juliet Depth Lab."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence


TOTAL_PASSES = 10
MILESTONES = (1, 3, 5, 10)
DEFAULT_DEPTH_ROOT = Path(__file__).with_name("data") / "depth_lab"
CLASS_TONES = {
    "character": 0,
    "emotion": 1,
    "relationship": 2,
}


@dataclass(frozen=True)
class DepthRecord:
    """One exact source-grounded extraction and the pass that discovered it."""

    extraction_class: str
    extraction_text: str
    attributes: dict[str, Any]
    start: int
    end: int
    discovery_pass: int

    @property
    def identity(self) -> tuple[Any, ...]:
        """Stable identity used to validate nested milestone artifacts."""
        return (
            self.start,
            self.end,
            self.extraction_class,
            self.extraction_text,
            json.dumps(self.attributes, sort_keys=True, ensure_ascii=False),
            self.discovery_pass,
        )


@dataclass(frozen=True)
class DepthSnapshot:
    """A validated cumulative view through one extraction milestone."""

    pass_count: int
    records: tuple[DepthRecord, ...]
    introduced_count: int
    class_counts: dict[str, int]
    jsonl_path: Path
    html_path: Path

    @property
    def count(self) -> int:
        return len(self.records)


@dataclass(frozen=True)
class DepthLab:
    """All immutable artifacts needed to render the Depth Lab."""

    root: Path
    title: str
    source: str
    model_id: str
    generated_at: str
    counts_by_pass: tuple[int, ...]
    prompt: str
    settings: dict[str, Any]
    workload: dict[str, Any]
    snapshots: dict[int, DepthSnapshot]
    langextract_version: str = "unknown"

    def snapshot(self, pass_count: int) -> DepthSnapshot:
        if pass_count not in self.snapshots:
            raise ValueError(f"Unsupported Depth Lab milestone: {pass_count}.")
        return self.snapshots[pass_count]


def merge_pass_records(
    pass_records: Sequence[Iterable[DepthRecord]],
) -> list[DepthRecord]:
    """Merges passes with half-open, first-listed/first-pass-wins semantics."""
    merged: list[DepthRecord] = []
    starts: list[int] = []
    ends: list[int] = []
    for records in pass_records:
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
            merged.append(record)
    return merged


def records_from_langextract(
    source: str,
    extractions: Iterable[Any],
    discovery_pass: int,
) -> list[DepthRecord]:
    """Converts LangExtract results, dropping anything not exactly grounded."""
    records: list[DepthRecord] = []
    for extraction in extractions:
        interval = getattr(extraction, "char_interval", None)
        start = getattr(interval, "start_pos", None)
        end = getattr(interval, "end_pos", None)
        text = str(getattr(extraction, "extraction_text", ""))
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(source)
            or source[start:end] != text
        ):
            continue
        raw_attributes = getattr(extraction, "attributes", None)
        attributes = dict(raw_attributes) if isinstance(raw_attributes, Mapping) else {}
        records.append(
            DepthRecord(
                extraction_class=str(
                    getattr(extraction, "extraction_class", "extraction")
                ),
                extraction_text=text,
                attributes=attributes,
                start=start,
                end=end,
                discovery_pass=discovery_pass,
            )
        )
    return merge_pass_records([records])


def _record_from_dict(item: Any, milestone: int) -> DepthRecord:
    if not isinstance(item, Mapping):
        raise ValueError(f"Depth pass {milestone} contains a non-object record.")
    try:
        attributes = item.get("attributes") or {}
        if not isinstance(attributes, Mapping):
            raise TypeError
        return DepthRecord(
            extraction_class=str(item["extraction_class"]),
            extraction_text=str(item["extraction_text"]),
            attributes=dict(attributes),
            start=int(item["start"]),
            end=int(item["end"]),
            discovery_pass=int(item["discovery_pass"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Depth pass {milestone} contains an invalid record."
        ) from error


def _validate_record(source: str, record: DepthRecord, milestone: int) -> None:
    if (
        record.start < 0
        or record.end <= record.start
        or record.end > len(source)
        or record.discovery_pass < 1
        or record.discovery_pass > milestone
    ):
        raise ValueError(f"Depth pass {milestone} contains an invalid interval.")
    if source[record.start : record.end] != record.extraction_text:
        raise ValueError(
            f"Depth pass {milestone} record does not match its exact source span."
        )


def _required_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Depth Lab manifest field {name!r} must be an object.")
    return value


def load_depth_lab(root: Path | str = DEFAULT_DEPTH_ROOT) -> DepthLab:
    """Loads and integrity-checks all public precomputed Depth Lab artifacts."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Depth Lab manifest is unavailable or invalid.") from error
    if not isinstance(manifest, Mapping):
        raise ValueError("Depth Lab manifest must be a JSON object.")

    try:
        source_path = root / str(manifest["source_file"])
        source = source_path.read_text()
    except (KeyError, OSError) as error:
        raise ValueError("Depth Lab source text is unavailable.") from error
    digest = sha256(source.encode()).hexdigest()
    if digest != manifest.get("source_sha256"):
        raise ValueError("Depth Lab source checksum does not match the manifest.")

    settings = dict(_required_mapping(manifest.get("settings"), "settings"))
    if settings.get("extraction_passes") != TOTAL_PASSES:
        raise ValueError(
            f"Depth Lab must record exactly {TOTAL_PASSES} extraction passes."
        )
    temperature = settings.get("temperature")
    if not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError("Depth Lab must record a nonzero sampling temperature.")
    workload = dict(_required_mapping(manifest.get("workload"), "workload"))
    parse_warnings = workload.get("parse_warnings_by_pass")
    if (
        not isinstance(parse_warnings, list)
        or len(parse_warnings) != TOTAL_PASSES
        or not all(isinstance(count, int) and count >= 0 for count in parse_warnings)
        or workload.get("total_parse_warnings") != sum(parse_warnings)
        or not isinstance(workload.get("provider_retry_count"), int)
        or workload["provider_retry_count"] < 0
    ):
        raise ValueError("Depth Lab parse-warning metadata is invalid.")

    raw_counts = manifest.get("counts_by_pass")
    if (
        not isinstance(raw_counts, list)
        or len(raw_counts) != TOTAL_PASSES
        or not all(isinstance(count, int) and count >= 0 for count in raw_counts)
        or any(left > right for left, right in zip(raw_counts, raw_counts[1:]))
    ):
        raise ValueError(
            "Depth Lab counts_by_pass must contain one non-decreasing count "
            f"for each of {TOTAL_PASSES} passes."
        )
    counts_by_pass = tuple(raw_counts)

    milestones = _required_mapping(manifest.get("milestones"), "milestones")
    snapshots: dict[int, DepthSnapshot] = {}
    previous_identities: set[tuple[Any, ...]] = set()
    previous_milestone = 0
    for milestone in MILESTONES:
        files = _required_mapping(milestones.get(str(milestone)), f"milestone {milestone}")
        try:
            records_path = root / str(files["records"])
            jsonl_path = root / str(files["jsonl"])
            html_path = root / str(files["html"])
            raw_records = json.loads(records_path.read_text())
            if not jsonl_path.is_file() or not html_path.is_file():
                raise OSError
        except (KeyError, OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Depth pass {milestone} artifacts are unavailable or invalid."
            ) from error
        checksums = _required_mapping(
            files.get("sha256"), f"milestone {milestone} sha256"
        )
        for artifact_name, artifact_path in (
            ("records", records_path),
            ("jsonl", jsonl_path),
            ("html", html_path),
        ):
            expected = checksums.get(artifact_name)
            actual = sha256(artifact_path.read_bytes()).hexdigest()
            if expected != actual:
                raise ValueError(
                    f"Depth pass {milestone} {artifact_name} artifact checksum "
                    "does not match the manifest."
                )
        if not isinstance(raw_records, list):
            raise ValueError(f"Depth pass {milestone} records must be a JSON array.")
        records = tuple(_record_from_dict(item, milestone) for item in raw_records)
        for record in records:
            _validate_record(source, record, milestone)
        identities = {record.identity for record in records}
        if len(identities) != len(records):
            raise ValueError(f"Depth pass {milestone} contains duplicate records.")
        if not previous_identities.issubset(identities):
            raise ValueError("Depth Lab milestone snapshots must be nested.")
        if len(merge_pass_records([records])) != len(records):
            raise ValueError(f"Depth pass {milestone} contains overlapping records.")
        introduced = sum(
            previous_milestone < record.discovery_pass <= milestone
            for record in records
        )
        snapshots[milestone] = DepthSnapshot(
            pass_count=milestone,
            records=records,
            introduced_count=int(introduced),
            class_counts=dict(Counter(record.extraction_class for record in records)),
            jsonl_path=jsonl_path,
            html_path=html_path,
        )
        previous_identities = identities
        previous_milestone = milestone

    final_records = snapshots[TOTAL_PASSES].records
    derived_counts = tuple(
        sum(record.discovery_pass <= pass_number for record in final_records)
        for pass_number in range(1, TOTAL_PASSES + 1)
    )
    if counts_by_pass != derived_counts:
        raise ValueError(
            "Depth Lab counts_by_pass does not match the cumulative snapshot records."
        )
    for milestone in MILESTONES:
        if counts_by_pass[milestone - 1] != snapshots[milestone].count:
            raise ValueError(
                "Depth Lab counts_by_pass contradicts a milestone artifact."
            )

    return DepthLab(
        root=root,
        title=str(manifest.get("title", "Romeo and Juliet")),
        source=source,
        model_id=str(manifest.get("model_id", "unknown model")),
        generated_at=str(manifest.get("generated_at", "unknown")),
        counts_by_pass=counts_by_pass,
        prompt=str(manifest.get("prompt", "")),
        settings=settings,
        workload=workload,
        snapshots=snapshots,
        langextract_version=str(
            manifest.get("langextract_version", "unknown")
        ),
    )


def build_depth_chart_html(
    counts_by_pass: Sequence[int],
    selected_pass: int,
) -> str:
    """Renders accessible desktop and phone cumulative-coverage charts."""
    if len(counts_by_pass) != TOTAL_PASSES:
        raise ValueError(
            f"Depth chart requires counts for exactly {TOTAL_PASSES} passes."
        )
    maximum = max(max(counts_by_pass), 1)

    def chart_svg(
        *,
        width: int,
        height: int,
        compact: bool,
        css_class: str,
    ) -> str:
        left = 48 if compact else 54
        right = 26 if compact else 42
        top = 36 if compact else 30
        bottom = 48 if compact else 46
        plot_width = width - left - right
        plot_height = height - top - bottom
        points = [
            (
                left + plot_width * index / (TOTAL_PASSES - 1),
                top + plot_height * (1 - count / maximum),
            )
            for index, count in enumerate(counts_by_pass)
        ]
        path = " ".join(
            f"{'M' if index == 0 else 'L'} {x:.1f} {y:.1f}"
            for index, (x, y) in enumerate(points)
        )
        dots = []
        labels = []
        deltas = []
        for pass_number, ((x, y), count) in enumerate(
            zip(points, counts_by_pass), start=1
        ):
            selected = pass_number == selected_pass
            count_label = (
                f'<text x="{x:.1f}" y="{max(y - 13, 16):.1f}" '
                f'text-anchor="middle">{count:,}</text>'
                if not compact or pass_number in MILESTONES
                else ""
            )
            dots.append(
                f'<g data-selected="{str(selected).lower()}">'
                f'<circle cx="{x:.1f}" cy="{y:.1f}" '
                f'r="{8 if selected else 5}" />'
                f"{count_label}</g>"
            )
            label = f"P{pass_number}" if compact else f"Pass {pass_number}"
            labels.append(
                f'<text x="{x:.1f}" y="{height - 13}" text-anchor="middle">'
                f"{label}</text>"
            )
            if not compact and pass_number > 1:
                previous_x, previous_y = points[pass_number - 2]
                delta = count - counts_by_pass[pass_number - 2]
                delta_x = (previous_x + x) / 2
                delta_y = min(
                    max((previous_y + y) / 2 + 30, 56),
                    height - bottom - 18,
                )
                deltas.append(
                    f'<text class="lx-chart-delta" x="{delta_x:.1f}" '
                    f'y="{delta_y:.1f}" text-anchor="middle">+{delta:,}</text>'
                )
        return (
            f'<svg class="{css_class}" viewBox="0 0 {width} {height}" '
            'role="img" aria-label="Cumulative grounded mentions by pass">'
            f'<line class="lx-depth-zero-line" x1="{left}" '
            f'y1="{height - bottom}" x2="{width - right}" '
            f'y2="{height - bottom}" />'
            f'<text class="lx-depth-zero-label" x="{left - 9}" '
            f'y="{height - bottom + 4}" text-anchor="end">0</text>'
            f'<path class="lx-depth-line" d="{path}" />'
            f'{"".join(dots)}{"".join(deltas)}{"".join(labels)}</svg>'
        )

    marginal_counts = [
        right_count - left_count
        for left_count, right_count in zip(
            counts_by_pass,
            counts_by_pass[1:],
        )
    ]
    marginal_copy = (
        f"After the first {counts_by_pass[0]:,}, new mentions by pass: "
        + " · ".join(f"+{count:,}" for count in marginal_counts)
        + "."
    )
    table_rows = "".join(
        f"<tr><th>Pass {index}</th><td>{count:,}</td></tr>"
        for index, count in enumerate(counts_by_pass, start=1)
    )
    return (
        '<figure class="lx-depth-chart">'
        '<figcaption>Cumulative grounded mentions</figcaption>'
        + chart_svg(
            width=700,
            height=250,
            compact=False,
            css_class="lx-depth-chart-wide",
        )
        + chart_svg(
            width=360,
            height=280,
            compact=True,
            css_class="lx-depth-chart-narrow",
        )
        +
        '<table class="lx-sr-only"><caption>Cumulative grounded mentions by pass'
        f"</caption><tbody>{table_rows}</tbody></table>"
        f'<p class="lx-chart-note">{escape(marginal_copy)}</p></figure>'
    )


def _attribute_summary(attributes: Mapping[str, Any]) -> str:
    if not attributes:
        return "No attributes"
    return " · ".join(
        f"{escape(str(key))}: {escape(str(value))}"
        for key, value in attributes.items()
    )


def _previous_milestone(selected_pass: int) -> int:
    try:
        index = MILESTONES.index(selected_pass)
    except ValueError as error:
        raise ValueError(f"Unsupported Depth Lab pass: {selected_pass}.") from error
    return 0 if index == 0 else MILESTONES[index - 1]


def _class_tone(extraction_class: str) -> int:
    normalized = extraction_class.strip().lower()
    return CLASS_TONES.get(
        normalized,
        sum(ord(character) for character in normalized) % 6,
    )


def _records_in_reading_order(
    records: Iterable[DepthRecord],
    selected_pass: int,
) -> list[DepthRecord]:
    eligible = [
        record for record in records if record.discovery_pass <= selected_pass
    ]
    return sorted(
        merge_pass_records([eligible]),
        key=lambda record: (record.start, record.end),
    )


def build_grounded_reader_shell(
    rendered_source: str,
    records: Iterable[Any],
    *,
    anchor_prefix: str,
    kicker: str,
    heading: str,
    reader_help: str,
    comparison_legend: str,
    aria_label: str,
    header_action: str = "",
    header_meta: str = "",
    extra_class: str = "",
) -> str:
    """Wraps safe annotated source in the shared full-play reader controls."""
    accepted = list(records)
    act_links = "".join(
        f'<a href="#{anchor_prefix}-act-{index}">Act {label}</a>'
        for index, label in enumerate(("I", "II", "III", "IV", "V"), start=1)
    )
    class_counts = Counter(
        record.extraction_class.strip().lower() for record in accepted
    )
    legend = "".join(
        f'<span class="lx-depth-legend-chip lx-tone-{_class_tone(name)}">'
        f"<strong>{escape(name.title())}</strong> {count:,}</span>"
        for name, count in sorted(
            class_counts.items(),
            key=lambda item: (
                CLASS_TONES.get(item[0], 99),
                item[0],
            ),
        )
    )
    lens_options = "".join(
        f'<input type="radio" name="{anchor_prefix}-lens" '
        f'id="{anchor_prefix}-lens-{value}" value="{value}"'
        f'{" checked" if value == "all" else ""}>'
        f'<label for="{anchor_prefix}-lens-{value}">{label}</label>'
        for value, label in (
            ("all", "All"),
            ("character", "Characters"),
            ("emotion", "Emotions"),
            ("relationship", "Relationships"),
        )
    )
    classes = "lx-depth-reader"
    if extra_class:
        classes = f"{classes} {escape(extra_class)}"
    reader_id = f"{anchor_prefix}-reader"
    disabled = " disabled" if not accepted else ""
    mark_navigation = (
        f'<div class="lx-mark-nav" data-reader="{reader_id}" '
        'aria-label="Browse grounded extractions">'
        f'<button type="button" data-direction="previous" '
        f'aria-label="Previous extraction" disabled>‹ <span>Previous</span></button>'
        f'<output id="{anchor_prefix}-mark-position" aria-live="polite" '
        f'aria-atomic="true">0 of {len(accepted):,}</output>'
        f'<button type="button" data-direction="next" '
        f'aria-label="Next extraction"{disabled}><span>Next</span> ›</button>'
        "</div>"
    )
    return (
        f'<section id="{reader_id}" class="{classes}" '
        f'aria-label="{escape(aria_label)}">'
        f"<header><div><p class=\"lx-depth-kicker\">{escape(kicker)}</p>"
        f"<h3>{escape(heading)}</h3>{header_meta}</div>"
        f'<div class="lx-reader-actions">{header_action}{mark_navigation}</div>'
        "</header>"
        f'<p class="lx-reader-help">{escape(reader_help)}</p>'
        f'<div class="lx-depth-legend" aria-label="Extraction class legend">'
        f"{legend}{comparison_legend}</div>"
        f'<fieldset class="lx-class-lens"><legend>Explore by class</legend>'
        f"{lens_options}</fieldset>"
        f'<nav class="lx-act-nav" aria-label="Jump to act">{act_links}</nav>'
        f'<a class="lx-skip-reader" href="#{anchor_prefix}-after-reader">'
        "Skip past the annotated play</a>"
        f'<pre class="lx-depth-text" tabindex="0">'
        f'{wrap_act_scene_anchors(rendered_source, anchor_prefix)}</pre>'
        f'<span id="{anchor_prefix}-after-reader" tabindex="-1"></span>'
        "</section>"
    )


def build_depth_reader_html(
    source: str,
    records: Iterable[DepthRecord],
    selected_pass: int,
) -> str:
    """Renders one safe, source-complete annotated reading surface."""
    if selected_pass not in MILESTONES:
        supported = ", ".join(str(pass_count) for pass_count in MILESTONES)
        raise ValueError(f"Depth reader supports passes {supported}.")
    padding = len(source) - len(source.lstrip())
    if padding:
        source = source[padding:]
        records = [
            DepthRecord(
                extraction_class=record.extraction_class,
                extraction_text=record.extraction_text,
                attributes=record.attributes,
                start=record.start - padding,
                end=record.end - padding,
                discovery_pass=record.discovery_pass,
            )
            for record in records
            if record.start >= padding
        ]
    accepted = _records_in_reading_order(records, selected_pass)
    previous = _previous_milestone(selected_pass)
    anchor_prefix = f"lx-p{selected_pass}"
    parts: list[str] = []
    cursor = 0
    new_index = 0
    for record in accepted:
        if record.start < cursor:
            continue
        parts.append(escape(source[cursor : record.start]))
        is_introduced = record.discovery_pass > previous
        is_visually_new = selected_pass > 1 and is_introduced
        mark_id = (
            f' id="{anchor_prefix}-new-{new_index}"'
            if is_introduced
            else ""
        )
        if is_introduced:
            new_index += 1
        normalized_class = record.extraction_class.strip().lower()
        tone = _class_tone(record.extraction_class)
        detail = (
            f"{escape(record.extraction_class)}: {escape(record.extraction_text)} · "
            f"First found in pass {record.discovery_pass}. "
            f"{_attribute_summary(record.attributes)}"
        )
        # Only [data-new="true"] is styled, so skip the attribute entirely when
        # false rather than repeating it on every mark.
        new_attr = 'data-new="true" ' if is_visually_new else ""
        parts.append(
            f'<mark{mark_id} class="lx-depth-mark lx-tone-{tone}" '
            f'data-class="{escape(normalized_class)}" '
            f"{new_attr}"
            f'tabindex="-1" aria-label="{detail}">'
            f"{escape(source[record.start : record.end])}</mark>"
        )
        cursor = record.end
    parts.append(escape(source[cursor:]))
    jump = (
        f'<a class="lx-next-new" href="#{anchor_prefix}-new-0">'
        "Jump to first new mention ↓</a>"
        if selected_pass > 1 and new_index
        else ""
    )
    if selected_pass == 1:
        reader_help = (
            "Each highlight is one mention tied to its exact source words; "
            "color shows its type. Click or tap any highlight for details."
        )
        comparison_legend = (
            '<span class="lx-depth-legend-new">Baseline · no later-pass '
            "underline</span>"
        )
    else:
        first_pass = previous + 1
        reader_help = (
            "Each highlight is one mention tied to its exact source words; "
            "color shows its type. Click or tap any highlight for details. "
            f"A double underline means it was first found in passes "
            f"{first_pass}–{selected_pass}."
        )
        comparison_legend = (
            '<span class="lx-depth-legend-new">Double underline · first found '
            f"in passes {first_pass}–{selected_pass}</span>"
        )
    return build_grounded_reader_shell(
        "".join(parts),
        accepted,
        anchor_prefix=anchor_prefix,
        kicker="Source-grounded report",
        heading=(
            "Romeo and Juliet · extraction report through pass "
            f"{selected_pass}"
        ),
        reader_help=reader_help,
        comparison_legend=comparison_legend,
        aria_label="Source-grounded Romeo and Juliet extraction report",
        header_action=jump,
    )


def wrap_act_scene_anchors(rendered_source: str, anchor_prefix: str) -> str:
    """Adds navigation targets without changing the already-escaped text."""
    expected = ("I", "II", "III", "IV", "V")
    final_headings: dict[str, re.Match[str]] = {}
    for match in re.finditer(r"(?m)^ACT (I|II|III|IV|V)$", rendered_source):
        final_headings[match.group(1)] = match

    replacements = [
        (final_headings[label], index)
        for index, label in enumerate(expected, start=1)
        if label in final_headings
    ]
    if not replacements:
        return rendered_source

    parts: list[str] = []
    cursor = 0
    for match, index in sorted(replacements, key=lambda item: item[0].start()):
        parts.append(rendered_source[cursor : match.start()])
        parts.append(
            f'<span id="{escape(anchor_prefix)}-act-{index}" '
            'class="lx-act-anchor" tabindex="-1">'
            f"{match.group(0)}</span>"
        )
        cursor = match.end()
    parts.append(rendered_source[cursor:])
    return "".join(parts)


def _phase_delta_label(selected_pass: int, previous_pass: int) -> str:
    if selected_pass == 1:
        return "passes · baseline"
    return f"Since pass {previous_pass}"


def _new_phase_copy(selected_pass: int, count: int) -> str:
    mention_noun = "mention" if count == 1 else "mentions"
    found_verb = "was" if count == 1 else "were"
    if selected_pass == 1:
        return f"One full pass found {count:,} grounded {mention_noun}."
    first_pass = _previous_milestone(selected_pass) + 1
    return (
        f"{count:,} more {mention_noun} {found_verb} found in passes "
        f"{first_pass}–{selected_pass}."
    )


def _pass_group_label(selected_pass: int) -> str:
    if selected_pass == 1:
        return "Representative first-pass extractions"
    first_pass = _previous_milestone(selected_pass) + 1
    return f"Added in passes {first_pass}–{selected_pass}"


def _plain_count(value: Any) -> str:
    names = {
        0: "zero",
        1: "one",
        2: "two",
        3: "three",
        4: "four",
        5: "five",
        6: "six",
        7: "seven",
        8: "eight",
        9: "nine",
        10: "ten",
    }
    return names.get(value, f"{value:,}" if isinstance(value, int) else str(value))


def build_depth_panel_html(lab: DepthLab, selected_pass: int) -> str:
    """Builds the complete selected-milestone panel."""
    snapshot = lab.snapshot(selected_pass)
    previous = _previous_milestone(selected_pass)
    delta = snapshot.introduced_count
    class_items = "".join(
        f'<li class="lx-depth-class lx-tone-{_class_tone(name)}">'
        f"<strong>{count:,}</strong><span>{escape(name.title())}</span></li>"
        for name, count in sorted(
            snapshot.class_counts.items(),
            key=lambda item: (
                CLASS_TONES.get(item[0].strip().lower(), 99),
                item[0],
            ),
        )
    )
    ordered_records = _records_in_reading_order(
        snapshot.records,
        selected_pass,
    )
    new_records = [
        record
        for record in ordered_records
        if previous < record.discovery_pass <= selected_pass
    ]
    if new_records:
        new_examples = "".join(
            f'<li><a class="lx-new-result" '
            f'href="#lx-p{selected_pass}-new-{index}">'
            f'<span class="lx-new-class lx-tone-'
            f'{_class_tone(record.extraction_class)}">'
            f"{escape(record.extraction_class)}</span>"
            f"<q>{escape(record.extraction_text)}</q>"
            f"<small>first found in pass {record.discovery_pass}</small>"
            "</a></li>"
            for index, record in enumerate(new_records[:6])
        )
        new_copy = _new_phase_copy(selected_pass, len(new_records))
        new_summary = (
            f"First {min(6, len(new_records)):,} of {len(new_records):,} "
            "· in reading order"
        )
    else:
        new_examples = (
            '<li class="lx-empty-delta">These passes found no additional '
            "grounded mentions.</li>"
        )
        new_copy = "These passes found no additional grounded mentions."
        new_summary = "No new mentions in these passes"
    chart = build_depth_chart_html(lab.counts_by_pass, selected_pass)
    reader = build_depth_reader_html(lab.source, snapshot.records, selected_pass)
    model_calls = lab.workload.get("total_chunk_passes", "Not available")
    chunks_per_pass = lab.workload.get("source_chunks_per_pass", "Not available")
    source_words = lab.workload.get("source_words", "Not available")
    parse_exclusions = lab.workload.get("total_parse_warnings", "Not available")
    provider_retries = lab.workload.get("provider_retry_count", "Not available")
    temperature = lab.settings.get("temperature", "Not available")
    max_char_buffer = lab.settings.get("max_char_buffer", "Not available")
    generated = escape(lab.generated_at.split("T")[0])
    delta_value = (
        f"1 of {TOTAL_PASSES}" if selected_pass == 1 else f"+{delta:,}"
    )
    excluded_label = _plain_count(parse_exclusions)
    retry_label = _plain_count(provider_retries)
    model_calls_label = (
        f"{model_calls:,}" if isinstance(model_calls, int) else str(model_calls)
    )
    chunks_per_pass_label = (
        f"{chunks_per_pass:,}"
        if isinstance(chunks_per_pass, int)
        else str(chunks_per_pass)
    )
    response_noun = "response" if model_calls == 1 else "responses"
    retry_noun = "request" if provider_retries == 1 else "requests"
    retry_verb = "was" if provider_retries == 1 else "were"
    data_hygiene = (
        f"{excluded_label.capitalize()} of the {model_calls_label} {response_noun} "
        f"could not be parsed and were excluded; {retry_label} {retry_noun} "
        f"{retry_verb} retried automatically."
    )
    return (
        f'<section id="lx-p{selected_pass}-panel" class="lx-depth-panel">'
        '<div class="lx-depth-overview">'
        '<div class="lx-depth-stat lx-depth-stat-primary">'
        f"<strong>{snapshot.count:,}</strong><span>Grounded mentions</span></div>"
        '<div class="lx-depth-stat">'
        f"<strong>{delta_value}</strong><span>"
        f"{_phase_delta_label(selected_pass, previous)}</span></div>"
        '<ul class="lx-depth-classes" aria-label="Grounded mentions by class">'
        f"{class_items}</ul></div>"
        '<p class="lx-depth-meaning"><strong>How to read the count:</strong> '
        "every mention matches exact source words. Higher totals mean broader "
        "grounded coverage here, not proven accuracy.</p>"
        f'<section class="lx-depth-chart-stage">{chart}</section>'
        '<div class="lx-depth-grid">'
        f"{reader}"
        '<aside class="lx-depth-side">'
        f'<section class="lx-new-phase"><p class="lx-depth-kicker">'
        f"{escape(_pass_group_label(selected_pass))}</p>"
        f"<h3>{escape(new_copy)}</h3>"
        f'<p class="lx-new-summary">{escape(new_summary)}</p>'
        f"<ul>{new_examples}</ul></section>"
        '<details class="lx-method"><summary>How this was made</summary>'
        f"<p>These are nested snapshots from one sequence of {TOTAL_PASSES} "
        "full-document passes, not four separate runs. This is one measured "
        "run: exact increments will vary when it is repeated, while the curve "
        "shows how returns diminished in this run. Sampling at temperature "
        f"{escape(str(temperature))} means each pass "
        "reads the same text but can surface a different subset of mentions. "
        "Passes stack: a later pass only adds exact mentions whose source words "
        "do not overlap an earlier find.</p>"
        f"<p>Each pass reads the input in {escape(chunks_per_pass_label)} chunks "
        f"of up to {escape(format(max_char_buffer, ','))} characters. "
        f"{escape(model_calls_label)} API calls across {TOTAL_PASSES} passes.</p>"
        f"<dl><div><dt>Model</dt><dd>{escape(lab.model_id)}</dd></div>"
        f"<div><dt>LangExtract</dt><dd>"
        f"{escape(lab.langextract_version)}</dd></div>"
        f"<div><dt>Temperature</dt><dd>{escape(str(temperature))}</dd></div>"
        f"<div><dt>Source</dt><dd>{escape(format(source_words, ','))} words</dd></div>"
        f"<div><dt>Chunk size</dt><dd>{escape(format(max_char_buffer, ','))} "
        "characters</dd></div>"
        f"<div><dt>Chunks per pass</dt><dd>{escape(chunks_per_pass_label)}</dd></div>"
        f"<div><dt>API calls</dt><dd>{escape(model_calls_label)} "
        f"({escape(chunks_per_pass_label)} chunks × {TOTAL_PASSES} passes)</dd></div>"
        f"<div><dt>Generated</dt><dd>{generated}</dd></div></dl>"
        f"<p>{escape(data_hygiene)}</p>"
        "<p><strong>What the counts mean.</strong> Every counted mention is "
        "machine-checked to match its exact source words. The counts cannot tell "
        "you whether each label is right, or what the model still missed. There "
        "is no human answer key here. Read rising counts as broader coverage, "
        "not higher accuracy.</p>"
        "</details></aside></div></section>"
    )
