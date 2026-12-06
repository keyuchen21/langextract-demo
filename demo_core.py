"""Pure presentation and validation logic for the LangExtract Space."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from html import escape
import json
from typing import Any, Iterable, Mapping


MAX_SOURCE_CHARS = 6_000
MAX_PROMPT_CHARS = 2_000
MAX_EXAMPLE_CHARS = 3_000
MAX_EXAMPLE_EXTRACTIONS = 24


@dataclass(frozen=True)
class ExtractionRecord:
    """A display-safe extraction and its optional exact source interval."""

    extraction_class: str
    extraction_text: str
    attributes: dict[str, Any]
    start: int | None
    end: int | None


@dataclass(frozen=True)
class Preset:
    """Inputs and reviewed cached output for one demonstration task."""

    source: str
    prompt: str
    example_text: str
    example_extractions: tuple[dict[str, Any], ...]
    cached_extractions: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class DemoPayload:
    """All synchronized UI outputs for one extraction result."""

    source: str
    prompt: str
    example_text: str
    example_json: str
    highlighted_html: str
    rows: list[list[str]]
    structured: list[dict[str, Any]]
    status: str


_PRESETS: dict[str, Preset] = {
    "Literature": Preset(
        source=(
            "Lady Juliet gazed longingly at the stars, her heart aching for "
            "Romeo. The quiet balcony became a bridge between hope and danger."
        ),
        prompt=(
            "Extract characters, emotions, relationships, and themes in order "
            "of appearance. Use exact source text and add concise attributes."
        ),
        example_text=(
            "ROMEO. But soft! What light through yonder window breaks? It is "
            "the east, and Juliet is the sun."
        ),
        example_extractions=(
            {
                "extraction_class": "character",
                "extraction_text": "ROMEO",
                "attributes": {"emotional_state": "wonder"},
            },
            {
                "extraction_class": "emotion",
                "extraction_text": "But soft!",
                "attributes": {"feeling": "gentle awe"},
            },
            {
                "extraction_class": "relationship",
                "extraction_text": "Juliet is the sun",
                "attributes": {"type": "metaphor"},
            },
        ),
        cached_extractions=(
            {
                "extraction_class": "character",
                "extraction_text": "Lady Juliet",
                "attributes": {"role": "protagonist"},
            },
            {
                "extraction_class": "emotion",
                "extraction_text": "gazed longingly at the stars",
                "attributes": {"feeling": "yearning"},
            },
            {
                "extraction_class": "character",
                "extraction_text": "Romeo",
                "attributes": {"role": "beloved"},
            },
            {
                "extraction_class": "theme",
                "extraction_text": "a bridge between hope and danger",
                "attributes": {"contrast": "hope versus danger"},
            },
        ),
    ),
    "Product review": Preset(
        source=(
            "After two weeks with the Atlas headphones, Priya praised the "
            "forty-hour battery life and clear calls, but found the clamping "
            "force uncomfortable during long flights."
        ),
        prompt=(
            "Extract products, people, product features, and sentiment. Keep "
            "each extraction grounded in exact text and explain sentiment in "
            "attributes."
        ),
        example_text=(
            "Marco loved the Nova camera's color science, although its menu "
            "system felt confusing."
        ),
        example_extractions=(
            {
                "extraction_class": "person",
                "extraction_text": "Marco",
                "attributes": {"role": "reviewer"},
            },
            {
                "extraction_class": "feature",
                "extraction_text": "color science",
                "attributes": {"sentiment": "positive"},
            },
            {
                "extraction_class": "feature",
                "extraction_text": "menu system",
                "attributes": {"sentiment": "negative"},
            },
        ),
        cached_extractions=(
            {
                "extraction_class": "product",
                "extraction_text": "Atlas headphones",
                "attributes": {"category": "audio"},
            },
            {
                "extraction_class": "person",
                "extraction_text": "Priya",
                "attributes": {"role": "reviewer"},
            },
            {
                "extraction_class": "feature",
                "extraction_text": "forty-hour battery life",
                "attributes": {"sentiment": "positive"},
            },
            {
                "extraction_class": "feature",
                "extraction_text": "clear calls",
                "attributes": {"sentiment": "positive"},
            },
            {
                "extraction_class": "feature",
                "extraction_text": "clamping force",
                "attributes": {"sentiment": "negative"},
            },
        ),
    ),
    "Research abstract": Preset(
        source=(
            "The ORBIT study enrolled 248 adults across six sites. Participants "
            "using the adaptive tutoring system showed an 18% improvement in "
            "assessment scores after eight weeks, with no serious adverse "
            "events reported."
        ),
        prompt=(
            "Extract study names, populations, interventions, outcomes, and "
            "safety statements. Preserve exact wording and capture quantities "
            "as attributes."
        ),
        example_text=(
            "The LUMEN trial followed 80 students using weekly retrieval "
            "practice and reported a 12% gain in final scores."
        ),
        example_extractions=(
            {
                "extraction_class": "study",
                "extraction_text": "LUMEN trial",
                "attributes": {"design": "longitudinal"},
            },
            {
                "extraction_class": "population",
                "extraction_text": "80 students",
                "attributes": {"count": "80"},
            },
            {
                "extraction_class": "outcome",
                "extraction_text": "12% gain in final scores",
                "attributes": {"change": "12%"},
            },
        ),
        cached_extractions=(
            {
                "extraction_class": "study",
                "extraction_text": "ORBIT study",
                "attributes": {"sites": "six"},
            },
            {
                "extraction_class": "population",
                "extraction_text": "248 adults",
                "attributes": {"count": "248"},
            },
            {
                "extraction_class": "intervention",
                "extraction_text": "adaptive tutoring system",
                "attributes": {"duration": "eight weeks"},
            },
            {
                "extraction_class": "outcome",
                "extraction_text": "18% improvement in assessment scores",
                "attributes": {"change": "18%"},
            },
            {
                "extraction_class": "safety",
                "extraction_text": "no serious adverse events reported",
                "attributes": {"serious_adverse_events": "none reported"},
            },
        ),
    ),
    "Clinical note": Preset(
        source=(
            "Patient started on lisinopril 40 mg daily for persistent "
            "hypertension. Reported mild dizziness since Tuesday and takes "
            "aspirin 81 mg every morning."
        ),
        prompt=(
            "Extract medications, conditions, and symptoms in order of "
            "appearance. Use exact source text and capture dosage, frequency, "
            "status, or onset as attributes."
        ),
        example_text=(
            "Started metformin 500 mg twice daily for type 2 diabetes; "
            "patient noted mild nausea after meals."
        ),
        example_extractions=(
            {
                "extraction_class": "medication",
                "extraction_text": "metformin",
                "attributes": {"dosage": "500 mg", "frequency": "twice daily"},
            },
            {
                "extraction_class": "condition",
                "extraction_text": "type 2 diabetes",
                "attributes": {"status": "active"},
            },
            {
                "extraction_class": "symptom",
                "extraction_text": "mild nausea",
                "attributes": {"onset": "after meals"},
            },
        ),
        cached_extractions=(
            {
                "extraction_class": "medication",
                "extraction_text": "lisinopril",
                "attributes": {"dosage": "40 mg", "frequency": "daily"},
            },
            {
                "extraction_class": "condition",
                "extraction_text": "persistent hypertension",
                "attributes": {"status": "active"},
            },
            {
                "extraction_class": "symptom",
                "extraction_text": "mild dizziness",
                "attributes": {"onset": "Tuesday"},
            },
            {
                "extraction_class": "medication",
                "extraction_text": "aspirin",
                "attributes": {"dosage": "81 mg", "frequency": "every morning"},
            },
        ),
    ),
}

PRESET_NAMES = tuple(_PRESETS)


def validate_source(source: str) -> str:
    """Validates source text without changing its character offsets."""
    if not source or not source.strip():
        raise ValueError("Enter source text before running an extraction.")
    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError(
            f"Source text is limited to {MAX_SOURCE_CHARS:,} characters in this demo."
        )
    return source


def validate_prompt(prompt: str) -> str:
    """Validates the extraction instruction used for live inference."""
    if not prompt or not prompt.strip():
        raise ValueError("Describe what LangExtract should extract.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"Extraction instructions are limited to {MAX_PROMPT_CHARS:,} characters."
        )
    return prompt.strip()


def parse_example_json(example_text: str, raw_json: str) -> list[dict[str, Any]]:
    """Parses and alignment-checks few-shot extractions from the editor."""
    if not example_text or not example_text.strip():
        raise ValueError("The few-shot example needs source text.")
    if len(example_text) > MAX_EXAMPLE_CHARS:
        raise ValueError(
            f"Few-shot text is limited to {MAX_EXAMPLE_CHARS:,} characters."
        )
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Few-shot extractions must be valid JSON: {error.msg}."
        ) from error
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Few-shot extractions must be a non-empty JSON array.")
    if len(parsed) > MAX_EXAMPLE_EXTRACTIONS:
        raise ValueError(f"Use at most {MAX_EXAMPLE_EXTRACTIONS} few-shot extractions.")

    normalized: list[dict[str, Any]] = []
    cursor = 0
    for item in parsed:
        if not isinstance(item, Mapping):
            raise ValueError("Every few-shot extraction must be a JSON object.")
        extraction_class = item.get("extraction_class")
        extraction_text = item.get("extraction_text")
        attributes = item.get("attributes", {})
        if not isinstance(extraction_class, str) or not extraction_class.strip():
            raise ValueError("Every extraction needs a non-empty extraction_class.")
        if not isinstance(extraction_text, str) or not extraction_text:
            raise ValueError("Every extraction needs a non-empty extraction_text.")
        if not isinstance(attributes, Mapping):
            raise ValueError("Extraction attributes must be a JSON object.")
        start = example_text.find(extraction_text, cursor)
        if start < 0:
            raise ValueError(
                "Few-shot extraction_text values must appear verbatim and in order "
                "in the example text."
            )
        cursor = start + len(extraction_text)
        normalized.append(
            {
                "extraction_class": extraction_class.strip(),
                "extraction_text": extraction_text,
                "attributes": dict(attributes),
            }
        )
    return normalized


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def records_from_extractions(
    source: str, extractions: Iterable[Any]
) -> list[ExtractionRecord]:
    """Converts LangExtract outputs without inventing missing source intervals."""
    records: list[ExtractionRecord] = []
    for extraction in extractions:
        extraction_class = str(_field(extraction, "extraction_class", "extraction"))
        extraction_text = str(_field(extraction, "extraction_text", ""))
        raw_attributes = _field(extraction, "attributes", {})
        attributes = dict(raw_attributes) if isinstance(raw_attributes, Mapping) else {}
        interval = _field(extraction, "char_interval")
        start = _field(interval, "start_pos") if interval is not None else None
        end = _field(interval, "end_pos") if interval is not None else None
        interval_is_exact = (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(source)
            and source[start:end] == extraction_text
        )
        records.append(
            ExtractionRecord(
                extraction_class=extraction_class,
                extraction_text=extraction_text,
                attributes=attributes,
                start=start if interval_is_exact else None,
                end=end if interval_is_exact else None,
            )
        )
    return records


def _cached_records(preset: Preset) -> list[ExtractionRecord]:
    records: list[ExtractionRecord] = []
    cursor = 0
    for item in preset.cached_extractions:
        text = str(item["extraction_text"])
        start = preset.source.find(text, cursor)
        if start < 0:
            raise ValueError(f"Cached extraction is not grounded: {text}")
        end = start + len(text)
        cursor = end
        records.append(
            ExtractionRecord(
                extraction_class=str(item["extraction_class"]),
                extraction_text=text,
                attributes=dict(item.get("attributes", {})),
                start=start,
                end=end,
            )
        )
    return records


def _mark_detail(record: ExtractionRecord) -> str:
    base = f"{record.extraction_class}: {record.extraction_text}"
    if not record.attributes:
        return base
    attrs = " · ".join(
        f"{key}: {_attribute_value(value)}"
        for key, value in record.attributes.items()
    )
    return f"{base} · {attrs}"


def _render_highlighted_with_indices(
    source: str, records: list[ExtractionRecord]
) -> tuple[str, set[int]]:
    tone_by_class: dict[str, int] = {}
    for record in records:
        tone_by_class.setdefault(record.extraction_class, len(tone_by_class) % 6)
    grounded = sorted(
        (
            (record_index, record)
            for record_index, record in enumerate(records)
            if record.start is not None and record.end is not None
        ),
        key=lambda item: (item[1].start, item[1].end),
    )
    parts = ['<div class="lx-document">']
    rendered_indices: set[int] = set()
    cursor = 0
    for record_index, record in grounded:
        assert record.start is not None and record.end is not None
        if record.start < cursor:
            continue
        rendered_indices.add(record_index)
        parts.append(escape(source[cursor : record.start]))
        tone = tone_by_class[record.extraction_class]
        detail = _mark_detail(record)
        parts.append(
            f'<mark class="lx-entity lx-tone-{tone}" '
            f'data-class="{escape(record.extraction_class)}" data-tone="{tone}" '
            f'data-record-index="{record_index}" tabindex="0" '
            f'aria-label="{escape(detail)}">'
            f"{escape(source[record.start : record.end])}</mark>"
        )
        cursor = record.end
    parts.append(escape(source[cursor:]))
    parts.append("</div>")
    return "".join(parts), rendered_indices


def render_highlighted_html(source: str, records: Iterable[ExtractionRecord]) -> str:
    """Renders exact grounded spans while escaping all model-controlled text."""
    rendered, _ = _render_highlighted_with_indices(source, list(records))
    return rendered


def _plural_class_name(extraction_class: str, count: int) -> str:
    if count == 1:
        return extraction_class
    if extraction_class.casefold() == "person":
        return "people"
    if extraction_class.endswith("y") and not extraction_class.endswith(
        ("ay", "ey", "iy", "oy", "uy")
    ):
        return f"{extraction_class[:-1]}ies"
    if extraction_class.endswith(("s", "x", "z", "ch", "sh")):
        return f"{extraction_class}es"
    return f"{extraction_class}s"


def _attribute_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def render_report_html(source: str, records: Iterable[ExtractionRecord]) -> str:
    """Renders the grounded document and accessible extraction detail cards."""
    records = list(records)
    tone_by_class: dict[str, int] = {}
    counts: dict[str, int] = {}
    for record in records:
        tone_by_class.setdefault(record.extraction_class, len(tone_by_class) % 6)
        counts[record.extraction_class] = counts.get(record.extraction_class, 0) + 1

    grounded_count = sum(
        record.start is not None and record.end is not None for record in records
    )
    parts = [
        '<section class="lx-report" aria-label="Extraction report">',
        '<header class="lx-report-head">',
        '<div><p class="lx-report-eyebrow">Source-grounded report</p>',
        "<h2>Extraction report</h2></div>",
        '<div class="lx-report-metrics" aria-label="Extraction summary">',
        f"<strong>{len(records)}</strong><span>extractions</span>",
        f"<strong>{grounded_count}</strong><span>grounded</span>",
        "</div></header>",
    ]
    if counts:
        interactive_legend = len(counts) > 1
        parts.append(
            '<div class="lx-legend" role="group" aria-label="Extraction classes">'
        )
        for extraction_class, count in counts.items():
            tone = tone_by_class[extraction_class]
            label = _plural_class_name(extraction_class, count)
            if interactive_legend:
                parts.append(
                    f'<button type="button" class="lx-legend-chip lx-tone-{tone}" '
                    f'data-tone="{tone}" data-class="{escape(extraction_class)}" '
                    f'aria-pressed="false" aria-label="{count} {escape(label)}">'
                    f"<strong>{count}</strong> {escape(label)}</button>"
                )
            else:
                parts.append(
                    f'<span class="lx-legend-chip lx-tone-{tone}" data-tone="{tone}" '
                    f'aria-label="{count} {escape(label)}">'
                    f"<strong>{count}</strong> {escape(label)}</span>"
                )
        parts.append("</div>")

    highlighted_html, rendered_indices = _render_highlighted_with_indices(
        source, records
    )
    if rendered_indices:
        hint = (
            "Filter by class chip, or select a card to jump to its source span."
            if len(counts) > 1
            else "Select a card to jump to its source span."
        )
        parts.append(f'<p class="lx-report-hint">{hint}</p>')
    parts.append(highlighted_html)
    if not records:
        parts.extend(
            [
                '<div class="lx-empty-state">',
                "<strong>No extractions found</strong>",
                "<span>Try more specific instructions or a richer few-shot "
                "example.</span>",
                "</div></section>",
            ]
        )
        return "".join(parts)

    parts.append('<div class="lx-cards" aria-label="Extraction details">')
    for record_index, record in enumerate(records):
        tone = tone_by_class[record.extraction_class]
        grounded = record.start is not None and record.end is not None
        is_linked_mark = record_index in rendered_indices
        grounded_attr = (
            ' data-grounded="true" role="button" tabindex="0"'
            if is_linked_mark
            else ""
        )
        parts.extend(
            [
                f'<article class="lx-card lx-card-tone-{tone}" '
                f'data-class="{escape(record.extraction_class)}" '
                f'data-tone="{tone}" data-record-index="{record_index}"'
                f"{grounded_attr}>",
                '<div class="lx-card-top">',
                f'<span class="lx-card-class">{escape(record.extraction_class)}</span>',
                (
                    '<span class="lx-grounding lx-grounded">Source grounded</span>'
                    if grounded
                    else '<span class="lx-grounding lx-ungrounded">Not grounded</span>'
                ),
                "</div>",
                f'<p class="lx-card-text">{escape(record.extraction_text)}</p>',
            ]
        )
        if record.attributes:
            parts.append('<dl class="lx-attributes">')
            for key, value in record.attributes.items():
                parts.extend(
                    [
                        "<div>",
                        f"<dt>{escape(str(key))}</dt>",
                        f"<dd>{escape(_attribute_value(value))}</dd>",
                        "</div>",
                    ]
                )
            parts.append("</dl>")
        parts.append("</article>")
    parts.append("</div></section>")
    return "".join(parts)


def records_to_rows(records: Iterable[ExtractionRecord]) -> list[list[str]]:
    """Returns rows for the extraction table."""
    rows: list[list[str]] = []
    for record in records:
        grounded = record.start is not None and record.end is not None
        span = f"{record.start}:{record.end}" if grounded else "Not available"
        attributes = " · ".join(
            f"{key}: {_attribute_value(value)}"
            for key, value in record.attributes.items()
        )
        rows.append(
            [
                record.extraction_class,
                record.extraction_text,
                attributes or "Not available",
                span,
                "Grounded" if grounded else "Ungrounded",
            ]
        )
    return rows


def records_to_json(records: Iterable[ExtractionRecord]) -> list[dict[str, Any]]:
    """Serializes extraction records for the structured-data view."""
    serialized: list[dict[str, Any]] = []
    for record in records:
        item = asdict(record)
        item["char_interval"] = (
            {"start_pos": record.start, "end_pos": record.end}
            if record.start is not None and record.end is not None
            else None
        )
        del item["start"]
        del item["end"]
        serialized.append(item)
    return serialized


def preset_payload(name: str) -> DemoPayload:
    """Builds the synchronized, cache-only initial view for a preset."""
    try:
        preset = _PRESETS[name]
    except KeyError as error:
        raise ValueError(f"Unknown preset: {name}") from error
    records = _cached_records(preset)
    return DemoPayload(
        source=preset.source,
        prompt=preset.prompt,
        example_text=preset.example_text,
        example_json=json.dumps(
            list(preset.example_extractions), ensure_ascii=False, indent=2
        ),
        highlighted_html=render_report_html(preset.source, records),
        rows=records_to_rows(records),
        structured=records_to_json(records),
        status=(
            f"**Reviewed example · {len(records)} extractions · "
            f"{len(records)} grounded**  \n"
            "Edit the task or source, then choose **Run live extraction**."
        ),
    )
