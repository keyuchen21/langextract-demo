import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from depth_lab import (
    DEFAULT_DEPTH_ROOT,
    DepthLab,
    DepthRecord,
    DepthSnapshot,
    _new_phase_copy,
    _phase_delta_label,
    build_depth_chart_html,
    build_depth_panel_html,
    build_depth_reader_html,
    load_depth_lab,
    merge_pass_records,
    records_from_langextract,
    wrap_act_scene_anchors,
)


class DepthMergeTest(unittest.TestCase):

    def test_merge_is_first_pass_wins_and_tracks_discovery_pass(self):
        passes = [
            [
                DepthRecord("character", "Romeo", {}, 0, 5, 1),
                DepthRecord("emotion", "sighs", {}, 6, 11, 1),
            ],
            [
                DepthRecord("relationship", "Romeo sighs", {}, 0, 11, 2),
                DepthRecord("character", "Juliet", {}, 12, 18, 2),
            ],
        ]

        merged = merge_pass_records(passes)

        self.assertEqual([record.extraction_text for record in merged], [
            "Romeo",
            "sighs",
            "Juliet",
        ])
        self.assertEqual([record.discovery_pass for record in merged], [1, 1, 2])

    def test_touching_half_open_intervals_do_not_overlap(self):
        passes = [
            [DepthRecord("character", "Romeo", {}, 0, 5, 1)],
            [DepthRecord("emotion", "sighs", {}, 5, 10, 2)],
        ]

        self.assertEqual(len(merge_pass_records(passes)), 2)

    def test_overlapping_records_within_one_pass_keep_first_listed(self):
        passes = [[
            DepthRecord("character", "Romeo", {}, 0, 5, 1),
            DepthRecord("relationship", "Romeo sighs", {}, 0, 11, 1),
        ]]

        merged = merge_pass_records(passes)

        self.assertEqual([record.extraction_text for record in merged], ["Romeo"])

    def test_langextract_conversion_keeps_only_exact_grounded_spans(self):
        source = "Romeo sighs."
        exact = type("Extraction", (), {
            "extraction_class": "character",
            "extraction_text": "Romeo",
            "attributes": {"role": "lead"},
            "char_interval": type("Interval", (), {"start_pos": 0, "end_pos": 5})(),
        })()
        mismatched = type("Extraction", (), {
            "extraction_class": "emotion",
            "extraction_text": "smiles",
            "attributes": {},
            "char_interval": type("Interval", (), {"start_pos": 6, "end_pos": 11})(),
        })()
        ungrounded = type("Extraction", (), {
            "extraction_class": "emotion",
            "extraction_text": "sad",
            "attributes": {},
            "char_interval": None,
        })()

        records = records_from_langextract(source, [exact, mismatched, ungrounded], 2)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].extraction_text, "Romeo")
        self.assertEqual(records[0].discovery_pass, 2)


class DepthArtifactTest(unittest.TestCase):

    def _refresh_checksum(
        self,
        root: Path,
        milestone: int,
        artifact: str = "records",
    ) -> None:
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        relative_path = manifest["milestones"][str(milestone)][artifact]
        manifest["milestones"][str(milestone)]["sha256"][artifact] = hashlib.sha256(
            (root / relative_path).read_bytes()
        ).hexdigest()
        manifest_path.write_text(json.dumps(manifest))

    def _write_fixture(self, root: Path) -> None:
        source = "Romeo sighs. Juliet answers."
        source_path = root / "romeo_and_juliet.txt"
        source_path.write_text(source)
        snapshots = {
            1: [
                {
                    "extraction_class": "character",
                    "extraction_text": "Romeo",
                    "attributes": {},
                    "start": 0,
                    "end": 5,
                    "discovery_pass": 1,
                }
            ],
            3: [
                {
                    "extraction_class": "character",
                    "extraction_text": "Romeo",
                    "attributes": {},
                    "start": 0,
                    "end": 5,
                    "discovery_pass": 1,
                },
                {
                    "extraction_class": "character",
                    "extraction_text": "Juliet",
                    "attributes": {},
                    "start": 13,
                    "end": 19,
                    "discovery_pass": 2,
                },
            ],
            5: [
                {
                    "extraction_class": "character",
                    "extraction_text": "Romeo",
                    "attributes": {},
                    "start": 0,
                    "end": 5,
                    "discovery_pass": 1,
                },
                {
                    "extraction_class": "character",
                    "extraction_text": "Juliet",
                    "attributes": {},
                    "start": 13,
                    "end": 19,
                    "discovery_pass": 2,
                },
                {
                    "extraction_class": "emotion",
                    "extraction_text": "answers",
                    "attributes": {"feeling": "responsive"},
                    "start": 20,
                    "end": 27,
                    "discovery_pass": 4,
                },
            ],
            10: [
                {
                    "extraction_class": "character",
                    "extraction_text": "Romeo",
                    "attributes": {},
                    "start": 0,
                    "end": 5,
                    "discovery_pass": 1,
                },
                {
                    "extraction_class": "character",
                    "extraction_text": "Juliet",
                    "attributes": {},
                    "start": 13,
                    "end": 19,
                    "discovery_pass": 2,
                },
                {
                    "extraction_class": "emotion",
                    "extraction_text": "answers",
                    "attributes": {"feeling": "responsive"},
                    "start": 20,
                    "end": 27,
                    "discovery_pass": 4,
                },
            ],
        }
        files = {}
        for milestone, records in snapshots.items():
            records_path = root / f"depth_pass_{milestone}.records.json"
            records_path.write_text(json.dumps(records))
            jsonl_path = root / f"depth_pass_{milestone}.jsonl"
            jsonl_path.write_text("{}\n")
            html_path = root / f"depth_pass_{milestone}.html"
            html_path.write_text("<html></html>")
            files[str(milestone)] = {
                "records": records_path.name,
                "jsonl": jsonl_path.name,
                "html": html_path.name,
                "sha256": {
                    "records": hashlib.sha256(records_path.read_bytes()).hexdigest(),
                    "jsonl": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
                    "html": hashlib.sha256(html_path.read_bytes()).hexdigest(),
                },
            }
        manifest = {
            "title": "Romeo and Juliet",
            "source_file": source_path.name,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "model_id": "test-model",
            "generated_at": "2026-07-23T00:00:00Z",
            "counts_by_pass": [1, 2, 2, 3, 3, 3, 3, 3, 3, 3],
            "milestones": files,
            "prompt": "Extract characters, emotions, and relationships.",
            "settings": {
                "max_char_buffer": 1000,
                "max_workers": 20,
                "temperature": 0.5,
                "extraction_passes": 10,
            },
            "workload": {
                "source_chunks_per_pass": 1,
                "total_chunk_passes": 10,
                "parse_warnings_by_pass": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "total_parse_warnings": 0,
                "provider_retry_count": 0,
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest))

    def test_loader_validates_nested_snapshots_and_source_checksum(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)

            lab = load_depth_lab(root)

            self.assertEqual(lab.snapshot(1).count, 1)
            self.assertEqual(lab.snapshot(3).introduced_count, 1)
            self.assertEqual(lab.snapshot(5).count, 3)
            self.assertEqual(lab.snapshot(5).class_counts["character"], 2)
            self.assertEqual(lab.snapshot(10).count, 3)

            (root / "romeo_and_juliet.txt").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_depth_lab(root)

    def test_shipped_depth_artifacts_pass_all_loader_checks(self):
        lab = load_depth_lab(DEFAULT_DEPTH_ROOT)

        self.assertEqual(lab.counts_by_pass[-1], 1631)
        self.assertEqual(tuple(lab.snapshots), (1, 3, 5, 10))
        self.assertEqual(lab.workload["source_characters"], len(lab.source))

    def test_loader_rejects_tampered_download_artifact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            (root / "depth_pass_3.html").write_text("<html>tampered</html>")

            with self.assertRaisesRegex(ValueError, "artifact checksum"):
                load_depth_lab(root)

    def test_loader_rejects_ungrounded_or_count_inconsistent_records(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            path = root / "depth_pass_3.records.json"
            records = json.loads(path.read_text())
            records[1]["extraction_text"] = "Juliex"
            path.write_text(json.dumps(records))
            self._refresh_checksum(root, 3)

            with self.assertRaisesRegex(ValueError, "exact source"):
                load_depth_lab(root)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            path = root / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["counts_by_pass"][2] = 99
            path.write_text(json.dumps(manifest))

            with self.assertRaisesRegex(ValueError, "counts_by_pass"):
                load_depth_lab(root)

    def test_loader_rejects_non_nested_milestones(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            path = root / "depth_pass_3.records.json"
            records = json.loads(path.read_text())
            records[0]["start"] = 6
            records[0]["end"] = 11
            records[0]["extraction_text"] = "sighs"
            path.write_text(json.dumps(records))
            self._refresh_checksum(root, 3)

            with self.assertRaisesRegex(ValueError, "nested"):
                load_depth_lab(root)


class DepthPresentationTest(unittest.TestCase):

    def test_baseline_delta_label_does_not_reference_pass_zero(self):
        self.assertEqual(_phase_delta_label(1, 0), "passes · baseline")
        self.assertEqual(_phase_delta_label(3, 1), "Since pass 1")

    def test_baseline_phase_copy_is_not_described_as_additional(self):
        self.assertEqual(
            _new_phase_copy(1, 969),
            "One full pass found 969 grounded mentions.",
        )
        self.assertEqual(
            _new_phase_copy(3, 265),
            "265 more mentions were found in passes 2–3.",
        )
        self.assertEqual(
            _new_phase_copy(5, 145),
            "145 more mentions were found in passes 4–5.",
        )
        self.assertEqual(
            _new_phase_copy(10, 50),
            "50 more mentions were found in passes 6–10.",
        )

    def test_act_navigation_skips_table_of_contents(self):
        source = (
            "CONTENTS\nTHE PROLOGUE.\nACT I\nACT II\n\n"
            "THE PROLOGUE\nTwo households\n\nACT I\n\nSCENE I.\n"
            "ACT II\nA chorus appears\n\nSCENE I."
        )

        rendered = wrap_act_scene_anchors(source, "lx-p3")

        self.assertIn("CONTENTS\nTHE PROLOGUE.\nACT I\nACT II", rendered)
        self.assertNotIn(
            'CONTENTS\nTHE PROLOGUE.\n<span id="lx-p3-act-1"', rendered
        )
        self.assertIn(
            'Two households\n\n<span id="lx-p3-act-1" '
            'class="lx-act-anchor" tabindex="-1">'
            "ACT I</span>",
            rendered,
        )
        self.assertIn(
            '<span id="lx-p3-act-2" class="lx-act-anchor" tabindex="-1">'
            "ACT II</span>"
            "\nA chorus appears\n\nSCENE I.",
            rendered,
        )

    def test_chart_exposes_all_passes_and_selected_milestone(self):
        rendered = build_depth_chart_html(
            [10, 16, 20, 23, 25, 26, 27, 28, 28, 29],
            selected_pass=10,
        )

        self.assertIn('aria-label="Cumulative grounded mentions by pass"', rendered)
        self.assertIn("Pass 1", rendered)
        self.assertIn("Pass 10", rendered)
        self.assertIn('data-selected="true"', rendered)
        self.assertIn("Cumulative grounded mentions", rendered)
        self.assertIn("lx-depth-chart-wide", rendered)
        self.assertIn("lx-depth-chart-narrow", rendered)
        self.assertIn('class="lx-depth-zero-line"', rendered)
        self.assertIn(
            '<text x="658.0" y="237" text-anchor="middle">Pass 10</text>',
            rendered,
        )
        self.assertIn(
            '<text x="334.0" y="267" text-anchor="middle">P10</text>',
            rendered,
        )
        self.assertIn("+6", rendered)
        self.assertIn("+4", rendered)
        self.assertIn("+3", rendered)
        self.assertIn("+2", rendered)
        self.assertIn("+1", rendered)
        self.assertEqual(rendered.count(">26</text>"), 1)
        self.assertEqual(rendered.count(">29</text>"), 2)

    def test_reader_escapes_source_and_identifies_new_mentions(self):
        source = "<script>x</script> Romeo sighs"
        start = source.index("Romeo")
        records = [
            DepthRecord("character", "Romeo", {"role": "<lead>"}, start, start + 5, 1),
            DepthRecord("emotion", "sighs", {}, start + 6, start + 11, 3),
        ]

        rendered = build_depth_reader_html(source, records, selected_pass=3)

        self.assertIn("&lt;script&gt;x&lt;/script&gt;", rendered)
        self.assertNotIn("<script>x</script>", rendered)
        self.assertIn('data-new="true"', rendered)
        self.assertIn("First found in pass 3", rendered)
        self.assertIn("&lt;lead&gt;", rendered)
        self.assertIn('tabindex="0"', rendered)
        self.assertIn('data-new="true" tabindex="-1"', rendered)
        self.assertNotIn('data-detail="', rendered)
        self.assertNotIn(' title="', rendered)
        self.assertIn("color shows its type", rendered)
        self.assertIn(
            "A double underline means it was first found in passes 2–3.",
            rendered,
        )
        self.assertIn(
            "Double underline · first found in passes 2–3",
            rendered,
        )
        self.assertIn('class="lx-depth-mark lx-tone-0"', rendered)
        self.assertIn('class="lx-depth-mark lx-tone-1"', rendered)
        self.assertIn('id="lx-p3-new-0"', rendered)
        self.assertIn('href="#lx-p3-act-1"', rendered)
        self.assertIn('id="lx-p3-lens-character"', rendered)
        self.assertIn('class="lx-mark-nav"', rendered)
        self.assertIn('data-reader="lx-p3-reader"', rendered)
        self.assertIn('data-direction="previous"', rendered)
        self.assertIn('data-direction="next"', rendered)
        self.assertIn('id="lx-p3-mark-position"', rendered)
        self.assertIn('aria-live="polite"', rendered)

    def test_milestone_five_marks_pass_four_as_new_since_milestone_three(self):
        source = "Romeo sighs"
        records = [
            DepthRecord("character", "Romeo", {}, 0, 5, 1),
            DepthRecord("emotion", "sighs", {}, 6, 11, 4),
        ]

        rendered = build_depth_reader_html(source, records, selected_pass=5)

        self.assertIn('data-new="true"', rendered)
        self.assertIn("First found in pass 4", rendered)
        self.assertIn('id="lx-p5-new-0"', rendered)
        self.assertIn(
            "Double underline · first found in passes 4–5",
            rendered,
        )

    def test_pass_ten_marks_pass_six_as_new_since_pass_five(self):
        source = "Romeo sighs"
        records = [
            DepthRecord("character", "Romeo", {}, 0, 5, 1),
            DepthRecord("emotion", "sighs", {}, 6, 11, 6),
        ]

        rendered = build_depth_reader_html(source, records, selected_pass=10)

        self.assertIn('data-new="true"', rendered)
        self.assertIn("First found in pass 6", rendered)
        self.assertIn('id="lx-p10-new-0"', rendered)
        self.assertIn(
            "Double underline · first found in passes 6–10",
            rendered,
        )

    def test_baseline_reader_does_not_describe_every_highlight_as_new(self):
        source = "Romeo sighs"
        records = [
            DepthRecord("character", "Romeo", {}, 0, 5, 1),
            DepthRecord("emotion", "sighs", {}, 6, 11, 1),
        ]

        rendered = build_depth_reader_html(source, records, selected_pass=1)

        self.assertNotIn('data-new="true"', rendered)
        self.assertNotIn("Double underline", rendered)
        self.assertNotIn("Jump to first new mention", rendered)
        self.assertIn(
            "Each highlight is one mention tied to its exact source words",
            rendered,
        )
        self.assertIn('id="lx-p1-new-0"', rendered)
        self.assertIn("Skip past the annotated play", rendered)

    def test_reader_handles_overlaps_without_duplicating_source(self):
        source = "Romeo sighs"
        records = [
            DepthRecord("character", "Romeo", {}, 0, 5, 1),
            DepthRecord("relationship", "Romeo sighs", {}, 0, 11, 2),
        ]

        rendered = build_depth_reader_html(source, records, selected_pass=3)

        self.assertEqual(rendered.count(">Romeo</mark>"), 1)
        self.assertNotIn('data-class="relationship"', rendered)
        self.assertEqual(rendered.count("sighs"), 1)

    def test_reader_trims_source_padding_without_shifting_spans(self):
        source = " \n\nRomeo"
        records = [
            DepthRecord("character", "Romeo", {}, 3, 8, 1),
        ]

        rendered = build_depth_reader_html(source, records, selected_pass=1)

        self.assertIn(
            '<pre class="lx-depth-text" tabindex="0"><mark',
            rendered,
        )
        self.assertIn(">Romeo</mark>", rendered)

    def test_reader_escapes_hostile_extraction_class(self):
        source = "Romeo"
        records = [
            DepthRecord("<img onerror=alert(1)>", "Romeo", {}, 0, 5, 1),
        ]

        rendered = build_depth_reader_html(source, records, selected_pass=1)

        self.assertIn("&lt;img onerror=alert(1)&gt;", rendered)
        self.assertNotIn("<img onerror", rendered)

    def test_panels_namespace_navigation_and_link_new_mentions_in_reading_order(self):
        source = "Juliet greets Romeo and sighs."
        juliet = DepthRecord("character", "Juliet", {}, 0, 6, 2)
        romeo = DepthRecord("character", "Romeo", {}, 14, 19, 2)
        sighs = DepthRecord("emotion", "sighs", {}, 24, 29, 3)
        snapshot = DepthSnapshot(
            pass_count=3,
            records=(romeo, sighs, juliet),
            introduced_count=3,
            class_counts={"character": 2, "emotion": 1},
            jsonl_path=Path("unused.jsonl"),
            html_path=Path("unused.html"),
        )
        lab = DepthLab(
            root=Path("."),
            title="Romeo and Juliet",
            source=source,
            model_id="test-model",
            generated_at="2026-07-24T00:00:00Z",
            counts_by_pass=(0, 2, 3, 3, 3, 3, 3, 3, 3, 3),
            prompt="Extract.",
            settings={"temperature": 0.5, "max_char_buffer": 1000},
            workload={
                "source_words": 5,
                "source_chunks_per_pass": 146,
                "total_chunk_passes": 1460,
                "total_parse_warnings": 2,
                "provider_retry_count": 1,
            },
            snapshots={3: snapshot},
        )

        rendered = build_depth_panel_html(lab, 3)

        self.assertIn('href="#lx-p3-new-0"', rendered)
        self.assertIn('href="#lx-p3-new-1"', rendered)
        self.assertIn('href="#lx-p3-new-2"', rendered)
        first_link = rendered.index('href="#lx-p3-new-0"')
        second_link = rendered.index('href="#lx-p3-new-1"')
        self.assertLess(rendered.index("<q>Juliet</q>", first_link), second_link)
        self.assertIn("<q>Romeo</q>", rendered[second_link:])
        self.assertIn("First 3 of 3 · in reading order", rendered)
        self.assertIn("first found in pass 2", rendered)
        self.assertNotIn("first seen", rendered)
        self.assertIn('id="lx-p3-after-reader"', rendered)
        self.assertIn("Added in passes 2–3", rendered)
        self.assertIn("146 chunks of up to 1,000 characters", rendered)
        self.assertIn("Two of the 1,460 responses could not be parsed", rendered)
        self.assertIn("one request was retried automatically", rendered)
        self.assertIn("What the counts mean.", rendered)
        self.assertIn("broader coverage, not higher accuracy", rendered)
        self.assertNotIn("Chunk-passes", rendered)
        self.assertNotIn("Parse skips", rendered)
        self.assertNotIn("Provider retries", rendered)
        self.assertNotIn("Coverage—not accuracy", rendered)
        self.assertNotIn("new this phase", rendered.lower())
        self.assertNotIn("this milestone", rendered.lower())

        other = wrap_act_scene_anchors("ACT I", "lx-p1")
        self.assertIn('id="lx-p1-act-1"', other)
        self.assertNotIn('id="lx-p3-act-1"', other)

    def test_baseline_panel_is_presented_as_a_baseline_not_an_increment(self):
        record = DepthRecord("character", "Romeo", {}, 0, 5, 1)
        snapshot = DepthSnapshot(
            pass_count=1,
            records=(record,),
            introduced_count=1,
            class_counts={"character": 1},
            jsonl_path=Path("unused.jsonl"),
            html_path=Path("unused.html"),
        )
        lab = DepthLab(
            root=Path("."),
            title="Romeo and Juliet",
            source="Romeo",
            model_id="test-model",
            generated_at="2026-07-24T00:00:00Z",
            counts_by_pass=(1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
            prompt="Extract.",
            settings={"temperature": 0.5, "max_char_buffer": 1000},
            workload={
                "source_words": 1,
                "source_chunks_per_pass": 1,
                "total_chunk_passes": 10,
                "total_parse_warnings": 0,
                "provider_retry_count": 0,
            },
            snapshots={1: snapshot},
        )

        rendered = build_depth_panel_html(lab, 1)

        self.assertIn("<strong>1 of 10</strong><span>passes · baseline", rendered)
        self.assertIn("Representative first-pass extractions", rendered)
        self.assertIn("One full pass found 1 grounded mention.", rendered)
        self.assertNotIn("Added in passes", rendered)
        self.assertNotIn("Jump to first new mention", rendered)


class DepthUiContractTest(unittest.TestCase):

    def test_app_uses_client_side_labs_and_pass_tabs_with_honest_copy(self):
        source = Path(__file__).with_name("app.py").read_text()
        depth_source = Path(__file__).with_name("depth_lab.py").read_text()
        combined = source + depth_source

        # Playground opens first because it is the only lab with no annotated
        # play to fetch. Declaration order below is unchanged.
        self.assertIn(
            'with gr.Tabs(selected="examples", elem_id="lab-tabs")',
            source,
        )
        context_tab = source.index('"Optimized Context",')
        multi_pass_tab = source.index('"Multi-pass",')
        examples_tab = source.index('"Playground",')
        self.assertLess(context_tab, multi_pass_tab)
        self.assertLess(multi_pass_tab, examples_tab)
        self.assertIn('"Multi-pass"', source)
        self.assertIn('"Optimized Context"', source)
        self.assertIn('"Playground"', source)
        self.assertEqual(source.count("Long document example"), 2)
        self.assertNotIn("Romeo &amp; Juliet · long context example", source)
        self.assertNotIn("controlled comparison", source.lower())
        self.assertNotIn('"Multi-pass Extraction"', source)
        self.assertNotIn('"More Examples"', source)
        self.assertNotIn('"Examples"', source)
        self.assertNotIn('"Small Context"', source)
        self.assertNotIn('"Leverage Small Context"', source)
        self.assertIn("Context size per request", source)
        self.assertIn('with gr.Tabs(selected="chunk-200"', source)
        self.assertNotIn('with gr.Tabs(selected="chunk-1000"', source)
        self.assertIn("model's context-window limit", source)
        self.assertRegex(
            source,
            r"See\s+Optimized Context for how request size affects recall",
        )
        self.assertNotIn("parallel workers</span>", source)
        self.assertIn("Parallel extraction across the input", source)
        self.assertIn(
            "LangExtract splits the input",
            source,
        )
        self.assertRegex(
            source,
            r"Smaller contexts let each call focus on\s+fewer tokens",
        )
        self.assertRegex(
            source,
            r"fewer tokens, which can improve recall",
        )
        self.assertRegex(
            source,
            r"LangExtract\s+parallelizes that work across more model requests",
        )
        self.assertNotIn("in this study", source)
        self.assertNotIn("at the cost of", source)
        self.assertNotIn("—", source)
        self.assertNotIn(
            "runs many requests in parallel. Context size here is",
            source,
        )
        self.assertNotIn("stronger extraction", source)
        self.assertNotIn('int(_CHUNK_LAB.settings["max_workers"])', source)
        self.assertIn("@media (prefers-reduced-motion: reduce)", source)
        self.assertIn(
            ".lx-depth-text { scroll-behavior: auto; }",
            source,
        )
        self.assertNotIn("scroll-behavior: smooth", source)
        self.assertNotIn(".lx-depth-reader:has(", source)
        self.assertIn("const readerMarks = new WeakMap();", source)
        self.assertIn("reader.dataset.activeClass = event.target.value", source)
        self.assertIn(
            'id="lx-star-count" hidden',
            source,
        )
        self.assertIn(
            "https://api.github.com/repos/google/langextract",
            source,
        )
        self.assertIn("sessionStorage", source)
        star_markup = re.search(
            r'<a class="lx-link-primary lx-star".*?</a>',
            source,
            re.DOTALL,
        )
        self.assertIsNotNone(star_markup)
        self.assertIn("View on GitHub", star_markup.group())
        self.assertNotIn("Star on GitHub", star_markup.group())
        self.assertRegex(
            star_markup.group(),
            r'id="lx-star-count" hidden><span[^>]*>★</span>'
            r'<span class="lx-star-number"></span>',
        )
        self.assertNotRegex(star_markup.group(), r"\d[\d,.]*[Kk]?")
        self.assertIn('node.querySelector(".lx-star-number")', source)
        self.assertIn(
            'with gr.Tabs(selected="pass-1", elem_id="pass-tabs")',
            source,
        )
        self.assertIn("for milestone in MILESTONES", source)
        self.assertIn("10 passes", source)
        self.assertIn("build_depth_panel_html", source)
        self.assertIn("Grounded mentions", combined)
        self.assertIn("What the counts mean", combined)
        self.assertIn("broader coverage", combined)
        self.assertIn("not higher accuracy", combined)
        self.assertNotIn("Coverage—not accuracy", combined)
        self.assertNotIn("Double underline · new this milestone", combined)
        self.assertNotIn("Skip annotated text", combined)
        self.assertNotIn("<dt>Parse skips</dt>", combined)
        self.assertNotIn("<dt>Provider retries</dt>", combined)
        self.assertNotIn("<dt>Chunk-passes</dt>", combined)
        self.assertNotIn('choices=["1 pass", "3 passes", "5 passes"]', source)
        self.assertNotIn("DownloadButton", source)
        self.assertNotIn("Download annotated HTML", source)
        self.assertNotIn("Download JSONL", source)
        self.assertNotIn("load_depth_milestone", source)
        self.assertNotIn("depth_picker.change", source)
        self.assertRegex(
            source,
            r"results after 1, 3, 5, and 10 passes across the complete\s+input",
        )
        self.assertIn("passes, not four separate runs", combined)
        self.assertIn("temperature", combined)
        self.assertIn('api_name="extract"', source)
        self.assertIn('api_name="load_preset"', source)
        self.assertIn('show_progress="hidden"', source)
        self.assertIn("Multi-pass artifacts are unavailable", source)
        self.assertIn("except (OSError, ValueError)", source)
        self.assertNotIn("No model call to explore", source)
        self.assertNotIn("Precomputed results", source)
        self.assertIn("10 passes", source)
        self.assertIn("Explore multi-pass extraction", source)
        self.assertNotIn("Improve extraction with multiple passes", source)
        self.assertRegex(
            source,
            r"LangExtract can make multiple passes over the same text to\s+"
            r"surface additional grounded mentions",
        )
        self.assertNotIn("approach its plateau", source)
        self.assertNotIn("precomputed so you can explore it instantly", source)
        self.assertIn("never uses one giant context", source)
        self.assertIn("requests per pass</span>", source)
        self.assertIn("scroll-margin-top: 90px", source)
        self.assertIn("font-size: 16px", source)
        self.assertNotIn("-webkit-line-clamp", source)
        self.assertIn(
            "@media (min-width: 721px) and (max-width: 1050px)",
            source,
        )
        self.assertRegex(
            source,
            r"(?s)@media \(min-width: 721px\) and \(max-width: 1050px\)"
            r"\s*\{.*?\.lx-depth-intro\s*\{\s*display: block;",
        )
        tablet_rules = source.split(
            "@media (min-width: 721px) and (max-width: 1050px)",
            1,
        )[1].split("@media (max-width: 720px)", 1)[0]
        self.assertRegex(
            tablet_rules,
            r"\.lx-depth-grid,\s*\.lx-chunk-grid\s*\{\s*"
            r"display: block;",
        )
        self.assertIn("grid-template-columns: 1fr;", tablet_rules)
        self.assertRegex(
            tablet_rules,
            r"\.lx-depth-reader header\s*\{\s*display: block;",
        )
        self.assertIn('Google release blog <span aria-hidden="true">↗</span>', source)
        self.assertIn('"Few-shot example",', source)
        self.assertIn("open=True", source)
        self.assertNotIn("Few-shot example · advanced", source)
        self.assertRegex(
            source,
            r"edit the source text,\s+instructions, or few-shot example",
        )
        self.assertRegex(
            source,
            r"Run live extraction with\s+\{_MODEL_ID\}",
        )
        self.assertNotIn("<strong>{_MODEL_ID}</strong>", source)
        self.assertRegex(
            source,
            r"check every extraction against its source\s+span",
        )
        self.assertIn(".lx-inputs .cm-editor", source)
        self.assertIn("max-height: 180px", source)
        self.assertIn(
            'aria-label="Google release blog: official LangExtract announcement '
            'on the Google Developers Blog"',
            source,
        )
        self.assertIn("https://x.com/intent/post?text=", source)
        self.assertIn("%23LangExtract", source)
        self.assertIn("%23NeurIPS2026", source)
        self.assertIn("%40AkshayGoelMD", source)
        self.assertIn("%40GoogleResearch", source)
        self.assertIn(
            "open-source%20Python%20library%20for%20LLM%20extraction"
            "%20with%20exact%20source%20grounding",
            source,
        )
        self.assertIn("google-langextract.hf.space", source)
        self.assertIn("google%2Flangextract", source)
        self.assertNotIn("%E2%AD%90", source)
        self.assertNotIn("%F0%9F%A7%AA", source)
        self.assertNotIn("Live%20demo", source)
        self.assertIn("Share at NeurIPS", source)
        self.assertNotIn("twitter.com", source)
        self.assertIn("Source-grounded report", depth_source)
        self.assertIn("extraction report through pass", depth_source)
        self.assertIn("lx-class-lens", depth_source)
        self.assertIn(".lx-skip-reader:focus-visible", source)
        self.assertIn(
            """.lx-depth-mark:target::after {
  top: calc(100% + 7px);
  bottom: auto;
}""",
            source,
        )
        self.assertIn(
            """.lx-depth-mark[data-new="true"] {
  text-decoration-line: underline;
  text-decoration-style: double;
  text-decoration-color: var(--lx-purple);""",
            source,
        )
        self.assertNotIn(
            "text-decoration: underline double var(--lx-purple)",
            source,
        )
        self.assertIn(
            "#lab-tabs > .tab-wrapper > .tab-container",
            source,
        )
        self.assertIn(
            "#pass-tabs > .tab-wrapper > .tab-container",
            source,
        )


if __name__ == "__main__":
    unittest.main()
