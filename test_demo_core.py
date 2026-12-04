import ast
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest

import demo_core


class DemoCoreTest(unittest.TestCase):

    def test_validate_source_enforces_empty_and_size_boundaries(self):
        with self.assertRaisesRegex(ValueError, "source text"):
            demo_core.validate_source("   ")

        accepted = "a" * demo_core.MAX_SOURCE_CHARS
        self.assertEqual(demo_core.validate_source(accepted), accepted)

        with self.assertRaisesRegex(ValueError, "6,000"):
            demo_core.validate_source(accepted + "a")

    def test_parse_example_json_requires_verbatim_ordered_extractions(self):
        example_text = "Maya shipped Atlas on Tuesday."
        valid_json = json.dumps(
            [
                {
                    "extraction_class": "person",
                    "extraction_text": "Maya",
                    "attributes": {"role": "owner"},
                },
                {
                    "extraction_class": "product",
                    "extraction_text": "Atlas",
                    "attributes": {"status": "shipped"},
                },
            ]
        )

        parsed = demo_core.parse_example_json(example_text, valid_json)

        self.assertEqual(
            [item["extraction_text"] for item in parsed], ["Maya", "Atlas"]
        )

        non_verbatim = valid_json.replace("Atlas", "Project Atlas")
        with self.assertRaisesRegex(ValueError, "verbatim"):
            demo_core.parse_example_json(example_text, non_verbatim)

    def test_records_from_extractions_never_fabricates_grounding(self):
        source = "Orion launched in Berlin."
        grounded = SimpleNamespace(
            extraction_class="product",
            extraction_text="Orion",
            attributes={"status": "launched"},
            char_interval=SimpleNamespace(start_pos=0, end_pos=5),
        )
        ungrounded = SimpleNamespace(
            extraction_class="city",
            extraction_text="Munich",
            attributes={},
            char_interval=None,
        )

        records = demo_core.records_from_extractions(source, [grounded, ungrounded])

        self.assertEqual((records[0].start, records[0].end), (0, 5))
        self.assertIsNone(records[1].start)
        self.assertIsNone(records[1].end)

    def test_highlight_html_escapes_source_and_ignores_ungrounded_records(self):
        source = "<script>alert(1)</script> Orion"
        grounded_start = source.index("Orion")
        records = [
            demo_core.ExtractionRecord(
                extraction_class="product",
                extraction_text="Orion",
                attributes={"status": "<ready>"},
                start=grounded_start,
                end=grounded_start + len("Orion"),
            ),
            demo_core.ExtractionRecord(
                extraction_class="city",
                extraction_text="Berlin",
                attributes={},
                start=None,
                end=None,
            ),
        ]

        rendered = demo_core.render_highlighted_html(source, records)

        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertIn(">Orion</mark>", rendered)
        self.assertNotIn(">Berlin</mark>", rendered)

    def test_cached_preset_payload_is_deterministic_and_grounded(self):
        first = demo_core.preset_payload("Literature")
        second = demo_core.preset_payload("Literature")

        self.assertEqual(first, second)
        self.assertIn("Reviewed example", first.status)
        self.assertNotIn("Cached", first.status)
        self.assertGreater(len(first.rows), 0)
        self.assertTrue(all(row[-1] == "Grounded" for row in first.rows))
        self.assertIn("<mark", first.highlighted_html)

    def test_report_groups_class_colors_and_surfaces_grounding_details(self):
        source = "Maya shipped Atlas while Maya celebrated."
        records = [
            demo_core.ExtractionRecord(
                extraction_class="person",
                extraction_text="Maya",
                attributes={"role": "owner"},
                start=0,
                end=4,
            ),
            demo_core.ExtractionRecord(
                extraction_class="product",
                extraction_text="Atlas",
                attributes={"status": "shipped"},
                start=13,
                end=18,
            ),
            demo_core.ExtractionRecord(
                extraction_class="person",
                extraction_text="Maya",
                attributes={"mood": "proud"},
                start=25,
                end=29,
            ),
            demo_core.ExtractionRecord(
                extraction_class="place",
                extraction_text="Berlin",
                attributes={},
                start=None,
                end=None,
            ),
        ]

        rendered = demo_core.render_report_html(source, records)

        self.assertIn('aria-label="Extraction summary"', rendered)
        self.assertIn('aria-label="2 people"', rendered)
        self.assertIn("Source grounded", rendered)
        self.assertIn("Not grounded", rendered)
        self.assertIn("role", rendered)
        self.assertIn("owner", rendered)
        self.assertIn("Berlin", rendered)
        self.assertEqual(rendered.count('data-class="person" data-tone="0"'), 4)
        self.assertEqual(rendered.count('data-record-index="0"'), 2)
        self.assertEqual(rendered.count('data-record-index="1"'), 2)
        self.assertEqual(rendered.count('data-record-index="2"'), 2)
        self.assertEqual(rendered.count('data-record-index="3"'), 1)
        self.assertEqual(rendered.count('data-grounded="true"'), 3)
        self.assertIn('aria-label="person: Maya · role: owner"', rendered)

    def test_overlapping_grounded_record_card_is_not_marked_clickable(self):
        source = "Lady Juliet smiled."
        records = [
            demo_core.ExtractionRecord("character", "Lady Juliet", {}, 0, 11),
            demo_core.ExtractionRecord("character", "Juliet", {}, 5, 11),
        ]

        rendered = demo_core.render_report_html(source, records)

        self.assertEqual(rendered.count("<mark"), 1)
        self.assertEqual(rendered.count('data-grounded="true"'), 1)

    def test_report_has_a_helpful_empty_state(self):
        rendered = demo_core.render_report_html("No entities here.", [])

        self.assertIn("No extractions found", rendered)
        self.assertIn("Try more specific instructions", rendered)
        self.assertIn("No entities here.", rendered)

    def test_table_formats_attributes_for_people(self):
        records = [
            demo_core.ExtractionRecord(
                extraction_class="person",
                extraction_text="Maya",
                attributes={"role": "owner", "sentiment": "positive"},
                start=0,
                end=4,
            )
        ]

        rows = demo_core.records_to_rows(records)

        self.assertEqual(rows[0][2], "role: owner · sentiment: positive")


class AppUiContractTest(unittest.TestCase):

    def test_ui_uses_a_branded_theme_and_report_first(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn("gr.themes.Soft", source)
        self.assertIn('with gr.Tab("Report")', source)
        self.assertIn("gr.Radio(", source)
        self.assertIn(".lx-document {\n  border-color: #36445e;", source)

    def test_resource_links_keep_button_styling_in_every_browser_state(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn(".lx-links a:visited", source)
        self.assertIn(".lx-links a.lx-link-primary:visited", source)
        self.assertIn(".lx-links a.lx-link-primary:active", source)
        self.assertIn(".lx-links a.lx-link-primary span", source)
        self.assertIn("color: inherit !important", source)
        self.assertIn("outline: 2px solid", source)

    def test_conference_shell_supports_theme_navigation_qr_and_x_share(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn(":root {\n  color-scheme: dark;", source)
        self.assertNotIn(":root {\n  color-scheme: light;", source)
        self.assertNotIn("body:has(.dark)", source)
        self.assertIn("background: #0b1020", source)
        self.assertIn(".lx-hero h1 span", source)
        self.assertIn(
            "Turn unstructured text into source-grounded structured data.",
            source,
        )
        self.assertNotIn("structured data you can trust", source)
        self.assertIn("#lab-tabs > .tab-wrapper > .tab-container", source)
        self.assertIn("flex: 1 1 0", source)
        self.assertIn('content: none !important', source)
        self.assertIn("https://google-langextract.hf.space", source)
        self.assertIn('class="lx-demo-qr"', source)
        self.assertIn('src="data:image/png;base64,{_DEMO_QR_DATA}"', source)
        self.assertIn('alt="QR code for the LangExtract demo"', source)
        qr_bytes = (
            Path(__file__).with_name("assets") / "langextract-demo-qr.png"
        ).read_bytes()
        self.assertTrue(qr_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">II", qr_bytes[16:24]), (900, 900))
        self.assertEqual(
            hashlib.sha256(qr_bytes).hexdigest(),
            "d87846eee558ffe37327dfeba2088ae32b136b4f3bd1190950766141ec24041b",
        )
        self.assertIn('class="lx-share-x"', source)
        self.assertIn("https://x.com/intent/post?text=", source)
        self.assertIn("Share on X", source)
        self.assertNotIn("navigator.share", source)
        self.assertNotIn("navigator.clipboard.writeText", source)

        self.assertIn('data-direction="next"', source)
        self.assertIn("focus({ preventScroll: true })", source)
        self.assertIn("focusWithinReader", source)
        self.assertIn('event.target.closest(".lx-act-nav a")', source)

    def test_conference_shell_forces_one_dark_theme_before_first_paint(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn('node.classList.add("dark")', source)
        self.assertIn("watchDark(document.documentElement)", source)
        self.assertIn("watchDark(document.body)", source)
        self.assertIn('attributeFilter: ["class"]', source)
        self.assertIn(":root {\n  color-scheme: dark;", source)
        self.assertIn("html,\nbody {\n  color-scheme: dark;", source)
        self.assertIn('<meta name="theme-color" content="#0b1020">', source)
        self.assertNotIn("\n.dark ", source)

    def test_overview_embeds_the_looping_concept_animation_below_the_hero(self):
        root = Path(__file__).parent
        source = (root / "app.py").read_text()
        concept_path = root / "assets" / "langextract-concept.html"

        self.assertTrue(concept_path.is_file())
        concept = concept_path.read_text()
        self.assertIn("animation: 25s var(--phase) infinite", concept)
        # Every timeline animation shares one negative delay so the loop opens
        # on the wordmark rather than raw monospace 21.6s in.
        self.assertIn("--phase: -23.3s;", concept)
        self.assertNotIn("animation: 25s infinite", concept)
        self.assertIn('class="stage"', concept)
        self.assertIn("fitStage", concept)
        self.assertIn("syncTheme", concept)
        self.assertNotIn("—", concept)

        title_position = source.index("<h1><span>LangExtract</span></h1>")
        supporting_copy_position = source.index(
            "Turn unstructured text into source-grounded structured data."
        )
        buttons_position = source.index("Share on X")
        overview_position = source.index('class="lx-concept-overview"')
        frame_position = source.index('class="lx-concept-frame"')
        self.assertLess(title_position, supporting_copy_position)
        self.assertLess(supporting_copy_position, buttons_position)
        self.assertLess(buttons_position, overview_position)
        self.assertLess(overview_position, frame_position)
        self.assertIn(
            'class="lx-concept-heading" id="lx-concept-title">Overview</h2>',
            source,
        )
        self.assertNotIn(
            'id="lx-concept-title">How LangExtract works</h2>',
            source,
        )
        self.assertIn('title="How LangExtract works"', source)
        self.assertIn('sandbox="allow-scripts allow-same-origin"', source)
        self.assertIn("aspect-ratio: 880 / 332", source)
        self.assertIn(".lx-concept-heading", source)
        self.assertIn("font-size: 11px", source)
        self.assertIn("width: min(100%, 930px)", source)
        self.assertIn("margin: 16px auto 0", source)
        self.assertIn(".lx-next-new, .lx-new-result", source)
        self.assertIn("reader.querySelectorAll", source)
        self.assertIn(".main.fillable.app", source)
        self.assertIn("padding-left: 12px !important", source)
        self.assertIn("padding-right: 12px !important", source)
        self.assertNotIn("-webkit-line-clamp", source)
        self.assertIn("grid-template-columns: minmax(0, 1fr)", source)
        self.assertIn(".lx-chunk-summary td::before", source)
        self.assertIn(".lx-chunk-summary caption", source)
        self.assertIn(".lx-chunk-chart svg", source)
        self.assertIn("overflow: visible", source)
        self.assertIn("paint-order: stroke", source)
        self.assertIn("flex: 0 0 auto", source)
        self.assertIn(".lx-chunk-bars", source)
        self.assertIn(".lx-bar-row", source)
        self.assertIn("background: rgba(11, 87, 208, .04);", source)
        self.assertIn("background: rgba(109, 74, 255, .06);", source)
        self.assertIn(".lx-chunk-summary-wrap { display: none; }", source)
        self.assertIn(".lx-pipeline-connector { display: none; }", source)
        self.assertIn("min-width: 52px;", source)
        self.assertIn(
            """.lx-pipeline-heading > span {
    display: none;
  }""",
            source,
        )
        self.assertIn("figure.lx-depth-chart-narrow .lx-chart-delta", source)

    def test_authored_interface_copy_avoids_em_dashes(self):
        root = Path(__file__).parent
        for filename in (
            "app.py",
            "chunk_lab.py",
            "demo_core.py",
            "depth_lab.py",
            "README.md",
        ):
            with self.subTest(filename=filename):
                self.assertNotIn("—", (root / filename).read_text())

    def test_live_run_shows_progress_before_inference(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn("def show_running_status", source)
        self.assertIn("Running live extraction", source)
        self.assertIn("run_event.then(", source)

    def test_code_views_never_enable_download_buttons(self):
        source = Path(__file__).with_name("app.py").read_text()
        tree = ast.parse(source)
        code_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "gr"
            and node.func.attr == "Code"
        ]

        self.assertEqual(len(code_calls), 2)
        for call in code_calls:
            buttons = next(
                (keyword.value for keyword in call.keywords if keyword.arg == "buttons"),
                None,
            )
            self.assertIsNotNone(buttons)
            self.assertEqual(ast.literal_eval(buttons), ["copy"])

    def test_rate_limit_uses_forwarded_client_before_proxy_host(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn('headers.get("x-forwarded-for")', source)
        self.assertIn("client_id = forwarded_client or", source)


if __name__ == "__main__":
    unittest.main()
