import ast
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import struct
from types import SimpleNamespace
import unittest
from urllib.parse import parse_qs, urlparse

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
        self.assertIn("Clinical note", demo_core.PRESET_NAMES)

        for name in demo_core.PRESET_NAMES:
            with self.subTest(preset=name):
                payload = demo_core.preset_payload(name)
                parsed_examples = demo_core.parse_example_json(
                    payload.example_text, payload.example_json
                )
                self.assertTrue(parsed_examples)
                self.assertTrue(payload.structured)
                prev_end = 0
                for item in payload.structured:
                    interval = item["char_interval"]
                    self.assertIsNotNone(interval)
                    start, end = interval["start_pos"], interval["end_pos"]
                    self.assertGreaterEqual(start, prev_end)
                    self.assertEqual(
                        payload.source[start:end], item["extraction_text"]
                    )
                    prev_end = end

        clinical = demo_core.preset_payload("Clinical note")
        self.assertEqual(len(clinical.structured), 4)
        self.assertEqual(
            [item["extraction_class"] for item in clinical.structured],
            ["medication", "condition", "symptom", "medication"],
        )
        self.assertIn(
            '<button type="button" class="lx-legend-chip',
            clinical.highlighted_html,
        )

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
        self.assertIn('class="lx-legend" role="group"', rendered)
        self.assertIn(
            '<button type="button" class="lx-legend-chip lx-tone-0" '
            'data-tone="0" data-class="person" aria-pressed="false" '
            'aria-label="2 people">',
            rendered,
        )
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
        self.assertIn(
            '<p class="lx-report-hint">Filter by class chip, or select a card '
            'to jump to its source span.</p><div class="lx-document">',
            rendered,
        )

        single_class = demo_core.render_report_html(source, [records[0]])
        self.assertIn(
            '<span class="lx-legend-chip lx-tone-0" data-tone="0" '
            'aria-label="1 person">',
            single_class,
        )
        self.assertIn(
            '<p class="lx-report-hint">Select a card to jump to its source '
            'span.</p><div class="lx-document">',
            single_class,
        )
        self.assertNotIn('<button type="button" class="lx-legend-chip', single_class)

        ungrounded_only = demo_core.render_report_html(source, [records[3]])
        self.assertNotIn("lx-report-hint", ungrounded_only)

    def test_report_filter_data_class_matches_across_chips_marks_and_cards(self):
        source = "Alice met Bob at R&D Lab."
        records = [
            demo_core.ExtractionRecord(
                extraction_class='R&D "lead"',
                extraction_text="Alice",
                attributes={},
                start=0,
                end=5,
            ),
            demo_core.ExtractionRecord(
                extraction_class="site & lab",
                extraction_text="R&D Lab",
                attributes={},
                start=17,
                end=24,
            ),
        ]

        rendered = demo_core.render_report_html(source, records)

        chip_classes = re.findall(
            r'<button[^>]*class="lx-legend-chip[^"]*"[^>]*data-class="([^"]+)"',
            rendered,
        )
        mark_classes = re.findall(
            r'<mark[^>]*class="lx-entity[^"]*"[^>]*data-class="([^"]+)"',
            rendered,
        )
        card_classes = re.findall(
            r'<article[^>]*class="lx-card[^"]*"[^>]*data-class="([^"]+)"',
            rendered,
        )
        expected = ["R&amp;D &quot;lead&quot;", "site &amp; lab"]
        self.assertEqual(chip_classes, expected)
        self.assertEqual(mark_classes, expected)
        self.assertEqual(card_classes, expected)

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
        self.assertIn("border: 1px solid var(--lx-doc-border);", source)
        self.assertIn("--lx-doc-border: #cbd7e8;", source)
        self.assertIn("--lx-doc-border: #36445e;", source)

    def test_resource_links_keep_button_styling_in_every_browser_state(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn(".lx-links a:visited", source)
        self.assertIn(".lx-links a.lx-link-primary:visited", source)
        self.assertIn(".lx-links a.lx-link-primary:active", source)
        self.assertIn(".lx-links a.lx-link-primary span", source)
        self.assertIn(".lx-links a.lx-link-primary :is(svg, svg *)", source)
        self.assertIn(".lx-links a.lx-share-x:visited", source)
        self.assertIn(".lx-links a.lx-share-x:focus-visible", source)
        self.assertIn(".lx-links a.lx-share-x span", source)
        self.assertIn(".lx-links a.lx-share-x :is(svg, svg *)", source)
        self.assertIn(".lx-hero a.lx-conference-badge:visited", source)
        self.assertIn(".lx-hero a.lx-conference-badge span", source)
        mobile_rules = source.split("@media (max-width: 720px)", 1)[1].split(
            "@media (prefers-reduced-motion: reduce)", 1
        )[0]
        reduced_motion_rules = source.split(
            "@media (prefers-reduced-motion: reduce)", 1
        )[1].split("@media (forced-colors: active)", 1)[0]
        self.assertIn(".lx-hero a.lx-conference-badge:any-link {", mobile_rules)
        self.assertIn("white-space: normal;", mobile_rules)
        self.assertIn(
            ".lx-hero a.lx-conference-badge:any-link,",
            reduced_motion_rules,
        )
        self.assertIn(
            ".lx-hero a.lx-conference-badge:hover { transform: none; }",
            reduced_motion_rules,
        )
        self.assertIn(
            ".lx-theme-switch button.lx-theme-btn :is(span, svg, svg *)",
            source,
        )
        self.assertIn("color: inherit !important", source)
        for focus_rule in (
            ".lx-links a:focus-visible {",
            ".lx-links a.lx-share-x:focus-visible {",
            ".lx-hero a.lx-conference-badge:focus-visible {",
            ".lx-theme-switch button.lx-theme-btn:focus-visible {",
            ".lx-concept-overview .lx-concept-head code.lx-install-cmd:focus-visible {",
            ".lx-concept-overview .lx-concept-tools button.lx-present-btn:focus-visible {",
            ".lx-concept-overview .lx-booth-bar button.lx-exit-btn:focus-visible {",
            ".lx-concept-overview .lx-booth-footer a.lx-booth-github:focus-visible {",
            ".lx-legend button.lx-legend-chip:focus-visible {",
            ".lx-pillars button.lx-pillar:focus-visible {",
        ):
            with self.subTest(focus_rule=focus_rule):
                block = source.split(focus_rule, 1)[1].split("}", 1)[0]
                self.assertIn("outline: 2px solid var(--lx-focus-ring);", block)

    def test_conference_shell_supports_theme_navigation_qr_and_x_share(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn(':root,\nhtml[data-theme="light"] {\n  color-scheme: light;', source)
        self.assertIn('html[data-theme="dark"] {\n  color-scheme: dark;', source)
        self.assertNotIn("body:has(.dark)", source)
        self.assertIn("--lx-page-bg: #f4f7fc;", source)
        self.assertIn("--lx-page-bg: #0b1020;", source)
        self.assertIn("background: var(--lx-page-bg);", source)
        self.assertIn(".lx-theme-switch", source)
        self.assertIn(
            '<a class="lx-conference-badge" '
            'href="https://research.google/conferences-and-events/google-at-neurips-2026-sydney/" '
            'target="_blank" rel="noopener noreferrer"',
            source,
        )
        self.assertIn("NeurIPS 2026 · Google Booth #108", source)
        self.assertIn(
            'NeurIPS 2026 · Google <span class="lx-nowrap">Booth #108 '
            '<span aria-hidden="true">↗</span></span>',
            source,
        )
        self.assertIn(".lx-nowrap {\n  white-space: nowrap;\n}", source)
        self.assertIn('PyPI <span aria-hidden="true">↗</span></a>', source)
        links_rule = source.split(
            ".lx-links a,\n.lx-links a:link,\n.lx-links a:visited {", 1
        )[1].split("}", 1)[0]
        self.assertIn("gap: 5px;", links_rule)
        star_rule = source.split(
            ".lx-links a.lx-star,\n.lx-links a.lx-star:link,\n.lx-links a.lx-star:visited {",
            1,
        )[1].split("}", 1)[0]
        self.assertIn("gap: 8px;", star_rule)
        share_rule = source.split(
            ".lx-links a.lx-share-x,\n.lx-links a.lx-share-x:link,\n.lx-links a.lx-share-x:visited {",
            1,
        )[1].split("}", 1)[0]
        self.assertIn("gap: 7px;", share_rule)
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
        share_match = re.search(
            r'<a class="lx-share-x" href="([^"]+)"[^>]*aria-label="([^"]+)"[^>]*>.*?<span>Share at NeurIPS</span>',
            source,
            re.DOTALL,
        )
        self.assertIsNotNone(share_match)
        share_href, share_aria = share_match.group(1), share_match.group(2)
        self.assertTrue(share_aria.startswith("Share at NeurIPS"))
        parsed_share = urlparse(share_href)
        self.assertEqual((parsed_share.scheme, parsed_share.netloc, parsed_share.path), ("https", "x.com", "/intent/post"))
        share_text = parse_qs(parsed_share.query)["text"][0]
        self.assertLessEqual(len(share_text), 280)
        self.assertEqual(
            share_text,
            "Checking out LangExtract with @AkshayGoelMD at @GoogleResearch "
            "Booth #108 (#NeurIPS2026 Sydney): open-source Python library for "
            "LLM extraction with exact source grounding.\n\n"
            "https://google-langextract.hf.space/?neurips26",
        )
        self.assertIn(
            '_SOCIAL_CARD_URL = "https://google-langextract.hf.space/og-card.png"',
            source,
        )
        social_card_bytes = (
            Path(__file__).with_name("assets") / "langextract-social-card.png"
        ).read_bytes()
        self.assertTrue(social_card_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(
            struct.unpack(">II", social_card_bytes[16:24]), (1200, 630)
        )
        readme = Path(__file__).with_name("README.md").read_text()
        self.assertIn(
            "thumbnail: https://huggingface.co/spaces/google/langextract/"
            "resolve/main/assets/langextract-social-card.png",
            readme,
        )
        self.assertNotIn("navigator.share", source)
        self.assertNotIn("navigator.clipboard.writeText", source)

        self.assertIn('data-direction="next"', source)
        self.assertIn("focus({ preventScroll: true })", source)
        self.assertIn("focusWithinReader", source)
        self.assertIn('event.target.closest(".lx-act-nav a")', source)

    def test_conference_shell_initializes_dual_theme_before_first_paint(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn('<meta name="color-scheme" content="light dark">', source)
        self.assertIn('<meta name="theme-color" content="#f4f7fc">', source)
        self.assertIn('desiredTheme === "dark" ? "#0b1020" : "#f4f7fc"', source)
        self.assertIn('html[data-theme="light"] body {\n  background: #f4f7fc;', source)
        self.assertIn('html[data-theme="dark"] body {\n  background: #0b1020;', source)
        self.assertIn("langextract-theme-v1", source)
        self.assertIn('readParam("__theme")', source)
        self.assertIn('readParam("theme")', source)
        self.assertIn("window.history.replaceState", source)
        self.assertIn("(prefers-color-scheme: dark)", source)
        self.assertIn("root.dataset.theme = desiredTheme", source)
        self.assertIn("root.dataset.cmMismatch = String(desiredTheme !== gradioTheme)", source)
        self.assertIn('node.classList.toggle("dark", wantDark)', source)
        self.assertIn("watchThemeClass(document.documentElement)", source)
        self.assertIn("watchThemeClass(document.body)", source)
        self.assertIn('attributeFilter: ["class"]', source)
        self.assertIn('body_background_fill="#f4f7fc"', source)
        self.assertIn('body_background_fill_dark="#0b1020"', source)
        self.assertIn('block_label_text_color="#141e30"', source)
        self.assertIn('block_label_text_color_dark="#eef3ff"', source)
        self.assertIn('checkbox_border_color="#64748b"', source)
        self.assertIn('button_primary_background_fill_hover_dark="#1d4ed8"', source)
        self.assertIn('data-theme-choice="light" aria-label="Light theme"', source)
        self.assertIn('data-theme-choice="dark" aria-label="Dark theme"', source)
        self.assertIn('"aria-pressed",\n        String(button.dataset.themeChoice === desiredTheme)', source)
        self.assertIn('.lx-theme-switch button.lx-theme-btn[aria-pressed="true"]', source)
        self.assertNotIn("\n.dark ", source)

    def test_theme_token_blocks_stay_in_sync_across_app_and_concept_iframe(self):
        def parse_tokens(block: str, prefix: str = "--") -> dict[str, str]:
            stripped = re.sub(r"/\*.*?\*/", "", block, flags=re.DOTALL)
            return {
                name: value.strip()
                for name, value in re.findall(
                    rf"({re.escape(prefix)}[a-z0-9-]+)\s*:\s*([^;]+);",
                    stripped,
                )
            }

        app_source = Path(__file__).with_name("app.py").read_text()
        css = app_source.split('_CSS = """', 1)[1].split('"""\n\n_THEME', 1)[0]
        light_block = css.split(':root,\nhtml[data-theme="light"] {', 1)[1].split("}", 1)[0]
        media_dark_block = css.split(':root:not([data-theme="light"]) {', 1)[1].split("}", 1)[0]
        explicit_dark_block = css.split('\nhtml[data-theme="dark"] {', 1)[1].split("}", 1)[0]

        light_tokens = parse_tokens(light_block, "--lx-")
        media_dark_tokens = parse_tokens(media_dark_block, "--lx-")
        explicit_dark_tokens = parse_tokens(explicit_dark_block, "--lx-")

        self.assertEqual(media_dark_tokens, explicit_dark_tokens)
        self.assertEqual(set(light_tokens), set(explicit_dark_tokens))
        self.assertEqual(light_tokens["--lx-page-bg"], "#f4f7fc")
        self.assertEqual(explicit_dark_tokens["--lx-page-bg"], "#0b1020")

        concept = (
            Path(__file__).with_name("assets") / "langextract-concept.html"
        ).read_text()
        c_root = concept.split("  :root {", 1)[1].split("  }", 1)[0]
        c_media_dark = concept.split(':root:not([data-theme="light"]) {', 1)[1].split("}", 1)[0]
        c_light = concept.split(':root[data-theme="light"] {', 1)[1].split("}", 1)[0]
        c_dark = concept.split(':root[data-theme="dark"] {', 1)[1].split("}", 1)[0]

        c_root_tokens = parse_tokens(c_root)
        c_media_dark_tokens = parse_tokens(c_media_dark)
        c_light_tokens = parse_tokens(c_light)
        c_dark_tokens = parse_tokens(c_dark)

        self.assertEqual(c_media_dark_tokens, c_dark_tokens)
        self.assertEqual(set(c_light_tokens), set(c_dark_tokens))
        for key, value in c_light_tokens.items():
            with self.subTest(concept_token=key):
                self.assertEqual(c_root_tokens.get(key), value)

    def test_hero_interactive_controls_satisfy_wcag_label_in_name(self):
        class HeroControlParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.controls: list[tuple[str, str, str]] = []
                self._active_tag: str | None = None
                self._active_aria: str | None = None
                self._hidden_stack: list[bool] = []
                self._text_parts: list[str] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                attr_map = dict(attrs)
                if self._active_tag is None and tag in ("a", "button") and "aria-label" in attr_map:
                    self._active_tag = tag
                    self._active_aria = attr_map["aria-label"] or ""
                    self._hidden_stack = []
                    self._text_parts = []
                elif self._active_tag is not None:
                    self._hidden_stack.append(attr_map.get("aria-hidden") == "true")

            def handle_endtag(self, tag: str) -> None:
                if self._active_tag is None:
                    return
                if not self._hidden_stack and tag == self._active_tag:
                    visible = " ".join("".join(self._text_parts).split())
                    self.controls.append((self._active_tag, visible, self._active_aria or ""))
                    self._active_tag = None
                    self._active_aria = None
                elif self._hidden_stack:
                    self._hidden_stack.pop()

            def handle_data(self, data: str) -> None:
                if self._active_tag is not None and not any(self._hidden_stack):
                    self._text_parts.append(data)

        source = Path(__file__).with_name("app.py").read_text()
        hero_match = re.search(r'<section class="lx-hero">.*?</section>', source, re.DOTALL)
        self.assertIsNotNone(hero_match)
        parser = HeroControlParser()
        parser.feed(hero_match.group())
        self.assertGreaterEqual(len(parser.controls), 5)
        for tag, visible, aria_label in parser.controls:
            with self.subTest(section="hero", tag=tag, visible=visible):
                self.assertTrue(visible)
                self.assertIn(visible.casefold(), aria_label.casefold())

        booth_match = re.search(
            r'<div class="lx-booth-bar">.*?</div>\s*<div class="lx-concept-head">',
            source,
            re.DOTALL,
        )
        self.assertIsNotNone(booth_match)
        booth_parser = HeroControlParser()
        booth_parser.feed(booth_match.group())
        self.assertGreaterEqual(len(booth_parser.controls), 3)
        for tag, visible, aria_label in booth_parser.controls:
            with self.subTest(section="booth-bar", tag=tag, visible=visible):
                self.assertTrue(visible)
                self.assertIn(visible.casefold(), aria_label.casefold())

    def test_codemirror_theming_preserves_selection_cursor_and_active_line_visibility(self):
        source = Path(__file__).with_name("app.py").read_text()

        self.assertIn("background-color: var(--lx-bar-fill) !important;", source)
        self.assertIn("background-color: var(--lx-cm-selection) !important;", source)
        self.assertIn("border-left-color: var(--lx-ink) !important;", source)
        self.assertIn(".cm-editor .cm-content,\n.cm-editor .cm-line {", source)
        self.assertIn("@media (forced-colors: active)", source)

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
        buttons_position = source.index("Share at NeurIPS")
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
        self.assertIn("background: var(--lx-bar-fill);", source)
        self.assertIn("background: var(--lx-bar-fill-selected);", source)
        self.assertIn("--lx-bar-fill: rgba(11, 87, 208, .09);", source)
        self.assertIn("--lx-bar-fill-selected: rgba(91, 55, 230, .13);", source)
        self.assertIn("--lx-bar-fill: rgba(138, 180, 248, .12);", source)
        self.assertIn("--lx-bar-fill-selected: rgba(181, 164, 255, .16);", source)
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
            "assets/langextract-concept.html",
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
