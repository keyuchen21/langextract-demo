from functools import partial
import gzip
import inspect
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest import mock

from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
import gradio as gr
from gradio.routes import App as GradioApp
from starlette.applications import Starlette
from starlette.responses import (
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

import app


class AppPerformanceTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.config = app.demo.get_config_file()
        cls.serialized_config = json.dumps(
            jsonable_encoder(cls.config),
            separators=(",", ":"),
        )
        cls.initial_html = "\n".join(
            value
            for component in cls.config["components"]
            if isinstance(
                value := component.get("props", {}).get("value"),
                str,
            )
        )

    def test_initial_config_defers_every_annotated_panel(self):
        self.assertLess(len(self.serialized_config), 400_000)
        self.assertEqual(
            self.initial_html.count('class="lx-panel-loading"'),
            8,
        )

        for buffer_size in (200, 500, 1_000, 3_000):
            with self.subTest(buffer_size=buffer_size):
                self.assertNotIn(
                    f'<section id="lx-chunk-{buffer_size}-panel"',
                    self.initial_html,
                )
        for milestone in (1, 3, 5, 10):
            with self.subTest(milestone=milestone):
                self.assertNotIn(
                    f'<section id="lx-p{milestone}-panel"',
                    self.initial_html,
                )

    def test_cached_panel_loader_returns_exact_html_only_once(self):
        panel_html = app._CHUNK_PANELS[500]

        loaded_html, loaded_state = app._load_cached_panel(
            panel_html,
            False,
        )
        self.assertEqual(loaded_html, panel_html)
        self.assertIs(loaded_state, True)

        skipped_html, skipped_state = app._load_cached_panel(
            panel_html,
            True,
        )
        self.assertEqual(skipped_html, gr.skip())
        self.assertEqual(skipped_state, gr.skip())

    def test_lazy_panel_events_never_queue_or_show_progress(self):
        lazy_dependencies = [
            dependency
            for dependency in self.config["dependencies"]
            if any(
                event_name == "select"
                for _, event_name in dependency["targets"]
            )
        ]

        self.assertEqual(len(lazy_dependencies), 8)
        for dependency in lazy_dependencies:
            self.assertIs(dependency["queue"], False)
            self.assertEqual(dependency["show_progress"], "hidden")
            self.assertEqual(dependency["api_visibility"], "private")

    def test_arrivals_land_on_the_playground_and_fetch_no_panel(self):
        self.assertIn(
            'gr.Tabs(selected="examples", elem_id="lab-tabs")',
            Path(app.__file__).read_text(),
        )

        # Nothing may run on page load: the annotated panels are the only
        # heavy payloads left, and none of them are visible on arrival.
        load_dependencies = [
            dependency
            for dependency in self.config["dependencies"]
            if any(
                event_name == "load"
                for _, event_name in dependency["targets"]
            )
        ]
        self.assertEqual(load_dependencies, [])

    def test_opening_the_context_lab_fetches_its_default_panel(self):
        components_by_id = {
            component["id"]: component
            for component in self.config["components"]
        }
        parent_selects = [
            dependency
            for dependency in self.config["dependencies"]
            if any(
                event_name == "select"
                and components_by_id[target_id]["props"].get("label")
                == "Optimized Context"
                for target_id, event_name in dependency["targets"]
            )
        ]

        self.assertEqual(len(parent_selects), 1)
        dependency = parent_selects[0]
        self.assertIs(dependency["queue"], False)

        loaded_html, loaded_state = app.demo.fns[dependency["id"]].fn(False)
        self.assertIn('id="lx-chunk-200-panel"', loaded_html)
        self.assertIs(loaded_state, True)

    def test_montserrat_faces_swap_instead_of_hiding_the_hero(self):
        faces = re.findall(r"@font-face\s*\{[^}]*\}", app._CSS)
        self.assertEqual(len(faces), 2)

        expected_sources = {
            "400": "static/fonts/Montserrat/Montserrat-Regular.woff2",
            "700": "static/fonts/Montserrat/Montserrat-Bold.woff2",
        }
        for face, weight in zip(faces, ("400", "700")):
            with self.subTest(weight=weight):
                self.assertIn("font-family: Montserrat;", face)
                self.assertIn(f"font-weight: {weight};", face)
                self.assertIn(
                    "font-display: swap;",
                    face,
                    msg="Without swap the theme blocks every heading on the "
                    "two woff2 files.",
                )
                # Reusing the theme's own URLs keeps this an override rather
                # than a second download.
                self.assertIn(expected_sources[weight], face)

    def test_html_panels_opt_out_of_the_theme_prose_layer(self):
        html_components = [
            component
            for component in self.config["components"]
            if component.get("type") == "html"
        ]
        self.assertEqual(len(html_components), 15)
        for component in html_components:
            with self.subTest(elem_id=component["props"].get("elem_id")):
                self.assertIs(
                    component["props"]["apply_default_css"],
                    False,
                    msg="The prose wrapper outranks the authored selectors and "
                    "shrinks the hero from 51px to 26px.",
                )

        # A raw gr.HTML would silently reintroduce the wrapper, and it only
        # shows up on the built Space, so guard the helper at the source.
        source = Path(app.__file__).read_text()
        self.assertIn(
            "_LX_HTML = partial(gr.HTML, apply_default_css=False)",
            source,
        )
        self.assertNotIn("gr.HTML(", source)

    def test_selectors_the_theme_outranks_are_doubled(self):
        # The bare single-class forms lose to `.gradio-container-<version>
        # <tag>` once the Space serves the CSS unscoped, so they must not
        # reappear alongside the doubled rules.
        for selector in (
            ".lx-concept-heading",
            ".lx-bar-mean",
            ".lx-method-list",
        ):
            with self.subTest(selector=selector):
                self.assertIn(f"{selector}{selector} {{", app._CSS)
                self.assertNotIn(f"\n{selector} {{", app._CSS)

        # This one keeps its bare rules for the properties the theme leaves
        # alone, so only the box properties are doubled.
        self.assertIn(".lx-depth-classes.lx-depth-classes {", app._CSS)
        self.assertIn(".lx-new-class.lx-new-class {", app._CSS)
        self.assertIn(".lx-theme-switch button.lx-theme-btn {", app._CSS)
        self.assertIn(".lx-hero a.lx-conference-badge,", app._CSS)
        self.assertIn("span.lx-grounding.lx-grounded {", app._CSS)
        self.assertIn("span.lx-grounding.lx-ungrounded {", app._CSS)
        self.assertIn(".lx-hero .lx-eyebrow-group p.lx-eyebrow {", app._CSS)
        self.assertIn(".lx-pillars button.lx-pillar {", app._CSS)
        self.assertIn(
            ".lx-pillars button.lx-pillar span.lx-pillar-cta span {",
            app._CSS,
        )
        self.assertIn(
            ".lx-concept-overview .lx-concept-head code.lx-install-cmd {",
            app._CSS,
        )
        self.assertIn(
            ".lx-concept-overview .lx-summary-strip p.lx-summary-lead {",
            app._CSS,
        )

    def test_css_avoids_gradio_cssom_shorthand_var_longhand_conflicts(self):
        # Gradio's CSSOM re-serializer empties a shorthand containing var(...)
        # when a true subproperty longhand appears in the same declaration block.
        subproperties = {
            "background": {
                "background-color",
                "background-image",
                "background-position",
                "background-size",
                "background-repeat",
                "background-origin",
                "background-clip",
                "background-attachment",
            },
            "border": {
                "border-width",
                "border-style",
                "border-color",
                "border-top",
                "border-right",
                "border-bottom",
                "border-left",
                "border-top-width",
                "border-right-width",
                "border-bottom-width",
                "border-left-width",
                "border-top-style",
                "border-right-style",
                "border-bottom-style",
                "border-left-style",
                "border-top-color",
                "border-right-color",
                "border-bottom-color",
                "border-left-color",
            },
        }
        for match in re.finditer(r"([^{}@]+)\{([^{}]+)\}", app._CSS):
            selector = " ".join(match.group(1).split())
            props = {}
            for declaration in match.group(2).split(";"):
                if ":" in declaration:
                    key, value = declaration.split(":", 1)
                    props[key.strip()] = value.strip()
            for shorthand, longs in subproperties.items():
                if shorthand in props and "var(" in props[shorthand]:
                    conflicts = sorted(longs.intersection(props))
                    self.assertEqual(
                        conflicts,
                        [],
                        msg=f"{selector} mixes {shorthand} with {conflicts}",
                    )

    def test_lazy_events_bind_each_tab_to_its_matching_panel(self):
        components_by_id = {
            component["id"]: component
            for component in self.config["components"]
        }
        expected_anchor_by_label = {
            # Both labs pull their pre-selected inner panel from the parent tab.
            "Optimized Context": "lx-chunk-200-panel",
            "500": "lx-chunk-500-panel",
            "1,000": "lx-chunk-1000-panel",
            "3,000": "lx-chunk-3000-panel",
            "3 passes": "lx-p3-panel",
            "5 passes": "lx-p5-panel",
            "10 passes": "lx-p10-panel",
            "Multi-pass": "lx-p1-panel",
        }
        lazy_dependencies = [
            dependency
            for dependency in self.config["dependencies"]
            if any(
                event_name == "select"
                for _, event_name in dependency["targets"]
            )
        ]

        for dependency in lazy_dependencies:
            tab_id, _ = dependency["targets"][0]
            tab_label = components_by_id[tab_id]["props"]["label"]
            callback = app.demo.fns[dependency["id"]].fn
            with self.subTest(tab_label=tab_label):
                self.assertIsInstance(callback, partial)
                loaded_html, loaded_state = callback(False)
                self.assertIn(
                    f'id="{expected_anchor_by_label[tab_label]}"',
                    loaded_html,
                )
                self.assertIs(loaded_state, True)

    def test_large_responses_use_gzip_without_buffering_event_streams(self):
        self.assertEqual(len(app._APP_MIDDLEWARE), 2)
        middleware = app._APP_MIDDLEWARE[0]
        social_middleware = app._APP_MIDDLEWARE[1]

        self.assertEqual(
            middleware.cls.__name__,
            "GZipMiddleware",
        )
        self.assertEqual(
            social_middleware.cls.__name__,
            "_SocialMetaMiddleware",
        )
        self.assertEqual(middleware.kwargs["minimum_size"], 1_024)
        self.assertEqual(middleware.kwargs["compresslevel"], 6)

        gradio_app = GradioApp.create_app(
            app.demo,
            app_kwargs=app._APP_KWARGS,
        )
        with TestClient(gradio_app) as client:
            response = client.get(
                "/config",
                headers={"Accept-Encoding": "gzip"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-encoding"], "gzip")
        self.assertLess(int(response.headers["content-length"]), 150_000)

        async def event_stream(_request):
            return StreamingResponse(
                iter([b"data: ready\n\n"]),
                media_type="text/event-stream",
            )

        sse_app = Starlette(
            routes=[Route("/events", event_stream)],
            middleware=app._APP_MIDDLEWARE,
        )
        with TestClient(sse_app) as client:
            response = client.get(
                "/events",
                headers={"Accept-Encoding": "gzip"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("content-encoding", response.headers)

        source = Path(app.__file__).read_text()
        self.assertIn("app_kwargs=_APP_KWARGS", source)
        self.assertIn("ssr_mode=False", source)

    def test_social_meta_middleware_rewrites_root_html_and_passes_other_routes(
        self,
    ):
        gradio_template = (
            Path(gr.__file__).parent / "templates" / "frontend" / "index.html"
        ).read_text()
        template_parts = gradio_template.split(
            "<script>window.gradio_config", 1
        )
        self.assertEqual(len(template_parts), 2)
        sample_html = (
            template_parts[0]
            + '<script>window.gradio_config = {"og:title": "keep-in-script"};</script>'
            + app._STAR_SCRIPT
            + "</head><body>app</body></html>"
        )

        async def root(_request):
            return HTMLResponse(sample_html)

        async def passthrough(_request):
            return PlainTextResponse("ok")

        test_app = Starlette(
            routes=[
                Route("/", root, methods=["GET", "HEAD"]),
                Route("/health", passthrough, methods=["GET"]),
            ],
            middleware=app._APP_MIDDLEWARE,
        )
        with TestClient(test_app) as client:
            get_resp = client.get("/", headers={"Accept-Encoding": "identity"})
            query_resp = client.get(
                "/?neurips26", headers={"Accept-Encoding": "identity"}
            )
            head_resp = client.head(
                "/", headers={"Accept-Encoding": "identity"}
            )
            gzip_resp = client.get("/", headers={"Accept-Encoding": "gzip"})
            card_get = client.get(
                "/og-card.png", headers={"Accept-Encoding": "gzip"}
            )
            card_head = client.head(
                "/og-card.png", headers={"Accept-Encoding": "gzip"}
            )
            other_resp = client.get("/health")

        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(
            int(get_resp.headers["content-length"]), len(get_resp.content)
        )
        self.assertEqual(query_resp.status_code, 200)
        self.assertEqual(query_resp.text, get_resp.text)
        self.assertEqual(head_resp.status_code, 200)
        self.assertEqual(head_resp.content, b"")
        self.assertEqual(
            int(head_resp.headers["content-length"]), len(get_resp.content)
        )
        self.assertEqual(gzip_resp.status_code, 200)
        self.assertEqual(gzip_resp.headers["content-encoding"], "gzip")
        self.assertEqual(gzip_resp.text, get_resp.text)
        self.assertEqual(card_get.status_code, 200)
        self.assertEqual(card_get.headers["content-type"], "image/png")
        self.assertEqual(
            card_get.headers["cache-control"], "public, max-age=86400"
        )
        self.assertNotIn("content-encoding", card_get.headers)
        self.assertEqual(
            int(card_get.headers["content-length"]),
            len(app._SOCIAL_CARD_BYTES),
        )
        self.assertEqual(card_get.content, app._SOCIAL_CARD_BYTES)
        self.assertEqual(card_head.status_code, 200)
        self.assertEqual(card_head.headers["content-type"], "image/png")
        self.assertEqual(
            int(card_head.headers["content-length"]),
            len(app._SOCIAL_CARD_BYTES),
        )
        self.assertEqual(card_head.content, b"")
        self.assertEqual(other_resp.status_code, 200)
        self.assertEqual(other_resp.text, "ok")

        html_body = get_resp.text
        self.assertIn(
            '<meta property="og:title" content="LangExtract · Grounded LLM Extraction" />',
            html_body,
        )
        self.assertIn(
            f'<meta property="og:image" content="{app._SOCIAL_CARD_URL}" />',
            html_body,
        )
        self.assertIn(
            f'<meta property="og:image:alt" content="{app._SOCIAL_IMAGE_ALT}" />',
            html_body,
        )
        self.assertIn(
            '<meta name="twitter:site" content="@GoogleResearch" />', html_body
        )
        self.assertIn(
            '<meta name="twitter:creator" content="@AkshayGoelMD" />', html_body
        )
        self.assertIn(
            f'<meta name="twitter:image" content="{app._SOCIAL_CARD_URL}" />',
            html_body,
        )
        self.assertIn(
            f'<meta name="twitter:image:alt" content="{app._SOCIAL_IMAGE_ALT}" />',
            html_body,
        )
        self.assertIn('{"og:title": "keep-in-script"}', html_body)
        self.assertIn(app._STAR_SCRIPT, html_body)
        self.assertNotIn("header-image.jpg", html_body)
        self.assertNotIn('content="Gradio"', html_body)
        self.assertNotIn("Click to try out the app!", html_body)
        self.assertNotIn("@Gradio", html_body)
        self.assertNotIn("@teamGradio", html_body)

    def test_social_meta_middleware_root_passthrough_and_edge_cases(self):
        passthrough_cases = [
            (
                "500-html",
                lambda _req: HTMLResponse(
                    '<html><head><meta property="og:title" content="Err" /></head><body>boom</body></html>',
                    status_code=500,
                ),
                500,
                b'<html><head><meta property="og:title" content="Err" /></head><body>boom</body></html>',
            ),
            (
                "302-redirect",
                lambda _req: RedirectResponse("/login", status_code=302),
                302,
                b"",
            ),
            (
                "200-plain",
                lambda _req: PlainTextResponse(
                    '<meta property="og:title" content="Plain" />'
                ),
                200,
                b'<meta property="og:title" content="Plain" />',
            ),
        ]
        for label, handler, expected_status, expected_body in passthrough_cases:
            with self.subTest(case=label):
                test_app = Starlette(
                    routes=[Route("/", handler, methods=["GET", "HEAD"])],
                    middleware=app._APP_MIDDLEWARE,
                )
                with TestClient(test_app) as client:
                    get_resp = client.get(
                        "/",
                        headers={"Accept-Encoding": "identity"},
                        follow_redirects=False,
                    )
                    head_resp = client.head(
                        "/",
                        headers={"Accept-Encoding": "identity"},
                        follow_redirects=False,
                    )
                self.assertEqual(get_resp.status_code, expected_status)
                self.assertEqual(get_resp.content, expected_body)
                self.assertEqual(head_resp.status_code, expected_status)
                self.assertEqual(head_resp.content, b"")

        pre_encoded_html = (
            '<html><head><meta name="viewport" content="width=device-width" />'
            '<meta property="og:title" content="Precompressed" /></head>'
            "<body>gz</body></html>"
        )
        compressed = gzip.compress(pre_encoded_html.encode("utf-8"))

        async def precompressed_root(_request):
            return Response(
                content=compressed,
                media_type="text/html",
                headers={"Content-Encoding": "gzip"},
            )

        precompressed_app = Starlette(
            routes=[Route("/", precompressed_root, methods=["GET", "HEAD"])],
            middleware=app._APP_MIDDLEWARE,
        )
        with TestClient(precompressed_app) as client:
            get_resp = client.get("/", headers={"Accept-Encoding": "gzip"})
            head_resp = client.head("/", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.headers["content-encoding"], "gzip")
        self.assertEqual(get_resp.text, pre_encoded_html)
        self.assertNotIn("LangExtract", get_resp.text)
        self.assertEqual(head_resp.status_code, 200)
        self.assertEqual(head_resp.content, b"")

        async def streamed_root(_request):
            return StreamingResponse(
                iter(
                    [
                        b'<!doctype html><html><head><meta name="viewport" content="width=device-width" />',
                        b'<meta property="og:title" content="Gradio" />',
                        b"</head><body>streamed</body></html>",
                    ]
                ),
                media_type="text/html",
            )

        streamed_app = Starlette(
            routes=[Route("/", streamed_root, methods=["GET", "HEAD"])],
            middleware=app._APP_MIDDLEWARE,
        )
        with TestClient(streamed_app) as client:
            get_resp = client.get("/", headers={"Accept-Encoding": "identity"})
            head_resp = client.head(
                "/", headers={"Accept-Encoding": "identity"}
            )
        self.assertEqual(get_resp.status_code, 200)
        self.assertIn(
            '<meta property="og:title" content="LangExtract · Grounded LLM Extraction" />',
            get_resp.text,
        )
        self.assertNotIn('content="Gradio"', get_resp.text)
        self.assertEqual(
            int(get_resp.headers["content-length"]), len(get_resp.content)
        )
        self.assertEqual(head_resp.status_code, 200)
        self.assertEqual(head_resp.content, b"")
        self.assertEqual(
            int(head_resp.headers["content-length"]), len(get_resp.content)
        )

        invalid_utf8 = (
            b'\xff\xfe<head><meta property="og:title" content="Gradio" /></head>'
        )

        async def invalid_utf8_root(_request):
            return Response(content=invalid_utf8, media_type="text/html")

        invalid_utf8_app = Starlette(
            routes=[Route("/", invalid_utf8_root, methods=["GET", "HEAD"])],
            middleware=app._APP_MIDDLEWARE,
        )
        with TestClient(invalid_utf8_app) as client:
            get_resp = client.get("/", headers={"Accept-Encoding": "identity"})
            head_resp = client.head(
                "/", headers={"Accept-Encoding": "identity"}
            )
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(get_resp.content, invalid_utf8)
        self.assertEqual(
            int(get_resp.headers["content-length"]), len(invalid_utf8)
        )
        self.assertEqual(head_resp.status_code, 200)
        self.assertEqual(head_resp.content, b"")
        self.assertEqual(
            int(head_resp.headers["content-length"]), len(invalid_utf8)
        )

    def test_live_extraction_avoids_overlapping_progress_and_bounds_runtime(self):
        extract_deps = [
            dependency
            for dependency in self.config["dependencies"]
            if dependency.get("api_name") == "extract"
        ]
        self.assertEqual(len(extract_deps), 1)
        self.assertEqual(extract_deps[0]["show_progress"], "hidden")

        from langextract.providers import gemini

        gemini_params = inspect.signature(
            gemini.GeminiLanguageModel.__init__
        ).parameters
        self.assertIn("http_options", gemini_params)
        self.assertIn("max_retries", gemini_params)

        fake_result = SimpleNamespace(
            extractions=[
                SimpleNamespace(
                    extraction_class="person",
                    extraction_text="Maya",
                    attributes={"role": "owner"},
                    char_interval=SimpleNamespace(start_pos=0, end_pos=4),
                )
            ]
        )
        example_json = json.dumps(
            [
                {
                    "extraction_class": "person",
                    "extraction_text": "Maya",
                    "attributes": {"role": "owner"},
                }
            ]
        )
        app._REQUEST_TIMES.clear()
        try:
            with (
                mock.patch.dict(os.environ, {"LANGEXTRACT_API_KEY": "test-key"}),
                mock.patch.object(
                    app.lx, "extract", return_value=fake_result
                ) as extract_mock,
            ):
                app.run_extraction(
                    "Maya shipped Atlas.",
                    "Extract people.",
                    "Maya shipped Atlas.",
                    example_json,
                )
            kwargs = extract_mock.call_args.kwargs
            self.assertEqual(
                kwargs["language_model_params"],
                {
                    "http_options": {"timeout": app._LIVE_TIMEOUT_MS},
                    "max_retries": 1,
                },
            )
        finally:
            app._REQUEST_TIMES.clear()

    def test_rate_limit_caps_and_prunes_clients(self):
        app._REQUEST_TIMES.clear()
        try:
            for index in range(app._MAX_RATE_LIMIT_CLIENTS + 5):
                app._REQUEST_TIMES[f"stale-{index}"].append(-10_000.0)
            app._enforce_rate_limit(None)
            self.assertEqual(list(app._REQUEST_TIMES.keys()), ["anonymous"])

            app._REQUEST_TIMES.clear()
            now = app.time.monotonic()
            for index in range(app._MAX_RATE_LIMIT_CLIENTS):
                app._REQUEST_TIMES[f"fresh-{index}"].append(now - index * 0.1)
            app._enforce_rate_limit(None)
            self.assertEqual(len(app._REQUEST_TIMES), app._MAX_RATE_LIMIT_CLIENTS)
            self.assertIn("anonymous", app._REQUEST_TIMES)
            self.assertNotIn(
                f"fresh-{app._MAX_RATE_LIMIT_CLIENTS - 1}",
                app._REQUEST_TIMES,
            )
        finally:
            app._REQUEST_TIMES.clear()

    def test_rate_limit_env_parsing_and_dynamic_enforcement(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LIVE_RUNS_PER_HOUR", None)
            self.assertEqual(
                app._parse_positive_int_env("LIVE_RUNS_PER_HOUR", 30), 30
            )
        for raw, expected in (
            ("", 30),
            ("   ", 30),
            ("1", 1),
            (" 30 ", 30),
            ("12", 12),
            ("1000", 1000),
            ("0", 30),
            ("-5", 30),
            ("abc", 30),
            ("30.5", 30),
            ("1001", 1000),
        ):
            with (
                self.subTest(raw=raw),
                mock.patch.dict(os.environ, {"LIVE_RUNS_PER_HOUR": raw}),
            ):
                self.assertEqual(
                    app._parse_positive_int_env("LIVE_RUNS_PER_HOUR", 30),
                    expected,
                )

        app._REQUEST_TIMES.clear()
        try:
            with mock.patch.object(app, "_LIVE_RUNS_PER_HOUR", 2):
                app._enforce_rate_limit(None)
                app._enforce_rate_limit(None)
                with self.assertRaisesRegex(
                    ValueError, "2 live extractions per hour"
                ):
                    app._enforce_rate_limit(None)
            app._REQUEST_TIMES.clear()
            with mock.patch.object(app, "_LIVE_RUNS_PER_HOUR", 1):
                app._enforce_rate_limit(None)
                with self.assertRaisesRegex(
                    ValueError, "1 live extraction per hour"
                ):
                    app._enforce_rate_limit(None)
        finally:
            app._REQUEST_TIMES.clear()

    def test_reset_button_and_race_free_live_run_controls(self):
        components_by_elem_id = {
            component.get("props", {}).get("elem_id"): component
            for component in self.config["components"]
            if component.get("props", {}).get("elem_id")
        }
        reset_comp = components_by_elem_id.get("reset-preset")
        self.assertIsNotNone(reset_comp)
        reset_deps = [
            dep
            for dep in self.config["dependencies"]
            if any(
                target_id == reset_comp["id"] and event == "click"
                for target_id, event in dep["targets"]
            )
        ]
        self.assertEqual(len(reset_deps), 1)
        self.assertFalse(reset_deps[0]["queue"])
        self.assertEqual(reset_deps[0]["show_progress"], "hidden")
        self.assertIs(app.demo.fns[reset_deps[0]["id"]].fn, app.load_preset)

        begin = app._begin_live_run()
        self.assertEqual(len(begin), 4)
        self.assertIsInstance(begin[0], str)
        for upd in begin[1:]:
            self.assertIsInstance(upd, dict)
            self.assertIs(upd["interactive"], False)

        reset = app._reset_run_button()
        self.assertEqual(len(reset), 3)
        for upd in reset:
            self.assertIsInstance(upd, dict)
            self.assertIs(upd["interactive"], True)

        failed = app._fail_live_run()
        self.assertEqual(len(failed), 4)
        self.assertIsInstance(failed[0], str)
        for upd in failed[1:]:
            self.assertIsInstance(upd, dict)
            self.assertIs(upd["interactive"], True)

        deps_by_fn = {
            app.demo.fns[dep["id"]].fn: dep
            for dep in self.config["dependencies"]
            if dep["id"] in app.demo.fns
        }
        for fn, expected_outputs in (
            (app._begin_live_run, 4),
            (app._reset_run_button, 3),
            (app._fail_live_run, 4),
        ):
            with self.subTest(fn=fn.__name__):
                dep = deps_by_fn[fn]
                self.assertEqual(len(dep["outputs"]), expected_outputs)
                self.assertEqual(dep["show_progress"], "hidden")

    def test_reader_tooltips_filters_disclosures_and_sticky_sidebars(self):
        self.assertIn('.lx-depth-mark[data-tip-y="below"]', app._CSS)
        self.assertIn('.lx-depth-mark[data-tip-x="right"]', app._CSS)
        for tooltip_rule in (
            ".lx-entity:hover::after,\n.lx-entity:focus::after {",
            ".lx-depth-mark:focus::after,\n.lx-depth-mark:hover::after {",
        ):
            with self.subTest(tooltip_rule=tooltip_rule):
                block = app._CSS.split(tooltip_rule, 1)[1].split("}", 1)[0]
                self.assertIn("box-sizing: border-box;", block)
                self.assertIn(
                    "max-width: min(var(--lx-tip-max-w, 320px), 78vw);", block
                )
                self.assertIn(
                    "transform: translateX(var(--lx-tip-shift, 0px));", block
                )
        self.assertIn("measureTooltipWidth", app._STAR_SCRIPT)
        self.assertIn("mark.getClientRects", app._STAR_SCRIPT)
        self.assertIn("--lx-tip-max-w", app._STAR_SCRIPT)
        self.assertIn("--lx-tip-shift", app._STAR_SCRIPT)
        self.assertIn("border-color: transparent !important;", app._CSS)
        self.assertIn("contain: layout style;", app._CSS)
        self.assertIn(".lx-method[open] > summary::after", app._CSS)
        self.assertIn("position: sticky;", app._CSS)
        self.assertIn("max-height: calc(100vh - 36px);", app._CSS)
        self.assertIn("overflow: clip;", app._CSS)
        self.assertIn("positionTooltip(target);", app._STAR_SCRIPT)
        self.assertIn("event.metaKey || event.ctrlKey || event.altKey", app._STAR_SCRIPT)

    def test_concept_animation_is_controllable_reduced_motion_safe_and_lightweight(
        self,
    ):
        concept = (
            Path(app.__file__).with_name("assets") / "langextract-concept.html"
        ).read_text()
        self.assertIn('id="ctrl-toggle"', concept)
        self.assertIn('id="ctrl-prev"', concept)
        self.assertIn('id="ctrl-next"', concept)
        self.assertIn('class="stage-dock" id="stage-dock"', concept)
        self.assertIn('class="mobile-ctrl-bar ctrl-bar"', concept)
        self.assertIn('class="step-nav"', concept)
        self.assertIn('class="kw kw-med"', concept)
        self.assertIn('class="kw kw-cond"', concept)
        self.assertIn('class="kw kw-symp"', concept)
        self.assertIn('class="ex ex-med"', concept)
        self.assertIn('class="ex ex-cond"', concept)
        self.assertIn('class="ex ex-symp"', concept)
        self.assertIn("--panel-ink:", concept)
        self.assertIn("--m-med-ink:", concept)
        self.assertIn("--m-cond-ink:", concept)
        self.assertIn("--m-symp-ink:", concept)
        self.assertIn('class="mk mk-med"', concept)
        self.assertIn('class="mk mk-cond"', concept)
        self.assertIn('class="mk mk-symp"', concept)
        mobile_mk_rule = concept.split(".mobile-copy .mk {", 1)[1].split(
            "}", 1
        )[0]
        self.assertIn("padding: 1px 2.5px;", mobile_mk_rule)
        mobile_example_rule = concept.split(".mobile-example {", 1)[1].split(
            "}", 1
        )[0]
        self.assertIn("color: var(--ink);", mobile_example_rule)
        self.assertNotIn("color: var(--muted);", mobile_example_rule)
        self.assertIn('<div class="mobile-card mobile-prompt">', concept)
        self.assertIn('<div class="mobile-examples">', concept)
        m2_block = concept.split('<div class="mobile-scene m2">', 1)[1].split(
            '<div class="mobile-scene m3">', 1
        )[0]
        self.assertNotIn("<em>", m2_block)
        for row_class, phrase, label in (
            ("mx-med", "aspirin 81mg", "medication"),
            ("mx-cond", "type 2 diabetes", "condition"),
            ("mx-symp", "low-grade fever", "symptom"),
        ):
            with self.subTest(m2_row=row_class):
                self.assertIn(f'class="mobile-example {row_class}"', m2_block)
                self.assertIn(f'<span class="mx-val">“{phrase}”</span>', m2_block)
                self.assertIn(f'<span class="mk-ex-cls">{label}</span>', m2_block)
        mobile_model_box = concept.split(".mobile-model > div {", 1)[1].split(
            "}", 1
        )[0]
        self.assertIn("border: 1px solid var(--model-border);", mobile_model_box)
        mobile_model_strong = concept.split(".mobile-model strong {", 1)[
            1
        ].split("}", 1)[0]
        self.assertNotIn("border:", mobile_model_strong)
        self.assertNotIn("padding:", mobile_model_strong)
        self.assertIn(
            "<div><strong>LLM</strong><span>parallel passes</span></div>",
            concept,
        )
        self.assertIn(
            "const BEATS = [1.2, 4.2, 8.5, 10.1, 14.6, 19.5];", concept
        )
        self.assertIn("@keyframes fly3 { 0%,39.84%", concept)
        self.assertIn('<div class="slice sl1" aria-hidden="true"></div>', concept)
        self.assertIn('<div class="slice sl2" aria-hidden="true"></div>', concept)
        self.assertIn('<div class="slice sl3" aria-hidden="true"></div>', concept)
        self.assertIn("@keyframes sl1 { 0%,29.50%", concept)
        self.assertIn("@keyframes sl2 { 0%,30.20%", concept)
        self.assertIn("@keyframes sl3 { 0%,31.30%", concept)
        self.assertIn("@keyframes tp1 { 0%,75.3%", concept)
        self.assertIn("@keyframes tp2 { 0%,78.3%", concept)
        self.assertIn("@keyframes tp3 { 0%,81.3%", concept)
        self.assertIn(
            ':root[data-paused="true"] .tok,\n'
            '  :root[data-frozen="true"] .tok,\n'
            '  #stage[data-focus-pair] .tok {\n'
            "    box-shadow: none !important;\n"
            "  }",
            concept,
        )
        self.assertIn(".tok {\n      box-shadow: none !important;\n    }", concept)
        self.assertIn(':root[data-frozen="true"] .stage-dock', concept)
        self.assertIn('data-pair="med"', concept)
        self.assertIn("stageEl.dataset.focusPair", concept)
        self.assertIn("--panel:", concept)
        self.assertIn("--step-active-bg:", concept)
        self.assertIn("--tok-ring-blue:", concept)
        self.assertIn(".ctrl-toggle[hidden]", concept)
        self.assertIn(".rail:has(:focus-visible)", concept)
        self.assertIn('class="seg seg-btn g1"', concept)
        self.assertIn("@media (prefers-reduced-motion: reduce)", concept)
        self.assertIn("function offsetWithin(", concept)
        self.assertIn(".mobile-logo > span {", concept)
        self.assertIn("pointer-events: none;", concept)
        self.assertIn('aria-label="LangExtract"', concept)
        self.assertIn("--model-ink:", concept)
        self.assertIn("--entity-ink:", concept)
        self.assertIn("--lnk-yellow:", concept)
        self.assertIn("--pulse-blue:", concept)
        self.assertIn('class="link-pulse" id="pls-med" pathLength="100"', concept)
        self.assertIn('class="link-pulse" id="pls-cond" pathLength="100"', concept)
        self.assertIn('class="link-pulse" id="pls-symp" pathLength="100"', concept)
        self.assertIn(
            ':root[data-paused="true"] .link-pulse {\n    visibility: hidden;\n  }',
            concept,
        )
        self.assertIn(
            "stageScale = isFrozen ? Math.min(1, rawScale) : rawScale;",
            concept,
        )
        self.assertIn("window.lxConcept = {", concept)
        self.assertIn("lx:exit-presentation", concept)
        self.assertIn("lx:toggle-presentation", concept)
        self.assertIn("lx:presentation-activity", concept)
        self.assertNotIn("postMessage", concept)
        self.assertIn("attributeFilter: ['class', 'data-theme']", concept)
        self.assertNotIn("parent.document.querySelector('.dark')", concept)
        self.assertNotIn("subtree: true", concept)

    def test_concept_animation_char_offsets_match_rendered_source_text(self):
        concept = (
            Path(app.__file__).with_name("assets") / "langextract-concept.html"
        ).read_text()

        def plain_text(fragment: str) -> str:
            lines = re.split(r"<br\s*/?>", fragment)
            return "\n".join(re.sub(r"<[^>]+>", "", line).strip() for line in lines)

        desktop_doc = re.search(
            r'<div class="txt">(.*?)</div>', concept, re.DOTALL
        )
        self.assertIsNotNone(desktop_doc)
        desktop_plain = plain_text(desktop_doc.group(1))
        for entity_id, expected_text in (
            ("ent-med", "lisinopril"),
            ("ent-cond", "hypertension"),
            ("ent-symp", "mild dizziness"),
        ):
            card_match = re.search(
                rf'id="{entity_id}".*?chars (\d+)–(\d+)', concept, re.DOTALL
            )
            self.assertIsNotNone(card_match)
            start, end = int(card_match.group(1)), int(card_match.group(2))
            self.assertEqual(desktop_plain[start:end], expected_text)

        mobile_doc = re.search(
            r'<div class="mobile-source">(.*?)</div>\s*<div class="mobile-spans">chars ([^<]+)</div>',
            concept,
            re.DOTALL,
        )
        self.assertIsNotNone(mobile_doc)
        mobile_plain = plain_text(mobile_doc.group(1))
        mobile_spans = [
            (int(start), int(end))
            for start, end in re.findall(r"(\d+)–(\d+)", mobile_doc.group(2))
        ]
        self.assertEqual(
            [mobile_plain[start:end] for start, end in mobile_spans],
            ["lisinopril", "hypertension", "mild dizziness"],
        )

        m1_doc = re.search(
            r'<div class="mobile-scene m1">.*?<div class="mobile-copy">(.*?)</div>',
            concept,
            re.DOTALL,
        )
        self.assertIsNotNone(m1_doc)
        self.assertEqual(plain_text(m1_doc.group(1)), mobile_plain)

        m3_doc = re.search(
            r'<div class="mobile-scene m3">(.*?)</div>\s*<div class="mobile-scene m4">',
            concept,
            re.DOTALL,
        )
        self.assertIsNotNone(m3_doc)
        m3_ranges = [
            (int(start), int(end))
            for start, end in re.findall(r"chars (\d+)–(\d+)", m3_doc.group(1))
        ]
        self.assertEqual(m3_ranges, [(0, 41), (24, 70), (58, 94)])
        self.assertEqual(m3_ranges[-1][1], len(mobile_plain))

    def test_overview_summary_strip_and_jump_pillars_preserve_contracts(self):
        source = Path(app.__file__).read_text()

        self.assertIn('class="lx-summary-strip" role="region"', source)
        self.assertIn('class="lx-install-cmd"', source)
        self.assertIn('data-jump-tab="examples"', source)
        self.assertIn('data-jump-tab="context-size"', source)
        self.assertIn('data-jump-tab="multi-pass"', source)
        self.assertIn("selectElementText", source)
        self.assertIn('button.lx-pillar[data-jump-tab]', source)
        self.assertNotIn("navigator.clipboard.writeText", source)
        self.assertIn(
            "@media (hover: hover) and (pointer: fine) {\n"
            "  .lx-pillars button.lx-pillar:hover {\n"
            "    border-color: var(--lx-blue);\n"
            "    background: var(--lx-link-hover);\n"
            "    transform: translateY(-1px);\n"
            "  }\n"
            "}",
            app._CSS,
        )
        self.assertNotIn("\n.lx-pillars button.lx-pillar:hover {", app._CSS)
        pillar_active_rule = app._CSS.split(
            ".lx-pillars button.lx-pillar:active {", 1
        )[1].split("}", 1)[0]
        self.assertIn("border-color: var(--lx-blue);", pillar_active_rule)
        self.assertIn("background: var(--lx-link-hover);", pillar_active_rule)
        self.assertIn("transform: translateY(0);", pillar_active_rule)

        jump_map_block = source.split("const jumpTabLabels = {", 1)[1].split(
            "};", 1
        )[0]
        jump_targets = dict(
            re.findall(r'["\']?([a-z-]+)["\']?\s*:\s*"([^"]+)"', jump_map_block)
        )
        tab_labels_by_id = {
            component["props"].get("id"): component["props"].get("label")
            for component in self.config["components"]
            if component.get("type") == "tabitem"
        }
        self.assertEqual(
            set(jump_targets), {"examples", "context-size", "multi-pass"}
        )
        for tab_id, label in jump_targets.items():
            with self.subTest(tab_id=tab_id):
                self.assertEqual(tab_labels_by_id.get(tab_id), label)

    def test_playground_table_configures_wider_type_column_widths(self):
        source = Path(app.__file__).read_text()

        self.assertIn(
            'column_widths=["128px", "185px", "195px", "96px", "108px"]',
            source,
        )

    def test_fullscreen_presentation_and_playground_class_filter_contracts(
        self,
    ):
        source = Path(app.__file__).read_text()

        present_match = re.search(
            r'<button type="button" class="lx-present-btn" id="lx-present-btn"[^>]*aria-keyshortcuts="F"[^>]*aria-label="([^"]+)">.*?<span>Fullscreen</span>',
            source,
            re.DOTALL,
        )
        self.assertIsNotNone(present_match)
        self.assertTrue(present_match.group(1).startswith("Fullscreen"))
        exit_match = re.search(
            r'<button type="button" class="lx-exit-btn" id="lx-exit-present-btn"[^>]*aria-keyshortcuts="F Escape"[^>]*aria-label="([^"]+)">.*?<span>Exit</span>',
            source,
            re.DOTALL,
        )
        self.assertIsNotNone(exit_match)
        self.assertTrue(exit_match.group(1).startswith("Exit"))

        booth_bar_rule = source.split(
            ".lx-concept-overview.lx-is-fullscreen .lx-booth-bar {", 1
        )[1].split("}", 1)[0]
        self.assertNotIn("background:", booth_bar_rule)
        self.assertIn("background-color: var(--lx-surface);", booth_bar_rule)
        self.assertIn("background-image: linear-gradient(", booth_bar_rule)
        fullscreen_rule = source.split(
            ".lx-concept-overview.lx-is-fullscreen {", 1
        )[1].split("}", 1)[0]
        self.assertNotIn("background:", fullscreen_rule)
        self.assertIn("background-color: var(--lx-stage-canvas);", fullscreen_rule)
        self.assertIn("background-image:", fullscreen_rule)
        self.assertIn("height: 100dvh;", fullscreen_rule)
        self.assertEqual(self.initial_html.count('class="lx-theme-switch"'), 2)
        self.assertIn("class=\"lx-booth-actions\"", self.initial_html)
        self.assertIn(
            ".lx-concept-overview.lx-is-fullscreen,\n"
            "  .lx-concept-overview.lx-is-fullscreen .lx-booth-bar {\n"
            "    background-image: none;\n"
            "  }",
            source,
        )
        self.assertIn(
            '#task-picker > .wrap:not([data-testid="status-tracker"]) {', source
        )
        short_viewport_block = source.split("@media (max-height: 540px) {", 1)[
            1
        ].split("@media (max-width: 520px)", 1)[0]
        self.assertIn(
            ".lx-concept-overview .lx-concept-tools button.lx-present-btn,",
            short_viewport_block,
        )
        self.assertIn(".lx-booth-qr {", short_viewport_block)
        self.assertIn("display: none;", short_viewport_block)
        self.assertIn(
            'window.matchMedia?.("(max-width: 720px), (max-height: 540px)").matches',
            source,
        )
        self.assertIn("const clearReportFilters = () => {", source)
        self.assertIn("const clearSpotlight = (report) => {", source)
        self.assertIn("const spotlightState = new WeakMap();", source)
        self.assertIn("clearSpotlight(report);", source)
        self.assertIn(".lx-results .lx-report p.lx-report-hint {", source)
        self.assertIn("@keyframes lx-entity-spotlight {", source)
        self.assertIn(
            ".lx-report mark.lx-entity.lx-is-spotlight {\n"
            "  animation: lx-entity-spotlight .52s ease-out 1;\n"
            "}",
            source,
        )
        reduced_motion_block = source.split(
            "@media (prefers-reduced-motion: reduce) {", 1
        )[1].split("@media (forced-colors: active)", 1)[0]
        self.assertIn(
            ".lx-report mark.lx-entity.lx-is-spotlight {\n"
            "    animation: none;\n"
            "    box-shadow:\n"
            "      inset 0 -3px var(--lx-mark-accent, var(--lx-blue)),\n"
            "      0 0 0 2px var(--lx-focus-ring);\n"
            "  }",
            reduced_motion_block,
        )
        self.assertIn("delete report.dataset.filterClass;", source)
        self.assertIn("setLinkedReportItem(report, null);", source)
        self.assertIn('chip.setAttribute("aria-pressed", "false");', source)
        self.assertIn('item.classList.remove("lx-is-filtered-out");', source)
        self.assertIn(
            'const resetBtn = event.target?.closest?.("#reset-preset");\n'
            "    if (resetBtn) {\n"
            "      if (!resetBtn.disabled) clearReportFilters();\n"
            "      return;\n"
            "    }",
            source,
        )
        self.assertNotIn("--lx-badge-", source)
        self.assertIn("border: 1px solid var(--lx-conf-border);", source)
        self.assertIn("background: var(--lx-conf-bg);", source)
        self.assertIn("color: var(--lx-conf-ink);", source)
        self.assertIn("font-size: clamp(28px, 2.8vw, 44px);", source)
        self.assertIn(
            ".lx-hero h1 span,\n  .lx-concept-overview .lx-booth-bar span.lx-booth-wordmark {",
            source,
        )
        self.assertEqual(self.initial_html.count('data-star-count="true"'), 2)
        self.assertEqual(self.initial_html.count('id="lx-star-count"'), 1)
        self.assertIn(
            'document.querySelectorAll(\'[data-star-count="true"]\')', source
        )
        self.assertIn("if (staleStars !== null) reveal(staleStars);", source)
        self.assertIn('throw new Error("Invalid star count");', source)
        self.assertIn(
            ".lx-concept-overview .lx-booth-footer a.lx-booth-github:visited",
            source,
        )
        self.assertIn(
            ".lx-concept-overview .lx-booth-footer a.lx-booth-github :is(span, svg, svg *)",
            source,
        )
        self.assertIn(
            ".lx-concept-overview .lx-booth-footer a.lx-booth-github span.lx-booth-star-count[hidden]",
            source,
        )
        self.assertIn(
            ".lx-concept-overview .lx-booth-footer code.lx-install-cmd,\n"
            ".lx-concept-overview .lx-concept-head code.lx-install-cmd {",
            source,
        )
        self.assertIn(
            ".lx-concept-overview .lx-booth-footer span.lx-install-feedback {\n"
            "  position: static;",
            source,
        )
        self.assertIn(
            ".lx-concept-overview .lx-concept-tools span.lx-install-feedback:empty {\n"
            "  opacity: 0;\n"
            "}",
            source,
        )
        self.assertIn(
            ".lx-concept-overview .lx-booth-footer span.lx-install-feedback:empty {\n"
            "  margin-left: 0;\n"
            "}",
            source,
        )
        self.assertIn("@media (max-width: 1000px)", source)
        self.assertIn("togglePresentation()", source)
        self.assertIn("if (now - lastToggleAt < 400) return;", source)
        self.assertIn("isEditableEventTarget(event)", source)
        self.assertIn('window.addEventListener("lx:toggle-presentation"', source)
        self.assertIn(
            'if (presentingInstall && (event.key === "Enter" || event.key === " ")) {\n'
            "        event.preventDefault();\n"
            "        if (!event.repeat) {\n"
            "          announceInstallSelection(presentingInstall);\n"
            "        }\n"
            "        return;\n"
            "      }",
            source,
        )
        self.assertLess(
            source.index("announceInstallSelection(presentingInstall);"),
            source.index("api?.toggle?.();"),
        )

        self.assertIn(".lx-concept-overview.lx-is-fullscreen {", source)
        self.assertIn('overview.setAttribute("role", "dialog")', source)
        self.assertIn('overview.setAttribute("aria-modal", "true")', source)
        self.assertIn('overview.removeAttribute("aria-labelledby")', source)
        self.assertIn("getConceptApi()?.clearPin?.()", source)
        self.assertIn("sibling.inert = true;", source)
        self.assertIn("overview.showPopover()", source)
        self.assertIn("requestFullscreen", source)
        self.assertIn("wakeLockPending", source)
        self.assertIn("navigator.wakeLock", source)
        self.assertIn("idleResumeMs = 45000", source)
        self.assertIn("hydrateBoothQr(overview)", source)
        self.assertNotIn('src=""', source)
        self.assertIn(
            '<span class="lx-install-feedback" role="status" aria-live="polite"></span>',
            source,
        )
        self.assertIn("Selected · ⌘C / Ctrl+C", source)
        self.assertIn(".lx-legend button.lx-legend-chip[data-class]", source)
        self.assertIn(
            ".lx-report mark.lx-entity.lx-is-filtered-out:not(.lx-is-linked) {\n"
            "  background: transparent;\n"
            "  box-shadow: none;\n"
            "  color: var(--lx-ink);\n"
            "}",
            source,
        )
        self.assertIn(
            ".lx-report .lx-card.lx-is-filtered-out:not(.lx-is-linked):not(:hover):not(:focus-visible)",
            source,
        )


if __name__ == "__main__":
    unittest.main()
