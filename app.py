"""Interactive Hugging Face Space for Google LangExtract."""

from __future__ import annotations

import base64
from collections import defaultdict, deque
from functools import partial
import html
import json
import logging
import os
from pathlib import Path
from pprint import pformat
import re
import threading
import time
from typing import Any

import gradio as gr
import langextract as lx
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware

from chunk_lab import (
    BUFFER_SIZES,
    DEFAULT_CHUNK_ROOT,
    ChunkLab,
    build_chunk_lab_html,
    load_chunk_lab,
)
from demo_core import (
    PRESET_NAMES,
    DemoPayload,
    parse_example_json,
    preset_payload,
    records_from_extractions,
    records_to_json,
    records_to_rows,
    render_report_html,
    validate_prompt,
    validate_source,
)
from depth_lab import (
    DEFAULT_DEPTH_ROOT,
    MILESTONES,
    DepthLab,
    build_depth_panel_html,
    load_depth_lab,
)


_LOGGER = logging.getLogger(__name__)


def _parse_positive_int_env(
    name: str,
    default: int,
    max_value: int = 1_000,
) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        _LOGGER.warning("Ignoring invalid %s=%r; using %d", name, raw, default)
        return default
    if value < 1:
        _LOGGER.warning(
            "Ignoring non-positive %s=%d (expected 1..%d); using %d",
            name,
            value,
            max_value,
            default,
        )
        return default
    if value > max_value:
        _LOGGER.warning(
            "Clamping %s=%d to max %d",
            name,
            value,
            max_value,
        )
        return max_value
    return value


_MODEL_ID = os.environ.get("MODEL_ID", "gemini-3.5-flash")
_LIVE_RUNS_PER_HOUR = _parse_positive_int_env("LIVE_RUNS_PER_HOUR", 30)
_RATE_WINDOW_SECONDS = 60 * 60
_LIVE_TIMEOUT_MS = 30_000
_MAX_RATE_LIMIT_CLIENTS = 4_096
_REQUEST_TIMES: defaultdict[str, deque[float]] = defaultdict(deque)
_RATE_LOCK = threading.Lock()
_SOCIAL_CARD_BYTES = (
    Path(__file__).with_name("assets") / "langextract-social-card.png"
).read_bytes()
_SOCIAL_CARD_URL = "https://google-langextract.hf.space/og-card.png"
_SOCIAL_IMAGE_ALT = (
    "LangExtract card showing Source Grounding from clinical text to "
    "structured JSON with exact character offsets"
)
_SOCIAL_META_HTML = (
    '\n\t\t<meta property="og:title" content="LangExtract · Grounded LLM Extraction" />'
    '\n\t\t<meta property="og:type" content="website" />'
    '\n\t\t<meta property="og:url" content="https://google-langextract.hf.space/" />'
    '\n\t\t<meta property="og:description" content="Open-source Python library for extracting structured information from unstructured text with exact source grounding." />'
    f'\n\t\t<meta property="og:image" content="{_SOCIAL_CARD_URL}" />'
    f'\n\t\t<meta property="og:image:alt" content="{_SOCIAL_IMAGE_ALT}" />'
    '\n\t\t<meta property="og:image:width" content="1200" />'
    '\n\t\t<meta property="og:image:height" content="630" />'
    '\n\t\t<meta name="twitter:card" content="summary_large_image" />'
    '\n\t\t<meta name="twitter:site" content="@GoogleResearch" />'
    '\n\t\t<meta name="twitter:creator" content="@AkshayGoelMD" />'
    '\n\t\t<meta name="twitter:title" content="LangExtract · Grounded LLM Extraction" />'
    '\n\t\t<meta name="twitter:description" content="Open-source Python library for extracting structured information from unstructured text with exact source grounding." />'
    f'\n\t\t<meta name="twitter:image" content="{_SOCIAL_CARD_URL}" />'
    f'\n\t\t<meta name="twitter:image:alt" content="{_SOCIAL_IMAGE_ALT}" />'
)
_HEAD_CLOSE_RE = re.compile(r"</head>", re.IGNORECASE)
_SCRIPT_BLOCK_RE = re.compile(
    r"(<script\b[^>]*>.*?</script>)",
    re.IGNORECASE | re.DOTALL,
)
_SOCIAL_META_RE = re.compile(
    r"<meta\b[^>]*(?:property|name)\s*=\s*[\"'](?:og:|twitter:)[^\"']*[\"'][^>]*/?>\s*",
    re.IGNORECASE | re.DOTALL,
)
_VIEWPORT_META_RE = re.compile(
    r"<meta\b[^>]*name\s*=\s*[\"']viewport[\"'][^>]*/?>",
    re.IGNORECASE | re.DOTALL,
)


def _rewrite_social_meta(html_text: str) -> str:
    head_match = _HEAD_CLOSE_RE.search(html_text)
    if head_match is None:
        return html_text
    head = html_text[: head_match.start()]
    rest = html_text[head_match.start() :]
    segments = _SCRIPT_BLOCK_RE.split(head)
    for index in range(0, len(segments), 2):
        segments[index] = _SOCIAL_META_RE.sub("", segments[index])
    cleaned_head = "".join(segments)
    viewport_match = _VIEWPORT_META_RE.search(cleaned_head)
    if viewport_match is not None:
        insert_at = viewport_match.end()
        cleaned_head = (
            cleaned_head[:insert_at]
            + _SOCIAL_META_HTML
            + cleaned_head[insert_at:]
        )
    else:
        cleaned_head = cleaned_head + _SOCIAL_META_HTML + "\n"
    return cleaned_head + rest


class _SocialMetaMiddleware:
    """Replaces Gradio's default OG and Twitter meta tags on landing HTML."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
    ) -> None:
        if scope.get("type") != "http" or scope.get("method") not in (
            "GET",
            "HEAD",
        ):
            await self.app(scope, receive, send)
            return

        path = scope.get("path")
        is_head = scope["method"] == "HEAD"
        if path == "/og-card.png":
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"image/png"),
                        (
                            b"content-length",
                            str(len(_SOCIAL_CARD_BYTES)).encode("ascii"),
                        ),
                        (b"cache-control", b"public, max-age=86400"),
                    ],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": b"" if is_head else _SOCIAL_CARD_BYTES,
                    "more_body": False,
                }
            )
            return

        if path not in ("", "/"):
            await self.app(scope, receive, send)
            return

        # Render via GET on HEAD so Content-Length reflects the rewritten HTML.
        downstream_scope = {**scope, "method": "GET"} if is_head else scope
        start_message: dict[str, Any] | None = None
        passthrough = False
        chunks: list[bytes] = []

        async def intercept_send(message: dict[str, Any]) -> None:
            nonlocal start_message, passthrough
            msg_type = message["type"]
            if msg_type == "http.response.start":
                headers = {
                    k.lower(): v for k, v in message.get("headers", [])
                }
                content_type = headers.get(b"content-type", b"").lower()
                content_encoding = (
                    headers.get(b"content-encoding", b"").strip().lower()
                )
                should_rewrite = (
                    message.get("status") == 200
                    and content_type.startswith(b"text/html")
                    and content_encoding in (b"", b"identity")
                )
                if not should_rewrite:
                    passthrough = True
                    await send(message)
                    return
                passthrough = False
                start_message = message
                return

            if msg_type != "http.response.body":
                await send(message)
                return

            if passthrough or start_message is None:
                if is_head:
                    if not message.get("more_body", False):
                        await send(
                            {
                                "type": "http.response.body",
                                "body": b"",
                                "more_body": False,
                            }
                        )
                    return
                await send(message)
                return

            body_chunk = message.get("body", b"")
            if body_chunk:
                chunks.append(body_chunk)
            if message.get("more_body", False):
                return

            raw_body = b"".join(chunks)
            try:
                rewritten = _rewrite_social_meta(
                    raw_body.decode("utf-8")
                ).encode("utf-8")
            except UnicodeDecodeError:
                rewritten = raw_body

            updated_headers = [
                (k, v)
                for k, v in start_message.get("headers", [])
                if k.lower() not in (b"content-length", b"etag")
            ]
            updated_headers.append(
                (b"content-length", str(len(rewritten)).encode("ascii"))
            )
            await send({**start_message, "headers": updated_headers})
            await send(
                {
                    "type": "http.response.body",
                    "body": b"" if is_head else rewritten,
                    "more_body": False,
                }
            )

        await self.app(downstream_scope, receive, intercept_send)


_APP_MIDDLEWARE = [
    Middleware(
        GZipMiddleware,
        minimum_size=1_024,
        compresslevel=6,
    ),
    Middleware(_SocialMetaMiddleware),
]
_APP_KWARGS = {"middleware": _APP_MIDDLEWARE}

_TABLE_HEADERS = ["Type", "Extracted text", "Attributes", "Source span", "Grounding"]
_DEMO_URL = "https://google-langextract.hf.space"
_DEMO_QR_DATA = base64.b64encode(
    (Path(__file__).with_name("assets") / "langextract-demo-qr.png").read_bytes()
).decode("ascii")
_CONCEPT_SRCDOC = html.escape(
    (
        Path(__file__).with_name("assets") / "langextract-concept.html"
    ).read_text(),
    quote=True,
)

_STAR_SCRIPT = """
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#f4f7fc">
<style id="lx-document-layout">
html[data-theme="light"],
html[data-theme="light"] body {
  background: #f4f7fc;
}
html[data-theme="dark"],
html[data-theme="dark"] body {
  background: #0b1020;
}
html[data-presentation="true"],
html[data-presentation="true"] body {
  overflow: hidden;
}
@media (max-width: 720px) {
  body .main.fillable.app {
    padding-left: 12px !important;
    padding-right: 12px !important;
  }
}
</style>
<script>
(() => {
  const storageKey = "langextract-theme-v1";
  const mediaQuery = window.matchMedia?.("(prefers-color-scheme: dark)");
  const isValidTheme = (value) => value === "light" || value === "dark";

  const readParam = (name) => {
    try {
      const value = new URLSearchParams(window.location.search).get(name);
      return isValidTheme(value) ? value : null;
    } catch (_) {
      return null;
    }
  };

  const readSavedTheme = () => {
    try {
      const value = localStorage.getItem(storageKey);
      return isValidTheme(value) ? value : null;
    } catch (_) {
      return null;
    }
  };

  const directUrlTheme = readParam("theme");
  const gradioUrlTheme = readParam("__theme");
  const savedTheme = readSavedTheme();
  let gradioTheme = gradioUrlTheme || (mediaQuery?.matches ? "dark" : "light");
  let hasExplicitPreference = Boolean(
    directUrlTheme || savedTheme || gradioUrlTheme
  );
  let desiredTheme =
    directUrlTheme ||
    savedTheme ||
    gradioUrlTheme ||
    (mediaQuery?.matches ? "dark" : "light");

  const syncClass = (node) => {
    if (!node) return;
    const wantDark = desiredTheme === "dark";
    if (node.classList.contains("dark") !== wantDark) {
      node.classList.toggle("dark", wantDark);
    }
  };

  const syncThemeButtons = (attempt = 0) => {
    const buttons = document.querySelectorAll(
      ".lx-theme-btn[data-theme-choice]"
    );
    if (!buttons.length) {
      if (attempt < 40) {
        window.setTimeout(() => syncThemeButtons(attempt + 1), 250);
      }
      return;
    }
    for (const button of buttons) {
      button.setAttribute(
        "aria-pressed",
        String(button.dataset.themeChoice === desiredTheme)
      );
    }
  };

  const applyTheme = (theme, { persist = false } = {}) => {
    desiredTheme = theme === "dark" ? "dark" : "light";
    const root = document.documentElement;
    root.dataset.theme = desiredTheme;
    root.dataset.cmMismatch = String(desiredTheme !== gradioTheme);
    root.style.colorScheme = desiredTheme;
    syncClass(root);
    syncClass(document.body);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute(
        "content",
        desiredTheme === "dark" ? "#0b1020" : "#f4f7fc"
      );
    }
    if (persist) {
      hasExplicitPreference = true;
      try {
        localStorage.setItem(storageKey, desiredTheme);
      } catch (_) {
        // Private browsing may disable storage; the live toggle still works.
      }
      try {
        const url = new URL(window.location.href);
        if (url.searchParams.has("theme") || url.searchParams.has("__theme")) {
          url.searchParams.delete("theme");
          url.searchParams.delete("__theme");
          window.history.replaceState(
            window.history.state,
            "",
            url.pathname + url.search + url.hash
          );
        }
      } catch (_) {
        // History updates are optional in restricted iframe environments.
      }
    }
    syncThemeButtons();
  };

  const watchThemeClass = (node) => {
    if (!node) return;
    syncClass(node);
    new MutationObserver(() => syncClass(node)).observe(node, {
      attributes: true,
      attributeFilter: ["class"]
    });
  };

  applyTheme(desiredTheme);
  watchThemeClass(document.documentElement);
  if (document.body) {
    watchThemeClass(document.body);
  } else {
    document.addEventListener(
      "DOMContentLoaded",
      () => {
        watchThemeClass(document.body);
        syncThemeButtons();
      },
      { once: true }
    );
  }

  mediaQuery?.addEventListener?.("change", (event) => {
    if (!gradioUrlTheme) {
      gradioTheme = event.matches ? "dark" : "light";
    }
    if (hasExplicitPreference) {
      document.documentElement.dataset.cmMismatch = String(
        desiredTheme !== gradioTheme
      );
      return;
    }
    applyTheme(event.matches ? "dark" : "light");
  });

  document.addEventListener("focusin", (event) => {
    if (event.target.closest?.(".lx-theme-switch")) {
      syncThemeButtons();
    }
  });

  document.addEventListener("click", (event) => {
    const button = event.target?.closest?.(".lx-theme-btn[data-theme-choice]");
    if (!button) return;
    const choice = button.dataset.themeChoice;
    if (isValidTheme(choice)) {
      applyTheme(choice, { persist: true });
    }
  });
})();
</script>
<script>
(() => {
  const endpoint = "https://api.github.com/repos/google/langextract";
  const cacheKey = "langextract-github-stars-v1";
  const maxAgeMs = 60 * 60 * 1000;

  const reveal = (stars, attempt = 0) => {
    const nodes = document.querySelectorAll('[data-star-count="true"]');
    if (!nodes.length) {
      if (attempt < 40) {
        window.setTimeout(() => reveal(stars, attempt + 1), 250);
      }
      return;
    }
    const compact = new Intl.NumberFormat(
      undefined,
      { notation: "compact", maximumFractionDigits: 1 }
    ).format(stars);
    const fullCount = new Intl.NumberFormat().format(stars);
    for (const node of nodes) {
      const number = node.querySelector(".lx-star-number");
      if (!number) continue;
      number.textContent = compact;
      node.title = `${fullCount} GitHub stars`;
      node.setAttribute("aria-label", `${fullCount} GitHub stars`);
      node.hidden = false;
    }
  };

  let staleStars = null;
  try {
    const cached = JSON.parse(sessionStorage.getItem(cacheKey) || "null");
    if (cached && Number.isFinite(cached.stars) && cached.stars > 0) {
      if (Date.now() - cached.savedAt < maxAgeMs) {
        reveal(cached.stars);
        return;
      }
      staleStars = cached.stars;
    }
  } catch (_) {
    // A blocked or malformed cache should never affect the demo.
  }

  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 4000);
  fetch(endpoint, {
    headers: { Accept: "application/vnd.github+json" },
    signal: controller.signal
  })
    .then((response) => {
      if (!response.ok) throw new Error("GitHub request failed");
      return response.json();
    })
    .then((data) => {
      const stars = Number(data.stargazers_count);
      if (!Number.isFinite(stars) || stars <= 0) {
        throw new Error("Invalid star count");
      }
      try {
        sessionStorage.setItem(
          cacheKey,
          JSON.stringify({ stars, savedAt: Date.now() })
        );
      } catch (_) {
        // Private browsing may disable storage; the live count still works.
      }
      reveal(stars);
    })
    .catch(() => {
      if (staleStars !== null) reveal(staleStars);
    })
    .finally(() => window.clearTimeout(timeout));
})();
</script>
<script>
(() => {
  const readerState = new WeakMap();
  const readerMarks = new WeakMap();

  const matchingMarks = (reader) => {
    const activeLens = reader.querySelector(".lx-class-lens input:checked");
    const selectedClass = activeLens ? activeLens.value : "all";
    let marksByClass = readerMarks.get(reader);
    if (!marksByClass) {
      const all = [...reader.querySelectorAll(".lx-depth-mark")];
      marksByClass = new Map([["all", all]]);
      for (const mark of all) {
        const extractionClass = mark.dataset.class;
        if (!marksByClass.has(extractionClass)) {
          marksByClass.set(extractionClass, []);
        }
        marksByClass.get(extractionClass).push(mark);
      }
      readerMarks.set(reader, marksByClass);
    }
    return marksByClass.get(selectedClass) || [];
  };

  let tipMeasureCtx = null;
  const measureTooltipWidth = (label, tipMax) => {
    if (!label) return tipMax;
    try {
      if (!tipMeasureCtx) {
        tipMeasureCtx = document.createElement("canvas").getContext("2d");
      }
      if (tipMeasureCtx) {
        tipMeasureCtx.font = "600 12px ui-sans-serif, system-ui, sans-serif";
        return Math.min(
          tipMax,
          Math.ceil(tipMeasureCtx.measureText(label).width) + 22
        );
      }
    } catch (_) {}
    return tipMax;
  };

  const positionTooltip = (mark) => {
    const container = mark.closest(".lx-depth-text, .lx-document");
    if (!container) return;
    const rects = mark.getClientRects?.();
    const firstRect =
      rects && rects.length ? rects[0] : mark.getBoundingClientRect();
    const lastRect =
      rects && rects.length ? rects[rects.length - 1] : firstRect;
    const boxRect = container.getBoundingClientRect();
    const innerLeft = boxRect.left + container.clientLeft;
    const innerW = container.clientWidth || boxRect.width;
    const innerRight = innerLeft + innerW;
    if (firstRect.top - boxRect.top < 76) {
      mark.dataset.tipY = "below";
    } else {
      delete mark.dataset.tipY;
    }
    const tipMax = Math.min(
      320,
      Math.floor(window.innerWidth * 0.78),
      Math.max(160, Math.floor(innerW - 16))
    );
    mark.style.setProperty("--lx-tip-max-w", `${tipMax}px`);
    const tipW = measureTooltipWidth(
      mark.getAttribute("aria-label") || "",
      tipMax
    );
    const spaceRight = innerRight - firstRect.left;
    const spaceLeft = lastRect.right - innerLeft;
    if (spaceRight >= tipW + 8) {
      delete mark.dataset.tipX;
      mark.style.setProperty("--lx-tip-shift", "0px");
    } else if (spaceLeft >= tipW + 8) {
      mark.dataset.tipX = "right";
      mark.style.setProperty("--lx-tip-shift", "0px");
    } else {
      delete mark.dataset.tipX;
      const desiredLeft = Math.max(
        innerLeft + 8,
        Math.min(firstRect.left, innerRight - 8 - tipW)
      );
      mark.style.setProperty(
        "--lx-tip-shift",
        `${Math.round(desiredLeft - firstRect.left)}px`
      );
    }
  };

  const focusWithinReader = (reader, target) => {
    const pre = reader.querySelector(".lx-depth-text");
    if (!pre || !target) return;
    const pageX = window.scrollX;
    const pageY = window.scrollY;
    target.focus({ preventScroll: true });
    const targetRect = target.getBoundingClientRect();
    const preRect = pre.getBoundingClientRect();
    pre.scrollTop +=
      targetRect.top - preRect.top - pre.clientHeight / 2
      + targetRect.height / 2;
    window.scrollTo(pageX, pageY);
    if (target.matches(".lx-depth-mark")) {
      positionTooltip(target);
    }
  };

  const renderPosition = (reader, requestedIndex, focusMark = false) => {
    const marks = matchingMarks(reader);
    const controls = reader.querySelector(".lx-mark-nav");
    if (!controls) return;
    const output = controls.querySelector("output");
    const previous = controls.querySelector('[data-direction="previous"]');
    const next = controls.querySelector('[data-direction="next"]');
    const activeLens = reader.querySelector(".lx-class-lens input:checked");
    const lensLabel = activeLens
      ? reader.querySelector(`label[for="${activeLens.id}"]`)?.textContent?.trim()
      : "";

    if (!marks.length) {
      readerState.set(reader, -1);
      output.textContent = lensLabel ? `0 of 0 · ${lensLabel}` : "0 of 0";
      previous.disabled = true;
      next.disabled = true;
      return;
    }

    const index = Math.max(0, Math.min(requestedIndex, marks.length - 1));
    readerState.set(reader, index);
    output.textContent = `${(index + 1).toLocaleString()} of ${
      marks.length.toLocaleString()
    }${
      lensLabel && lensLabel !== "All" ? ` · ${lensLabel}` : ""
    }`;
    previous.disabled = index === 0;
    next.disabled = index === marks.length - 1;

    if (focusMark) {
      focusWithinReader(reader, marks[index]);
    }
  };

  document.addEventListener("click", (event) => {
    const navigationButton = event.target.closest(
      ".lx-mark-nav button[data-direction]"
    );
    if (navigationButton) {
      const reader = navigationButton.closest(".lx-depth-reader");
      const current = readerState.get(reader);
      const direction = navigationButton.dataset.direction;
      const nextIndex =
        current == null || current < 0
          ? 0
          : current + (direction === "next" ? 1 : -1);
      renderPosition(reader, nextIndex, true);
      return;
    }

    const actLink = event.target.closest(".lx-act-nav a");
    if (actLink) {
      const reader = actLink.closest(".lx-depth-reader");
      const target = document.getElementById(
        decodeURIComponent(actLink.hash.slice(1))
      );
      if (reader && target && reader.contains(target)) {
        event.preventDefault();
        focusWithinReader(reader, target);
      }
      return;
    }

    const resultLink = event.target.closest(".lx-next-new, .lx-new-result");
    if (resultLink) {
      const target = document.getElementById(
        decodeURIComponent(resultLink.hash.slice(1))
      );
      const reader = target?.closest(".lx-depth-reader");
      if (reader && target?.matches(".lx-depth-mark")) {
        event.preventDefault();
        let index = matchingMarks(reader).indexOf(target);
        if (index < 0) {
          const allLens = reader.querySelector(
            '.lx-class-lens input[value="all"]'
          );
          if (allLens) {
            allLens.checked = true;
            reader.dataset.activeClass = "all";
          }
          index = matchingMarks(reader).indexOf(target);
        }
        renderPosition(reader, Math.max(index, 0), true);
      }
      return;
    }

    const mark = event.target.closest(".lx-depth-mark");
    if (mark) {
      const reader = mark.closest(".lx-depth-reader");
      const index = matchingMarks(reader).indexOf(mark);
      if (index >= 0) renderPosition(reader, index);
    }
  });

  document.addEventListener("change", (event) => {
    if (!event.target.matches(".lx-class-lens input")) return;
    const reader = event.target.closest(".lx-depth-reader");
    reader.dataset.activeClass = event.target.value;
    renderPosition(reader, 0, true);
  });

  const setLinkedReportItem = (report, recordIndex) => {
    if (!report) return;
    const nextValue = recordIndex == null ? "" : String(recordIndex);
    if (report.dataset.linkedIndex === nextValue) return;
    report.dataset.linkedIndex = nextValue;
    for (const node of report.querySelectorAll(".lx-is-linked")) {
      node.classList.remove("lx-is-linked");
    }
    if (!nextValue) return;
    for (const node of report.querySelectorAll(
      `[data-record-index="${nextValue}"]`
    )) {
      node.classList.add("lx-is-linked");
    }
  };

  const spotlightState = new WeakMap();

  const clearSpotlight = (report) => {
    if (!report) return;
    const prev = spotlightState.get(report);
    if (!prev) return;
    window.clearTimeout(prev.timer);
    prev.mark.removeEventListener("animationend", prev.onEnd);
    prev.mark.classList.remove("lx-is-spotlight");
    spotlightState.delete(report);
  };

  const activateReportCard = (card) => {
    const report = card.closest(".lx-report");
    const mark = report?.querySelector(
      `.lx-entity[data-record-index="${card.dataset.recordIndex}"]`
    );
    if (!mark) return;
    clearSpotlight(report);
    setLinkedReportItem(report, card.dataset.recordIndex);
    void mark.offsetWidth;
    mark.classList.add("lx-is-spotlight");
    const onEnd = (event) => {
      if (
        event.target === mark &&
        event.animationName === "lx-entity-spotlight"
      ) {
        clearSpotlight(report);
      }
    };
    mark.addEventListener("animationend", onEnd);
    const timer = window.setTimeout(() => clearSpotlight(report), 650);
    spotlightState.set(report, { mark, timer, onEnd });
    positionTooltip(mark);
    mark.focus({ preventScroll: false });
  };

  document.addEventListener("mouseover", (event) => {
    const tipMark = event.target.closest(".lx-depth-mark, .lx-entity");
    if (tipMark) positionTooltip(tipMark);
    const linked = event.target.closest(".lx-report [data-record-index]");
    if (linked) {
      setLinkedReportItem(
        linked.closest(".lx-report"),
        linked.dataset.recordIndex
      );
    }
  });

  document.addEventListener("mouseout", (event) => {
    const linked = event.target.closest(".lx-report [data-record-index]");
    if (!linked) return;
    const next = event.relatedTarget?.closest?.(".lx-report [data-record-index]");
    if (next && next.dataset.recordIndex === linked.dataset.recordIndex) return;
    const report = linked.closest(".lx-report");
    const active = document.activeElement?.closest?.(
      ".lx-report [data-record-index]"
    );
    if (active && active.closest(".lx-report") === report) {
      setLinkedReportItem(report, active.dataset.recordIndex);
      return;
    }
    setLinkedReportItem(report, null);
  });

  document.addEventListener("focusin", (event) => {
    const tipMark = event.target.closest(".lx-depth-mark, .lx-entity");
    if (tipMark) positionTooltip(tipMark);
    const linked = event.target.closest(".lx-report [data-record-index]");
    if (linked) {
      setLinkedReportItem(
        linked.closest(".lx-report"),
        linked.dataset.recordIndex
      );
    }
  });

  document.addEventListener("focusout", (event) => {
    const linked = event.target.closest(".lx-report [data-record-index]");
    if (linked) setLinkedReportItem(linked.closest(".lx-report"), null);
  });

  const selectElementText = (node) => {
    const selection = window.getSelection?.();
    if (!selection) return;
    const range = document.createRange();
    range.selectNodeContents(node);
    selection.removeAllRanges();
    selection.addRange(range);
  };

  let installCueTimer = null;
  const announceInstallSelection = (installCmd) => {
    selectElementText(installCmd);
    const feedback = installCmd.parentElement?.querySelector(
      ".lx-install-feedback"
    );
    if (!feedback) return;
    window.clearTimeout(installCueTimer);
    feedback.textContent = "";
    window.requestAnimationFrame(() => {
      feedback.textContent = "Selected · ⌘C / Ctrl+C";
    });
    installCueTimer = window.setTimeout(() => {
      feedback.textContent = "";
    }, 2200);
  };

  let isPresenting = false;
  let activeOverview = null;
  let savedScrollY = 0;
  let savedLabelledBy = null;
  let inertedNodes = [];
  let usedPopover = false;
  let usedNativeFullscreen = false;
  let wakeLockSentinel = null;
  let wakeLockPending = false;
  let idleResumeTimer = null;
  const idleResumeMs = 45000;

  const getConceptApi = () => {
    try {
      return activeOverview?.querySelector("iframe.lx-concept-frame")
        ?.contentWindow?.lxConcept || null;
    } catch (_) {
      return null;
    }
  };

  const requestWakeLock = () => {
    if (
      !isPresenting ||
      document.hidden ||
      wakeLockSentinel ||
      wakeLockPending ||
      !navigator.wakeLock?.request
    ) {
      return;
    }
    wakeLockPending = true;
    try {
      navigator.wakeLock
        .request("screen")
        .then((sentinel) => {
          wakeLockPending = false;
          if (!isPresenting || document.hidden) {
            sentinel.release?.().catch?.(() => {});
            return;
          }
          wakeLockSentinel = sentinel;
          sentinel.addEventListener?.("release", () => {
            if (wakeLockSentinel === sentinel) wakeLockSentinel = null;
          });
        })
        .catch(() => {
          wakeLockPending = false;
        });
    } catch (_) {
      wakeLockPending = false;
    }
  };

  const releaseWakeLock = () => {
    wakeLockPending = false;
    if (!wakeLockSentinel) return;
    const sentinel = wakeLockSentinel;
    wakeLockSentinel = null;
    try {
      sentinel.release?.().catch?.(() => {});
    } catch (_) {}
  };

  const resetIdleResumeTimer = () => {
    window.clearTimeout(idleResumeTimer);
    idleResumeTimer = null;
    if (!isPresenting) return;
    idleResumeTimer = window.setTimeout(() => {
      if (!isPresenting) return;
      getConceptApi()?.resume?.();
    }, idleResumeMs);
  };

  const hydrateBoothQr = (overview) => {
    const qrBox = overview.querySelector(".lx-booth-qr");
    const frame = overview.querySelector(".lx-booth-qr-frame");
    if (!qrBox || !frame) return;
    if (frame.querySelector("img")) {
      qrBox.hidden = false;
      return;
    }
    const sourceImg = document.querySelector(".lx-demo-qr img");
    const src = sourceImg?.getAttribute("src");
    if (!src) {
      qrBox.hidden = true;
      return;
    }
    const clone = document.createElement("img");
    clone.src = src;
    clone.alt = "QR code for the LangExtract demo";
    clone.width = 220;
    clone.height = 220;
    frame.appendChild(clone);
    qrBox.hidden = false;
  };

  const maybePromotePopover = (overview) => {
    if (!isPresenting || activeOverview !== overview || usedPopover) return;
    if (document.fullscreenElement === overview) return;
    // Promote to the top layer if an ancestor creates a containing block that
    // traps position: fixed.
    const rect = overview.getBoundingClientRect();
    if (
      (Math.abs(rect.width - window.innerWidth) > 4 ||
        Math.abs(rect.height - window.innerHeight) > 4) &&
      typeof overview.showPopover === "function"
    ) {
      try {
        overview.setAttribute("popover", "manual");
        overview.showPopover();
        usedPopover = true;
      } catch (_) {
        overview.removeAttribute("popover");
      }
    }
  };

  const exitFullscreenMode = () => {
    if (!isPresenting) return;
    getConceptApi()?.clearPin?.();
    isPresenting = false;
    const overview = activeOverview;
    activeOverview = null;
    usedNativeFullscreen = false;
    window.clearTimeout(idleResumeTimer);
    idleResumeTimer = null;
    releaseWakeLock();
    for (const node of inertedNodes) {
      node.inert = false;
    }
    inertedNodes = [];
    delete document.documentElement.dataset.presentation;
    if (overview) {
      if (usedPopover) {
        usedPopover = false;
        try {
          overview.hidePopover?.();
        } catch (_) {}
        overview.removeAttribute("popover");
      }
      overview.classList.remove("lx-is-fullscreen");
      overview.removeAttribute("role");
      overview.removeAttribute("aria-modal");
      overview.removeAttribute("aria-label");
      overview.removeAttribute("tabindex");
      if (savedLabelledBy) {
        overview.setAttribute("aria-labelledby", savedLabelledBy);
      }
      savedLabelledBy = null;
      if (document.fullscreenElement === overview) {
        try {
          document.exitFullscreen?.()?.catch?.(() => {});
        } catch (_) {}
      }
    }
    window.scrollTo(0, savedScrollY);
    document.getElementById("lx-present-btn")?.focus?.({ preventScroll: true });
  };

  const enterFullscreenMode = () => {
    if (isPresenting) return;
    if (
      window.matchMedia?.("(max-width: 720px), (max-height: 540px)").matches
    ) {
      return;
    }
    const overview = document.querySelector(".lx-concept-overview");
    if (!overview) return;
    isPresenting = true;
    activeOverview = overview;
    usedNativeFullscreen = false;
    savedScrollY = window.scrollY;
    savedLabelledBy = overview.getAttribute("aria-labelledby");
    hydrateBoothQr(overview);
    const currentTheme =
      document.documentElement.dataset.theme ||
      (window.matchMedia?.("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light");
    for (const button of overview.querySelectorAll(
      ".lx-theme-btn[data-theme-choice]"
    )) {
      button.setAttribute(
        "aria-pressed",
        String(button.dataset.themeChoice === currentTheme)
      );
    }
    document.documentElement.dataset.presentation = "true";
    overview.classList.add("lx-is-fullscreen");
    overview.removeAttribute("aria-labelledby");
    overview.setAttribute("role", "dialog");
    overview.setAttribute("aria-modal", "true");
    overview.setAttribute("aria-label", "LangExtract overview presentation");
    overview.setAttribute("tabindex", "-1");
    inertedNodes = [];
    for (
      let node = overview;
      node && node !== document.body;
      node = node.parentElement
    ) {
      const parent = node.parentElement;
      if (!parent) break;
      for (const sibling of parent.children) {
        if (sibling !== node && !sibling.inert) {
          sibling.inert = true;
          inertedNodes.push(sibling);
        }
      }
    }
    overview.focus({ preventScroll: true });
    let fullscreenPromise = null;
    try {
      fullscreenPromise = overview.requestFullscreen?.() || null;
    } catch (_) {
      fullscreenPromise = null;
    }
    if (fullscreenPromise && typeof fullscreenPromise.then === "function") {
      fullscreenPromise
        .then(() => {
          if (isPresenting && document.fullscreenElement === overview) {
            usedNativeFullscreen = true;
          } else if (!isPresenting && document.fullscreenElement === overview) {
            document.exitFullscreen?.()?.catch?.(() => {});
          } else {
            maybePromotePopover(overview);
          }
        })
        .catch(() => {
          maybePromotePopover(overview);
        });
    } else {
      maybePromotePopover(overview);
    }
    requestWakeLock();
    resetIdleResumeTimer();
  };

  document.addEventListener("fullscreenchange", () => {
    if (!isPresenting) return;
    if (document.fullscreenElement === activeOverview) {
      usedNativeFullscreen = true;
      return;
    }
    if (usedNativeFullscreen) {
      usedNativeFullscreen = false;
      exitFullscreenMode();
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (isPresenting && !document.hidden) {
      requestWakeLock();
    }
  });

  document.addEventListener("pointerdown", () => {
    if (isPresenting) resetIdleResumeTimer();
  });

  let lastToggleAt = 0;
  const togglePresentation = () => {
    const now = performance.now();
    if (now - lastToggleAt < 400) return;
    if (isPresenting) {
      lastToggleAt = now;
      exitFullscreenMode();
      return;
    }
    const presentBtn = document.getElementById("lx-present-btn");
    if (!presentBtn || presentBtn.offsetParent === null) return;
    const overview = document.querySelector(".lx-concept-overview");
    if (!overview) return;
    const rect = overview.getBoundingClientRect();
    if (rect.bottom <= 0 || rect.top >= window.innerHeight) return;
    lastToggleAt = now;
    enterFullscreenMode();
  };

  const isEditableEventTarget = (event) => {
    const target = event.composedPath?.()[0] || event.target;
    if (!target || target.nodeType !== 1) return false;
    if (target.isContentEditable) return true;
    return Boolean(
      target.closest?.(
        'input, textarea, select, [contenteditable], .cm-editor, ' +
          '[role="textbox"], [role="combobox"], [role="listbox"]'
      )
    );
  };

  window.addEventListener("lx:exit-presentation", () => {
    exitFullscreenMode();
  });

  window.addEventListener("lx:toggle-presentation", () => {
    togglePresentation();
  });

  window.addEventListener("lx:presentation-activity", () => {
    if (isPresenting) resetIdleResumeTimer();
  });

  const jumpTabLabels = {
    "context-size": "Optimized Context",
    "multi-pass": "Multi-pass",
    examples: "Playground",
  };

  const clearReportFilters = () => {
    for (const report of document.querySelectorAll(".lx-report")) {
      clearSpotlight(report);
      delete report.dataset.filterClass;
      setLinkedReportItem(report, null);
      for (const chip of report.querySelectorAll(
        ".lx-legend button.lx-legend-chip[data-class]"
      )) {
        chip.setAttribute("aria-pressed", "false");
      }
      for (const item of report.querySelectorAll(".lx-is-filtered-out")) {
        item.classList.remove("lx-is-filtered-out");
      }
    }
  };

  document.addEventListener("click", (event) => {
    const presentBtn = event.target?.closest?.("#lx-present-btn");
    if (presentBtn) {
      enterFullscreenMode();
      return;
    }
    const exitPresentBtn = event.target?.closest?.("#lx-exit-present-btn");
    if (exitPresentBtn) {
      exitFullscreenMode();
      return;
    }
    const resetBtn = event.target?.closest?.("#reset-preset");
    if (resetBtn) {
      if (!resetBtn.disabled) clearReportFilters();
      return;
    }
    const installCmd = event.target?.closest?.("code.lx-install-cmd");
    if (installCmd) {
      announceInstallSelection(installCmd);
      return;
    }
    const legendChip = event.target?.closest?.(
      ".lx-legend button.lx-legend-chip[data-class]"
    );
    if (legendChip) {
      const report = legendChip.closest(".lx-report");
      if (!report) return;
      const clickedClass = legendChip.dataset.class || "";
      const nextClass =
        report.dataset.filterClass === clickedClass ? "" : clickedClass;
      if (nextClass) {
        report.dataset.filterClass = nextClass;
      } else {
        delete report.dataset.filterClass;
      }
      for (const chip of report.querySelectorAll(
        ".lx-legend button.lx-legend-chip[data-class]"
      )) {
        chip.setAttribute(
          "aria-pressed",
          String(Boolean(nextClass && chip.dataset.class === nextClass))
        );
      }
      for (const item of report.querySelectorAll(
        "mark.lx-entity[data-class], .lx-card[data-class]"
      )) {
        item.classList.toggle(
          "lx-is-filtered-out",
          Boolean(nextClass && item.dataset.class !== nextClass)
        );
      }
      return;
    }
    const pillar = event.target?.closest?.("button.lx-pillar[data-jump-tab]");
    if (pillar) {
      const targetLabel = jumpTabLabels[pillar.dataset.jumpTab];
      const labTabs = document.getElementById("lab-tabs");
      if (!targetLabel || !labTabs) return;
      const tabs = labTabs.querySelectorAll(
        ':scope > .tab-wrapper > .tab-container [role="tab"]'
      );
      for (const tab of tabs) {
        if (tab.textContent?.trim() !== targetLabel) continue;
        if (tab.getAttribute("aria-selected") !== "true") {
          tab.click();
        }
        labTabs.scrollIntoView({ block: "start" });
        tab.focus({ preventScroll: true });
        break;
      }
      return;
    }
    const card = event.target.closest('.lx-card[data-grounded="true"]');
    if (card) {
      if (window.getSelection?.()?.toString()) return;
      activateReportCard(card);
      return;
    }
    const entityMark = event.target.closest(".lx-report .lx-entity");
    if (entityMark) {
      const report = entityMark.closest(".lx-report");
      const targetCard = report?.querySelector(
        `.lx-card[data-record-index="${entityMark.dataset.recordIndex}"]`
      );
      setLinkedReportItem(report, entityMark.dataset.recordIndex);
      positionTooltip(entityMark);
      targetCard?.scrollIntoView({ block: "nearest" });
    }
  });

  document.addEventListener("keydown", (event) => {
    if (
      !event.defaultPrevented &&
      !event.repeat &&
      !event.isComposing &&
      event.keyCode !== 229 &&
      !event.metaKey &&
      !event.ctrlKey &&
      !event.altKey &&
      event.key?.toLowerCase() === "f" &&
      !isEditableEventTarget(event)
    ) {
      const wasPresenting = isPresenting;
      togglePresentation();
      if (isPresenting !== wasPresenting) {
        event.preventDefault();
      }
      return;
    }
    if (isPresenting) {
      resetIdleResumeTimer();
      const api = getConceptApi();
      if (event.key === "Escape") {
        event.preventDefault();
        if (!api?.clearPin?.()) {
          exitFullscreenMode();
        }
        return;
      }
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const presentingInstall = event.target?.closest?.("code.lx-install-cmd");
      if (presentingInstall && (event.key === "Enter" || event.key === " ")) {
        event.preventDefault();
        if (!event.repeat) {
          announceInstallSelection(presentingInstall);
        }
        return;
      }
      if (event.key === "ArrowRight") {
        event.preventDefault();
        api?.step?.(1);
        return;
      }
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        api?.step?.(-1);
        return;
      }
      if (
        event.key === " " &&
        !event.target?.closest?.(
          'button, a, input, textarea, select, [role="button"]'
        )
      ) {
        event.preventDefault();
        api?.toggle?.();
        return;
      }
      return;
    }
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const installCmd = event.target?.closest?.("code.lx-install-cmd");
    if (installCmd && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      announceInstallSelection(installCmd);
      return;
    }
    const card = event.target.closest?.('.lx-card[data-grounded="true"]');
    if (card && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      activateReportCard(card);
      return;
    }
    const mark = event.target.closest?.(".lx-depth-mark");
    if (!mark) return;
    const reader = mark.closest(".lx-depth-reader");
    if (!reader) return;
    if (event.key === "ArrowRight" || event.key === "]") {
      event.preventDefault();
      const marks = matchingMarks(reader);
      const focusedIndex = marks.indexOf(mark);
      const current = focusedIndex >= 0 ? focusedIndex : readerState.get(reader);
      renderPosition(reader, current == null || current < 0 ? 0 : current + 1, true);
    } else if (event.key === "ArrowLeft" || event.key === "[") {
      event.preventDefault();
      const marks = matchingMarks(reader);
      const focusedIndex = marks.indexOf(mark);
      const current = focusedIndex >= 0 ? focusedIndex : readerState.get(reader);
      renderPosition(reader, current == null || current <= 0 ? 0 : current - 1, true);
    } else if (event.key === "Escape") {
      mark.blur();
    }
  });
})();
</script>
"""

try:
    _DEPTH_LAB: DepthLab | None = load_depth_lab(DEFAULT_DEPTH_ROOT)
    _DEPTH_ERROR: str | None = None
except (OSError, ValueError) as error:
    _DEPTH_LAB = None
    _DEPTH_ERROR = str(error)
    _LOGGER.warning("Depth Lab artifacts unavailable: %s", error)

try:
    _CHUNK_LAB: ChunkLab | None = load_chunk_lab(DEFAULT_CHUNK_ROOT)
    _CHUNK_ERROR: str | None = None
except (OSError, ValueError) as error:
    _CHUNK_LAB = None
    _CHUNK_ERROR = str(error)
    _LOGGER.warning("Chunk Lab artifacts unavailable: %s", error)

_CSS = """
/* The theme ships Montserrat without a font-display descriptor, so the browser
   defaults to `auto` and hides every heading until the two woff2 files land.
   Re-declare the same faces last so `swap` wins: the hero paints in the
   fallback stack immediately and upgrades to Montserrat when it arrives. */
@font-face {
  font-family: Montserrat;
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url("static/fonts/Montserrat/Montserrat-Regular.woff2") format("woff2");
}
@font-face {
  font-family: Montserrat;
  font-style: normal;
  font-weight: 700;
  font-display: swap;
  src: url("static/fonts/Montserrat/Montserrat-Bold.woff2") format("woff2");
}

:root,
html[data-theme="light"] {
  color-scheme: light;
  --lx-page-bg: #f4f7fc;
  --lx-ink: #141e30;
  --lx-muted: #475569;
  --lx-line: #d0dbe9;
  --lx-blue: #0b57d0;
  --lx-purple: #5b37e6;
  --lx-surface: #ffffff;
  --lx-surface-soft: #f8fafd;
  --lx-surface-raised: #f1f5fb;
  --lx-doc-bg: #ffffff;
  --lx-doc-border: #cbd7e8;
  --lx-reader-bg: #ffffff;
  --lx-hero-border: #c5d6ee;
  --lx-hero-glow-a: rgba(91, 55, 230, .11);
  --lx-hero-glow-b: rgba(11, 87, 208, .12);
  --lx-link-border: #b8cae3;
  --lx-link-surface: #ffffff;
  --lx-link-hover: #e8f0fe;
  --lx-primary: #0b57d0;
  --lx-primary-hover: #0842a0;
  --lx-tab-active-bg: #0b57d0;
  --lx-tab-active-ink: #ffffff;
  --lx-focus-ring: #0b57d0;
  --lx-target-ring: #b45309;
  --lx-shadow: 0 14px 36px rgba(15, 23, 42, .08);
  --lx-grounded-bg: #e6f4ea;
  --lx-grounded-ink: #137333;
  --lx-ungrounded-bg: #fce8e6;
  --lx-ungrounded-ink: #b3261e;
  --lx-tone-0-bg: rgba(29, 78, 216, .12);
  --lx-tone-0-accent: #1d4ed8;
  --lx-tone-1-bg: rgba(109, 40, 217, .12);
  --lx-tone-1-accent: #6d28d9;
  --lx-tone-2-bg: rgba(21, 128, 61, .13);
  --lx-tone-2-accent: #15803d;
  --lx-tone-3-bg: rgba(180, 83, 9, .14);
  --lx-tone-3-accent: #b45309;
  --lx-tone-4-bg: rgba(190, 18, 60, .12);
  --lx-tone-4-accent: #be123c;
  --lx-tone-5-bg: rgba(14, 116, 144, .12);
  --lx-tone-5-accent: #0e7490;
  --lx-bar-fill: rgba(11, 87, 208, .09);
  --lx-bar-fill-selected: rgba(91, 55, 230, .13);
  --lx-conf-bg: #ede9fe;
  --lx-conf-border: #c4b5fd;
  --lx-conf-ink: #4c1d95;
  --lx-share-bg: #eef2ff;
  --lx-share-border: #a5b4fc;
  --lx-share-ink: #312e81;
  --lx-share-hover: #e0e7ff;
  --lx-switch-bg: #e8eef8;
  --lx-switch-active-bg: #0b57d0;
  --lx-switch-active-border: #0b57d0;
  --lx-switch-active-ink: #ffffff;
  --lx-running-halo: rgba(11, 87, 208, .20);
  --lx-cm-selection: rgba(11, 87, 208, .22);
  --lx-json-key: #1d4ed8;
  --lx-json-string: #15803d;
  --lx-json-number: #b45309;
  --lx-json-punct: #475569;
  --lx-json-bracket: #5b37e6;
  --lx-stage-canvas: #eef3fc;
  --lx-stage-glow-a: rgba(91, 55, 230, .12);
  --lx-stage-glow-b: rgba(11, 87, 208, .13);
  --lx-stage-card-border: rgba(180, 198, 226, .85);
  --lx-stage-card-shadow: 0 22px 60px rgba(15, 23, 42, .10);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --lx-page-bg: #0b1020;
    --lx-ink: #eef3ff;
    --lx-muted: #aebbd0;
    --lx-line: #303b50;
    --lx-blue: #8ab4f8;
    --lx-purple: #b5a4ff;
    --lx-surface: #151c2b;
    --lx-surface-soft: #111827;
    --lx-surface-raised: #1b2435;
    --lx-doc-bg: #111827;
    --lx-doc-border: #36445e;
    --lx-reader-bg: #0e1524;
    --lx-hero-border: #354361;
    --lx-hero-glow-a: rgba(139, 114, 255, .20);
    --lx-hero-glow-b: rgba(66, 133, 244, .18);
    --lx-link-border: #455673;
    --lx-link-surface: rgba(17, 24, 39, .64);
    --lx-link-hover: #1b2a44;
    --lx-primary: #0b57d0;
    --lx-primary-hover: #1d4ed8;
    --lx-tab-active-bg: #8ab4f8;
    --lx-tab-active-ink: #0f172a;
    --lx-focus-ring: #8ab4f8;
    --lx-target-ring: #f9ab00;
    --lx-shadow: 0 18px 48px rgba(0, 0, 0, .26);
    --lx-grounded-bg: #173524;
    --lx-grounded-ink: #81c995;
    --lx-ungrounded-bg: #442320;
    --lx-ungrounded-ink: #f2aaa3;
    --lx-tone-0-bg: rgba(96, 165, 250, .14);
    --lx-tone-0-accent: #60a5fa;
    --lx-tone-1-bg: rgba(167, 139, 250, .14);
    --lx-tone-1-accent: #a78bfa;
    --lx-tone-2-bg: rgba(74, 222, 128, .14);
    --lx-tone-2-accent: #4ade80;
    --lx-tone-3-bg: rgba(251, 191, 36, .15);
    --lx-tone-3-accent: #fbbf24;
    --lx-tone-4-bg: rgba(251, 113, 133, .14);
    --lx-tone-4-accent: #fb7185;
    --lx-tone-5-bg: rgba(34, 211, 238, .14);
    --lx-tone-5-accent: #22d3ee;
    --lx-bar-fill: rgba(138, 180, 248, .12);
    --lx-bar-fill-selected: rgba(181, 164, 255, .16);
    --lx-conf-bg: rgba(181, 164, 255, .14);
    --lx-conf-border: rgba(181, 164, 255, .38);
    --lx-conf-ink: #d4cbff;
    --lx-share-bg: rgba(139, 114, 255, .16);
    --lx-share-border: rgba(181, 164, 255, .45);
    --lx-share-ink: #ddd6fe;
    --lx-share-hover: rgba(139, 114, 255, .26);
    --lx-switch-bg: #0b1020;
    --lx-switch-active-bg: #1d4ed8;
    --lx-switch-active-border: #60a5fa;
    --lx-switch-active-ink: #ffffff;
    --lx-running-halo: rgba(138, 180, 248, .22);
    --lx-cm-selection: rgba(138, 180, 248, .32);
    --lx-json-key: #93c5fd;
    --lx-json-string: #86efac;
    --lx-json-number: #fcd34d;
    --lx-json-punct: #94a3b8;
    --lx-json-bracket: #c4b5fd;
    --lx-stage-canvas: #070c18;
    --lx-stage-glow-a: rgba(139, 114, 255, .20);
    --lx-stage-glow-b: rgba(59, 130, 246, .20);
    --lx-stage-card-border: rgba(96, 130, 196, .28);
    --lx-stage-card-shadow: 0 24px 68px rgba(0, 0, 0, .55);
  }
}
html[data-theme="dark"] {
  color-scheme: dark;
  --lx-page-bg: #0b1020;
  --lx-ink: #eef3ff;
  --lx-muted: #aebbd0;
  --lx-line: #303b50;
  --lx-blue: #8ab4f8;
  --lx-purple: #b5a4ff;
  --lx-surface: #151c2b;
  --lx-surface-soft: #111827;
  --lx-surface-raised: #1b2435;
  --lx-doc-bg: #111827;
  --lx-doc-border: #36445e;
  --lx-reader-bg: #0e1524;
  --lx-hero-border: #354361;
  --lx-hero-glow-a: rgba(139, 114, 255, .20);
  --lx-hero-glow-b: rgba(66, 133, 244, .18);
  --lx-link-border: #455673;
  --lx-link-surface: rgba(17, 24, 39, .64);
  --lx-link-hover: #1b2a44;
  --lx-primary: #0b57d0;
  --lx-primary-hover: #1d4ed8;
  --lx-tab-active-bg: #8ab4f8;
  --lx-tab-active-ink: #0f172a;
  --lx-focus-ring: #8ab4f8;
  --lx-target-ring: #f9ab00;
  --lx-shadow: 0 18px 48px rgba(0, 0, 0, .26);
  --lx-grounded-bg: #173524;
  --lx-grounded-ink: #81c995;
  --lx-ungrounded-bg: #442320;
  --lx-ungrounded-ink: #f2aaa3;
  --lx-tone-0-bg: rgba(96, 165, 250, .14);
  --lx-tone-0-accent: #60a5fa;
  --lx-tone-1-bg: rgba(167, 139, 250, .14);
  --lx-tone-1-accent: #a78bfa;
  --lx-tone-2-bg: rgba(74, 222, 128, .14);
  --lx-tone-2-accent: #4ade80;
  --lx-tone-3-bg: rgba(251, 191, 36, .15);
  --lx-tone-3-accent: #fbbf24;
  --lx-tone-4-bg: rgba(251, 113, 133, .14);
  --lx-tone-4-accent: #fb7185;
  --lx-tone-5-bg: rgba(34, 211, 238, .14);
  --lx-tone-5-accent: #22d3ee;
  --lx-bar-fill: rgba(138, 180, 248, .12);
  --lx-bar-fill-selected: rgba(181, 164, 255, .16);
  --lx-conf-bg: rgba(181, 164, 255, .14);
  --lx-conf-border: rgba(181, 164, 255, .38);
  --lx-conf-ink: #d4cbff;
  --lx-share-bg: rgba(139, 114, 255, .16);
  --lx-share-border: rgba(181, 164, 255, .45);
  --lx-share-ink: #ddd6fe;
  --lx-share-hover: rgba(139, 114, 255, .26);
  --lx-switch-bg: #0b1020;
  --lx-switch-active-bg: #1d4ed8;
  --lx-switch-active-border: #60a5fa;
  --lx-switch-active-ink: #ffffff;
  --lx-running-halo: rgba(138, 180, 248, .22);
  --lx-cm-selection: rgba(138, 180, 248, .32);
  --lx-json-key: #93c5fd;
  --lx-json-string: #86efac;
  --lx-json-number: #fcd34d;
  --lx-json-punct: #94a3b8;
  --lx-json-bracket: #c4b5fd;
  --lx-stage-canvas: #070c18;
  --lx-stage-glow-a: rgba(139, 114, 255, .20);
  --lx-stage-glow-b: rgba(59, 130, 246, .20);
  --lx-stage-card-border: rgba(96, 130, 196, .28);
  --lx-stage-card-shadow: 0 24px 68px rgba(0, 0, 0, .55);
}
html,
body {
  background: var(--lx-page-bg);
}
.gradio-container {
  max-width: 1440px !important;
  overflow-x: clip !important;
  overflow-y: visible !important;
  padding-top: 46px !important;
}
.lx-hero {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 24px;
  padding: 22px 26px;
  border: 1px solid var(--lx-hero-border);
  border-radius: 20px;
  background:
    radial-gradient(circle at 94% 8%, var(--lx-hero-glow-a), transparent 24rem),
    radial-gradient(circle at 4% 0%, var(--lx-hero-glow-b), transparent 26rem),
    var(--lx-surface-soft);
  color: var(--lx-ink);
  box-shadow: var(--lx-shadow);
}
.lx-hero-copy {
  min-width: 0;
}
.lx-hero-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 14px;
  margin-bottom: 8px;
}
.lx-eyebrow-group {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 10px;
  min-width: 0;
}
.lx-eyebrow {
  margin: 0 0 6px;
  color: var(--lx-blue);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: .12em;
  text-transform: uppercase;
}
.lx-hero .lx-eyebrow-group p.lx-eyebrow {
  margin: 0;
}
.lx-hero a.lx-conference-badge,
.lx-hero a.lx-conference-badge:link,
.lx-hero a.lx-conference-badge:visited {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 9px;
  border: 1px solid var(--lx-conf-border);
  border-radius: 999px;
  background: var(--lx-conf-bg);
  color: var(--lx-conf-ink) !important;
  font-size: 11px;
  font-weight: 800;
  letter-spacing: .06em;
  line-height: 1.25;
  text-decoration: none !important;
  text-transform: uppercase;
  white-space: nowrap;
  transition:
    background-color .15s ease,
    border-color .15s ease,
    transform .15s ease;
}
.lx-hero a.lx-conference-badge:hover {
  border-color: var(--lx-purple);
  background: var(--lx-share-hover);
  color: var(--lx-conf-ink) !important;
  transform: translateY(-1px);
}
.lx-hero a.lx-conference-badge:active {
  border-color: var(--lx-purple);
  background: var(--lx-share-hover);
  color: var(--lx-conf-ink) !important;
  transform: translateY(0);
}
.lx-hero a.lx-conference-badge:focus-visible {
  border-color: var(--lx-purple);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
  color: var(--lx-conf-ink) !important;
}
.lx-hero a.lx-conference-badge span {
  color: inherit !important;
}
.lx-theme-switch {
  display: inline-flex;
  flex: 0 0 auto;
  align-items: center;
  gap: 3px;
  padding: 3px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-switch-bg);
}
.lx-theme-switch button.lx-theme-btn {
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  min-height: 36px;
  padding: 0 11px;
  border: 1px solid transparent;
  border-radius: 999px;
  background: transparent;
  color: var(--lx-muted);
  font: inherit;
  font-size: 12px;
  font-weight: 700;
  line-height: 1;
  cursor: pointer;
  transition:
    background-color .15s ease,
    border-color .15s ease,
    color .15s ease,
    box-shadow .15s ease;
}
.lx-theme-switch button.lx-theme-btn :is(span, svg, svg *) {
  color: inherit;
}
.lx-theme-switch button.lx-theme-btn:hover {
  color: var(--lx-ink);
}
.lx-theme-switch button.lx-theme-btn:focus-visible {
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
  color: var(--lx-ink);
}
.lx-theme-switch button.lx-theme-btn[aria-pressed="true"],
.lx-theme-switch button.lx-theme-btn[aria-pressed="true"]:hover {
  border-color: var(--lx-switch-active-border);
  background: var(--lx-switch-active-bg);
  color: var(--lx-switch-active-ink);
  box-shadow: 0 2px 8px rgba(11, 87, 208, .22);
}
html[data-theme="light"] .gradio-container.gradio-container .lx-theme-switch button.lx-theme-btn[data-theme-choice="light"],
html[data-theme="dark"] .gradio-container.gradio-container .lx-theme-switch button.lx-theme-btn[data-theme-choice="dark"] {
  border-color: var(--lx-switch-active-border);
  background: var(--lx-switch-active-bg);
  color: var(--lx-switch-active-ink);
  box-shadow: 0 2px 8px rgba(11, 87, 208, .22);
}
.lx-hero h1 {
  margin: 0;
  font-size: clamp(2.2rem, 4vw, 3.35rem);
  letter-spacing: -.035em;
  line-height: 1;
}
.lx-hero h1 span {
  background-image: linear-gradient(
    120deg,
    var(--lx-blue) 5%,
    var(--lx-purple) 82%
  );
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  color: transparent;
}
.lx-concept-overview {
  width: min(100%, 930px);
  margin: 16px auto 0;
  padding: 20px 24px 22px;
  border: 1px solid var(--lx-line);
  border-radius: 20px;
  background: var(--lx-surface-soft);
  color: var(--lx-ink);
  box-shadow: var(--lx-shadow);
}
.lx-concept-head {
  width: min(100%, 880px);
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
}
/* Doubled for the same reason as the legend chips: this renders as an h2, and
   the theme's `.gradio-container-<version> h2` outranks a single class, so
   without the bump the label inherits its size and weight instead of holding
   the 11px/800 eyebrow treatment. */
.lx-concept-heading.lx-concept-heading {
  width: auto;
  margin: 0;
  color: var(--lx-blue);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: .12em;
  text-transform: uppercase;
}
.lx-concept-tools {
  position: relative;
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}
.lx-install-wrap {
  position: relative;
  display: inline-flex;
  align-items: center;
}
.lx-concept-overview .lx-booth-footer code.lx-install-cmd,
.lx-concept-overview .lx-concept-head code.lx-install-cmd {
  display: inline-flex;
  align-items: center;
  padding: 5px 11px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-surface);
  color: var(--lx-ink);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  font-weight: 650;
  line-height: 1.25;
  user-select: all;
  cursor: pointer;
  transition: border-color .15s ease;
}
.lx-concept-overview .lx-booth-footer code.lx-install-cmd:hover,
.lx-concept-overview .lx-concept-head code.lx-install-cmd:hover {
  border-color: var(--lx-blue);
}
.lx-concept-overview .lx-booth-footer code.lx-install-cmd:focus-visible,
.lx-concept-overview .lx-concept-head code.lx-install-cmd:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-concept-overview .lx-concept-tools span.lx-install-feedback {
  position: absolute;
  top: calc(100% + 4px);
  right: 0;
  z-index: 4;
  padding: 2px 8px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-surface);
  box-shadow: 0 4px 12px rgba(15, 23, 42, .10);
  color: var(--lx-blue);
  font-size: 11px;
  font-weight: 700;
  line-height: 1.2;
  white-space: nowrap;
  pointer-events: none;
}
.lx-concept-overview .lx-concept-tools span.lx-install-feedback:empty {
  opacity: 0;
}
.lx-nowrap {
  white-space: nowrap;
}
.lx-concept-overview .lx-concept-tools button.lx-present-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 11px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-surface);
  color: var(--lx-ink);
  font: inherit;
  font-size: 12px;
  font-weight: 700;
  line-height: 1.25;
  cursor: pointer;
  transition: border-color .15s ease, background-color .15s ease, color .15s ease;
}
.lx-concept-overview .lx-concept-tools button.lx-present-btn :is(span, svg, svg *) {
  color: inherit !important;
}
.lx-concept-overview .lx-concept-tools button.lx-present-btn:hover {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
  color: var(--lx-blue);
}
.lx-concept-overview .lx-concept-tools button.lx-present-btn:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-booth-bar,
.lx-booth-footer {
  display: none;
}
.lx-concept-overview.lx-is-fullscreen {
  position: fixed;
  inset: 0;
  z-index: 9999;
  width: auto;
  height: 100dvh;
  max-width: none;
  margin: 0;
  padding: 0;
  border: 0;
  border-radius: 0;
  background-color: var(--lx-stage-canvas);
  background-image:
    radial-gradient(
      720px circle at 12% 0%,
      var(--lx-stage-glow-b),
      transparent 56%
    ),
    radial-gradient(
      640px circle at 88% 100%,
      var(--lx-stage-glow-a),
      transparent 54%
    );
  box-shadow: none;
  display: grid;
  grid-template-rows: auto minmax(0, 1fr) auto;
}
.lx-concept-overview.lx-is-fullscreen:focus {
  outline: none;
}
.lx-concept-overview.lx-is-fullscreen .lx-concept-head,
.lx-concept-overview.lx-is-fullscreen .lx-summary-strip {
  display: none;
}
.lx-concept-overview.lx-is-fullscreen .lx-booth-bar {
  grid-row: 1;
  position: relative;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 28px;
  border-bottom: 0;
  background-color: var(--lx-surface);
  background-image: linear-gradient(90deg, var(--lx-blue), var(--lx-purple));
  background-repeat: no-repeat;
  background-position: bottom;
  background-size: 100% 2px;
}
.lx-booth-brand {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px 14px;
}
.lx-concept-overview .lx-booth-bar span.lx-booth-wordmark {
  display: inline;
  padding: 0 .04em .08em;
  background-image: linear-gradient(
    120deg,
    var(--lx-blue) 5%,
    var(--lx-purple) 82%
  );
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  color: transparent;
  font-size: clamp(28px, 2.8vw, 44px);
  font-weight: 850;
  letter-spacing: -.035em;
  line-height: 1.08;
}
.lx-concept-overview .lx-booth-bar span.lx-booth-badge {
  display: inline-flex;
  align-items: center;
  padding: 5px 12px;
  border: 1px solid var(--lx-conf-border);
  border-radius: 999px;
  background: var(--lx-conf-bg);
  color: var(--lx-conf-ink);
  font-size: 12.5px;
  font-weight: 800;
  letter-spacing: .06em;
  text-transform: uppercase;
}
.lx-booth-actions {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}
.lx-concept-overview .lx-booth-bar .lx-theme-switch {
  position: static;
  margin: 0;
}
.lx-concept-overview .lx-booth-bar button.lx-exit-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 40px;
  padding: 8px 16px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-surface-raised);
  color: var(--lx-ink);
  font: inherit;
  font-size: 13.5px;
  font-weight: 750;
  line-height: 1.2;
  cursor: pointer;
  transition: border-color .15s ease, background-color .15s ease, color .15s ease;
}
.lx-concept-overview .lx-booth-bar button.lx-exit-btn :is(span, svg, svg *) {
  color: inherit !important;
}
.lx-concept-overview .lx-booth-bar button.lx-exit-btn:hover {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
  color: var(--lx-blue);
}
.lx-concept-overview .lx-booth-bar button.lx-exit-btn:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-concept-overview.lx-is-fullscreen .lx-concept-shell {
  grid-row: 2;
  box-sizing: border-box;
  width: auto;
  height: auto;
  aspect-ratio: auto;
  max-width: none;
  max-height: none;
  min-height: 0;
  overflow: hidden;
  margin: 14px 28px;
  padding: 10px 18px;
  border: 1px solid var(--lx-stage-card-border);
  border-radius: 22px;
  background-color: var(--lx-surface);
  box-shadow: var(--lx-stage-card-shadow);
}
.lx-concept-overview.lx-is-fullscreen .lx-concept-frame {
  display: block;
  width: 100%;
  height: 100%;
  aspect-ratio: auto;
}
.lx-concept-overview.lx-is-fullscreen .lx-booth-footer {
  grid-row: 3;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  padding: 14px 28px;
  border-top: 1px solid var(--lx-line);
  background: var(--lx-surface);
}
.lx-booth-meta {
  display: grid;
  min-width: 0;
  gap: 10px;
}
.lx-concept-overview .lx-booth-footer p.lx-booth-tagline {
  margin: 0;
  color: var(--lx-ink);
  font-size: clamp(18px, 1.6vw, 26px);
  font-weight: 800;
  letter-spacing: -.015em;
  line-height: 1.25;
}
.lx-booth-pills {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 10px;
}
.lx-concept-overview .lx-booth-footer a.lx-booth-github:link,
.lx-concept-overview .lx-booth-footer a.lx-booth-github:visited {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  min-height: 42px;
  padding: 8px 14px 8px 16px;
  border: 1px solid var(--lx-primary);
  border-radius: 999px;
  background: var(--lx-primary);
  color: #ffffff !important;
  font-size: clamp(14px, 1.1vw, 17px);
  font-weight: 750;
  line-height: 1.2;
  text-decoration: none !important;
  white-space: nowrap;
  transition: border-color .15s ease, background-color .15s ease;
}
.lx-concept-overview .lx-booth-footer a.lx-booth-github :is(span, svg, svg *) {
  color: inherit !important;
}
.lx-concept-overview .lx-booth-footer a.lx-booth-github:hover {
  border-color: var(--lx-primary-hover);
  background: var(--lx-primary-hover);
  color: #ffffff !important;
  text-decoration: none !important;
}
.lx-concept-overview .lx-booth-footer a.lx-booth-github:active {
  border-color: var(--lx-primary-hover);
  background: var(--lx-primary-hover);
  color: #ffffff !important;
  text-decoration: none !important;
}
.lx-concept-overview .lx-booth-footer a.lx-booth-github:focus-visible {
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
  text-decoration: none !important;
}
.lx-concept-overview .lx-booth-footer a.lx-booth-github span.lx-booth-star-count {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 9px;
  border-radius: 999px;
  background: rgba(255, 255, 255, .18);
  color: inherit;
  font-size: .88em;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.lx-concept-overview .lx-booth-footer a.lx-booth-github span.lx-booth-star-count[hidden] {
  display: none;
}
.lx-concept-overview .lx-booth-footer code.lx-install-cmd {
  min-height: 42px;
  padding: 8px 15px;
  font-size: clamp(14px, 1.1vw, 17px);
  white-space: nowrap;
}
.lx-concept-overview .lx-booth-footer span.lx-install-feedback {
  position: static;
  margin-left: 8px;
  color: var(--lx-blue);
  font-size: 12.5px;
  font-weight: 700;
  line-height: 1.2;
  white-space: nowrap;
  pointer-events: none;
}
.lx-concept-overview .lx-booth-footer span.lx-install-feedback:empty {
  margin-left: 0;
}
.lx-concept-overview .lx-booth-footer p.lx-booth-keys {
  margin: 0;
  color: var(--lx-muted);
  font-size: 13px;
  line-height: 1.4;
}
.lx-concept-overview .lx-booth-footer p.lx-booth-keys span {
  display: inline-block;
  padding: 1px 6px;
  border: 1px solid var(--lx-line);
  border-radius: 5px;
  background: var(--lx-surface-soft);
  color: var(--lx-ink);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11.5px;
  font-weight: 700;
}
.lx-booth-qr {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 14px;
  padding: 8px 16px 8px 8px;
  border: 1px solid var(--lx-line);
  border-radius: 14px;
  background: var(--lx-surface-raised);
}
.lx-booth-qr[hidden] {
  display: none;
}
.lx-booth-qr-frame {
  display: grid;
  place-items: center;
  padding: 6px;
  border-radius: 10px;
  background: #ffffff;
}
.lx-booth-qr-frame img {
  display: block;
  width: clamp(120px, 18vh, 220px);
  height: clamp(120px, 18vh, 220px);
  image-rendering: pixelated;
}
.lx-booth-qr-copy {
  display: grid;
  gap: 4px;
}
.lx-concept-overview .lx-booth-qr-copy strong {
  color: var(--lx-ink);
  font-size: clamp(15px, 1.3vw, 19px);
  font-weight: 850;
}
.lx-concept-overview .lx-booth-qr-copy span {
  color: var(--lx-blue);
  font-size: clamp(13px, 1.1vw, 15.5px);
  font-weight: 750;
}
@media (max-width: 1000px) {
  .lx-concept-overview .lx-booth-footer p.lx-booth-keys {
    display: none;
  }
}
.lx-concept-shell {
  width: min(100%, 880px);
  margin: 14px auto 0;
  overflow: hidden;
  border: 1px solid var(--lx-line);
  border-radius: 16px;
  background: var(--lx-surface-soft);
  box-shadow: 0 10px 28px rgba(22, 37, 63, .10);
}
.lx-summary-strip {
  width: min(100%, 880px);
  margin: 14px auto 0;
}
.lx-concept-overview .lx-summary-strip p.lx-summary-lead {
  margin: 0;
  color: var(--lx-muted);
  font-size: 14px;
  line-height: 1.5;
}
.lx-concept-overview .lx-summary-strip p.lx-summary-lead strong {
  color: var(--lx-ink);
}
.lx-pillars {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-top: 12px;
}
.lx-pillars button.lx-pillar {
  display: grid;
  align-content: start;
  gap: 4px;
  min-width: 0;
  padding: 12px 14px;
  border: 1px solid var(--lx-line);
  border-radius: 13px;
  background: var(--lx-surface);
  color: var(--lx-ink);
  font: inherit;
  text-align: left;
  cursor: pointer;
  transition:
    border-color .15s ease,
    background-color .15s ease,
    transform .15s ease;
}
@media (hover: hover) and (pointer: fine) {
  .lx-pillars button.lx-pillar:hover {
    border-color: var(--lx-blue);
    background: var(--lx-link-hover);
    transform: translateY(-1px);
  }
}
.lx-pillars button.lx-pillar:active {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
  transform: translateY(0);
}
.lx-pillars button.lx-pillar:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-pillars button.lx-pillar span.lx-pillar-title {
  color: var(--lx-ink);
  font-size: 13px;
  font-weight: 800;
  line-height: 1.3;
}
.lx-pillars button.lx-pillar span.lx-pillar-body {
  color: var(--lx-muted);
  font-size: 12px;
  line-height: 1.45;
}
.lx-pillars button.lx-pillar span.lx-pillar-cta {
  margin-top: 4px;
  color: var(--lx-blue);
  font-size: 11.5px;
  font-weight: 750;
}
.lx-pillars button.lx-pillar span.lx-pillar-cta span {
  color: inherit;
}
.lx-concept-frame {
  display: block;
  width: 100%;
  height: auto;
  aspect-ratio: 880 / 332;
  border: 0;
  background: transparent;
  color-scheme: light dark;
}
.lx-hero p:not(.lx-eyebrow) {
  max-width: 850px;
  margin: 10px 0 0;
  color: var(--lx-muted);
  font-size: 16px;
  line-height: 1.5;
}
.lx-links {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.lx-links a,
.lx-links a:link,
.lx-links a:visited {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  min-height: 44px;
  padding: 7px 13px;
  border: 1px solid var(--lx-link-border);
  border-radius: 999px;
  color: var(--lx-blue) !important;
  background: var(--lx-link-surface);
  font-size: 13px;
  font-weight: 750;
  text-decoration: none !important;
  transition:
    background-color .15s ease,
    border-color .15s ease,
    box-shadow .15s ease,
    transform .15s ease;
}
.lx-links a:hover {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
  box-shadow: 0 5px 18px rgba(11, 87, 208, .14);
  transform: translateY(-1px);
}
.lx-links a:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-links a:active {
  background: var(--lx-link-hover);
  box-shadow: none;
  transform: translateY(0);
}
.lx-links a.lx-link-primary,
.lx-links a.lx-link-primary:link,
.lx-links a.lx-link-primary:visited,
.lx-links a.lx-link-primary:hover,
.lx-links a.lx-link-primary:focus-visible,
.lx-links a.lx-link-primary:active {
  border-color: var(--lx-primary);
  background: var(--lx-primary);
  color: #fff !important;
}
.lx-links a.lx-link-primary:hover,
.lx-links a.lx-link-primary:active {
  border-color: var(--lx-primary-hover);
  background: var(--lx-primary-hover);
}
.lx-links a.lx-link-primary span,
.lx-links a.lx-link-primary :is(svg, svg *) {
  color: inherit !important;
}
.lx-links a.lx-star,
.lx-links a.lx-star:link,
.lx-links a.lx-star:visited {
  gap: 8px;
  padding-right: 8px;
}
.lx-github-label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.lx-github-arrow {
  font-size: 11px;
  opacity: .8;
}
.lx-star-count:not([hidden]) {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  min-height: 24px;
  padding: 4px 8px;
  border: 1px solid rgba(255, 255, 255, .32);
  border-radius: 999px;
  background: rgba(255, 255, 255, .14);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  line-height: 1;
  animation: lx-star-reveal .24s ease-out both;
}
.lx-star-symbol {
  font-size: 11px;
  line-height: 1;
}
@keyframes lx-star-reveal {
  from { opacity: 0; transform: translateX(-3px); }
  to { opacity: 1; transform: translateX(0); }
}
.lx-demo-qr {
  display: grid;
  width: 200px;
  flex: 0 0 auto;
  justify-items: center;
  gap: 6px;
  padding: 12px;
  border: 1px solid #cbd5e1;
  border-radius: 16px;
  background: #ffffff;
  box-shadow: 0 12px 30px rgba(15, 23, 42, .13);
  color: #172033;
  text-align: center;
}
.lx-demo-qr img {
  display: block;
  width: 132px;
  height: 132px;
  image-rendering: pixelated;
}
.lx-demo-qr strong {
  color: #172033 !important;
  font-size: 12px;
}
.lx-demo-qr span {
  max-width: 178px;
  overflow: hidden;
  color: #334155 !important;
  font-size: 11px;
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.lx-links a.lx-share-x,
.lx-links a.lx-share-x:link,
.lx-links a.lx-share-x:visited {
  gap: 7px;
  border-color: var(--lx-share-border);
  background: var(--lx-share-bg);
  color: var(--lx-share-ink) !important;
}
.lx-links a.lx-share-x:hover,
.lx-links a.lx-share-x:active {
  border-color: var(--lx-purple);
  background: var(--lx-share-hover);
  color: var(--lx-share-ink) !important;
}
.lx-links a.lx-share-x:focus-visible {
  border-color: var(--lx-purple);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
  color: var(--lx-share-ink) !important;
}
.lx-links a.lx-share-x span,
.lx-links a.lx-share-x :is(svg, svg *) {
  color: inherit !important;
}
.lx-share-icon {
  flex: 0 0 auto;
}
#lab-tabs {
  margin-top: 22px;
}
#lab-tabs > .tab-wrapper > .tab-container {
  display: flex;
  min-height: 74px;
  align-items: stretch;
  gap: 10px;
  padding: 8px;
  overflow: visible;
  border: 1px solid var(--lx-line);
  border-radius: 18px;
  background: var(--lx-surface-soft);
  box-shadow: 0 10px 30px rgba(27, 45, 78, .05);
}
#lab-tabs > .tab-wrapper > .tab-container [role="tab"] {
  flex: 1 1 0;
  min-width: 0;
  min-height: 58px;
  padding: 11px 16px;
  border: 1px solid var(--lx-line);
  border-radius: 13px;
  color: var(--lx-ink);
  background: var(--lx-surface);
  box-shadow: 0 5px 14px rgba(27, 45, 78, .05);
  font-size: 15px;
  font-weight: 760;
  line-height: 1.25;
  text-align: center;
  white-space: normal;
  transition:
    border-color .15s ease,
    box-shadow .15s ease,
    transform .15s ease;
}
#lab-tabs > .tab-wrapper > .tab-container [role="tab"]:hover {
  border-color: var(--lx-blue);
  box-shadow: 0 9px 20px rgba(11, 87, 208, .12);
  transform: translateY(-1px);
}
#lab-tabs > .tab-wrapper > .tab-container [role="tab"]:focus-visible,
#pass-tabs > .tab-wrapper > .tab-container [role="tab"]:focus-visible,
#chunk-tabs > .tab-wrapper > .tab-container [role="tab"]:focus-visible {
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
#lab-tabs > .tab-wrapper > .tab-container [role="tab"][aria-selected="true"] {
  color: #fff !important;
  border-color: transparent;
  background: linear-gradient(120deg, #0b57d0, #5b37e6);
  box-shadow: 0 7px 18px rgba(52, 84, 209, .22);
}
#lab-tabs > .tabitem {
  padding-top: 8px;
}
#pass-tabs > .tab-wrapper > .tab-container,
#chunk-tabs > .tab-wrapper > .tab-container {
  display: inline-flex;
  max-width: 100%;
  gap: 5px;
  margin: 0 0 12px;
  padding: 5px;
  overflow-x: auto;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-surface-soft);
}
#pass-tabs > .tab-wrapper > .tab-container [role="tab"],
#chunk-tabs > .tab-wrapper > .tab-container [role="tab"] {
  min-height: 38px;
  padding: 7px 14px;
  border: 0;
  border-radius: 999px;
  color: var(--lx-muted);
  background: transparent;
  font-size: 12px;
  font-weight: 760;
  white-space: nowrap;
}
#lab-tabs > .tab-wrapper > .tab-container [role="tab"]::after,
#pass-tabs > .tab-wrapper > .tab-container [role="tab"]::after,
#chunk-tabs > .tab-wrapper > .tab-container [role="tab"]::after {
  display: none !important;
  content: none !important;
}
#pass-tabs > .tab-wrapper > .tab-container [role="tab"][aria-selected="true"],
#chunk-tabs > .tab-wrapper > .tab-container [role="tab"][aria-selected="true"] {
  color: var(--lx-tab-active-ink) !important;
  background: var(--lx-tab-active-bg);
}
.lx-depth-control-label {
  margin: 0 0 7px 3px;
  color: var(--lx-muted);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: .08em;
  text-transform: uppercase;
}
#task-picker {
  margin-bottom: 12px;
  padding: 13px 15px 10px;
  border: 1px solid var(--lx-line);
  border-radius: 15px;
  background: var(--lx-surface);
  box-shadow: 0 8px 26px rgba(27, 45, 78, .05);
}
#task-picker label {
  font-weight: 650;
}
.lx-workspace {
  gap: 16px;
}
.lx-inputs,
.lx-results {
  min-width: 0;
}
.lx-status {
  margin-bottom: 2px;
  padding: 11px 14px;
  border: 1px solid var(--lx-line);
  border-radius: 13px;
  background: var(--lx-surface-soft);
}
.lx-status p {
  margin: 0;
  color: var(--lx-muted);
  font-size: 13px;
}
.lx-status strong {
  color: var(--lx-ink);
}
.lx-status .lx-running-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  margin-right: 7px;
  border-radius: 50%;
  background: var(--lx-blue);
  box-shadow: 0 0 0 3px var(--lx-running-halo);
  vertical-align: 1px;
  animation: lx-running-pulse 1.2s ease-in-out infinite;
}
@keyframes lx-running-pulse {
  0%, 100% { opacity: .45; transform: scale(.86); }
  50% { opacity: 1; transform: scale(1.08); }
}
.block.lx-status .lx-status {
  margin: 0;
  padding: 0;
  border: 0;
  background: transparent;
}
.lx-report {
  padding: 18px;
  border: 1px solid var(--lx-line);
  border-radius: 18px;
  background: var(--lx-surface);
  box-shadow: var(--lx-shadow);
  color: var(--lx-ink);
}
.lx-report-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 18px;
  margin-bottom: 13px;
}
.lx-report-head h2 {
  margin: 1px 0 0;
  color: var(--lx-ink);
  font-size: 20px;
  letter-spacing: -.02em;
}
.lx-report-eyebrow {
  margin: 0;
  color: var(--lx-blue);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .11em;
  text-transform: uppercase;
}
.lx-report-metrics {
  display: grid;
  grid-template-columns: auto auto;
  align-items: baseline;
  column-gap: 6px;
  color: var(--lx-muted);
  font-size: 11px;
  white-space: nowrap;
}
.lx-report-metrics strong {
  color: var(--lx-ink);
  font-size: 15px;
}
.lx-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-bottom: 12px;
}
.lx-legend-chip {
  padding: 5px 9px;
  border: 1px solid transparent;
  border-radius: 999px;
  color: #26354a;
  font-size: 11px;
  line-height: 1.2;
}
.lx-legend-chip strong {
  color: #26354a;
}
.lx-document {
  min-height: 128px;
  padding: 17px 18px;
  border: 1px solid var(--lx-doc-border);
  border-radius: 14px;
  background: var(--lx-doc-bg);
  color: var(--lx-ink);
  font-size: 16px;
  line-height: 1.9;
  white-space: pre-wrap;
}
.lx-entity {
  position: relative;
  padding: 2px 3px 1px;
  border-radius: 4px;
  color: inherit;
  background: transparent;
  cursor: pointer;
  transition: outline-color .15s ease, background-color .15s ease;
}
.lx-entity:hover,
.lx-entity:focus,
.lx-entity.lx-is-linked {
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 1px;
}
.lx-entity:hover::after,
.lx-entity:focus::after {
  position: absolute;
  z-index: 6;
  left: 0;
  bottom: calc(100% + 7px);
  box-sizing: border-box;
  width: max-content;
  max-width: min(var(--lx-tip-max-w, 320px), 78vw);
  padding: 7px 10px;
  border: 1px solid var(--lx-line);
  border-radius: 9px;
  background: var(--lx-surface);
  box-shadow: var(--lx-shadow);
  color: var(--lx-ink);
  content: attr(aria-label);
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.4;
  pointer-events: none;
  transform: translateX(var(--lx-tip-shift, 0px));
  white-space: normal;
}
.lx-entity[data-tip-y="below"]:hover::after,
.lx-entity[data-tip-y="below"]:focus::after {
  top: calc(100% + 7px);
  bottom: auto;
}
.lx-entity[data-tip-x="right"]:hover::after,
.lx-entity[data-tip-x="right"]:focus::after {
  left: auto;
  right: 0;
}
.lx-tone-0 { background: #dbeafe; }
.lx-tone-1 { background: #ede9fe; }
.lx-tone-2 { background: #dcfce7; }
.lx-tone-3 { background: #fef3c7; }
.lx-tone-4 { background: #ffe4e6; }
.lx-tone-5 { background: #cffafe; }
mark.lx-tone-0 { --lx-mark-accent: var(--lx-tone-0-accent); background: var(--lx-tone-0-bg); box-shadow: inset 0 -3px var(--lx-mark-accent); }
mark.lx-tone-1 { --lx-mark-accent: var(--lx-tone-1-accent); background: var(--lx-tone-1-bg); box-shadow: inset 0 -3px var(--lx-mark-accent); }
mark.lx-tone-2 { --lx-mark-accent: var(--lx-tone-2-accent); background: var(--lx-tone-2-bg); box-shadow: inset 0 -3px var(--lx-mark-accent); }
mark.lx-tone-3 { --lx-mark-accent: var(--lx-tone-3-accent); background: var(--lx-tone-3-bg); box-shadow: inset 0 -3px var(--lx-mark-accent); }
mark.lx-tone-4 { --lx-mark-accent: var(--lx-tone-4-accent); background: var(--lx-tone-4-bg); box-shadow: inset 0 -3px var(--lx-mark-accent); }
mark.lx-tone-5 { --lx-mark-accent: var(--lx-tone-5-accent); background: var(--lx-tone-5-bg); box-shadow: inset 0 -3px var(--lx-mark-accent); }
.lx-results .lx-report p.lx-report-hint {
  margin: 0 0 10px;
  color: var(--lx-muted);
  font-size: 12px;
  line-height: 1.4;
}
@keyframes lx-entity-spotlight {
  35% {
    box-shadow:
      inset 0 -3px var(--lx-mark-accent, var(--lx-blue)),
      0 0 0 6px var(--lx-running-halo);
  }
}
.lx-report mark.lx-entity.lx-is-spotlight {
  animation: lx-entity-spotlight .52s ease-out 1;
}
.lx-legend-chip {
  color: #172033;
}
.lx-legend-chip strong {
  color: #172033;
}
.lx-legend button.lx-legend-chip {
  font: inherit;
  font-size: 11px;
  line-height: 1.2;
  color: #172033;
  cursor: pointer;
  transition: opacity .15s ease, border-color .15s ease, transform .15s ease;
}
.lx-legend button.lx-legend-chip:hover {
  border-color: rgba(23, 32, 51, .38);
  transform: translateY(-1px);
}
.lx-legend button.lx-legend-chip:focus-visible {
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-report[data-filter-class] .lx-legend button.lx-legend-chip[aria-pressed="false"] {
  opacity: .68;
}
.lx-report[data-filter-class] .lx-legend button.lx-legend-chip[aria-pressed="true"] {
  border-color: #172033;
  box-shadow: 0 2px 8px rgba(23, 32, 51, .16);
}
.lx-report mark.lx-entity.lx-is-filtered-out:not(.lx-is-linked) {
  background: transparent;
  box-shadow: none;
  color: var(--lx-ink);
}
.lx-report .lx-card.lx-is-filtered-out:not(.lx-is-linked):not(:hover):not(:focus-visible) {
  opacity: .42;
}
.lx-cards {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-top: 12px;
}
.lx-card {
  min-width: 0;
  padding: 13px 14px;
  border-width: 1px 1px 1px 4px;
  border-style: solid;
  border-color: var(--lx-line);
  border-radius: 13px;
  background: var(--lx-surface-raised);
  transition:
    border-color .15s ease,
    background-color .15s ease,
    box-shadow .15s ease,
    transform .15s ease;
}
.lx-card[data-grounded="true"] {
  cursor: pointer;
}
.lx-card[data-grounded="true"]:hover,
.lx-card[data-grounded="true"].lx-is-linked {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
  box-shadow: 0 8px 22px rgba(11, 87, 208, .18);
  transform: translateY(-1px);
}
.lx-card[data-grounded="true"]:focus-visible {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-card-tone-0 { border-left-color: var(--lx-tone-0-accent); }
.lx-card-tone-1 { border-left-color: var(--lx-tone-1-accent); }
.lx-card-tone-2 { border-left-color: var(--lx-tone-2-accent); }
.lx-card-tone-3 { border-left-color: var(--lx-tone-3-accent); }
.lx-card-tone-4 { border-left-color: var(--lx-tone-4-accent); }
.lx-card-tone-5 { border-left-color: var(--lx-tone-5-accent); }
.lx-card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.lx-card-class {
  overflow: hidden;
  color: var(--lx-ink);
  font-size: 10px;
  font-weight: 850;
  letter-spacing: .08em;
  text-overflow: ellipsis;
  text-transform: uppercase;
  white-space: nowrap;
}
.lx-grounding {
  flex: 0 0 auto;
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 750;
}
span.lx-grounding.lx-grounded {
  background: var(--lx-grounded-bg);
  color: var(--lx-grounded-ink);
}
span.lx-grounding.lx-ungrounded {
  background: var(--lx-ungrounded-bg);
  color: var(--lx-ungrounded-ink);
}
.lx-card-text {
  margin: 9px 0 0;
  color: var(--lx-ink);
  font-size: 14px;
  font-weight: 600;
  line-height: 1.4;
}
.lx-attributes {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 9px 0 0;
}
.lx-attributes div {
  display: inline-flex;
  gap: 4px;
  padding: 4px 7px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-surface);
  font-size: 10px;
}
.lx-attributes dt {
  color: var(--lx-muted);
}
.lx-attributes dt::after {
  content: ":";
}
.lx-attributes dd {
  margin: 0;
  color: var(--lx-ink);
  font-weight: 650;
}
.lx-empty-state {
  display: grid;
  gap: 3px;
  margin-top: 12px;
  padding: 17px;
  border: 1px dashed var(--lx-line);
  border-radius: 13px;
  color: var(--lx-muted);
  text-align: center;
}
.lx-empty-state strong {
  color: var(--lx-ink);
}
.lx-run-actions {
  flex-wrap: nowrap !important;
  align-items: stretch;
  gap: 10px;
}
#run-live,
#reset-preset {
  min-height: 46px;
  border-radius: 999px !important;
  font-weight: 750;
  white-space: nowrap;
}
#reset-preset {
  border: 1px solid var(--lx-link-border);
  background: var(--lx-link-surface);
  color: var(--lx-ink);
}
#reset-preset:hover:not(:disabled) {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
  color: var(--lx-blue);
}
#reset-preset:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
#reset-preset:disabled {
  opacity: .55;
  cursor: not-allowed;
}
.lx-results [role="tablist"] {
  overflow-x: auto;
  flex-wrap: nowrap;
}
.lx-results [role="tab"] {
  flex: 0 0 auto;
}
.cm-editor {
  background: var(--lx-doc-bg) !important;
  color: var(--lx-ink) !important;
}
.cm-editor .cm-content,
.cm-editor .cm-line {
  color: var(--lx-ink) !important;
}
.cm-editor .cm-gutters {
  background: var(--lx-surface-soft) !important;
  border-right: 1px solid var(--lx-line) !important;
  color: var(--lx-muted) !important;
}
.cm-editor .cm-activeLine,
.cm-editor .cm-activeLineGutter {
  background-color: var(--lx-bar-fill) !important;
}
.cm-editor .cm-selectionBackground,
.cm-editor.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground {
  background-color: var(--lx-cm-selection) !important;
}
.cm-editor .cm-cursor,
.cm-editor .cm-dropCursor {
  border-left-color: var(--lx-ink) !important;
}
.cm-editor .cm-content {
  caret-color: var(--lx-ink) !important;
}
html[data-theme="light"] .cm-editor .cm-line span,
html[data-theme="dark"][data-cm-mismatch="true"] .cm-editor .cm-line span {
  color: var(--lx-ink) !important;
}
.lx-results .json-node.json-node.json-node {
  --text-color: var(--lx-ink);
  --key-color: var(--lx-json-key);
  --string-color: var(--lx-json-string);
  --number-color: var(--lx-json-number);
  --bracket-color: var(--lx-json-bracket);
  --square-bracket-color: var(--lx-json-bracket);
  --punctuation-color: var(--lx-json-punct);
  --line-number-color: var(--lx-muted);
  --separator-color: var(--lx-line);
}
.lx-depth-intro {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 24px;
  margin: 20px 0 10px;
  padding: 18px 4px 4px;
}
.lx-depth-intro h2 {
  margin: 2px 0 7px;
  color: var(--lx-ink);
  font-size: clamp(1.75rem, 3vw, 2.45rem);
  letter-spacing: -.035em;
}
.lx-depth-intro p {
  max-width: 780px;
  margin: 0;
  color: var(--lx-muted);
  font-size: 14px;
  line-height: 1.6;
}
.lx-depth-badges {
  display: flex;
  flex: 0 0 auto;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 7px;
}
.lx-depth-badges span {
  padding: 6px 10px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  color: var(--lx-blue);
  background: var(--lx-surface);
  font-size: 11px;
  font-weight: 750;
}
div.form:has(#task-picker) {
  border: 0;
  background: transparent;
  box-shadow: none;
}
.lx-depth-panel {
  overflow: hidden;
  overflow: clip;
  border: 1px solid var(--lx-line);
  border-radius: 22px;
  background: var(--lx-surface);
  box-shadow: var(--lx-shadow);
  color: var(--lx-ink);
}
.lx-depth-overview {
  display: grid;
  grid-template-columns: minmax(145px, auto) minmax(125px, auto) 1fr;
  gap: 1px;
  border-bottom: 1px solid var(--lx-line);
  background: var(--lx-line);
}
.lx-depth-meaning {
  margin: 0;
  padding: 9px 18px;
  border-bottom: 1px solid var(--lx-line);
  color: var(--lx-muted);
  background: var(--lx-link-hover);
  font-size: 11px;
  line-height: 1.45;
}
.lx-depth-meaning strong {
  color: var(--lx-ink);
}
.lx-depth-stat,
.lx-depth-classes {
  min-width: 0;
  margin: 0;
  padding: 16px 18px;
  background: var(--lx-surface);
}
.lx-depth-stat {
  display: grid;
  align-content: center;
}
.lx-depth-stat strong {
  color: var(--lx-ink);
  font-size: 25px;
  letter-spacing: -.03em;
  line-height: 1;
}
.lx-depth-stat-primary strong {
  color: var(--lx-blue);
}
.lx-depth-stat span,
.lx-depth-classes span {
  margin-top: 5px;
  color: var(--lx-muted);
  font-size: 10px;
  font-weight: 700;
  letter-spacing: .055em;
  text-transform: uppercase;
}
.lx-depth-classes {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 22px;
  list-style: none;
}
/* The Space serves the authored CSS unscoped, so the theme's element-level
   `.gradio-container-<version> ul` reset outranks the single-class rule above
   and flattens this card while its .lx-depth-stat siblings keep their padding.
   Doubling only the box properties leaves the responsive overrides further
   down, which set grid-column and gap, on their own specificity. */
.lx-depth-classes.lx-depth-classes {
  margin: 0;
  padding: 16px 18px;
}
.lx-depth-classes li {
  display: grid;
  flex: 0 0 auto;
  min-width: 0;
}
.lx-depth-class {
  padding: 6px 9px;
  border-radius: 10px;
  color: #172033;
}
.lx-depth-classes strong {
  color: #172033;
  font-size: 17px;
}
.lx-depth-class span,
.lx-depth-legend-chip strong {
  color: #26354a;
}
.lx-depth-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(330px, .8fr);
  min-height: 650px;
}
.lx-depth-reader {
  min-width: 0;
  padding: 22px;
  border-right: 1px solid var(--lx-line);
  background: var(--lx-surface);
}
.lx-depth-reader header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 18px;
}
.lx-reader-actions {
  display: grid;
  flex: 0 0 auto;
  justify-items: end;
  gap: 8px;
}
.lx-mark-nav {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  background: var(--lx-surface-soft);
}
.lx-mark-nav button {
  display: inline-flex;
  min-width: 44px;
  min-height: 44px;
  align-items: center;
  justify-content: center;
  gap: 4px;
  padding: 7px 11px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  color: var(--lx-ink);
  background: var(--lx-surface);
  font: inherit;
  font-size: 11px;
  font-weight: 760;
  cursor: pointer;
}
.lx-mark-nav button:hover:not(:disabled),
.lx-mark-nav button:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 1px;
  color: var(--lx-blue);
}
.lx-mark-nav button:disabled {
  opacity: .42;
  cursor: default;
}
.lx-mark-nav output {
  min-width: 76px;
  color: var(--lx-muted);
  font-size: 10px;
  font-variant-numeric: tabular-nums;
  font-weight: 760;
  text-align: center;
}
.lx-depth-reader h3,
.lx-new-phase h3 {
  margin: 2px 0 0;
  color: var(--lx-ink);
  font-size: 17px;
  letter-spacing: -.015em;
}
.lx-depth-kicker {
  margin: 0;
  color: var(--lx-blue);
  font-size: 10px;
  font-weight: 850;
  letter-spacing: .1em;
  text-transform: uppercase;
}
.lx-next-new,
.lx-next-new:visited {
  flex: 0 0 auto;
  color: var(--lx-blue) !important;
  font-size: 11px;
  font-weight: 750;
  text-decoration: none !important;
}
.lx-next-new:focus-visible {
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
  border-radius: 4px;
}
.lx-no-new-jump {
  color: var(--lx-muted);
  font-size: 11px;
}
.lx-reader-help {
  margin: 8px 0 12px;
  color: var(--lx-muted);
  font-size: 12px;
}
.lx-depth-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 0 0 11px;
}
.lx-depth-legend-chip,
.lx-depth-legend-new {
  padding: 5px 8px;
  border-radius: 999px;
  color: #26354a;
  font-size: 10px;
  line-height: 1.2;
}
.lx-depth-legend-new {
  border: 1px dashed var(--lx-purple);
  color: var(--lx-purple);
  background: var(--lx-surface);
  font-weight: 750;
}
/* Gradio's dark theme applies a near-white body colour that outranks the
   single-class rules above. These chips sit on light lx-tone-* swatches, so
   the authored dark ink has to win or the labels vanish -- the green tone
   lands at a 1.0 contrast ratio. Doubling each class keeps the specificity
   bump local instead of reaching for !important. */
.lx-legend-chip.lx-legend-chip,
.lx-legend-chip.lx-legend-chip strong,
.lx-depth-legend-chip.lx-depth-legend-chip,
.lx-depth-class.lx-depth-class,
.lx-depth-classes.lx-depth-classes strong,
.lx-new-class.lx-new-class {
  color: #172033;
}
.lx-depth-legend-chip.lx-depth-legend-chip strong,
.lx-depth-class.lx-depth-class span {
  color: #26354a;
}
.lx-depth-legend-new.lx-depth-legend-new {
  color: var(--lx-purple);
}
.lx-class-lens {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin: 0 0 10px;
  padding: 0;
  border: 0;
}
.lx-class-lens legend {
  width: 100%;
  margin-bottom: 4px;
  color: var(--lx-muted);
  font-size: 10px;
  font-weight: 760;
}
.lx-class-lens input {
  position: absolute;
  width: 1px;
  height: 1px;
  opacity: 0;
}
.lx-class-lens label {
  display: inline-flex;
  min-height: 44px;
  align-items: center;
  padding: 5px 9px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  color: var(--lx-muted);
  background: var(--lx-surface);
  font-size: 10px;
  font-weight: 700;
  cursor: pointer;
}
.lx-class-lens input:checked + label {
  border-color: var(--lx-blue);
  color: var(--lx-blue);
  background: var(--lx-link-hover);
}
.lx-class-lens input:focus-visible + label {
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-act-nav {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin: 0 0 10px;
}
.lx-act-nav a,
.lx-act-nav a:visited {
  display: inline-flex;
  min-height: 44px;
  align-items: center;
  padding: 4px 8px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  color: var(--lx-muted) !important;
  font-size: 10px;
  font-weight: 700;
  text-decoration: none !important;
}
.lx-act-nav a:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
  color: var(--lx-blue) !important;
}
.lx-depth-text {
  overflow: auto;
  height: 560px;
  margin: 0;
  padding: 20px;
  border: 1px solid var(--lx-line);
  border-radius: 15px;
  background: var(--lx-reader-bg);
  color: var(--lx-ink);
  contain: layout style;
  font-family: ui-serif, Georgia, Cambria, "Times New Roman", serif;
  font-size: 14px;
  line-height: 1.8;
  scroll-behavior: auto;
  white-space: pre-wrap;
  word-break: normal;
}
.lx-depth-mark {
  position: relative;
  scroll-margin-top: 90px;
  padding: 1px 0;
  border-radius: 2px;
  color: inherit;
  background: var(--lx-tone-0-bg);
  box-shadow: inset 0 -2px var(--lx-tone-0-accent);
  cursor: help;
}
.lx-depth-mark.lx-tone-0 {
  border-left: 3px solid var(--lx-tone-0-accent);
}
.lx-depth-mark.lx-tone-1 {
  border: 1px dotted var(--lx-tone-1-accent);
}
.lx-depth-mark.lx-tone-2 {
  border-radius: 999px;
}
.lx-depth-mark:focus,
.lx-depth-mark:hover {
  outline: 3px solid var(--lx-focus-ring);
  outline-offset: 2px;
}
.lx-depth-mark:focus::after,
.lx-depth-mark:hover::after {
  position: absolute;
  z-index: 5;
  left: 0;
  bottom: calc(100% + 7px);
  box-sizing: border-box;
  width: max-content;
  max-width: min(var(--lx-tip-max-w, 320px), 78vw);
  padding: 8px 10px;
  border: 1px solid var(--lx-line);
  border-radius: 9px;
  background: var(--lx-surface);
  box-shadow: var(--lx-shadow);
  color: var(--lx-ink);
  content: attr(aria-label);
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.4;
  pointer-events: none;
  transform: translateX(var(--lx-tip-shift, 0px));
  white-space: normal;
}
.lx-depth-mark[data-tip-y="below"]:focus::after,
.lx-depth-mark[data-tip-y="below"]:hover::after {
  top: calc(100% + 7px);
  bottom: auto;
}
.lx-depth-mark[data-tip-x="right"]:focus::after,
.lx-depth-mark[data-tip-x="right"]:hover::after {
  left: auto;
  right: 0;
}
.lx-depth-mark[data-new="true"] {
  text-decoration-line: underline;
  text-decoration-style: double;
  text-decoration-color: var(--lx-purple);
  text-decoration-thickness: 1.5px;
  text-underline-offset: 4px;
}
.lx-depth-reader[data-active-class="character"]
  .lx-depth-mark:not([data-class="character"]),
.lx-depth-reader[data-active-class="emotion"]
  .lx-depth-mark:not([data-class="emotion"]),
.lx-depth-reader[data-active-class="relationship"]
  .lx-depth-mark:not([data-class="relationship"]) {
  background: transparent !important;
  border-color: transparent !important;
  box-shadow: none !important;
  text-decoration: none;
}
.lx-depth-mark:target {
  outline: 3px solid var(--lx-target-ring);
  outline-offset: 3px;
}
.lx-depth-mark:target::after {
  top: calc(100% + 7px);
  bottom: auto;
}
.lx-act-anchor {
  scroll-margin-top: 16px;
}
.lx-skip-reader,
.lx-skip-reader:visited {
  position: absolute !important;
  width: 1px !important;
  height: 1px !important;
  padding: 0 !important;
  margin: -1px !important;
  overflow: hidden !important;
  clip: rect(0, 0, 0, 0) !important;
  white-space: nowrap !important;
  border: 0 !important;
}
.lx-skip-reader:focus-visible {
  position: static !important;
  display: inline-flex;
  width: auto !important;
  height: auto !important;
  margin: 9px 0 0 !important;
  padding: 5px 8px !important;
  overflow: visible !important;
  clip: auto !important;
  border: 1px solid var(--lx-blue) !important;
  border-radius: 999px;
  color: var(--lx-blue) !important;
  font-size: 10px;
  font-weight: 750;
  text-decoration: none !important;
  white-space: normal !important;
}
.lx-depth-side {
  min-width: 0;
  background: var(--lx-surface-soft);
}
.lx-depth-chart-stage {
  padding: 18px 22px;
  border-bottom: 1px solid var(--lx-line);
  background:
    radial-gradient(circle at 92% 0%, rgba(109, 74, 255, .08), transparent 24rem),
    var(--lx-surface-soft);
}
.lx-depth-chart,
.lx-new-phase,
.lx-method {
  margin: 0;
  padding: 20px;
  border-bottom: 1px solid var(--lx-line);
}
.lx-depth-chart-stage .lx-depth-chart {
  max-width: 900px;
  margin: 0 auto;
  padding: 0;
  border: 0;
}
.lx-depth-chart-narrow {
  display: none !important;
}
figure.lx-depth-chart-narrow text {
  font-size: 17px;
}
figure.lx-depth-chart-narrow .lx-chart-delta,
figure.lx-depth-chart-narrow .lx-depth-zero-label {
  font-size: 14px;
}
.lx-depth-chart figcaption {
  color: var(--lx-ink);
  font-size: 13px;
  font-weight: 800;
}
.lx-depth-chart svg {
  display: block;
  width: 100%;
  height: auto;
  margin-top: 6px;
  overflow: visible;
}
.lx-depth-line {
  fill: none;
  stroke: var(--lx-blue);
  stroke-width: 3;
}
.lx-depth-zero-line {
  stroke: var(--lx-line);
  stroke-width: 2;
}
.lx-depth-chart .lx-depth-zero-label {
  fill: var(--lx-muted);
  font-size: 12px;
  font-weight: 700;
}
.lx-depth-chart circle {
  fill: var(--lx-surface);
  stroke: var(--lx-blue);
  stroke-width: 3;
}
.lx-depth-chart [data-selected="true"] circle {
  fill: var(--lx-purple);
  stroke: var(--lx-purple);
}
.lx-depth-chart text {
  fill: var(--lx-muted);
  font-size: 16px;
  font-weight: 650;
}
.lx-depth-chart .lx-chart-delta {
  fill: var(--lx-purple);
  font-size: 12px;
  font-weight: 800;
}
.lx-chart-note {
  margin: 4px 0 0;
  color: var(--lx-muted);
  font-size: 12px;
  font-weight: 650;
  line-height: 1.45;
}
.lx-new-phase ul {
  display: grid;
  gap: 8px;
  max-height: 220px;
  margin: 13px 0 0;
  padding: 0;
  overflow-y: auto;
  list-style: none;
}
.lx-new-phase li {
  min-width: 0;
}
.lx-new-result,
.lx-new-result:visited {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  align-items: baseline;
  gap: 3px 8px;
  padding: 10px 11px;
  border: 1px solid var(--lx-line);
  border-radius: 11px;
  background: var(--lx-surface);
  color: inherit !important;
  text-decoration: none !important;
}
.lx-new-result:hover {
  border-color: var(--lx-blue);
  background: var(--lx-link-hover);
}
.lx-new-result:focus-visible {
  border-color: var(--lx-blue);
  outline: 2px solid var(--lx-focus-ring);
  outline-offset: 2px;
  background: var(--lx-link-hover);
}
.lx-new-phase q {
  overflow: hidden;
  color: var(--lx-ink);
  font-size: 12px;
  font-weight: 650;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.lx-new-phase small {
  grid-column: 2;
  color: var(--lx-muted);
  font-size: 10px;
}
.lx-new-summary {
  margin: 6px 0 0;
  color: var(--lx-muted);
  font-size: 10px;
  font-weight: 700;
}
.lx-new-class {
  padding: 3px 5px;
  border-radius: 5px;
  color: #26354a;
  font-size: 10px;
  font-weight: 850;
  letter-spacing: .05em;
  text-transform: uppercase;
}
.lx-empty-delta {
  display: block !important;
  color: var(--lx-muted);
  font-size: 12px;
}
.lx-method {
  border-bottom: 0;
  color: var(--lx-muted);
  font-size: 12px;
  line-height: 1.55;
}
.lx-method summary {
  display: flex;
  min-height: 44px;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  color: var(--lx-ink);
  font-size: 12px;
  font-weight: 800;
  list-style: none;
  cursor: pointer;
}
.lx-method summary::-webkit-details-marker {
  display: none;
}
.lx-method summary::after {
  flex: 0 0 auto;
  width: 7px;
  height: 7px;
  margin-right: 4px;
  border-right: 2px solid var(--lx-muted);
  border-bottom: 2px solid var(--lx-muted);
  content: "";
  transform: rotate(-45deg);
  transition: transform .16s ease, border-color .16s ease;
}
.lx-method[open] > summary::after {
  border-color: var(--lx-blue);
  transform: rotate(45deg);
}
.lx-method summary:hover {
  color: var(--lx-blue);
}
.lx-method summary:hover::after {
  border-color: var(--lx-blue);
}
/* Same ul reset as .lx-depth-classes, and the marker the default layer used to
   supply goes with it, so restore both. No media query overrides this one. */
.lx-method-list.lx-method-list {
  display: grid;
  gap: 6px;
  margin: 10px 0;
  padding-left: 16px;
  list-style: circle outside;
}
.lx-method dl {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 7px;
  margin: 11px 0;
}
.lx-method dl div {
  padding: 8px;
  border: 1px solid var(--lx-line);
  border-radius: 9px;
  background: var(--lx-surface);
}
.lx-method dt {
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .06em;
  text-transform: uppercase;
}
.lx-method dd {
  overflow: hidden;
  margin: 2px 0 0;
  color: var(--lx-ink);
  font-weight: 650;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.lx-chunk-panel {
  overflow: hidden;
  overflow: clip;
  border: 1px solid var(--lx-line);
  border-radius: 22px;
  background: var(--lx-surface);
  box-shadow: var(--lx-shadow);
  color: var(--lx-ink);
}
.lx-chunk-overview {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}
.lx-chunk-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.65fr) minmax(280px, .7fr);
}
.lx-chunk-main {
  min-width: 0;
  padding: 22px;
  border-right: 1px solid var(--lx-line);
}
.lx-chunk-main > h2 {
  margin: 3px 0 7px;
  color: var(--lx-ink);
  font-size: 20px;
  letter-spacing: -.025em;
}
.lx-chunk-main > p:not(.lx-depth-kicker) {
  margin: 0;
  color: var(--lx-muted);
  font-size: 13px;
  line-height: 1.55;
}
.lx-chunk-comparison {
  margin-top: 17px;
  padding: 17px;
  border: 1px solid var(--lx-line);
  border-radius: 15px;
  background: var(--lx-surface-soft);
}
.lx-chunk-comparison h3 {
  margin: 3px 0 12px;
  color: var(--lx-ink);
  font-size: 15px;
}
.lx-chunk-chart {
  margin: 0 0 12px;
  padding: 13px;
  border: 1px solid var(--lx-line);
  border-radius: 12px;
  background: var(--lx-surface);
}
.lx-chart-subtitle {
  margin: 2px 0 0 !important;
  color: var(--lx-muted);
  font-size: 11px !important;
  font-weight: 650 !important;
  text-align: left !important;
}
.lx-chunk-chart figcaption {
  color: var(--lx-ink);
  font-size: 12px;
  font-weight: 800;
}
.lx-chunk-chart svg {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}
.lx-chunk-gridline {
  stroke: var(--lx-line);
  stroke-width: 1;
}
.lx-chunk-y-axis {
  stroke: var(--lx-muted);
  stroke-width: 1.5;
}
.lx-chunk-range {
  stroke: var(--lx-blue);
  stroke-width: 7;
  stroke-linecap: round;
  opacity: .28;
}
.lx-chunk-mean-line {
  fill: none;
  stroke: var(--lx-purple);
  stroke-width: 3;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.lx-chunk-mean-tick {
  stroke: var(--lx-blue);
  stroke-width: 3;
  stroke-linecap: round;
}
.lx-chunk-range-row circle {
  fill: var(--lx-surface);
  stroke: var(--lx-blue);
  stroke-width: 4;
}
.lx-chunk-range-row[data-selected="true"] circle {
  fill: var(--lx-purple);
  stroke: var(--lx-purple);
}
.lx-chunk-range-row text {
  fill: var(--lx-muted);
  font-size: 13px;
  font-weight: 700;
}
.lx-chunk-range-row .lx-chunk-mean-label {
  fill: var(--lx-ink);
  font-size: 14px;
  font-weight: 850;
}
.lx-chunk-range-row .lx-chunk-range-label {
  fill: var(--lx-muted);
  font-size: 11px;
  font-weight: 700;
}
.lx-chunk-range-row .lx-chunk-mean-label,
.lx-chunk-range-row .lx-chunk-range-label {
  paint-order: stroke;
  stroke: var(--lx-surface);
  stroke-linejoin: round;
  stroke-width: 4px;
}
.lx-chunk-range-row .lx-chunk-call-label,
.lx-chunk-y-tick {
  fill: var(--lx-muted);
  font-size: 11px;
  font-weight: 650;
}
.lx-chunk-y-title,
.lx-chunk-x-title {
  fill: var(--lx-muted);
  font-size: 11px;
  font-weight: 750;
}
.lx-chunk-chart > p {
  margin: -4px 0 0;
  color: var(--lx-muted);
  font-size: 10px;
  font-weight: 700;
  text-align: center;
}
.lx-chunk-chart > .lx-chunk-spread-note {
  margin-top: 5px;
  font-weight: 600;
}
.lx-chunk-bars {
  display: none;
  margin: 0 0 10px;
  padding: 12px;
  border: 1px solid var(--lx-line);
  border-radius: 12px;
  background: var(--lx-surface);
}
.lx-chunk-bars figcaption {
  color: var(--lx-ink);
  font-size: 13px;
  font-weight: 800;
}
.lx-chunk-bars > p {
  margin: 3px 0 0;
  color: var(--lx-muted);
  font-size: 10.5px;
  line-height: 1.35;
}
.lx-bar-list {
  display: grid;
  gap: 7px;
  margin: 10px 0 0;
  padding: 0;
  list-style: none;
}
.lx-bar-row {
  position: relative;
  display: grid;
  min-width: 0;
  overflow: hidden;
  padding: 8px 10px;
  border: 1px solid var(--lx-line);
  border-radius: 10px;
  background: var(--lx-surface-raised);
}
.lx-bar-row::before {
  position: absolute;
  inset: 0 auto 0 0;
  width: var(--lx-bar);
  background: var(--lx-bar-fill);
  content: "";
}
.lx-bar-row[data-selected="true"] {
  border-color: var(--lx-purple);
  box-shadow: inset 3px 0 0 var(--lx-purple);
}
.lx-bar-row[data-selected="true"]::before {
  background: var(--lx-bar-fill-selected);
}
.lx-bar-head {
  position: relative;
  display: flex;
  min-width: 0;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  margin: 0;
  line-height: 1.2;
}
.lx-bar-size {
  min-width: 0;
  color: var(--lx-ink);
  font-size: 12.5px;
  font-weight: 800;
}
/* Doubled so the tabular weight survives the theme's `b, strong` rule. */
.lx-bar-mean.lx-bar-mean {
  flex: 0 0 auto;
  color: var(--lx-blue);
  font-size: 15px;
  font-variant-numeric: tabular-nums;
  font-weight: 850;
}
.lx-bar-row[data-selected="true"] .lx-bar-mean {
  color: var(--lx-purple);
}
.lx-bar-meta {
  position: relative;
  margin: 2px 0 0;
  color: var(--lx-muted);
  font-size: 10.5px;
  font-variant-numeric: tabular-nums;
  line-height: 1.3;
}
.lx-pipeline {
  margin-top: 17px;
  padding: 17px;
  overflow: hidden;
  border: 1px solid var(--lx-line);
  border-radius: 15px;
  background:
    radial-gradient(circle at 94% 0%, rgba(109, 74, 255, .10), transparent 18rem),
    var(--lx-surface-soft);
}
.lx-pipeline-heading {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
}
.lx-pipeline-heading h3 {
  margin: 3px 0 0;
  color: var(--lx-ink);
  font-size: 15px;
}
.lx-pipeline-heading > span {
  flex: 0 0 auto;
  padding: 5px 8px;
  border: 1px solid var(--lx-line);
  border-radius: 999px;
  color: var(--lx-blue);
  background: var(--lx-surface);
  font-size: 9px;
  font-weight: 800;
  letter-spacing: .05em;
  text-transform: uppercase;
}
.lx-pipeline-flow {
  display: grid;
  grid-template-columns:
    minmax(105px, 1fr) 28px minmax(105px, 1fr) 28px
    minmax(105px, 1fr) 28px minmax(105px, 1fr);
  align-items: stretch;
  gap: 4px;
  margin-top: 14px;
}
.lx-pipeline-stage {
  display: grid;
  min-width: 0;
  min-height: 126px;
  align-content: center;
  justify-items: center;
  padding: 12px 8px;
  border: 1px solid var(--lx-line);
  border-radius: 12px;
  background: var(--lx-surface);
  text-align: center;
}
.lx-pipeline-stage strong {
  margin-top: 9px;
  color: var(--lx-ink);
  font-size: 11px;
}
.lx-pipeline-stage small {
  margin-top: 3px;
  color: var(--lx-muted);
  font-size: 9px;
  line-height: 1.35;
}
.lx-pipeline-connector {
  position: relative;
  display: grid;
  place-items: center;
  color: var(--lx-blue);
}
.lx-pipeline-connector::before {
  position: absolute;
  right: 0;
  left: 0;
  top: 50%;
  height: 1px;
  background: var(--lx-line);
  content: "";
}
.lx-pipeline-connector span {
  position: relative;
  z-index: 1;
  padding-left: 11px;
  background: var(--lx-surface-soft);
  font-size: 15px;
}
.lx-pipeline-dot {
  position: absolute;
  z-index: 2;
  left: 0;
  top: calc(50% - 3px);
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--lx-purple);
  box-shadow: 0 0 0 3px rgba(109, 74, 255, .12);
  animation: lx-pipeline-travel 2.8s ease-in-out infinite;
}
.lx-pipeline-connector:nth-child(4) .lx-pipeline-dot {
  animation-delay: .55s;
}
.lx-pipeline-connector:nth-child(6) .lx-pipeline-dot {
  animation-delay: 1.1s;
}
@keyframes lx-pipeline-travel {
  0%, 18% { opacity: 0; transform: translateX(0); }
  28%, 72% { opacity: 1; }
  82%, 100% { opacity: 0; transform: translateX(22px); }
}
.lx-pipeline-document {
  display: grid;
  width: 42px;
  gap: 4px;
  padding: 9px 7px;
  border: 2px solid var(--lx-blue);
  border-radius: 5px;
  background: rgba(66, 133, 244, .08);
  box-shadow: 5px 5px 0 rgba(66, 133, 244, .10);
}
.lx-pipeline-document i {
  height: 2px;
  border-radius: 2px;
  background: var(--lx-blue);
  opacity: .55;
}
.lx-pipeline-document i:last-child {
  width: 63%;
}
.lx-pipeline-chunks {
  display: grid;
  grid-template-columns: repeat(3, 15px);
  gap: 4px;
}
.lx-pipeline-chunks i {
  height: 22px;
  border: 1px solid var(--lx-blue);
  border-radius: 3px;
  background: rgba(66, 133, 244, .10);
}
.lx-pipeline-chunks i:nth-child(2n) {
  border-color: var(--lx-purple);
  background: rgba(109, 74, 255, .10);
}
.lx-pipeline-workers {
  display: grid;
  grid-template-columns: repeat(3, 13px);
  gap: 5px;
}
.lx-pipeline-workers i {
  width: 13px;
  height: 13px;
  border-radius: 4px;
  background: var(--lx-blue);
  box-shadow: 0 0 0 3px rgba(66, 133, 244, .10);
  animation: lx-worker-pulse 1.8s ease-in-out infinite alternate;
}
.lx-pipeline-workers i:nth-child(2),
.lx-pipeline-workers i:nth-child(5) {
  animation-delay: .35s;
}
.lx-pipeline-workers i:nth-child(3) {
  animation-delay: .7s;
}
.lx-pipeline-workers b {
  color: var(--lx-muted);
  font-size: 13px;
  line-height: 8px;
}
@keyframes lx-worker-pulse {
  from { opacity: .42; transform: scale(.88); }
  to { opacity: 1; transform: scale(1); }
}
.lx-pipeline-merge {
  position: relative;
  width: 50px;
  height: 40px;
}
.lx-pipeline-merge::after {
  position: absolute;
  right: 5px;
  bottom: 2px;
  width: 27px;
  height: 22px;
  border: 2px solid var(--lx-purple);
  border-radius: 6px;
  background: rgba(109, 74, 255, .11);
  box-shadow: 0 0 18px rgba(109, 74, 255, .18);
  content: "";
}
.lx-pipeline-merge i {
  position: absolute;
  left: 2px;
  width: 22px;
  height: 4px;
  border-radius: 5px;
  background: var(--lx-blue);
}
.lx-pipeline-merge i:nth-child(1) { top: 3px; }
.lx-pipeline-merge i:nth-child(2) { top: 13px; width: 29px; }
.lx-pipeline-merge i:nth-child(3) { top: 23px; width: 17px; }
.lx-pipeline-merge i:nth-child(4) { top: 33px; width: 25px; }
.lx-pipeline-note {
  margin: 10px 0 0;
  color: var(--lx-muted);
  font-size: 9px;
  line-height: 1.4;
  text-align: center;
}
.lx-chunk-summary-wrap {
  max-width: 100%;
  margin-top: 12px;
  overflow-x: auto;
}
.lx-chunk-summary {
  width: 100%;
  min-width: 720px;
  border-collapse: collapse;
  color: var(--lx-ink);
  font-size: 12px;
  text-align: left;
}
.lx-chunk-summary caption {
  margin-bottom: 7px;
  color: var(--lx-muted);
  font-size: 10px;
  font-weight: 800;
  text-align: left;
}
.lx-chunk-summary th,
.lx-chunk-summary td {
  padding: 9px 11px;
  border-bottom: 1px solid var(--lx-line);
  font-variant-numeric: tabular-nums;
}
.lx-chunk-summary thead th {
  color: var(--lx-muted);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .035em;
  text-transform: uppercase;
}
.lx-chunk-summary tbody th {
  border-left: 3px solid transparent;
  font-weight: 800;
}
.lx-chunk-summary tbody tr[data-selected="true"] {
  background: rgba(109, 74, 255, .08);
}
.lx-chunk-summary tbody tr[data-selected="true"] th {
  border-left-color: var(--lx-purple);
  color: var(--lx-purple);
}
.lx-chunk-reader {
  margin-top: 17px;
  overflow: hidden;
  border: 1px solid var(--lx-line);
  border-radius: 15px;
}
.lx-chunk-reader h3 {
  margin: 3px 0 0;
  color: var(--lx-ink);
  font-size: 15px;
}
.lx-chunk-reader .lx-depth-text {
  height: 560px;
  margin-top: 10px;
}
.lx-chunk-union-meta {
  margin: 6px 0 0;
  color: var(--lx-muted);
  font-size: 11px;
}
.lx-chunk-union-meta strong {
  color: var(--lx-purple);
}
.lx-chunk-union-meta span {
  margin-left: 5px;
}
.lx-chunk-side {
  min-width: 0;
  background: var(--lx-surface-soft);
}
.lx-chunk-side > section {
  padding: 20px;
  border-bottom: 1px solid var(--lx-line);
}
.lx-chunk-side h3 {
  margin: 3px 0 7px;
  color: var(--lx-ink);
  font-size: 18px;
}
.lx-chunk-side p:not(.lx-depth-kicker) {
  margin: 0;
  color: var(--lx-muted);
  font-size: 12px;
  line-height: 1.55;
}
.lx-live-bridge {
  margin: 12px 4px 14px;
  padding-top: 8px;
}
.lx-live-bridge h2 {
  margin: 0;
  color: var(--lx-ink);
  font-size: 21px;
  letter-spacing: -.02em;
}
.lx-live-bridge p {
  margin: 5px 0 0;
  color: var(--lx-muted);
  font-size: 13px;
}
.lx-panel-loading {
  display: grid;
  grid-template-columns: 42px minmax(0, 1fr);
  align-items: center;
  gap: 13px;
  min-height: 132px;
  margin: 12px 0;
  padding: 22px;
  border: 1px solid var(--lx-line);
  border-radius: 18px;
  background: var(--lx-surface-soft);
}
.lx-panel-loading-mark {
  width: 42px;
  height: 42px;
  border-width: 2px;
  border-style: solid;
  border-color: var(--lx-purple) var(--lx-line) var(--lx-line) var(--lx-line);
  border-radius: 14px;
  box-shadow: inset 0 0 0 7px rgba(109, 74, 255, .08);
}
.lx-panel-loading strong,
.lx-panel-loading span {
  display: block;
}
.lx-panel-loading strong {
  color: var(--lx-ink);
  font-size: 14px;
}
.lx-panel-loading span {
  margin-top: 3px;
  color: var(--lx-muted);
  font-size: 11px;
}
.lx-depth-unavailable {
  margin: 18px 0;
  padding: 16px;
  border: 1px dashed var(--lx-line);
  border-radius: 15px;
  color: var(--lx-muted);
  background: var(--lx-surface-soft);
}
.lx-sr-only {
  position: absolute !important;
  width: 1px !important;
  height: 1px !important;
  padding: 0 !important;
  margin: -1px !important;
  overflow: hidden !important;
  clip: rect(0, 0, 0, 0) !important;
  white-space: nowrap !important;
  border: 0 !important;
}
.footer-note {
  color: var(--lx-muted);
  font-size: 12px;
  text-align: center;
}
@media (min-width: 1051px) {
  .lx-depth-side,
  .lx-chunk-side {
    position: sticky;
    top: 18px;
    align-self: start;
    max-height: calc(100vh - 36px);
    overflow-y: auto;
  }
}
@media (min-width: 721px) and (max-width: 1050px) {
  .lx-depth-intro {
    display: block;
  }
  .lx-depth-intro > div:first-child {
    max-width: 780px;
  }
  .lx-depth-badges {
    justify-content: flex-start;
    margin-top: 14px;
  }
  .lx-depth-panel,
  .lx-chunk-panel {
    border-radius: 18px;
  }
  .lx-depth-overview,
  .lx-chunk-overview {
    grid-template-columns: 1fr 1fr;
  }
  .lx-depth-classes {
    grid-column: 1 / -1;
    justify-content: flex-start;
  }
  .lx-depth-grid,
  .lx-chunk-grid {
    display: block;
    min-height: 0;
  }
  .lx-depth-reader,
  .lx-chunk-main {
    border-right: 0;
    border-bottom: 1px solid var(--lx-line);
  }
  .lx-depth-reader header {
    display: block;
  }
  .lx-reader-actions {
    justify-items: start;
    margin-top: 12px;
  }
  .lx-mark-nav {
    width: 100%;
    justify-content: space-between;
  }
  .lx-mark-nav output {
    flex: 1 1 auto;
  }
  .lx-pipeline {
    padding: 16px;
  }
  .lx-pipeline-heading {
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: flex-start;
  }
  .lx-pipeline-heading > span {
    display: none;
  }
  .lx-pipeline-flow {
    grid-template-columns: 1fr;
    gap: 2px;
    margin-top: 11px;
  }
  .lx-pipeline-stage {
    position: relative;
    display: grid;
    min-height: 0;
    grid-template-columns: 14px minmax(0, 1fr);
    grid-template-rows: auto auto;
    align-content: center;
    justify-items: start;
    padding: 7px 0;
    border: 0;
    background: transparent;
    text-align: left;
  }
  .lx-pipeline-stage > div {
    display: none;
  }
  .lx-pipeline-stage::before {
    z-index: 1;
    grid-column: 1;
    grid-row: 1 / 3;
    align-self: start;
    width: 8px;
    height: 8px;
    margin-top: 5px;
    border: 2px solid var(--lx-surface-soft);
    border-radius: 50%;
    background: var(--lx-blue);
    box-shadow: 0 0 0 1px var(--lx-blue);
    content: "";
  }
  .lx-pipeline-stage:not(.lx-pipeline-result)::after {
    position: absolute;
    z-index: 0;
    top: 17px;
    bottom: -8px;
    left: 3px;
    width: 1px;
    background: var(--lx-line);
    content: "";
  }
  .lx-pipeline-result::before {
    background: var(--lx-purple);
    box-shadow: 0 0 0 1px var(--lx-purple);
  }
  .lx-pipeline-stage strong {
    grid-column: 2;
    margin-top: 0;
    font-size: 12.5px;
  }
  .lx-pipeline-stage small {
    grid-column: 2;
    margin-top: 2px;
    font-size: 10.5px;
  }
  .lx-pipeline-connector {
    display: none;
  }
  .lx-pipeline-note {
    margin-top: 8px;
    text-align: left;
  }
  .lx-chunk-side > section,
  .lx-chunk-side .lx-method {
    padding: 18px 22px;
  }
}
@media (max-width: 720px) {
  .gradio-container { padding-top: 12px !important; }
  .lx-hero {
    grid-template-columns: minmax(0, 1fr);
    gap: 10px;
    padding: 16px;
    border-radius: 17px;
  }
  .lx-hero-top {
    flex-wrap: nowrap;
    align-items: flex-start;
    gap: 8px;
  }
  .lx-hero a.lx-conference-badge:any-link {
    display: inline-block;
    max-width: 100%;
    padding: 4px 8px;
    border-radius: 12px;
    letter-spacing: .03em;
    white-space: normal;
  }
  .lx-theme-switch button.lx-theme-btn {
    min-width: 44px;
    min-height: 44px;
    padding: 0;
  }
  .lx-theme-switch button.lx-theme-btn span {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
  }
  .lx-hero h1 { font-size: 2.15rem; }
  .lx-concept-overview {
    margin: 12px auto 0;
    padding: 15px 14px 16px;
    border-radius: 17px;
  }
  .lx-concept-shell {
    margin-top: 10px;
    border-radius: 13px;
  }
  .lx-concept-frame {
    height: 252px;
    aspect-ratio: auto;
  }
  .lx-concept-overview .lx-concept-head code.lx-install-cmd {
    font-size: 11.5px;
  }
  .lx-concept-overview .lx-concept-tools button.lx-present-btn,
  .lx-concept-overview .lx-booth-footer p.lx-booth-keys,
  .lx-booth-qr {
    display: none;
  }
  .lx-pillars {
    grid-template-columns: 1fr;
    gap: 8px;
  }
  .lx-pillars button.lx-pillar {
    min-height: 44px;
    padding: 11px 13px;
  }
  .lx-hero p:not(.lx-eyebrow) {
    margin-top: 7px;
    font-size: 14px;
    line-height: 1.45;
  }
  .lx-hero-detail { display: none; }
  .lx-hero .lx-eyebrow {
    font-size: 10.5px;
    letter-spacing: .09em;
  }
  .lx-links {
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
  }
  .lx-links a {
    min-height: 44px;
    padding: 7px 11px;
    font-size: 12px;
  }
  .lx-demo-qr { display: none; }
  #lab-tabs { margin-top: 14px; }
  #pass-tabs > .tab-wrapper > .tab-container,
  #chunk-tabs > .tab-wrapper > .tab-container {
    flex-wrap: nowrap;
    max-width: 100%;
    overflow-x: auto;
  }
  #lab-tabs > .tab-wrapper > .tab-container {
    min-height: 70px;
    gap: 6px;
    padding: 6px;
    overflow: visible;
  }
  #lab-tabs > .tab-wrapper > .tab-container [role="tab"],
  #pass-tabs > .tab-wrapper > .tab-container [role="tab"],
  #chunk-tabs > .tab-wrapper > .tab-container [role="tab"] {
    min-height: 44px;
  }
  #pass-tabs > .tab-wrapper > .tab-container button,
  #chunk-tabs > .tab-wrapper > .tab-container button {
    min-width: 52px;
    padding-inline: 5px !important;
    font-size: 11px !important;
  }
  #lab-tabs > .tab-wrapper > .tab-container button {
    min-height: 58px;
    padding: 9px 7px !important;
    font-size: 13px !important;
  }
  #task-picker { padding: 11px 12px 8px; }
  .lx-inputs .cm-editor { max-height: 180px; }
  .lx-inputs .cm-scroller { overflow: auto; }
  .lx-report { padding: 13px; }
  .lx-report-head { gap: 10px; }
  .lx-document { min-height: 118px; padding: 14px; font-size: 15px; }
  .lx-cards { grid-template-columns: 1fr; }
  .lx-depth-intro {
    display: block;
    margin-top: 8px;
    padding-top: 8px;
  }
  .lx-depth-intro h2 {
    margin-bottom: 5px;
    font-size: 1.55rem;
    line-height: 1.08;
  }
  .lx-depth-intro p:not(.lx-eyebrow) {
    font-size: 13px;
    line-height: 1.45;
  }
  .lx-depth-badges { justify-content: flex-start; margin-top: 12px; }
  .lx-depth-panel { border-radius: 17px; }
  .lx-depth-overview { grid-template-columns: 1fr 1fr; }
  .lx-depth-classes {
    grid-column: 1 / -1;
    justify-content: flex-start;
    gap: 18px;
    overflow-x: auto;
  }
  .lx-depth-grid { display: block; min-height: 0; }
  .lx-depth-reader { padding: 14px; border-right: 0; border-bottom: 1px solid var(--lx-line); }
  .lx-depth-reader header { display: block; }
  .lx-reader-actions { justify-items: start; margin-top: 10px; }
  .lx-mark-nav { width: 100%; justify-content: space-between; }
  .lx-mark-nav output { flex: 1 1 auto; }
  .lx-next-new, .lx-no-new-jump { display: inline-block; margin-top: 6px; }
  .lx-class-lens label { min-height: 44px; padding: 8px 11px; }
  .lx-act-nav a, .lx-act-nav a:visited { min-height: 44px; padding: 8px 11px; }
  .lx-depth-text { height: 470px; padding: 15px; font-size: 14px; }
  .lx-depth-chart-stage { padding: 15px 12px; }
  .lx-depth-chart-wide { display: none !important; }
  .lx-depth-chart-narrow { display: block !important; }
  .lx-depth-chart, .lx-new-phase, .lx-method { padding: 15px; }
  .lx-chunk-panel { border-radius: 17px; }
  .lx-chunk-overview { grid-template-columns: 1fr 1fr; }
  .lx-chunk-grid { display: block; }
  .lx-chunk-main { padding: 14px; border-right: 0; border-bottom: 1px solid var(--lx-line); }
  .lx-pipeline {
    padding: 14px;
  }
  .lx-pipeline-heading {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: flex-start;
    gap: 6px 10px;
  }
  .lx-pipeline-heading h3 {
    font-size: 13.5px;
    line-height: 1.3;
  }
  .lx-pipeline-heading > span {
    display: none;
  }
  .lx-pipeline-flow {
    grid-template-columns: 1fr;
    gap: 2px;
    margin-top: 10px;
  }
  .lx-pipeline-stage {
    position: relative;
    display: grid;
    min-height: 0;
    grid-template-columns: 14px minmax(0, 1fr);
    grid-template-rows: auto auto;
    align-content: center;
    justify-items: start;
    padding: 6px 0;
    border: 0;
    background: transparent;
    text-align: left;
  }
  .lx-pipeline-stage > div {
    display: none;
  }
  .lx-pipeline-stage::before {
    z-index: 1;
    grid-column: 1;
    grid-row: 1 / 3;
    align-self: start;
    width: 8px;
    height: 8px;
    margin-top: 5px;
    border: 2px solid var(--lx-surface-soft);
    border-radius: 50%;
    background: var(--lx-blue);
    box-shadow: 0 0 0 1px var(--lx-blue);
    content: "";
  }
  .lx-pipeline-stage:not(.lx-pipeline-result)::after {
    position: absolute;
    z-index: 0;
    top: 17px;
    bottom: -8px;
    left: 3px;
    width: 1px;
    background: var(--lx-line);
    content: "";
  }
  .lx-pipeline-result::before {
    background: var(--lx-purple);
    box-shadow: 0 0 0 1px var(--lx-purple);
  }
  .lx-pipeline-stage strong {
    grid-column: 2;
    margin-top: 0;
    font-size: 12.5px;
  }
  .lx-pipeline-stage small {
    grid-column: 2;
    margin-top: 2px;
    font-size: 10.5px;
    line-height: 1.3;
  }
  .lx-pipeline-connector { display: none; }
  .lx-pipeline-note {
    margin-top: 7px;
    font-size: 10.5px;
    text-align: left;
  }
  .lx-chunk-comparison {
    margin-right: -14px;
    margin-left: -14px;
    padding: 10px 4px;
    border-right: 0;
    border-left: 0;
    border-radius: 0;
  }
  .lx-chunk-chart { padding: 8px 2px; }
  .lx-chunk-chart-wide { display: none; }
  .lx-chunk-bars { display: block; }
  .lx-chunk-summary-wrap { display: none; }
  .lx-chunk-summary {
    display: block;
    min-width: 0;
    font-size: 13px;
  }
  .lx-chunk-summary caption {
    display: block;
    width: 100%;
    margin: 0 0 8px;
    padding: 0;
    border: 0;
    text-align: left;
    white-space: normal;
  }
  .lx-chunk-summary thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
  }
  .lx-chunk-summary tbody {
    display: grid;
    gap: 9px;
  }
  .lx-chunk-summary tbody tr {
    display: grid;
    gap: 4px;
    padding: 12px;
    border: 1px solid var(--lx-line);
    border-radius: 12px;
    background: var(--lx-surface);
  }
  .lx-chunk-summary th,
  .lx-chunk-summary td {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 4px 0;
    border: 0;
    text-align: right;
  }
  .lx-chunk-summary tbody th {
    display: block;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--lx-line);
    border-left: 0;
    color: var(--lx-blue);
    font-size: 15px;
    text-align: left;
  }
  .lx-chunk-summary td::before {
    color: var(--lx-muted);
    content: attr(data-label);
    font-size: 11px;
    font-weight: 700;
    text-align: left;
  }
  .lx-chunk-summary tbody tr[data-selected="true"] {
    border-color: var(--lx-purple);
    background: rgba(109, 74, 255, .07);
  }
  .lx-chunk-reader .lx-depth-text { height: 470px; }
  .lx-chunk-side > section { padding: 15px; }
}
@media (max-height: 540px) {
  .lx-concept-overview .lx-concept-tools button.lx-present-btn,
  .lx-concept-overview .lx-booth-footer p.lx-booth-keys,
  .lx-booth-qr {
    display: none;
  }
}
@media (max-width: 520px) {
  #task-picker > .wrap:not([data-testid="status-tracker"]) {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  #run-live,
  #reset-preset {
    padding-left: 12px;
    padding-right: 12px;
    font-size: 13.5px;
  }
}
@media (prefers-reduced-motion: reduce) {
  .lx-depth-text { scroll-behavior: auto; }
  .lx-hero a.lx-conference-badge:any-link,
  .lx-concept-overview .lx-concept-head code.lx-install-cmd,
  .lx-concept-overview .lx-booth-footer code.lx-install-cmd,
  .lx-concept-overview .lx-booth-footer a.lx-booth-github:any-link,
  .lx-concept-overview .lx-concept-tools button.lx-present-btn,
  .lx-concept-overview .lx-booth-bar button.lx-exit-btn,
  .lx-legend button.lx-legend-chip,
  .lx-pillars button.lx-pillar,
  .lx-theme-switch button.lx-theme-btn { transition: none; }
  .lx-hero a.lx-conference-badge:hover { transform: none; }
  .lx-pillars button.lx-pillar:hover { transform: none; }
  .lx-legend button.lx-legend-chip:hover { transform: none; }
  .lx-running-dot,
  .lx-star-count:not([hidden]),
  .lx-pipeline-dot,
  .lx-pipeline-workers i {
    animation: none;
  }
  .lx-pipeline-dot {
    left: calc(50% - 3px);
    opacity: 1;
  }
  .lx-report mark.lx-entity.lx-is-spotlight {
    animation: none;
    box-shadow:
      inset 0 -3px var(--lx-mark-accent, var(--lx-blue)),
      0 0 0 2px var(--lx-focus-ring);
  }
}
@media (forced-colors: active) {
  .lx-hero h1 span,
  .lx-concept-overview .lx-booth-bar span.lx-booth-wordmark {
    background-image: none;
    -webkit-text-fill-color: CanvasText;
    color: CanvasText;
  }
  .lx-concept-overview.lx-is-fullscreen,
  .lx-concept-overview.lx-is-fullscreen .lx-booth-bar {
    background-image: none;
  }
}
"""

_THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate").set(
    body_background_fill="#f4f7fc",
    body_background_fill_dark="#0b1020",
    body_text_color="#141e30",
    body_text_color_dark="#eef3ff",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#aebbd0",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#151c2b",
    background_fill_secondary="#f8fafd",
    background_fill_secondary_dark="#111827",
    border_color_primary="#d0dbe9",
    border_color_primary_dark="#303b50",
    block_background_fill="#ffffff",
    block_background_fill_dark="#151c2b",
    block_border_color="#d0dbe9",
    block_border_color_dark="#303b50",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="#141e30",
    block_label_text_color_dark="#eef3ff",
    block_label_padding="0",
    block_label_margin="0 0 6px 0",
    block_label_radius="0px",
    input_background_fill="#ffffff",
    input_background_fill_dark="#111827",
    input_border_color="#c6d3e5",
    input_border_color_dark="#36445e",
    checkbox_background_color="#ffffff",
    checkbox_background_color_dark="#111827",
    checkbox_border_color="#64748b",
    checkbox_border_color_dark="#64748b",
    checkbox_border_color_hover="#0b57d0",
    checkbox_border_color_hover_dark="#8ab4f8",
    table_even_background_fill="#ffffff",
    table_even_background_fill_dark="#151c2b",
    table_odd_background_fill="#f8fafd",
    table_odd_background_fill_dark="#111827",
    table_border_color="#d0dbe9",
    table_border_color_dark="#303b50",
    button_primary_background_fill="#0b57d0",
    button_primary_background_fill_dark="#2563eb",
    button_primary_background_fill_hover="#0842a0",
    button_primary_background_fill_hover_dark="#1d4ed8",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
)


def _python_snippet(
    source: str,
    prompt: str,
    example_text: str,
    example_extractions: list[dict[str, Any]],
) -> str:
    extraction_lines = []
    for item in example_extractions:
        extraction_lines.append(
            "            lx.data.Extraction(\n"
            f'                extraction_class={item["extraction_class"]!r},\n'
            f'                extraction_text={item["extraction_text"]!r},\n'
            f'                attributes={pformat(item["attributes"], width=70)},\n'
            "            ),"
        )
    extractions = "\n".join(extraction_lines)
    return f"""import langextract as lx

prompt = {prompt!r}
examples = [
    lx.data.ExampleData(
        text={example_text!r},
        extractions=[
{extractions}
        ],
    )
]

result = lx.extract(
    text_or_documents={source!r},
    prompt_description=prompt,
    examples=examples,
    model_id={_MODEL_ID!r},
)
"""


def _payload_outputs(payload: DemoPayload) -> tuple[Any, ...]:
    examples = json.loads(payload.example_json)
    return (
        payload.source,
        payload.prompt,
        payload.example_text,
        payload.example_json,
        payload.highlighted_html,
        payload.rows,
        payload.structured,
        _python_snippet(payload.source, payload.prompt, payload.example_text, examples),
        payload.status,
    )


def load_preset(name: str) -> tuple[Any, ...]:
    """Loads a reviewed cached example without making a model request."""
    return _payload_outputs(preset_payload(name))


def show_running_status() -> str:
    """Returns immediate progress copy before a live model request starts."""
    return (
        '<span class="lx-running-dot" aria-hidden="true"></span>'
        "**Running live extraction…**  \n"
        "Grounding each extraction against the exact source text."
    )


def show_failed_status() -> str:
    """Returns stable status copy when a live model request fails."""
    return (
        "**Live extraction could not be completed.**  \n"
        "Your inputs are preserved. Adjust the task or try again in a moment."
    )


def _begin_live_run() -> tuple[
    str,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    return (
        show_running_status(),
        gr.update(interactive=False, value="Running live extraction…"),
        gr.update(interactive=False),
        gr.update(interactive=False),
    )


def _reset_run_button() -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    return (
        gr.update(interactive=True, value="Run live extraction"),
        gr.update(interactive=True),
        gr.update(interactive=True),
    )


def _fail_live_run() -> tuple[
    str,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    return show_failed_status(), *_reset_run_button()


def _enforce_rate_limit(request: gr.Request | None) -> None:
    headers = getattr(request, "headers", None)
    forwarded_for = headers.get("x-forwarded-for") if headers is not None else None
    forwarded_client = (
        forwarded_for.split(",", maxsplit=1)[0].strip()
        if isinstance(forwarded_for, str)
        else ""
    )
    client = getattr(request, "client", None)
    client_id = forwarded_client or getattr(client, "host", None) or "anonymous"
    now = time.monotonic()
    with _RATE_LOCK:
        if len(_REQUEST_TIMES) >= _MAX_RATE_LIMIT_CLIENTS and client_id not in _REQUEST_TIMES:
            stale_clients = [
                key
                for key, times in _REQUEST_TIMES.items()
                if not times or now - times[-1] >= _RATE_WINDOW_SECONDS
            ]
            for key in stale_clients:
                del _REQUEST_TIMES[key]
            while len(_REQUEST_TIMES) >= _MAX_RATE_LIMIT_CLIENTS:
                oldest_key = min(
                    _REQUEST_TIMES,
                    key=lambda key: _REQUEST_TIMES[key][-1]
                    if _REQUEST_TIMES[key]
                    else float("-inf"),
                )
                del _REQUEST_TIMES[oldest_key]
        recent = _REQUEST_TIMES[client_id]
        while recent and now - recent[0] >= _RATE_WINDOW_SECONDS:
            recent.popleft()
        if len(recent) >= _LIVE_RUNS_PER_HOUR:
            unit = "extraction" if _LIVE_RUNS_PER_HOUR == 1 else "extractions"
            raise ValueError(
                f"This public demo allows {_LIVE_RUNS_PER_HOUR} live {unit} "
                "per hour per visitor."
            )
        recent.append(now)


def run_extraction(
    source: str,
    prompt: str,
    example_text: str,
    example_json: str,
    request: gr.Request | None = None,
) -> tuple[str, list[list[str]], list[dict[str, Any]], str, str]:
    """Runs LangExtract and returns grounded HTML, a table, JSON, code, and status."""
    try:
        source = validate_source(source)
        prompt = validate_prompt(prompt)
        parsed_examples = parse_example_json(example_text, example_json)
        api_key = os.environ.get("LANGEXTRACT_API_KEY")
        if not api_key:
            raise ValueError(
                "Live extraction is not configured yet. Explore a reviewed example "
                "or ask the Space owner to add LANGEXTRACT_API_KEY as a secret."
            )
        _enforce_rate_limit(request)
        examples = [
            lx.data.ExampleData(
                text=example_text,
                extractions=[
                    lx.data.Extraction(
                        extraction_class=item["extraction_class"],
                        extraction_text=item["extraction_text"],
                        attributes=item["attributes"],
                    )
                    for item in parsed_examples
                ],
            )
        ]
        result = lx.extract(
            text_or_documents=source,
            prompt_description=prompt,
            examples=examples,
            model_id=_MODEL_ID,
            api_key=api_key,
            temperature=0.0,
            max_char_buffer=3_000,
            max_workers=2,
            language_model_params={
                "http_options": {"timeout": _LIVE_TIMEOUT_MS},
                "max_retries": 1,
            },
            show_progress=False,
        )
        records = records_from_extractions(source, result.extractions)
        grounded_count = sum(record.start is not None for record in records)
        guidance = ""
        if not records:
            guidance = (
                "  \nNo extractions found. Try more specific instructions or a "
                "richer few-shot example."
            )
        status = (
            f"**Live extraction · {len(records)} extractions · "
            f"{grounded_count} grounded · {_MODEL_ID}**{guidance}"
        )
        return (
            render_report_html(source, records),
            records_to_rows(records),
            records_to_json(records),
            _python_snippet(source, prompt, example_text, parsed_examples),
            status,
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    except (
        Exception
    ) as error:  # Provider failures should not leak internals to visitors.
        _LOGGER.error("LangExtract live request failed: %s", type(error).__name__)
        raise gr.Error(
            "The live extraction could not be completed. Try a reviewed example or "
            "retry in a moment."
        ) from None


def _load_cached_panel(
    panel_html: str,
    is_loaded: bool,
) -> tuple[str | dict[str, Any], bool | dict[str, Any]]:
    """Returns a cached panel once for the current browser session."""
    if is_loaded:
        return gr.skip(), gr.skip()
    return panel_html, True


_PANEL_LOADING_HTML = """
<section class="lx-panel-loading" role="status" aria-live="polite">
  <span class="lx-panel-loading-mark" aria-hidden="true"></span>
  <div>
    <strong>Loading annotated play</strong>
    <span>Preparing the complete source-grounded view.</span>
  </div>
</section>
"""


_INITIAL = preset_payload("Literature")
_INITIAL_EXAMPLES = json.loads(_INITIAL.example_json)
if _DEPTH_LAB is not None:
    _DEPTH_PANELS = {
        milestone: build_depth_panel_html(_DEPTH_LAB, milestone)
        for milestone in MILESTONES
    }
else:
    _DEPTH_PANELS = {}
if _CHUNK_LAB is not None:
    depth_first_pass_count = (
        _DEPTH_LAB.counts_by_pass[0] if _DEPTH_LAB is not None else None
    )
    _CHUNK_PANELS = {
        buffer_size: build_chunk_lab_html(
            _CHUNK_LAB,
            buffer_size,
            depth_first_pass_count=depth_first_pass_count,
        )
        for buffer_size in BUFFER_SIZES
    }
else:
    _CHUNK_PANELS = {}

# Bound inside the Blocks context below when the chunk lab is available.
_DEFAULT_CHUNK_PANEL: gr.HTML | None = None
_DEFAULT_CHUNK_STATE: gr.State | None = None

# Gradio wraps gr.HTML output in `prose gradio-style`, and the resulting
# `.gradio-container-<version> .prose *` rules outrank the authored
# single-class selectors above, repainting 70+ declarations: the hero drops
# from 51px to 26px and its gradient is covered by the theme's body colour.
# This only reproduces on the Space, which serves _CSS verbatim. A local run
# instead rewrites every selector to `.gradio-container.gradio-container-<ver>
# .contain <selector>`, lifting the authored rules above the theme, so the
# whole class of conflict is invisible there. Verify cascade changes against a
# deployed build. The authored CSS styles these panels end to end, so opt out
# of the default layer rather than bumping every rule past it.
_LX_HTML = partial(gr.HTML, apply_default_css=False)

with gr.Blocks(title="LangExtract · Grounded extraction") as demo:
    _LX_HTML(
        f"""
        <section class="lx-hero">
          <div class="lx-hero-copy">
            <div class="lx-hero-top">
              <div class="lx-eyebrow-group">
                <p class="lx-eyebrow">Open-source grounded extraction</p>
                <a class="lx-conference-badge" href="https://research.google/conferences-and-events/google-at-neurips-2026-sydney/" target="_blank" rel="noopener noreferrer" aria-label="NeurIPS 2026 · Google Booth #108: view Google at NeurIPS 2026 Sydney schedule">NeurIPS 2026 · Google <span class="lx-nowrap">Booth #108 <span aria-hidden="true">↗</span></span></a>
              </div>
              <div class="lx-theme-switch" role="group" aria-label="Color theme">
                <button type="button" class="lx-theme-btn" data-theme-choice="light" aria-label="Light theme" aria-pressed="false"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg><span>Light</span></button>
                <button type="button" class="lx-theme-btn" data-theme-choice="dark" aria-label="Dark theme" aria-pressed="false"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg><span>Dark</span></button>
              </div>
            </div>
            <h1><span>LangExtract</span></h1>
            <p>Turn unstructured text into source-grounded structured data.<span
            class="lx-hero-detail"> Define the task, then inspect every
            extraction against its exact source words.</span></p>
            <nav class="lx-links" aria-label="LangExtract resources">
              <a class="lx-link-primary lx-star" href="https://github.com/google/langextract" target="_blank" rel="noopener noreferrer"><span class="lx-github-label">View on GitHub <span class="lx-github-arrow" aria-hidden="true">↗</span></span><span class="lx-star-count" data-star-count="true" id="lx-star-count" hidden><span class="lx-star-symbol" aria-hidden="true">★</span><span class="lx-star-number"></span></span></a>
              <a href="https://developers.googleblog.com/en/introducing-langextract-a-gemini-powered-information-extraction-library" target="_blank" rel="noopener noreferrer" aria-label="Google release blog: official LangExtract announcement on the Google Developers Blog">Google release blog <span aria-hidden="true">↗</span></a>
              <a href="https://pypi.org/project/langextract/" target="_blank" rel="noopener noreferrer">PyPI <span aria-hidden="true">↗</span></a>
              <a class="lx-share-x" href="https://x.com/intent/post?text=Checking%20out%20LangExtract%20with%20%40AkshayGoelMD%20at%20%40GoogleResearch%20Booth%20%23108%20%28%23NeurIPS2026%20Sydney%29%3A%20open-source%20Python%20library%20for%20LLM%20extraction%20with%20exact%20source%20grounding.%0A%0Ahttps%3A%2F%2Fgoogle-langextract.hf.space%2F%3Fneurips26" target="_blank" rel="noopener noreferrer" aria-label="Share at NeurIPS: post the LangExtract demo on X"><svg class="lx-share-icon" width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z"/></svg><span>Share at NeurIPS</span><span class="lx-github-arrow" aria-hidden="true">↗</span></a>
            </nav>
          </div>
          <aside class="lx-demo-qr" aria-label="Open this demo on your phone">
            <img src="data:image/png;base64,{_DEMO_QR_DATA}"
                 alt="QR code for the LangExtract demo" width="132" height="132">
            <strong>Scan to open this demo</strong>
            <span>google-langextract.hf.space</span>
          </aside>
        </section>
        <section class="lx-concept-overview" aria-labelledby="lx-concept-title">
          <div class="lx-booth-bar">
            <div class="lx-booth-brand">
              <span class="lx-booth-wordmark">LangExtract</span>
              <span class="lx-booth-badge">NeurIPS 2026 · Google Booth #108</span>
            </div>
            <div class="lx-booth-actions">
              <div class="lx-theme-switch" role="group" aria-label="Color theme">
                <button type="button" class="lx-theme-btn" data-theme-choice="light" aria-label="Light theme" aria-pressed="false"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg><span>Light</span></button>
                <button type="button" class="lx-theme-btn" data-theme-choice="dark" aria-label="Dark theme" aria-pressed="false"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg><span>Dark</span></button>
              </div>
              <button type="button" class="lx-exit-btn" id="lx-exit-present-btn" aria-keyshortcuts="F Escape" aria-label="Exit fullscreen">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>
                <span>Exit</span>
              </button>
            </div>
          </div>
          <div class="lx-concept-head">
            <h2 class="lx-concept-heading" id="lx-concept-title">Overview</h2>
            <div class="lx-concept-tools">
              <div class="lx-install-wrap">
                <code class="lx-install-cmd" tabindex="0" role="button" aria-label="pip install langextract: select install command">pip install langextract</code>
                <span class="lx-install-feedback" role="status" aria-live="polite"></span>
              </div>
              <button type="button" class="lx-present-btn" id="lx-present-btn" aria-keyshortcuts="F" title="Open fullscreen presentation (F)" aria-label="Fullscreen: open overview in booth presentation mode">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
                <span>Fullscreen</span>
              </button>
            </div>
          </div>
          <div class="lx-concept-shell">
            <iframe
              class="lx-concept-frame"
              title="How LangExtract works"
              srcdoc="{_CONCEPT_SRCDOC}"
              sandbox="allow-scripts allow-same-origin"
              loading="eager"
            ></iframe>
          </div>
          <div class="lx-booth-footer">
            <div class="lx-booth-meta">
              <p class="lx-booth-tagline">Grounded structured extraction with exact source spans</p>
              <div class="lx-booth-pills">
                <a class="lx-booth-github" href="https://github.com/google/langextract" target="_blank" rel="noopener noreferrer">
                  <svg class="lx-booth-gh-icon" width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.57.1.78-.25.78-.55 0-.27-.01-1.18-.02-2.14-3.2.69-3.87-1.36-3.87-1.36-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.68 0-1.25.45-2.28 1.19-3.08-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11.02 11.02 0 0 1 5.78 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.8 1.19 1.83 1.19 3.08 0 4.41-2.69 5.38-5.25 5.67.41.36.78 1.06.78 2.13 0 1.54-.01 2.78-.01 3.16 0 .31.21.66.79.55A11.5 11.5 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z"/></svg>
                  <span>google/langextract</span>
                  <span class="lx-star-count lx-booth-star-count" data-star-count="true" hidden><span class="lx-star-symbol" aria-hidden="true">★</span><span class="lx-star-number"></span></span>
                </a>
                <div class="lx-install-wrap">
                  <code class="lx-install-cmd" tabindex="0" role="button" aria-label="pip install langextract: select install command">pip install langextract</code>
                  <span class="lx-install-feedback" role="status" aria-live="polite"></span>
                </div>
              </div>
              <p class="lx-booth-keys" aria-hidden="true"><span>← →</span> step · <span>Space</span> pause · <span>F / Esc</span> exit</p>
            </div>
            <div class="lx-booth-qr" role="group" aria-label="Scan to try live demo">
              <div class="lx-booth-qr-frame"></div>
              <div class="lx-booth-qr-copy">
                <strong>Scan to try live</strong>
                <span>google-langextract.hf.space</span>
              </div>
            </div>
          </div>
          <div class="lx-summary-strip" role="region" aria-label="What LangExtract does">
            <p class="lx-summary-lead"><strong>LangExtract</strong> extracts
            structured entities and attributes from unstructured text using
            few-shot examples, grounding every output to its exact character
            span across Gemini, other cloud, or local models.</p>
            <div class="lx-pillars">
              <button type="button" class="lx-pillar" data-jump-tab="examples">
                <span class="lx-pillar-title">Exact source grounding</span>
                <span class="lx-pillar-body">Maps every extraction to verbatim character offsets for instant verification.</span>
                <span class="lx-pillar-cta">Try Playground <span aria-hidden="true">↓</span></span>
              </button>
              <button type="button" class="lx-pillar" data-jump-tab="context-size">
                <span class="lx-pillar-title">Chunked long documents</span>
                <span class="lx-pillar-body">Splits long inputs into focused parallel requests to preserve recall.</span>
                <span class="lx-pillar-cta">See Optimized Context <span aria-hidden="true">↓</span></span>
              </button>
              <button type="button" class="lx-pillar" data-jump-tab="multi-pass">
                <span class="lx-pillar-title">Multi-pass recall &amp; any LLM</span>
                <span class="lx-pillar-body">Runs sequential passes to surface missed mentions without fine-tuning.</span>
                <span class="lx-pillar-cta">See Multi-pass <span aria-hidden="true">↓</span></span>
              </button>
            </div>
          </div>
        </section>
        """
    )
    # Playground opens first: it is the only lab that carries no annotated
    # play, so arrivals paint without waiting on a 660 KB panel fetch.
    with gr.Tabs(selected="examples", elem_id="lab-tabs"):
        with gr.Tab(
            "Optimized Context",
            id="context-size",
            elem_classes=["lx-lab-panel"],
        ) as context_size_tab:
            if _CHUNK_LAB is not None:
                _LX_HTML(
                    f"""
                    <section class="lx-depth-intro">
                      <div>
                        <p class="lx-eyebrow">Long document example</p>
                        <h2>Leverage smaller contexts</h2>
                        <p>Context size here means characters per request, not the
                        model's context-window limit. LangExtract splits the input
                        into parallel requests and grounds every result to exact
                        source words. Smaller contexts let each call focus on
                        fewer tokens, which can improve recall. LangExtract
                        parallelizes that work across more model requests.</p>
                      </div>
                      <div class="lx-depth-badges"
                           aria-label="Optimized Context lab characteristics">
                        <span>Four context sizes</span>
                        <span>Three runs each</span>
                        <span>Parallel extraction across the input</span>
                      </div>
                    </section>
                    """
                )
                _LX_HTML(
                    '<p class="lx-depth-control-label">'
                    "Context size per request · characters</p>"
                )
                with gr.Tabs(selected="chunk-200", elem_id="chunk-tabs"):
                    for buffer_size in BUFFER_SIZES:
                        with gr.Tab(
                            f"{buffer_size:,}",
                            id=f"chunk-{buffer_size}",
                            elem_classes=["lx-chunk-tab-panel"],
                        ) as chunk_tab:
                            chunk_panel = _LX_HTML(_PANEL_LOADING_HTML)
                            chunk_panel_loaded = gr.State(False)
                            if buffer_size == BUFFER_SIZES[0]:
                                # Selected on arrival, so demo.load fills it in
                                # after the first paint. Binding select as well
                                # would race that load with a duplicate fetch,
                                # and the value persists across tab switches.
                                _DEFAULT_CHUNK_PANEL = chunk_panel
                                _DEFAULT_CHUNK_STATE = chunk_panel_loaded
                                continue
                            chunk_tab.select(
                                fn=partial(
                                    _load_cached_panel,
                                    _CHUNK_PANELS[buffer_size],
                                ),
                                inputs=chunk_panel_loaded,
                                outputs=[chunk_panel, chunk_panel_loaded],
                                queue=False,
                                show_progress="hidden",
                                api_name=False,
                            )
            else:
                _LX_HTML(
                    """
                    <section class="lx-depth-unavailable" role="status">
                      <strong>Context-size artifacts are unavailable.</strong>
                      The Multi-pass lab and live examples remain available.
                    </section>
                    """
                )

        with gr.Tab(
            "Multi-pass",
            id="multi-pass",
            elem_classes=["lx-lab-panel"],
        ) as multi_pass_tab:
            if _DEPTH_LAB is not None:
                _LX_HTML(
                    f"""
                    <section class="lx-depth-intro">
                      <div>
                        <p class="lx-eyebrow">Long document example</p>
                        <h2>Explore multi-pass extraction</h2>
                        <p>LangExtract can make multiple passes over the same text to
                        surface additional grounded mentions. Compare cumulative
                        results after 1, 3, 5, and 10 passes across the complete
                        input, using
                        {int(_DEPTH_LAB.settings["max_char_buffer"]):,} characters
                        per request. It never uses one giant context. See
                        Optimized Context for how request size affects recall.</p>
                      </div>
                      <div class="lx-depth-badges"
                           aria-label="Multi-pass lab characteristics">
                        <span>1, 3, 5, and 10 passes</span>
                        <span>{int(_DEPTH_LAB.workload["source_chunks_per_pass"]):,}
                        requests per pass</span>
                        <span>{int(_DEPTH_LAB.settings["max_char_buffer"]):,}
                        characters per request</span>
                      </div>
                    </section>
                    """
                )
                _LX_HTML(
                    '<p class="lx-depth-control-label">Extraction depth</p>'
                )
                with gr.Tabs(selected="pass-1", elem_id="pass-tabs"):
                    depth_tabs = {}
                    depth_panels = {}
                    depth_panel_states = {}
                    for milestone in MILESTONES:
                        pass_label = (
                            "1 pass" if milestone == 1 else f"{milestone} passes"
                        )
                        with gr.Tab(
                            pass_label,
                            id=f"pass-{milestone}",
                            elem_classes=["lx-pass-panel"],
                        ) as depth_tab:
                            depth_tabs[milestone] = depth_tab
                            depth_panels[milestone] = _LX_HTML(
                                _PANEL_LOADING_HTML
                            )
                            depth_panel_states[milestone] = gr.State(False)
                    for milestone in MILESTONES[1:]:
                        depth_tabs[milestone].select(
                            fn=partial(
                                _load_cached_panel,
                                _DEPTH_PANELS[milestone],
                            ),
                            inputs=depth_panel_states[milestone],
                            outputs=[
                                depth_panels[milestone],
                                depth_panel_states[milestone],
                            ],
                            queue=False,
                            show_progress="hidden",
                            api_name=False,
                        )
                multi_pass_tab.select(
                    fn=partial(
                        _load_cached_panel,
                        _DEPTH_PANELS[MILESTONES[0]],
                    ),
                    inputs=depth_panel_states[MILESTONES[0]],
                    outputs=[
                        depth_panels[MILESTONES[0]],
                        depth_panel_states[MILESTONES[0]],
                    ],
                    queue=False,
                    show_progress="hidden",
                    api_name=False,
                )
            else:
                _LX_HTML(
                    """
                    <section class="lx-depth-unavailable" role="status">
                      <strong>Multi-pass artifacts are unavailable.</strong>
                      The Optimized Context lab and live examples remain available.
                    </section>
                    """
                )

        with gr.Tab(
            "Playground",
            id="examples",
            elem_classes=["lx-lab-panel"],
        ):
            _LX_HTML(
                f"""
                <section class="lx-live-bridge">
                  <p class="lx-eyebrow">Edit · run · verify</p>
                  <h2>Teach the model with an example</h2>
                  <p>Pick a starting task, then edit the source text,
                  instructions, or few-shot example. Run live extraction with
                  {_MODEL_ID} and check every extraction against its source
                  span.</p>
                </section>
                """
            )
            preset = gr.Radio(
                choices=list(PRESET_NAMES),
                value="Literature",
                label="Choose a task",
                elem_id="task-picker",
            )

            with gr.Row(equal_height=False, elem_classes=["lx-workspace"]):
                with gr.Column(
                    scale=5,
                    min_width=340,
                    elem_classes=["lx-inputs"],
                ):
                    source = gr.Textbox(
                        value=_INITIAL.source,
                        label="Source text",
                        lines=8,
                        max_lines=18,
                        placeholder="Paste text to structure…",
                    )
                    prompt = gr.Textbox(
                        value=_INITIAL.prompt,
                        label="Extraction instructions",
                        lines=3,
                        max_lines=8,
                    )
                    with gr.Accordion(
                        "Few-shot example",
                        open=True,
                    ):
                        example_text = gr.Textbox(
                            value=_INITIAL.example_text,
                            label="Example source text",
                            lines=4,
                        )
                        example_json = gr.Code(
                            value=_INITIAL.example_json,
                            language="json",
                            label="Example extractions",
                            lines=14,
                            buttons=["copy"],
                        )
                    with gr.Row(elem_classes=["lx-run-actions"]):
                        run_button = gr.Button(
                            "Run live extraction",
                            variant="primary",
                            elem_id="run-live",
                            scale=3,
                        )
                        reset_button = gr.Button(
                            "Reset",
                            variant="secondary",
                            elem_id="reset-preset",
                            scale=1,
                            min_width=96,
                        )

                with gr.Column(
                    scale=7,
                    min_width=420,
                    elem_classes=["lx-results"],
                ):
                    status = gr.Markdown(
                        _INITIAL.status,
                        elem_classes=["lx-status"],
                    )
                    with gr.Tabs():
                        with gr.Tab("Report"):
                            highlighted = _LX_HTML(_INITIAL.highlighted_html)
                        with gr.Tab("Table"):
                            table = gr.Dataframe(
                                value=_INITIAL.rows,
                                headers=_TABLE_HEADERS,
                                datatype=["str", "str", "str", "str", "str"],
                                column_widths=["128px", "185px", "195px", "96px", "108px"],
                                interactive=False,
                                wrap=True,
                            )
                        with gr.Tab("JSON"):
                            structured = gr.JSON(
                                value=_INITIAL.structured,
                                label="Extractions",
                            )
                        with gr.Tab("Python"):
                            code = gr.Code(
                                value=_python_snippet(
                                    _INITIAL.source,
                                    _INITIAL.prompt,
                                    _INITIAL.example_text,
                                    _INITIAL_EXAMPLES,
                                ),
                                language="python",
                                interactive=False,
                                label="Reproduce this task",
                                buttons=["copy"],
                            )

    gr.Markdown(
        "LangExtract is an open-source library for information extraction. "
        "Model output can be incomplete or incorrect; verify results against "
        "the highlighted source evidence.",
        elem_classes=["footer-note"],
    )

    preset_outputs = [
        source,
        prompt,
        example_text,
        example_json,
        highlighted,
        table,
        structured,
        code,
        status,
    ]
    preset.change(
        fn=load_preset,
        inputs=preset,
        outputs=preset_outputs,
        api_name="load_preset",
        show_progress="hidden",
    )
    reset_button.click(
        fn=load_preset,
        inputs=preset,
        outputs=preset_outputs,
        queue=False,
        show_progress="hidden",
        api_name=False,
    )
    run_event = run_button.click(
        fn=_begin_live_run,
        inputs=None,
        outputs=[status, run_button, reset_button, preset],
        queue=False,
        show_progress="hidden",
        api_name=False,
    )
    live_event = run_event.then(
        fn=run_extraction,
        inputs=[source, prompt, example_text, example_json],
        outputs=[highlighted, table, structured, code, status],
        concurrency_limit=2,
        show_progress="hidden",
        api_name="extract",
    )
    live_event.success(
        fn=_reset_run_button,
        inputs=None,
        outputs=[run_button, reset_button, preset],
        queue=False,
        show_progress="hidden",
        api_name=False,
    )
    live_event.failure(
        fn=_fail_live_run,
        inputs=None,
        outputs=[status, run_button, reset_button, preset],
        queue=False,
        show_progress="hidden",
        api_name=False,
    )

    if _DEFAULT_CHUNK_PANEL is not None:
        # chunk-200 is pre-selected inside this lab, so its own tab never fires
        # a select. Hang the fetch off the parent instead: opening the lab is
        # the first moment the panel can be seen, and arrivals that stay in the
        # Playground never pay for it.
        context_size_tab.select(
            fn=partial(
                _load_cached_panel,
                _CHUNK_PANELS[BUFFER_SIZES[0]],
            ),
            inputs=_DEFAULT_CHUNK_STATE,
            outputs=[_DEFAULT_CHUNK_PANEL, _DEFAULT_CHUNK_STATE],
            queue=False,
            show_progress="hidden",
            api_name=False,
        )

demo.queue(default_concurrency_limit=2, max_size=20)

if __name__ == "__main__":
    demo.launch(
        theme=_THEME,
        css=_CSS,
        head=_STAR_SCRIPT,
        mcp_server=True,
        ssr_mode=False,
        app_kwargs=_APP_KWARGS,
    )
