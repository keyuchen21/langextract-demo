---
title: LangExtract
emoji: 🔎
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
python_version: "3.12"
license: apache-2.0
header: mini
fullWidth: true
pinned: false
short_description: Grounded structured extraction with LangExtract
thumbnail: https://huggingface.co/spaces/google/langextract/resolve/main/assets/langextract-social-card.png
tags:
  - langextract
  - gemini
  - information-extraction
  - structured-data
  - source-grounding
---

# LangExtract interactive demo

Explore [LangExtract](https://github.com/google/langextract), Google's
open-source Python library for extracting structured information from
unstructured text with exact source grounding.

The Space opens on the interactive Playground with three reviewed extraction
tasks that work without an API call. Visitors can edit the source,
instructions, and few-shot example before running a live extraction. Two
measured long-context labs over the complete text of *Romeo and Juliet* are
also included: Optimized Context compares four request sizes, and Multi-pass
shows extraction depth across ten passes.

## Space configuration

Live extraction requires this Space secret:

```text
LANGEXTRACT_API_KEY=<Gemini API key>
```

Optional public configuration:

```text
MODEL_ID=gemini-3.5-flash
```

The app is intentionally CPU-only because inference runs through the Gemini
API. Public live runs are bounded by input limits, queue concurrency, and an
in-memory per-visitor rate limit.

## Links

- [LangExtract on GitHub](https://github.com/google/langextract)
- [LangExtract release blog](https://developers.googleblog.com/en/introducing-langextract-a-gemini-powered-information-extraction-library)
- [LangExtract on PyPI](https://pypi.org/project/langextract/)

LangExtract is not an officially supported Google product. Model output can be
incomplete or incorrect; verify extractions against the grounded source spans.
