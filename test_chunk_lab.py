import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from chunk_lab import (
    DEFAULT_CHUNK_ROOT,
    build_chunk_lab_html,
    load_chunk_lab,
)
from scripts.build_chunk_lab import (
    BUFFER_SIZES,
    EXTRACTION_PASSES,
    RUNS_PER_SIZE,
    _raw_run_path,
)


class ChunkExperimentContractTest(unittest.TestCase):

    def test_controlled_experiment_uses_four_buffers_and_repeated_single_passes(self):
        self.assertEqual(BUFFER_SIZES, (200, 500, 1000, 3000))
        self.assertEqual(RUNS_PER_SIZE, 3)
        self.assertEqual(EXTRACTION_PASSES, 1)

    def test_each_buffer_and_run_has_an_independent_resumable_raw_path(self):
        root = Path("raw")

        paths = {
            _raw_run_path(root, buffer_size, run_number)
            for buffer_size in BUFFER_SIZES
            for run_number in range(1, RUNS_PER_SIZE + 1)
        }

        self.assertEqual(len(paths), 12)
        self.assertIn(root / "buffer_200_run_1.jsonl", paths)
        self.assertIn(root / "buffer_500_run_1.jsonl", paths)
        self.assertIn(root / "buffer_3000_run_3.jsonl", paths)

    def test_builder_requires_an_explicit_campaign_directory(self):
        source = (
            Path(__file__).with_name("scripts") / "build_chunk_lab.py"
        ).read_text()

        self.assertIn('"--raw-dir"', source)
        self.assertIn("required=True", source)
        self.assertNotIn("args.output_dir / \"raw\"", source)


class ChunkArtifactTest(unittest.TestCase):

    def _write_fixture(self, root: Path) -> None:
        source = "Romeo greets Juliet and sighs."
        source_path = root / "romeo_and_juliet.txt"
        source_path.write_text(source)
        spans = [
            ("character", "Romeo", 0, 5),
            ("character", "Juliet", 13, 19),
            ("emotion", "sighs", 24, 29),
        ]
        counts_by_buffer = {
            200: (2, 3, 3),
            500: (1, 2, 2),
            1000: (2, 2, 3),
            3000: (1, 1, 2),
        }
        variants = {}
        union_keys_by_buffer = {}
        for buffer_size, counts in counts_by_buffer.items():
            runs = []
            union_keys = set()
            for run_number, count in enumerate(counts, start=1):
                records = [
                    {
                        "extraction_class": extraction_class,
                        "extraction_text": extraction_text,
                        "attributes": {},
                        "start": start,
                        "end": end,
                    }
                    for extraction_class, extraction_text, start, end in spans[:count]
                ]
                for record in records:
                    union_keys.add(
                        (
                            record["start"],
                            record["end"],
                            record["extraction_class"],
                            record["extraction_text"],
                        )
                    )
                records_path = (
                    root / f"buffer_{buffer_size}_run_{run_number}.records.json"
                )
                records_path.write_text(json.dumps(records))
                runs.append(
                    {
                        "run": run_number,
                        "records": records_path.name,
                        "sha256": hashlib.sha256(
                            records_path.read_bytes()
                        ).hexdigest(),
                        "count": count,
                        "duration_seconds": float(run_number),
                    }
                )
            union_keys_by_buffer[buffer_size] = union_keys
            variants[str(buffer_size)] = {
                "chunks_per_run": {200: 4, 500: 2, 1000: 1, 3000: 1}[
                    buffer_size
                ],
                "total_chunk_calls": {200: 12, 500: 6, 1000: 3, 3000: 3}[
                    buffer_size
                ],
                "run_counts": list(counts),
                "mean_count": sum(counts) / len(counts),
                "min_count": min(counts),
                "max_count": max(counts),
                "mean_duration_seconds": 2.0,
                "union_count": len(union_keys),
                "unique_to_buffer_count": 0,
                "runs": runs,
            }
        for buffer_size, union_keys in union_keys_by_buffer.items():
            other_keys = set().union(
                *(
                    keys
                    for other_size, keys in union_keys_by_buffer.items()
                    if other_size != buffer_size
                )
            )
            variants[str(buffer_size)]["unique_to_buffer_count"] = len(
                union_keys - other_keys
            )
        manifest = {
            "title": "Romeo and Juliet",
            "source_file": source_path.name,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "model_id": "test-model",
            "generated_at": "2026-07-24T00:00:00Z",
            "prompt": "Extract.",
            "settings": {
                "temperature": 0.5,
                "extraction_passes": 1,
                "runs_per_size": 3,
                "max_char_buffers": [200, 500, 1000, 3000],
                "run_order": "interleaved_by_repeat",
                "collection_protocol": "fresh_interleaved_matrix",
                "max_workers": 20,
                "batch_length": 20,
            },
            "excerpt": {
                "start": 0,
                "end": len(source),
                "anchor": "Romeo",
            },
            "workload": {
                "source_characters": len(source),
                "source_words": len(source.split()),
                "total_parse_warnings": 2,
                "provider_retry_count": 0,
            },
            "variants": variants,
        }
        (root / "manifest.json").write_text(json.dumps(manifest))

    def test_loader_validates_repeated_runs_and_exposes_full_union_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)

            lab = load_chunk_lab(root)

        self.assertEqual(lab.variant(500).run_counts, (1, 2, 2))
        self.assertEqual(lab.variant(500).run_durations, (1.0, 2.0, 3.0))
        self.assertAlmostEqual(lab.variant(1000).mean_count, 7 / 3)
        self.assertEqual(lab.variant(1000).union_count, 3)
        self.assertEqual(lab.workload["total_parse_warnings"], 2)
        self.assertEqual(
            [record.extraction_text for record in lab.variant(1000).union_records],
            ["Romeo", "Juliet", "sighs"],
        )
        self.assertEqual(
            [record.run_count for record in lab.variant(1000).union_records],
            [3, 3, 1],
        )

    def test_shipped_four_size_artifacts_pass_all_loader_checks(self):
        lab = load_chunk_lab(DEFAULT_CHUNK_ROOT)

        self.assertEqual(tuple(lab.variants), (200, 500, 1000, 3000))
        self.assertEqual(
            lab.settings["collection_protocol"],
            "fresh_interleaved_matrix",
        )
        self.assertEqual(
            {size: len(variant.run_counts) for size, variant in lab.variants.items()},
            {200: 3, 500: 3, 1000: 3, 3000: 3},
        )

    def test_loader_rejects_tampered_run_records(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            path = root / "buffer_1000_run_2.records.json"
            path.write_text("[]")

            with self.assertRaisesRegex(ValueError, "checksum"):
                load_chunk_lab(root)

    def test_loader_requires_the_fresh_four_size_collection_protocol(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            del manifest["variants"]["200"]
            manifest_path.write_text(json.dumps(manifest))

            with self.assertRaisesRegex(ValueError, "variant 200"):
                load_chunk_lab(root)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["settings"]["collection_protocol"] = "mixed_sessions"
            manifest_path.write_text(json.dumps(manifest))

            with self.assertRaisesRegex(ValueError, "controlled design"):
                load_chunk_lab(root)

    def test_cached_panel_explains_distribution_cost_and_limits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            lab = load_chunk_lab(root)

            rendered = build_chunk_lab_html(
                lab,
                1000,
                depth_first_pass_count=2,
            )

        self.assertIn("1,000-character contexts", rendered)
        self.assertIn("Three repeated runs", rendered)
        self.assertIn("Grounded mentions recovered per run", rendered)
        self.assertIn("Context cap per request", rendered)
        self.assertIn("Grounded mentions per run", rendered)
        self.assertIn(
            "Mean of three runs · range = lowest to highest run",
            rendered,
        )
        self.assertNotIn("Cumulative grounded mentions", rendered)
        self.assertIn('class="lx-chunk-chart lx-chunk-chart-wide"', rendered)
        self.assertNotIn("lx-chunk-chart-narrow", rendered)
        self.assertIn('class="lx-chunk-bars"', rendered)
        self.assertEqual(rendered.count('class="lx-bar-row"'), 4)
        self.assertEqual(rendered.count('aria-current="true"'), 1)
        self.assertEqual(rendered.count('data-size="200"'), 2)
        self.assertEqual(rendered.count('data-size="500"'), 2)
        self.assertEqual(rendered.count('data-size="1000"'), 2)
        self.assertEqual(rendered.count('data-size="3000"'), 2)
        self.assertEqual(rendered.count('class="lx-chunk-call-label"'), 4)
        self.assertEqual(rendered.count(" req/run</text>"), 4)
        self.assertIn('x1="80"', rendered)
        self.assertNotIn('x1="70"', rendered)
        self.assertRegex(
            rendered,
            r'data-size="200".*?x1="125\.0"',
        )
        self.assertIn("2–3", rendered)
        self.assertIn('class="lx-pipeline"', rendered)
        self.assertIn("How one run processes the input", rendered)
        self.assertIn("Parallel extraction", rendered)
        self.assertNotIn("Parallel workers", rendered)
        self.assertNotIn("up to 20 at once", rendered)
        self.assertNotIn("batches of 20", rendered)
        self.assertIn("Each result aligns to exact source text", rendered)
        self.assertNotIn("Each chunks", rendered)
        self.assertIn("×1 per run", rendered)
        self.assertNotIn(
            "Coverage and runtime across all nine measured runs",
            rendered,
        )
        self.assertNotIn("lx-chunk-scatter", rendered)
        self.assertNotIn("lx-scatter-point", rendered)
        comparison_index = rendered.index('class="lx-chunk-comparison"')
        pipeline_index = rendered.index('class="lx-pipeline"')
        reader_index = rendered.index('class="lx-depth-reader lx-chunk-reader"')
        self.assertLess(comparison_index, pipeline_index)
        self.assertLess(pipeline_index, reader_index)
        self.assertIn("<th>Run counts (3 runs)</th>", rendered)
        self.assertIn("Mean grounded mentions", rendered)
        self.assertIn("Requests per run", rendered)
        self.assertIn("Non-overlapping union", rendered)
        self.assertIn('class="lx-chunk-summary"', rendered)
        self.assertIn("Mean runtime", rendered)
        self.assertIn('data-label="Mean grounded mentions"', rendered)
        self.assertIn('data-label="Non-overlapping union"', rendered)
        self.assertIn("highlights never stack", rendered)
        self.assertNotIn("lx-chunk-comparison-card", rendered)
        self.assertNotIn("API calls", rendered)
        self.assertIn("Complete annotated play", rendered)
        self.assertIn(
            "Non-overlapping union across three runs",
            rendered,
        )
        self.assertIn("non-overlapping union of three runs", rendered)
        self.assertIn("Found in 1 of 3 runs", rendered)
        self.assertEqual(rendered.count("<mark"), 3)
        self.assertIn("its first pass found 2 grounded mentions", rendered)
        self.assertIn("inside the 2–3 range measured here", rendered)
        self.assertNotIn("uses this same 1,000-character setting", rendered)
        self.assertIn("uses the 1,000-character setting", rendered)
        self.assertIn("does not determine which setting is more accurate", rendered)
        self.assertIn("Everything except context size stays fixed.", rendered)
        self.assertIn(
            "2 of 24 request results could not be parsed and were excluded; "
            "no run needed a provider-level restart.",
            rendered,
        )
        self.assertNotIn("The model, prompt, examples,", rendered)
        self.assertIn(
            '<details class="lx-method"><summary>Method &amp; limitations</summary>',
            rendered,
        )
        self.assertNotIn('<details class="lx-method" open>', rendered)
        self.assertNotIn("Annotated balcony excerpt", rendered)
        self.assertNotIn("Download", rendered)
        self.assertNotIn("Processing", rendered)

        bar_figure = rendered[
            rendered.index('class="lx-chunk-bars"') :
            rendered.index("</figure>", rendered.index('class="lx-chunk-bars"'))
        ]
        for expected in (
            "2 · 3 · 3",
            "1 · 2 · 2",
            "2 · 2 · 3",
            "1 · 1 · 2",
            "2.7",
            "1.7",
            "2.3",
            "1.3",
            "Union 3",
            "4 requests/run",
            "2 requests/run",
            "1 request/run",
            "2.0s",
            "--lx-bar:100.0%",
            "--lx-bar:62.5%",
            "--lx-bar:87.5%",
            "--lx-bar:50.0%",
        ):
            self.assertIn(expected, bar_figure)
        selected_row = re.search(
            r'<li class="lx-bar-row" data-size="1000"[^>]*>',
            bar_figure,
        )
        self.assertIsNotNone(selected_row)
        self.assertIn('data-selected="true"', selected_row.group())
        self.assertIn('aria-current="true"', selected_row.group())

    def test_cross_lab_copy_only_claims_containment_when_true(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            lab = load_chunk_lab(root)

            rendered = build_chunk_lab_html(
                lab,
                1000,
                depth_first_pass_count=99,
            )

        self.assertNotIn("—inside the 2–3 range", rendered)
        self.assertIn(
            "For comparison, three independent runs here measured 2–3",
            rendered,
        )

    def test_full_play_reader_ids_are_unique_across_chunk_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            lab = load_chunk_lab(root)

            rendered = "".join(
                build_chunk_lab_html(lab, buffer_size)
                for buffer_size in (200, 500, 1000, 3000)
            )

        identifiers = re.findall(r' id="([^"]+)"', rendered)
        self.assertEqual(len(identifiers), len(set(identifiers)))
        for prefix in ("lx-c200", "lx-c500", "lx-c1000", "lx-c3000"):
            self.assertIn(f'id="{prefix}-reader"', rendered)
            self.assertIn(f'id="{prefix}-after-reader"', rendered)
            self.assertIn(f'id="{prefix}-mark-position"', rendered)
            self.assertIn(f'data-reader="{prefix}-reader"', rendered)

    def test_copy_never_confuses_byte_size_with_character_count(self):
        sources = (
            Path(__file__).with_name("app.py").read_text(),
            Path(__file__).with_name("chunk_lab.py").read_text(),
            Path(__file__).with_name("depth_lab.py").read_text(),
        )

        self.assertNotIn("144,500", "".join(sources))

    def test_lowest_desktop_range_label_clears_its_marker(self):
        source = Path(__file__).with_name("chunk_lab.py").read_text()

        self.assertIn("baseline_y - 3", source)

    def test_merge_records_ignores_zero_length_intervals(self):
        from chunk_lab import ChunkRecord, _merge_records

        merged = _merge_records(
            [
                [
                    ChunkRecord("character", "", {}, 5, 5),
                    ChunkRecord("character", "Romeo", {}, 5, 10),
                ]
            ]
        )
        self.assertEqual([r.extraction_text for r in merged], ["Romeo"])


if __name__ == "__main__":
    unittest.main()
