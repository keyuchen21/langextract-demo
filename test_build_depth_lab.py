import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from scripts import build_depth_lab
from scripts.build_depth_lab import (
    PASS_COUNT,
    _normalize_gutenberg_source,
    _parse_run_metadata,
    _raw_source_matches,
    _run_missing_passes,
)


class GutenbergSourceTest(unittest.TestCase):

    def test_normalization_returns_bare_work_and_preserves_offsets(self):
        downloaded = (
            "Project Gutenberg metadata\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK 1513 ***\n"
            "THE PLAY\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK 1513 ***\n"
            "Section 1. General Terms of Use\n"
        )
        marked_work = downloaded[
            downloaded.index("*** START") :
            downloaded.index("*** END") + len(
                "*** END OF THE PROJECT GUTENBERG EBOOK 1513 ***"
            ) + 1
        ]

        normalized = _normalize_gutenberg_source(downloaded)

        self.assertEqual(len(normalized), len(marked_work))
        self.assertNotIn("Project Gutenberg metadata", normalized)
        self.assertNotIn("*** START OF THE PROJECT", normalized)
        self.assertNotIn("*** END OF THE PROJECT", normalized)
        self.assertNotIn("Section 1. General Terms of Use", normalized)
        self.assertIn("THE PLAY", normalized)

    def test_raw_pass_may_match_the_pre_sanitized_source(self):
        raw_source = (
            "*** START OF THE PROJECT GUTENBERG EBOOK 1513 ***\n"
            "THE PLAY\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK 1513 ***\n"
        )
        sanitized_source = (
            " " * len("*** START OF THE PROJECT GUTENBERG EBOOK 1513 ***")
            + "\nTHE PLAY\n"
            + " " * len("*** END OF THE PROJECT GUTENBERG EBOOK 1513 ***")
            + "\n"
        )

        self.assertTrue(_raw_source_matches(sanitized_source, raw_source))
        self.assertTrue(_raw_source_matches(sanitized_source, sanitized_source))
        self.assertFalse(_raw_source_matches(sanitized_source, "different"))

    def test_depth_run_extends_to_ten_passes(self):
        self.assertEqual(PASS_COUNT, 10)

    def test_run_metadata_tracks_parse_warnings_through_pass_ten(self):
        with TemporaryDirectory() as directory:
            build_log = Path(directory) / "build.log"
            build_log.write_text(
                "Pass 6/10: extracting full play (attempt 1/4)\n"
                "Skipping chunk: parse error\n"
                "Pass 10/10: extracting full play (attempt 1/4)\n"
                "Skipping chunk: parse error\n"
                "Skipping chunk: parse error\n"
                "Pass 10: provider attempt 1 failed (Error); retrying in 20s\n"
            )

            warnings, retries = _parse_run_metadata(build_log)

        self.assertEqual(len(warnings), 10)
        self.assertEqual(warnings[5], 1)
        self.assertEqual(warnings[9], 2)
        self.assertEqual(retries, 1)

    def test_resumable_run_reuses_first_five_and_persists_six_through_ten(self):
        with TemporaryDirectory() as directory:
            raw_dir = Path(directory)
            for pass_number in range(1, 6):
                (raw_dir / f"pass_{pass_number}.jsonl").write_text("existing")

            def persist_result(
                documents,
                *,
                output_dir,
                output_name,
                show_progress,
            ):
                del documents, show_progress
                (Path(output_dir) / output_name).write_text("new")

            with (
                mock.patch.dict(
                    os.environ,
                    {"LANGEXTRACT_API_KEY": "test-key"},
                ),
                mock.patch.object(
                    build_depth_lab.lx,
                    "extract",
                    autospec=True,
                    return_value=object(),
                ) as extract,
                mock.patch.object(
                    build_depth_lab.lx.io,
                    "save_annotated_documents",
                    autospec=True,
                    side_effect=persist_result,
                ),
            ):
                _run_missing_passes("Romeo", raw_dir)

            self.assertEqual(extract.call_count, 5)
            for pass_number in range(6, 11):
                self.assertTrue((raw_dir / f"pass_{pass_number}.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
