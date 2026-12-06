"""Regression tests for source-aligned Luna evidence and offline receipt replay."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import tempfile
import unittest

import build_markdown
from review_openrouter_batch import (LIVE_MODEL, LIVE_PROVIDER, MODEL, PROVIDER, anchored_numeric_rows,
                                     original_raster_hashes, positional_evidence, result_json,
                                     supplemented_decision, truncated_evidence, verified_rows,
                                     visual_followup_id)
from review_pdf_evidence import canonical, digest
from review_proofs import SCHEMA, manifest, page
from test_review_fidelity import DRAFT, stream
from test_recover_pdf_tables import write_pdf


class OpenRouterReviewTest(unittest.TestCase):
    def source_rows(self):
        return [
            {"draft_line": 2, "text": "Class     Change      Cap", "gutters": [], "bbox": [50, 40, 300, 52]},
            {"draft_line": 3, "text": "Class A   -1.25%      9.00%", "gutters": [[7, 10, 45]], "bbox": [50, 68, 300, 78]},
            {"draft_line": 4, "text": "Class B   +2.75%      7.00%", "gutters": [[7, 10, 45]], "bbox": [50, 93, 300, 103]},
        ]

    def decision(self):
        return {"verdict": "PASS", "rationale": "Both numeric rows and their labels match.",
                "rows": [{"candidate_line": n, "source_label": label, "source_top_percent": y,
                          "cells": [{"column": column, "source_value": value, "draft_value": value}
                                    for column, value in zip(("Change", "Cap"), pair)]}
                         for n, label, y, pair in ((3, "Class A", 23, ("-1.25%", "9.00%")),
                                                   (4, "Class B", 31, ("+2.75%", "7.00%")))]}

    def test_column_swap_and_sign_loss_stay_held(self):
        baseline = self.decision()
        self.assertEqual(verified_rows(self.source_rows(), baseline, 300), 2)
        for patch in [("draft_value", "9.00%"), ("source_value", "1.25%")]:
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "ordered original"):
                decision = self.decision()
                decision["rows"][0]["cells"][0][patch[0]] = patch[1]
                verified_rows(self.source_rows(), decision, 300)

    def test_missing_rows_and_false_labels_stay_held(self):
        decision = self.decision()
        decision["rows"].pop()
        with self.assertRaisesRegex(ValueError, "omitted material"):
            verified_rows(self.source_rows(), decision, 300)
        decision = self.decision()
        decision["rows"][0]["source_label"] = "unrelated investor"
        with self.assertRaisesRegex(ValueError, "unrelated"):
            verified_rows(self.source_rows(), decision, 300)
        decision = self.decision()
        decision["verdict"] = "UNCERTAIN"
        with self.assertRaisesRegex(ValueError, "did not approve"):
            verified_rows(self.source_rows(), decision, 300)

    def test_wrong_display_line_can_be_reanchored_only_by_unique_source_evidence(self):
        decision = self.decision()
        decision["rows"][0]["candidate_line"] = 102
        self.assertEqual(verified_rows(self.source_rows(), decision, 300), 2)
        decision["rows"][0]["source_top_percent"] = 68
        with self.assertRaisesRegex(ValueError, "coordinates"):
            verified_rows(self.source_rows(), decision, 300)

    def test_exact_article_body_preserves_separate_number_and_continuation_anchors(self):
        rows = [
            {"draft_line": 1, "text": "Artigo 05.    Os cotistas têm direito a 2 avisos.",
             "gutters": [[9, 14, 22]], "bbox": [50, 30, 300, 42]},
            {"draft_line": 2, "text": "               O prazo consta abaixo.",
             "gutters": [], "bbox": [50, 45, 300, 57]},
            {"draft_line": 5, "text": "               A taxa aplicável é -0,15% a.a.",
             "gutters": [], "bbox": [50, 72, 300, 84]},
            {"draft_line": 7, "text": "Artigo 06.    A vigência depende de aprovação.",
             "gutters": [[9, 14, 22]], "bbox": [50, 100, 300, 112]},
        ]

        def quote(line, label, y, body):
            return {"candidate_line": line, "source_label": label, "source_top_percent": y,
                    "cells": [{"column": "body text", "source_value": body, "draft_value": body}]}

        evidence = [
            quote(1, "Artigo 05.", 10, "Os cotistas têm direito a 2 avisos."),
            quote(5, "Artigo 05.", 24, "A taxa aplicável é -0,15% a.a."),
            quote(7, "Artigo 06.", 33, "A vigência depende de aprovação."),
        ]
        decision = {"verdict": "PASS", "rationale": "All three physical rows match.", "rows": evidence}
        self.assertEqual(verified_rows(rows, decision, 300), 3)
        for bad in (
            quote(1, "Artigo 06.", 10, "Os cotistas têm direito a 2 avisos."),
            quote(1, "Artigo 05.", 42, "Os cotistas têm direito a 2 avisos."),
            quote(1, "Artigo 05.", 10, "Os cotistas têm direito a 3 avisos."),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verified_rows(rows, {**decision, "rows": [bad, *evidence[1:]]}, 300)
        evidence[1]["cells"][0]["draft_value"] = "A taxa aplicável é +0,15% a.a."
        with self.assertRaisesRegex(ValueError, "ordered original"):
            verified_rows(rows, decision, 300)

    def test_response_must_match_exact_batch_custom_id_and_model(self):
        result = {"custom_id": "aligned-page", "response": {"status_code": 200, "body": {
            "status": "completed", "model": "openai/gpt-6-luna-20260922",
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": canonical(self.decision()).decode()}]}]}}}
        self.assertEqual(result_json(result, "aligned-page")["verdict"], "PASS")
        with self.assertRaisesRegex(ValueError, "different physical-page"):
            result_json(result, "different")
        result["response"]["body"]["model"] = "another-model"
        with self.assertRaisesRegex(ValueError, "complete Luna"):
            result_json(result, "aligned-page")

    def test_compact_reply_replays_the_same_evidence(self):
        baseline = self.decision()
        compact = {"v": baseline["verdict"], "why": baseline["rationale"], "rows": [
            {"id": row["candidate_line"], "label": row["source_label"], "y": row["source_top_percent"],
             "cells": [{"at": cell["column"], "s": cell["source_value"], "d": cell["draft_value"]}
                       for cell in row["cells"]]} for row in baseline["rows"]]}
        actual = {"custom_id": "new", "response": {"status_code": 200, "body": {
            "status": "completed", "model": MODEL, "output": [{"type": "message", "content": [
                {"type": "output_text", "text": canonical(compact).decode()}]}]}}}
        self.assertEqual(result_json(actual, "new"), baseline)

    def test_truncated_reply_retains_answers_and_accepts_only_disjoint_completion(self):
        baseline = self.decision()

        def reply(identifier, status, text):
            return {"custom_id": identifier, "response": {"status_code": 200, "body": {
                "status": status, "model": MODEL, "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}}}

        first, second = baseline["rows"]
        partial = ('{"verdict":"PASS","rationale":"Both healthy.","rows":['
                   + canonical(first).decode() + ',{"candidate_line":4,"source_label":"Cla')
        original = reply("original", "incomplete", partial)
        self.assertEqual(truncated_evidence(original, "original")["rows"], [first])
        supplement = reply("missing", "completed", canonical({
            "verdict": "EVIDENCE_ONLY", "rationale": "", "rows": [second]}).decode())
        decision = supplemented_decision(original, "original", supplement, "missing", [4])
        self.assertEqual(decision["rows"], baseline["rows"])
        self.assertEqual(verified_rows(self.source_rows(), decision, 300), 2)
        with self.assertRaisesRegex(ValueError, "only the unanswered"):
            supplemented_decision(original, "original", supplement, "missing", [3, 4])

    def test_literal_adjacent_prose_can_cover_two_rows_without_double_counting(self):
        rows = [
            {"draft_line": 1, "text": "Nos termos do artigo 10,",
             "gutters": [], "bbox": [50, 30, 300, 40]},
            {"draft_line": 2, "text": "a taxa é de -0,15% a.a.",
             "gutters": [], "bbox": [50, 42, 205, 52]},
            {"draft_line": 3, "text": "O pagamento vence em 24 dias.",
             "gutters": [], "bbox": [50, 54, 280, 64]},
        ]

        def evidence(line, top, label, quote):
            return {"candidate_line": line, "source_label": label, "source_top_percent": top,
                    "cells": [{"column": "texto", "source_value": quote, "draft_value": quote}]}

        first = evidence(1, 10, "Nos termos do artigo", "Nos termos do artigo 10, a taxa é de -0,15% a.a.")
        second = evidence(2, 14, "a taxa", "a taxa é de -0,15% a.a.")
        third = evidence(3, 18, "O pagamento", "O pagamento vence em 24 dias.")
        partial = {"verdict": "PASS", "rationale": "Literal text verified.", "rows": [first, second]}
        self.assertEqual(anchored_numeric_rows(rows, partial, 300), {1, 2})
        with self.assertRaisesRegex(ValueError, "omitted material"):
            verified_rows(rows, partial, 300)
        whole = {**partial, "rows": [first, second, third]}
        self.assertEqual(verified_rows(rows, whole, 300), 3)
        with self.assertRaisesRegex(ValueError, "repeated a physical"):
            verified_rows(rows, {**whole, "rows": [first, first, second, third]}, 300)
        dangerous_gutter = [{**rows[0], "gutters": [[2, 9, 25]]}, *rows[1:]]
        with self.assertRaisesRegex(ValueError, "ordered original"):
            verified_rows(dangerous_gutter, whole, 300)
        first["cells"][0]["draft_value"] = "Nos termos do artigo 10, a taxa é de +0,15% a.a."
        with self.assertRaisesRegex(ValueError, "ordered original"):
            verified_rows(rows, whole, 300)

    def test_offline_replay_requires_original_current_text_and_receipt_hash(self):
        try:
            import pypdfium2
        except ImportError:
            self.skipTest("PDFium dependency is optional")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original.pdf"
            write_pdf(original, [stream()])
            source_sha = digest(original.read_bytes())
            candidate_sha = digest(DRAFT)
            ptext = root / "page.txt"
            ptext.write_bytes(DRAFT)
            coordinates, _, _ = positional_evidence(original, 1, DRAFT)
            draft = root / "drafts" / source_sha / "p0001.txt"
            build_markdown.atomic_write(draft, DRAFT)
            decision = self.decision()
            for row in decision["rows"]:
                row["source_label"] = "A" if row["candidate_line"] == 3 else "B"
            decision["rows"].append({"candidate_line": 5, "source_label": "Footnote",
                                     "source_top_percent": 40, "cells": [
                                         {"column": "note number", "source_value": "1", "draft_value": "1"}]})
            request_sha = digest(b"authorized provider request fixture")
            remote = {"custom_id": "br-" + digest(f"{source_sha}:1:{candidate_sha}".encode()),
                      "response": {"status_code": 200, "body": {"status": "completed", "model": MODEL,
                       "output": [{"type": "message", "content": [
                           {"type": "output_text", "text": canonical(decision).decode()}]}]}}}
            wrapper = {"provider": PROVIDER, "route": "OpenAI", "model": MODEL, "is_byok": False,
                       "source_sha256": source_sha, "physical_page": 1, "draft_sha256": candidate_sha,
                       "request_sha256": request_sha, "batch_id": "batch-test-only", "page_result": remote,
                       "batch_result_sha256": digest(b"test batch"), "native_pdf_sha256": source_sha,
                       "batch_charge_usd": "0.001"}
            file = root / "receipts" / source_sha / "p0001.json"
            build_markdown.atomic_write(file, canonical(wrapper))
            entry = {"source_sha256": source_sha, "physical_page": 1, "draft_sha256": candidate_sha,
                     "local_text_sha256": candidate_sha, "request_sha256": request_sha,
                     "evidence_sha256": coordinates, "provider_reply_sha256": digest(canonical(wrapper)),
                     "response_sha256": digest(canonical(decision))}
            raw = canonical({"schema": SCHEMA, "provider": PROVIDER, "pages": [entry]})
            build_markdown.atomic_write(root / "manifest.json", raw)
            record = manifest(root, digest(raw))[source_sha, 1]
            md, proof = page(root, record, original, 1, ptext)
            self.assertIn(DRAFT.decode(), md)
            self.assertEqual((proof["provider"], proof["numeric_rows_checked"]), (PROVIDER, 3))

            with closing(pypdfium2.PdfDocument(original)) as source, closing(source[0]) as source_page:
                with closing(source_page.render(scale=2)) as raster:
                    pixels_sha = digest(raster.to_pil().convert("RGB").tobytes())
            visual = {**remote, "custom_id": visual_followup_id(remote["custom_id"])}
            wrapper["supplement"] = {"kind": "visual", "batch_id": "batch-visual-test", "batch_charge_usd": "0.001",
                                     "result": visual, "batch_result_sha256": digest(b"visual response batch"),
                                     "request_sha256": digest(b"visual request"), "raster_media_sha256": digest(b"raster"),
                                     "source_pixels_sha256": pixels_sha, "diagnostic_receipt_sha256": digest(b"diagnostic")}

            def update_record():
                sealed = canonical(wrapper)
                build_markdown.atomic_write(file, sealed)
                return {**record, "provider_reply_sha256": digest(sealed)}

            with self.assertRaisesRegex(ValueError, "no established missing visual"):
                page(root, update_record(), original, 1, ptext)
            wrapper["page_result"] = {"custom_id": remote["custom_id"], "response": {
                "status_code": 200, "body": {"status": "completed", "model": MODEL, "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": canonical({
                        "verdict": "UNCERTAIN", "rationale": "Only parsed text is available.", "rows": []}).decode()}]}]}}}
            _, proof = page(root, update_record(), original, 1, ptext)
            self.assertEqual(proof["visual_followup"]["batch_id"], "batch-visual-test")
            wrapper["supplement"]["source_pixels_sha256"] = digest(b"incorrect raster")
            with self.assertRaisesRegex(ValueError, "source image changed"):
                page(root, update_record(), original, 1, ptext)

            rgb, png = original_raster_hashes(original, 1)
            wrapper.pop("supplement")
            wrapper.update(provider=LIVE_PROVIDER, model=LIVE_MODEL, transport="live-png",
                           batch_id="gen-fixture", source_png_sha256=png, source_pixels_sha256=rgb,
                           page_result=remote)
            remote["response"]["body"].update(id="gen-fixture", model=LIVE_MODEL)
            live = {**entry, "provider": LIVE_PROVIDER, "provider_reply_sha256": digest(canonical(wrapper))}
            mixed = canonical({"schema": SCHEMA, "provider": PROVIDER, "pages": [live]})
            build_markdown.atomic_write(root / "manifest.json", mixed)
            build_markdown.atomic_write(file, canonical(wrapper))
            live_record = manifest(root, digest(mixed))[source_sha, 1]
            _, proof = page(root, live_record, original, 1, ptext)
            self.assertEqual((proof["provider"], proof["generation_id"], proof["source_png_sha256"]),
                             (LIVE_PROVIDER, "gen-fixture", png))
            wrapper["source_png_sha256"] = digest(b"different exact original PNG")
            with self.assertRaisesRegex(ValueError, "original page image changed"):
                page(root, {**update_record(), "provider": LIVE_PROVIDER}, original, 1, ptext)

            file.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "receipt digest changed"):
                page(root, record, original, 1, ptext)


if __name__ == "__main__":
    unittest.main()
