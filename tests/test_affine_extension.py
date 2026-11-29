"""Native cognition tests for the strict bounded GF(2) command extension."""
import json
import unittest
from types import SimpleNamespace

from ntsa_x.affine_ciu import AffineTransition
from ntsa_x.affine_extension import (
    AffineReasoningTask,
    affine_reasoning_extension,
)
from ntsa_x.unified_cognition import (
    ASSISTANT,
    BOS,
    EOS,
    USER,
    UnifiedCognitiveMechanism,
)
from ntsa_x.xor_ciu import XorTransition


class TestModel:
    config = SimpleNamespace(max_context=4096)

    def unified_draft(self, prefix, **kwargs):
        self.prefix = prefix
        return list(b"native host response")


class AffineExtensionTests(unittest.TestCase):
    def setUp(self):
        width = 4
        self.chain = AffineReasoningTask(
            "singular", "revision-1", width, "chain",
            (AffineTransition(width, (0, 0, 0, 0), 5),),
        )
        identity = AffineTransition.identity(width)
        xor = XorTransition(width, 5, 1)
        self.parallel = AffineReasoningTask(
            "cross", "revision-1", width, "parallel", (identity, xor),
        )
        self.extension = affine_reasoning_extension((self.chain, self.parallel))

    def result(self, query):
        self.assertTrue(self.extension.supports(query), query)
        return json.loads(self.extension.contribute(SimpleNamespace(request=query)))

    def test_vertical_preimage_and_fixed_point(self):
        preimage = self.result("gf2 preimage singular 5 7")
        self.assertEqual(preimage["status"], "solved")
        self.assertEqual(preimage["rank"], 0)
        self.assertEqual(preimage["nullity"], 4)
        self.assertEqual(preimage["solution_count"], "16")
        self.assertEqual(preimage["selected"], "0x7")
        self.assertTrue(preimage["certificate_valid"])
        self.assertEqual(preimage["evidence_scope"],
                         "deterministic_gf2_symbolic_computation")

        fixed = self.result("gf2 fixed singular 0")
        self.assertEqual(fixed["status"], "solved")
        self.assertEqual(fixed["solution_count"], "1")
        self.assertEqual(fixed["selected"], "0x5")
        self.assertTrue(fixed["certificate_valid"])

        completed = self.result("gf2 complete singular 1 1 5 5")
        self.assertEqual(completed["status"], "solved")
        self.assertEqual(completed["rank"], 1)
        self.assertEqual(completed["nullity"], 3)
        self.assertEqual(completed["solution_count"], "8")
        self.assertEqual(completed["selected"], "0x5")
        self.assertTrue(completed["certificate_valid"])

    def test_selector_bounds_and_inconsistent_horizontal_constraints(self):
        outside = self.result("gf2 preimage singular 5 16")
        self.assertEqual(outside["status"], "selector_out_of_range")
        self.assertIsNone(outside["selected"])
        self.assertTrue(outside["certificate_valid"])

        inconsistent = self.result("gf2 constraints cross 5 2")
        self.assertEqual(inconsistent["status"], "inconsistent")
        self.assertEqual(inconsistent["solution_count"], "0")
        self.assertFalse(inconsistent["certificate_valid"])

    def test_horizontal_constraints_and_partial_completion(self):
        constraints = self.result("gf2 constraints cross 10 15")
        self.assertEqual(constraints["status"], "solved")
        self.assertEqual(constraints["rank"], 4)
        self.assertEqual(constraints["solution_count"], "1")
        self.assertEqual(constraints["selected"], "0xa")
        self.assertTrue(constraints["certificate_valid"])

        completed = self.result("gf2 complete cross 2 2 10 15")
        self.assertEqual(completed["status"], "solved")
        self.assertEqual(completed["selected"], "0xa")
        self.assertTrue(completed["certificate_valid"])

    def test_digest_is_deterministic_and_request_bound(self):
        first = self.result("gf2 preimage singular 5 7")
        repeated = self.result("gf2 preimage singular 5 7")
        other_selector = self.result("gf2 preimage singular 5 6")
        self.assertEqual(first["digest"], repeated["digest"])
        self.assertNotEqual(first["digest"], other_selector["digest"])
        self.assertEqual(len(first["digest"]), 64)
        self.assertEqual(len(first["solution_space_digest"]), 64)

    def test_parser_is_strict_and_task_scoped(self):
        for query in (
            "gf2 preimage missing 5",
            "gf2 constraints singular 5",
            "gf2 preimage singular -1",
            "gf2 preimage singular 0x100",
            "gf2 preimage singular 5 extra extra",
            "gf2 preimage singular 5; __import__('os')",
            "gf2 complete cross 1 2 10 15",
        ):
            self.assertFalse(self.extension.supports(query), query)

        self.assertFalse(self.extension.supports("gf2 fixed singular 0;"))
        self.assertFalse(self.extension.supports("gf2 preimage singular 5 " + "9" * 79))

    def test_native_host_injects_result_as_unverified_extension_context(self):
        model = TestModel()
        host = UnifiedCognitiveMechanism(model, extensions=(self.extension,))
        query = "gf2 preimage singular 5 7"
        prompt = [BOS, USER, *query.encode("utf-8"), EOS, ASSISTANT]
        self.assertEqual(bytes(host.generate(prompt)), b"native host response")
        context = bytes(token for token in model.prefix if 0 <= token <= 255)
        self.assertIn(b"[Extension gf2.affine, unverified text]", context)
        payload = context.split(b"[Extension gf2.affine, unverified text] ", 1)[1]
        result, _ = json.JSONDecoder().raw_decode(payload.decode("utf-8"))
        self.assertEqual(result["selected"], "0x7")
        self.assertEqual(host.last_receipt["native_extensions"], ["gf2.affine"])
        self.assertFalse(host.last_receipt["verified_external_truth"])


if __name__ == "__main__":
    unittest.main()
