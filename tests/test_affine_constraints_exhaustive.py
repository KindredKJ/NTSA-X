"""Small-width exhaustive independent oracle checks for GF(2) affine constraints."""
import random
import unittest

from ntsa_x.affine_ciu import (
    AffineTransition, GF2ConstraintSystem, GF2Solution,
    solve_affine_chain, solve_affine_constraints,
)


class GF2ConstraintExhaustiveTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261128)

    def check_exact(self, system, expected):
        solution = system.solve()
        if not expected:
            self.assertIsNone(solution)
        else:
            self.assertIsNotNone(solution)
            self.assertTrue(system.verifies(solution))
            self.assertEqual(set(solution.solutions()), expected)
            self.assertEqual(len(solution.nullspace), system.width - solution.rank)

    def test_horizontal_pair_and_known_bit_completion(self):
        for width in range(1, 6):
            cap = 1 << width
            for _ in range(36):
                a, b = [
                    AffineTransition(width, tuple(self.rng.randrange(cap) for _ in range(width)),
                                     self.rng.randrange(cap))
                    for unused in range(2)
                ]
                target_a = self.rng.randrange(cap)
                target_b = self.rng.randrange(cap)
                system = GF2ConstraintSystem.from_affine(((a, target_a), (b, target_b)))
                combined = a.constraints(target_a).combine(b.constraints(target_b))
                self.assertEqual(system, combined)
                expected = {x for x in range(cap)
                            if a.apply(x) == target_a and b.apply(x) == target_b}
                self.check_exact(system, expected)
                solved = solve_affine_constraints(((a, target_a), (b, target_b)))
                self.assertEqual(set(solved.solutions()) if solved else set(), expected)
                mask = self.rng.randrange(cap)
                known = self.rng.randrange(cap) & mask
                completed = system.complete(mask, known)
                filtered = {x for x in expected if (x & mask) == known}
                self.assertEqual(set(completed.solutions()) if completed else set(), filtered)

    def test_affine_preimages_and_fixed_points(self):
        for width in range(1, 6):
            cap = 1 << width
            for _ in range(36):
                transition = AffineTransition(
                    width, tuple(self.rng.randrange(cap) for unused in range(width)),
                    self.rng.randrange(cap))
                target = self.rng.randrange(cap)
                expected = {x for x in range(cap) if transition.apply(x) == target}
                self.check_exact(transition.constraints(target), expected)
                self.assertEqual(set(transition.solve(target).solutions()) if expected else None,
                                 expected if expected else None)
                rhs = self.rng.randrange(cap)
                fixed = transition.solve_xor_fixed_point(rhs)
                fixed_expected = {x for x in range(cap) if x ^ transition.apply(x) == rhs}
                self.assertEqual(set(fixed.solutions()) if fixed else set(), fixed_expected)
                chain = solve_affine_chain((transition, AffineTransition.identity(width)), target)
                self.assertEqual(set(chain.solutions()) if chain else set(), expected)

    def test_inconsistent_and_forged_certificate(self):
        impossible = GF2ConstraintSystem(3, (1, 1), (0, 1))
        self.assertIsNone(impossible.solve())
        self.assertIsNone(impossible.complete(0, 0))
        system = GF2ConstraintSystem(3, (1, 2), (1, 0))
        solution = system.solve()
        self.assertEqual(set(solution.solutions()), {1, 5})
        self.assertTrue(system.verifies(solution))
        forged = GF2Solution(3, solution.particular ^ 1, solution.nullspace, solution.rank)
        self.assertFalse(system.verifies(forged))
        with self.assertRaises(ValueError):
            system.complete(0b001, 0b010)
        underdetermined = GF2ConstraintSystem(5, (), ()).solve()
        self.assertEqual(underdetermined.solution_count, 32)
        with self.assertRaises(ValueError):
            underdetermined.solutions(max_solutions=8)


if __name__ == '__main__':
    unittest.main()
