import random
import unittest

from ntsa_x.affine_ciu import (
    AffineTransition,
    GF2ConstraintSystem,
    GF2Solution,
    compose_affine_chain,
    solve_affine_chain,
    solve_affine_constraints,
)
from ntsa_x.xor_ciu import XorTransition


def sequential(width, state, program):
    limit = (1 << width) - 1
    for op, arg in program:
        if op == 'xor':
            state ^= arg
        elif op == 'rotl':
            state = ((state << arg) | (state >> (width - arg))) & limit
        elif op == 'xorshl':
            state ^= (state << arg) & limit
        elif op == 'xorshr':
            state ^= state >> arg
        else:
            raise ValueError(op)
    return state


class AffineCIUTests(unittest.TestCase):
    def test_all_eight_bit_inputs(self):
        program = [('xor', 135), ('rotl', 3), ('xorshl', 2), ('xorshr', 5)]
        rule = AffineTransition.compile(8, program)
        for s in range(256):
            self.assertEqual(rule.apply(s), sequential(8, s, program))

    def test_recursive_composition(self):
        a = [('xor', 123), ('xorshl', 3)]
        b = [('rotl', 2), ('xorshr', 4)]
        c = [('xor', 37), ('rotl', 1)]
        x, y, z = (AffineTransition.compile(8, p) for p in (a, b, c))
        self.assertEqual(x.then(y).then(z), x.then(y.then(z)))
        self.assertEqual(x.then(y).then(z), AffineTransition.compile(8, a+b+c))

    def test_fixed_xor_compatibility(self):
        base = XorTransition.compose(8, [12, 99, 32])
        affine = AffineTransition.from_xor(base)
        self.assertEqual(affine.count, base.count)
        for s in range(256):
            self.assertEqual(affine.apply(s), base.apply(s))

    def test_unseen_inputs(self):
        rng = random.Random(92)
        program = [('xor', rng.getrandbits(64)), ('rotl', 11),
                   ('xorshl', 7), ('xorshr', 19)] * 128
        rule = AffineTransition.compile(64, program)
        for _ in range(512):
            s = rng.getrandbits(64)
            self.assertEqual(rule.apply(s), sequential(64, s, program))

    def test_reject_outside_algebra(self):
        for program in [[('and_state', 1)], [('add', 1)], [('xor', 256)],
                        [('rotl', 8)], [('xorshr', 0)]]:
            with self.assertRaises(ValueError):
                AffineTransition.compile(8, program)
        with self.assertRaises(ValueError):
            AffineTransition.identity(257)
        with self.assertRaises(ValueError):
            AffineTransition.identity(8).then(AffineTransition.identity(16))
        with self.assertRaises(ValueError):
            AffineTransition.identity(8).apply(-1)

    def test_preimages_exhaustively_across_small_widths(self):
        rng = random.Random(314159)
        for width in range(1, 6):
            domain = range(1 << width)
            for _ in range(8):
                columns = tuple(rng.randrange(1 << width) for _ in range(width))
                rule = AffineTransition(width, columns, rng.randrange(1 << width))
                for target in domain:
                    expected = {state for state in domain if rule.apply(state) == target}
                    solution = rule.solve(target)
                    if not expected:
                        self.assertIsNone(solution)
                        continue
                    self.assertIsNotNone(solution)
                    actual = set(solution.solutions(max_solutions=1 << width))
                    self.assertEqual(actual, expected)
                    self.assertEqual(solution.solution_count, len(expected))
                    self.assertEqual(solution.unique, len(expected) == 1)
                    self.assertTrue(rule.constraints(target).verifies(solution))

    def test_fixed_point_solutions_exhaustively(self):
        rng = random.Random(271828)
        for width in range(1, 6):
            domain = range(1 << width)
            for _ in range(8):
                columns = tuple(rng.randrange(1 << width) for _ in range(width))
                rule = AffineTransition(width, columns, rng.randrange(1 << width))
                for rhs in domain:
                    expected = {state for state in domain
                                if state == (rule.apply(state) ^ rhs)}
                    solution = rule.solve_xor_fixed_point(rhs)
                    if not expected:
                        self.assertIsNone(solution)
                    else:
                        self.assertIsNotNone(solution)
                        actual = set(solution.solutions(max_solutions=1 << width))
                        self.assertEqual(actual, expected)

    def test_horizontal_constraint_fusion_and_conflict(self):
        left = AffineTransition.compile(4, [('xorshl', 1), ('xor', 3)])
        right = AffineTransition.compile(4, [('rotl', 1), ('xorshr', 2)])
        state = 11
        constraints = GF2ConstraintSystem.from_affine((
            (left, left.apply(state)),
            (right, right.apply(state)),
        ))
        solution = constraints.solve()
        expected = {candidate for candidate in range(16)
                    if left.apply(candidate) == left.apply(state)
                    and right.apply(candidate) == right.apply(state)}
        self.assertEqual(set(solution.solutions(max_solutions=16)), expected)
        self.assertIn(state, expected)
        self.assertTrue(constraints.verifies(solution))
        fused = solve_affine_constraints(((left, left.apply(state)),
                                          (right, right.apply(state))))
        self.assertEqual(set(fused.solutions(max_solutions=16)), expected)

        identity = AffineTransition.identity(4)
        contradictory = GF2ConstraintSystem.from_affine(((identity, 5), (identity, 2)))
        self.assertIsNone(contradictory.solve())
        self.assertIsNone(solve_affine_constraints(((identity, 5), (identity, 2))))

    def test_vertical_chain_completion_and_solution_certificate(self):
        chain = (
            XorTransition.compose(6, [3, 9]),
            AffineTransition.compile(6, [('xorshl', 1), ('xor', 5)]),
            AffineTransition.compile(6, [('rotl', 2), ('xorshr', 3)]),
        )
        composed = compose_affine_chain(chain)
        for state in range(64):
            target = composed.apply(state)
            expected = {candidate for candidate in range(64)
                        if composed.apply(candidate) == target}
            solution = solve_affine_chain(chain, target)
            self.assertEqual(set(solution.solutions(max_solutions=64)), expected)
            self.assertIn(state, expected)
            self.assertTrue(composed.constraints(target).verifies(solution))

        system = GF2ConstraintSystem(4, (0b0011, 0b0100), (1, 1))
        completed = system.complete(known_mask=0b0001, known_values=0b0001)
        self.assertEqual(set(completed.solutions(max_solutions=16)), {0b0101, 0b1101})
        self.assertIsNone(system.complete(known_mask=0b0101, known_values=0b0001))
        self.assertTrue(system.verifies(
            completed, known_mask=0b0001, known_values=0b0001))
        with self.assertRaises(ValueError):
            system.complete(known_mask=0b0001, known_values=0b0010)

        incomplete_certificate = GF2Solution(2, 0, (), 2)
        self.assertFalse(GF2ConstraintSystem(2, (1,), (0,)).verifies(incomplete_certificate))
        with self.assertRaises(ValueError):
            GF2Solution(3, 0, (1, 1), 1)

    def test_solution_enumeration_bound(self):
        all_states = GF2ConstraintSystem(8, (), ()).solve()
        self.assertEqual(all_states.solution_count, 256)
        with self.assertRaises(ValueError):
            all_states.solutions(max_solutions=128)


if __name__ == "__main__":
    unittest.main()
