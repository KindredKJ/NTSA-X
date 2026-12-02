"""Strict native-cognition commands for bounded affine GF(2) tasks.

Only immutable, operator-registered transition systems are executable. Requests
select among those systems; they never provide code, matrices, or callbacks.
Results are deterministic symbolic-computation evidence and remain unverified
context to the UnifiedCognitiveMechanism host.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re
from typing import Literal

from .affine_ciu import (
    AffineTransition,
    GF2ConstraintSystem,
    GF2Solution,
    compose_affine_chain,
)
from .xor_ciu import XorTransition, _bits

_TASK_NAME = re.compile(r"[a-z][a-z0-9_.-]{1,40}")
_DECIMAL = re.compile(r"[0-9]{1,78}")
_HEX = re.compile(r"0x[0-9a-fA-F]{1,65}")
MAX_TASKS = 128
MAX_TRANSITIONS = 64
MAX_PARALLEL_CONSTRAINTS = 32
MAX_REQUEST_BYTES = 8192
MAX_RESULT_BYTES = 2048


@dataclass(frozen=True)
class AffineReasoningTask:
    """A named, revision-scoped immutable set of GF(2) transitions."""
    name: str
    revision: str
    width: int
    mode: Literal["chain", "parallel"]
    transitions: tuple[AffineTransition | XorTransition, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not _TASK_NAME.fullmatch(self.name):
            raise ValueError("invalid affine task name")
        if (not isinstance(self.revision, str) or not self.revision.strip()
                or len(self.revision) > 256):
            raise ValueError("invalid task revision")
        if type(self.width) is not int or not 1 <= self.width <= 256:
            raise ValueError("task width must be 1..256")
        if self.mode not in ("chain", "parallel"):
            raise ValueError("task mode must be chain or parallel")
        if type(self.transitions) is not tuple or not self.transitions:
            raise ValueError("transitions must be a nonempty immutable tuple")
        maximum = MAX_TRANSITIONS if self.mode == "chain" else MAX_PARALLEL_CONSTRAINTS
        if len(self.transitions) > maximum:
            raise ValueError("task transition limit exceeded")
        for transition in self.transitions:
            if type(transition) not in (AffineTransition, XorTransition):
                raise TypeError("only affine and XOR transitions are supported")
            if transition.width != self.width:
                raise ValueError("all task transitions must have the task width")


def _transition_spec(transition: AffineTransition | XorTransition) -> dict:
    if type(transition) is XorTransition:
        return {
            "kind": "xor",
            "width": transition.width,
            "mask": hex(transition.mask),
            "count": transition.count,
        }
    return {
        "kind": "affine",
        "width": transition.width,
        "columns": [hex(column) for column in transition.columns],
        "offset": hex(transition.offset),
        "count": transition.count,
    }


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    return sha256(b"ntsa-x/gf2-native/v1\0" + encoded).hexdigest()


def _integer(token: str, *, width: int | None = None) -> int | None:
    if _HEX.fullmatch(token):
        value = int(token[2:], 16)
    elif _DECIMAL.fullmatch(token):
        value = int(token, 10)
    else:
        return None
    if width is not None and value.bit_length() > width:
        return None
    return value


def _as_affine(transition: AffineTransition | XorTransition) -> AffineTransition:
    return (AffineTransition.from_xor(transition)
            if type(transition) is XorTransition else transition)


def _space_payload(solution: GF2Solution | None) -> dict | None:
    if solution is None:
        return None
    return {
        "width": solution.width,
        "rank": solution.rank,
        "particular": hex(solution.particular),
        "nullspace": [hex(vector) for vector in solution.nullspace],
    }


@dataclass(frozen=True)
class _ParsedRequest:
    operation: str
    task: AffineReasoningTask
    values: tuple[int, ...]
    selector: int
    known_mask: int = 0
    known_values: int = 0
    request_text: str = ""


def _parse(request: str, catalog: dict[str, AffineReasoningTask]) -> _ParsedRequest | None:
    if not isinstance(request, str) or not request:
        return None
    try:
        if len(request.encode("utf-8")) > MAX_REQUEST_BYTES:
            return None
    except UnicodeError:
        return None
    tokens = request.strip().split()
    if len(tokens) < 4 or len(tokens) > MAX_PARALLEL_CONSTRAINTS + 6:
        return None
    if tokens[0] != "gf2":
        return None
    operation = tokens[1]
    task = catalog.get(tokens[2])
    if task is None:
        return None
    args = tokens[3:]

    if operation in ("preimage", "fixed"):
        if task.mode != "chain" or len(args) not in (1, 2):
            return None
        first = _integer(args[0], width=task.width)
        selector = 0 if len(args) == 1 else _integer(args[1])
        if first is None or selector is None:
            return None
        values = (first,)
    elif operation == "constraints":
        if task.mode != "parallel":
            return None
        count = len(task.transitions)
        if len(args) not in (count, count + 1):
            return None
        raw_targets = args[:count]
        values_list = [_integer(token, width=task.width) for token in raw_targets]
        if any(value is None for value in values_list):
            return None
        selector = 0 if len(args) == count else _integer(args[-1])
        if selector is None:
            return None
        values = tuple(values_list)
    elif operation == "complete":
        count = len(task.transitions) if task.mode == "parallel" else 1
        base_count = count + 2
        if len(args) not in (base_count, base_count + 1):
            return None
        known_mask = _integer(args[0], width=task.width)
        known_values = _integer(args[1], width=task.width)
        values_list = [_integer(token, width=task.width)
                       for token in args[2:base_count]]
        if (known_mask is None or known_values is None
                or known_values & ~known_mask
                or any(value is None for value in values_list)):
            return None
        selector = 0 if len(args) == base_count else _integer(args[-1])
        if selector is None:
            return None
        values = tuple(values_list)
        return _ParsedRequest(
            operation, task, values, selector, known_mask, known_values,
            request.strip())
    else:
        return None

    return _ParsedRequest(operation, task, values, selector,
                          request_text=request.strip())


def _system_for(parsed: _ParsedRequest) -> tuple[GF2ConstraintSystem, int, int]:
    task = parsed.task
    if parsed.operation == "preimage":
        system = compose_affine_chain(task.transitions).constraints(parsed.values[0])
        return system, 0, 0
    if parsed.operation == "fixed":
        system = compose_affine_chain(task.transitions).fixed_point_constraints(
            parsed.values[0])
        return system, 0, 0
    if parsed.operation == "complete" and task.mode == "chain":
        system = compose_affine_chain(task.transitions).constraints(
            parsed.values[0])
        return system, parsed.known_mask, parsed.known_values
    pairs = tuple((_as_affine(transition), target)
                  for transition, target in zip(task.transitions, parsed.values))
    system = GF2ConstraintSystem.from_affine(pairs)
    if parsed.operation == "complete":
        return system, parsed.known_mask, parsed.known_values
    return system, 0, 0


def _result(parsed: _ParsedRequest) -> str:
    system, known_mask, known_values = _system_for(parsed)
    solution = (system.complete(known_mask, known_values)
                if parsed.operation == "complete" else system.solve())
    if solution is not None:
        rank = solution.rank
    elif known_mask:
        known_rows = tuple(1 << bit for bit in range(system.width)
                           if known_mask & (1 << bit))
        all_rows = system.rows + known_rows
        rank = GF2ConstraintSystem(
            system.width, all_rows, (0,) * len(all_rows)
        ).rank
    else:
        rank = system.rank
    if solution is None:
        status = "inconsistent"
        selected = None
        certificate_valid = False
    else:
        certificate_valid = system.verifies(
            solution, known_mask=known_mask, known_values=known_values)
        if parsed.selector >= solution.solution_count:
            status = "selector_out_of_range"
            selected = None
        else:
            status = "solved"
            selected = hex(solution.select(parsed.selector))

    space = _space_payload(solution)
    payload = {
        "schema": "ntsa-x/gf2-result/v1",
        "operation": parsed.operation,
        "task": parsed.task.name,
        "revision": parsed.task.revision,
        "mode": parsed.task.mode,
        "width": parsed.task.width,
        "status": status,
        "rank": rank,
        "nullity": parsed.task.width - rank,
        "solution_count": str(solution.solution_count) if solution else "0",
        "particular": hex(solution.particular) if solution else None,
        "selected": selected,
        "certificate_valid": certificate_valid,
        "evidence_scope": "deterministic_gf2_symbolic_computation",
        "solution_space_digest": _canonical_digest(space),
        "digest": _canonical_digest({
            "task": {
                "name": parsed.task.name,
                "revision": parsed.task.revision,
                "width": parsed.task.width,
                "mode": parsed.task.mode,
                "transitions": [
                    _transition_spec(item) for item in parsed.task.transitions
                ],
            },
            "request": parsed.request_text,
            "operation": parsed.operation,
            "values": [hex(value) for value in parsed.values],
            "selector": str(parsed.selector),
            "known_mask": hex(known_mask),
            "known_values": hex(known_values),
            "solution_space": space,
            "status": status,
        }),
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True,
                         separators=(",", ":"))
    if len(encoded.encode("utf-8")) > MAX_RESULT_BYTES:
        raise ValueError("native GF(2) result exceeded output limit")
    return encoded


def affine_reasoning_extension(
    tasks: tuple[AffineReasoningTask, ...],
):
    """Register explicit GF(2) reasoning commands with the native cognition host.

    Commands:
      gf2 preimage <chain-task> <target> [selector]
      gf2 fixed <chain-task> <rhs> [selector]
      gf2 constraints <parallel-task> <target...> [selector]
      gf2 complete <parallel-task> <known-mask> <known-values> <target...> [selector]

    Numbers use unsigned decimal or 0x-prefixed hexadecimal notation.
    """
    from .unified_cognition import NativeExtension

    if type(tasks) is not tuple or len(tasks) > MAX_TASKS:
        raise ValueError("tasks must be a tuple of at most 128 entries")
    catalog = {}
    for task in tasks:
        if type(task) is not AffineReasoningTask:
            raise TypeError("AffineReasoningTask entries required")
        if task.name in catalog:
            raise ValueError("duplicate affine task name")
        catalog[task.name] = task

    def supports(request: str) -> bool:
        return _parse(request, catalog) is not None

    def contribute(frame) -> str:
        parsed = _parse(frame.request, catalog)
        return "" if parsed is None else _result(parsed)

    return NativeExtension("gf2.affine", supports, contribute)
