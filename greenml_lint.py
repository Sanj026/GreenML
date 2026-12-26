#!/usr/bin/env python3
"""GreenML Linter: find energy-related code smells in Python ML scripts via AST."""

from __future__ import annotations

import argparse
import ast
import os
import sys
from dataclasses import dataclass


TENSOR_NAME_HINTS = (
  "tensor", "data", "batch", "sample", "array", "output", "logits", "pred",
)

OBJECT_CREATION_NAMES = {
  "list", "dict", "set",
}

TORCH_CREATION_ATTRS = {
  "zeros", "ones", "empty", "tensor", "randn", "rand", "full",
}

NUMPY_CREATION_ATTRS = {
  "array", "zeros", "ones", "empty",
}

BUILTIN_REDUCTIONS = {"sum", "max", "min"}

# Numbers below come from our Phase 2 runs (see results/ and dissertation Table 1)
IMPACT_C1 = (
  "Our experiments showed architectural complexity increases energy by up to 265%"
)
IMPACT_C3 = (
  "Inefficient iteration patterns increase energy overhead by up to 94% "
  "in our batch size experiments"
)
IMPACT_C6 = (
  "Creating objects every iteration adds memory and GC work during training"
)
IMPACT_C7 = (
  "Recursion can be slower and more expensive than a simple loop here"
)
IMPACT_C10 = (
  "Python built-ins on tensors miss GPU/vectorised ops; "
  "our baseline used 0.000227 kWh with normal torch code"
)


@dataclass
class Smell:
  line: int
  name: str
  taxonomy: str
  problem: str
  fix: str
  impact: str = IMPACT_C3


def _lineno(node: ast.AST) -> int:
  return getattr(node, "lineno", 1)


def _name_of(node: ast.AST) -> str | None:
  if isinstance(node, ast.Name):
    return node.id
  if isinstance(node, ast.Attribute):
    return node.attr
  return None


def _looks_like_tensor_name(name: str | None) -> bool:
  if not name:
    return False
  lower = name.lower()
  return any(hint in lower for hint in TENSOR_NAME_HINTS)


def _iter_target_names(target: ast.AST) -> set[str]:
  names: set[str] = set()
  if isinstance(target, ast.Name):
    names.add(target.id)
  elif isinstance(target, (ast.Tuple, ast.List)):
    for elt in target.elts:
      names.update(_iter_target_names(elt))
  return names


def _expr_depends_on(node: ast.AST, names: set[str]) -> bool:
  for child in ast.walk(node):
    if isinstance(child, ast.Name) and child.id in names:
      return True
  return False


def _is_len_or_shape_call(node: ast.AST) -> bool:
  if not isinstance(node, ast.Call):
    return False
  func = node.func
  if isinstance(func, ast.Name) and func.id == "len":
    return True
  if isinstance(func, ast.Attribute) and func.attr in {"shape", "size"}:
    return True
  return False


def _is_shape_attr(node: ast.AST) -> bool:
  return isinstance(node, ast.Attribute) and node.attr == "shape"


def _is_object_creation_call(node: ast.Call) -> bool:
  func = node.func
  if isinstance(func, ast.Name) and func.id in OBJECT_CREATION_NAMES:
    return True
  if isinstance(func, ast.Attribute):
    root = func.value
    root_name = _name_of(root)
    if root_name == "torch" and func.attr in TORCH_CREATION_ATTRS:
      return True
    if root_name in {"np", "numpy"} and func.attr in NUMPY_CREATION_ATTRS:
      return True
    if func.attr == "array" and root_name in {"np", "numpy"}:
      return True
  return False


def _is_torch_iterable(node: ast.AST) -> bool:
  """Heuristic: is this for-loop iterating over something tensor-like?"""
  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
    if node.func.attr == "items":
      return True
    base_name = _name_of(node.func.value)
    if _looks_like_tensor_name(base_name):
      return True

  name = _name_of(node)
  if _looks_like_tensor_name(name):
    return True

  if isinstance(node, ast.Attribute):
    if _looks_like_tensor_name(node.attr):
      return True
    if _looks_like_tensor_name(_name_of(node.value)):
      return True

  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
    if _name_of(node.func.value) == "torch":
      return True

  return False


class SmellVisitor(ast.NodeVisitor):
  def __init__(self) -> None:
    self.smells: list[Smell] = []
    self._func_stack: list[str] = []

  def report(
    self,
    node: ast.AST,
    name: str,
    taxonomy: str,
    problem: str,
    fix: str,
    impact: str,
  ) -> None:
    self.smells.append(
      Smell(
        line=_lineno(node),
        name=name,
        taxonomy=taxonomy,
        problem=problem,
        fix=fix,
        impact=impact,
      )
    )

  # C7 recursion + C1 oversized function
  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
    self._check_oversized_function(node)
    self._func_stack.append(node.name)
    self.generic_visit(node)
    self._func_stack.pop()

  def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
    self._check_oversized_function(node)
    self._func_stack.append(node.name)
    self.generic_visit(node)
    self._func_stack.pop()

  def _check_oversized_function(self, node: ast.AST) -> None:
    end = getattr(node, "end_lineno", None)
    start = getattr(node, "lineno", None)
    if start is None or end is None:
      return
    length = end - start + 1
    if length > 40:
      self.report(
        node,
        "Oversized Function [C1 - Redundant Computation / Poor Modularity]",
        "C1",
        "Function is {} lines long (threshold is 40)".format(length),
        "Split into smaller helpers",
        IMPACT_C1,
      )

  def visit_Call(self, node: ast.Call) -> None:
    # same function calling itself
    if self._func_stack and isinstance(node.func, ast.Name):
      if node.func.id == self._func_stack[-1]:
        self.report(
          node,
          "Unnecessary Recursion [C7 - Avoidable Recursion]",
          "C7",
          "Function '{}' calls itself recursively".format(node.func.id),
          "Use a loop or a vectorised op instead",
          IMPACT_C7,
        )

    self._check_missing_vectorisation(node)
    self.generic_visit(node)

  def _check_missing_vectorisation(self, node: ast.Call) -> None:
    if not isinstance(node.func, ast.Name):
      return
    if node.func.id not in BUILTIN_REDUCTIONS:
      return
    if not node.args:
      return
    arg = node.args[0]
    arg_name = _name_of(arg)
    if isinstance(arg, ast.Attribute):
      arg_name = arg.attr if _looks_like_tensor_name(arg.attr) else _name_of(arg.value)
    if _looks_like_tensor_name(arg_name):
      self.report(
        node,
        "Missing Vectorisation [C10 - Skipping Optimised Built-ins]",
        "C10",
        "Python built-in {}() applied to tensor/array-like variable".format(
          node.func.id
        ),
        "Prefer torch.sum / torch.max / torch.min (or numpy)",
        IMPACT_C10,
      )

  # C3 loop-over-tensor, C3 recompute, C6 object creation in loop
  def visit_For(self, node: ast.For) -> None:
    self._check_loop_over_tensor(node)
    self._check_loop_body(node, _iter_target_names(node.target))
    self.generic_visit(node)

  def visit_While(self, node: ast.While) -> None:
    self._check_loop_body(node, set())
    self.generic_visit(node)

  def _check_loop_over_tensor(self, node: ast.For) -> None:
    if _is_torch_iterable(node.iter):
      self.report(
        node,
        "Loop Over Tensor [C3 - Inefficient Iteration]",
        "C3",
        "Python for-loop iterating over tensor data",
        "Use PyTorch tensor ops instead of a Python loop",
        IMPACT_C3,
      )

  def _check_loop_body(self, node: ast.AST, loop_vars: set[str]) -> None:
    body = getattr(node, "body", [])
    for stmt in body:
      for child in ast.walk(stmt):
        # C6: building list/dict/tensor inside the loop
        if isinstance(child, ast.Call) and _is_object_creation_call(child):
          self.report(
            child,
            "Object Creation Inside Loop [C6 - Unnecessary Object Creation]",
            "C6",
            "Object constructed inside a loop body",
            "Create it once outside the loop, or use in-place ops",
            IMPACT_C6,
          )

        # C3: len()/size()/.shape that don't depend on the loop variable
        if isinstance(child, ast.Call):
          if self._is_invariant_len_or_size(child, loop_vars):
            self.report(
              child,
              "Recomputing Inside Loop [C3 - Recomputing Loop-Invariant Values]",
              "C3",
              "Loop-invariant len()/size() call recomputed on every iteration",
              "Compute once before the loop and reuse",
              IMPACT_C3,
            )
        if isinstance(child, ast.Attribute) and child.attr == "shape":
          if not _expr_depends_on(child.value, loop_vars):
            self.report(
              child,
              "Recomputing Inside Loop [C3 - Recomputing Loop-Invariant Values]",
              "C3",
              "Loop-invariant .shape access recomputed on every iteration",
              "Read .shape once before the loop",
              IMPACT_C3,
            )

  def _is_invariant_len_or_size(self, node: ast.Call, loop_vars: set[str]) -> bool:
    func = node.func
    if isinstance(func, ast.Name) and func.id == "len":
      if node.args and not _expr_depends_on(node.args[0], loop_vars):
        return True
    if isinstance(func, ast.Attribute) and func.attr == "size":
      if not _expr_depends_on(func.value, loop_vars):
        if not node.args or not any(_expr_depends_on(a, loop_vars) for a in node.args):
          return True
    return False


def scan_file(path: str) -> tuple[list[Smell], int]:
  with open(path, "r", encoding="utf-8") as f:
    source = f.read()
  line_count = len(source.splitlines())
  tree = ast.parse(source, filename=path)
  visitor = SmellVisitor()
  visitor.visit(tree)

  # drop exact duplicates (same line + same message)
  unique: list[Smell] = []
  seen: set[tuple[int, str, str]] = set()
  for smell in visitor.smells:
    key = (smell.line, smell.name, smell.problem)
    if key not in seen:
      seen.add(key)
      unique.append(smell)
  unique.sort(key=lambda s: s.line)
  return unique, line_count


def format_report(path: str, smells: list[Smell], line_count: int) -> str:
  lines = [
    "GreenML Linter - Energy Smell Detector",
    "Based on Mehditabar et al. 2026 energy smell taxonomy",
    "Scanning: {}".format(path),
  ]
  separator = "━" * 48

  if not smells:
    lines.append(separator)
    lines.append("No energy smells detected. Code looks clean.")
    lines.append(separator)
    lines.append(
      "Scan complete. 0 smells found in {} lines of code.".format(line_count)
    )
    return "\n".join(lines)

  for smell in smells:
    lines.append(separator)
    lines.append(
      "LINE {} | SMELL: {}".format(smell.line, smell.name)
    )
    lines.append("Problem : {}".format(smell.problem))
    lines.append("Fix     : {}".format(smell.fix))
    lines.append("Impact  : {}".format(smell.impact))

  lines.append(separator)
  noun = "smell" if len(smells) == 1 else "smells"
  lines.append(
    "Scan complete. {} {} found in {} lines of code.".format(
      len(smells), noun, line_count
    )
  )
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    description="GreenML Linter: detect energy-inefficient patterns in ML scripts",
  )
  parser.add_argument(
    "path",
    help="Python file to scan",
  )
  args = parser.parse_args(argv)

  path = args.path
  if not os.path.isfile(path):
    print("Error: file not found: {}".format(path), file=sys.stderr)
    return 1
  if not path.endswith(".py"):
    print("Error: expected a .py file, got: {}".format(path), file=sys.stderr)
    return 1

  try:
    smells, line_count = scan_file(path)
  except SyntaxError as exc:
    print("Error: could not parse {}: {}".format(path, exc), file=sys.stderr)
    return 1
  except OSError as exc:
    print("Error: could not read {}: {}".format(path, exc), file=sys.stderr)
    return 1

  print(format_report(path, smells, line_count))
  return 0


if __name__ == "__main__":
  sys.exit(main())
