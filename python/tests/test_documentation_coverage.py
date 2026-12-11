"""Automated enforcement tests for Python docstrings, PyO3 docs, and PEP 561 type stubs.

Run standalone (in minimal or full Python environments):
    python python/tests/test_documentation_coverage.py
    python python/tests/test_documentation_coverage.py --strict-stubs
    python python/tests/test_documentation_coverage.py --warn-only
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
import warnings
from pathlib import Path

import survey_sim
import survey_sim.survey_sim as ext

_REPO_PYTHON_PKG = Path(__file__).resolve().parents[1] / "survey_sim"


def _emit_or_fail(title: str, file_rel: str, items: list[str], *, blocking: bool) -> None:
    """Fail with AssertionError when blocking, or surface non-blocking GitHub PR warnings."""
    if not items:
        return
    summary = ", ".join(items)
    msg = f"{title} ({summary})"
    if blocking:
        raise AssertionError(msg)
    warnings.warn(msg, UserWarning, stacklevel=3)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::warning file={file_rel},line=1,title={title}::{msg}", flush=True)
        step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if step_summary:
            with open(step_summary, "a", encoding="utf-8") as fh:
                fh.write(f"### {title} (`{file_rel}`)\n\n")
                for item in items:
                    fh.write(f"- `{item}`\n")
                fh.write("\n")


def test_compiled_extension_docstrings(warn_only: bool = False) -> None:
    """Every public PyO3 class, function, method, and property must carry a non-placeholder docstring."""
    assert survey_sim.__doc__ and len(survey_sim.__doc__.strip()) >= 25
    assert ext.__doc__ and len(ext.__doc__.strip()) >= 25

    missing: list[str] = []
    placeholders: list[str] = []

    for mod_label, mod in [("survey_sim.survey_sim", ext), ("survey_sim", survey_sim)]:
        for name in sorted(dir(mod)):
            if name.startswith("_"):
                continue
            obj = getattr(mod, name)
            if inspect.ismodule(obj):
                continue
            doc = (inspect.getdoc(obj) or "").strip()
            if len(doc) < 25:
                missing.append(f"{mod_label}.{name} (len={len(doc)})")
            if doc.startswith("Python wrapper for"):
                placeholders.append(f"{mod_label}.{name}")

            if inspect.isclass(obj) and obj.__module__ == ext.__name__:
                for attr_name in sorted(n for n in dir(obj) if not n.startswith("_")):
                    attr = inspect.getattr_static(obj, attr_name)
                    attr_doc = (inspect.getdoc(attr) or "").strip()
                    if not attr_doc:
                        missing.append(f"{mod_label}.{name}.{attr_name}")

    _emit_or_fail(
        "Placeholder PyO3 docstrings found",
        "python/src/lib.rs",
        placeholders,
        blocking=not warn_only,
    )
    _emit_or_fail(
        "Missing or too-short extension docstrings",
        "python/src/lib.rs",
        missing,
        blocking=not warn_only,
    )


def test_pure_python_ast_docstrings(warn_only: bool = False) -> None:
    """Every pure-Python module, public class, public function, and public method must have a docstring."""
    py_files = sorted(_REPO_PYTHON_PKG.glob("*.py"))
    assert py_files, f"No Python modules found under {_REPO_PYTHON_PKG}"

    missing: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if not ast.get_docstring(tree):
            missing.append(f"{path.name}:<module>")
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    continue
                if not ast.get_docstring(node):
                    missing.append(f"{path.name}:class {node.name}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name.startswith("_") and item.name != "__init__":
                            continue
                        if not ast.get_docstring(item):
                            missing.append(f"{path.name}:{node.name}.{item.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                if not ast.get_docstring(node):
                    missing.append(f"{path.name}:{node.name}")

    _emit_or_fail(
        "Missing pure-Python docstrings",
        "python/survey_sim/__init__.py",
        missing,
        blocking=not warn_only,
    )


def test_pyi_stub_completeness(strict: bool = False) -> None:
    """Ensure ``py.typed`` exists and check ``survey_sim.pyi`` parity against the compiled extension."""
    py_typed = _REPO_PYTHON_PKG / "py.typed"
    stub_path = _REPO_PYTHON_PKG / "survey_sim.pyi"
    assert py_typed.is_file(), f"Missing PEP 561 marker: {py_typed}"
    assert stub_path.is_file(), f"Missing type stub file: {stub_path}"

    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))
    stub_classes: dict[str, set[str]] = {}
    stub_funcs: set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            members: set[str] = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not item.name.startswith("_"):
                        members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if not item.target.id.startswith("_"):
                        members.add(item.target.id)
            stub_classes[node.name] = members
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                stub_funcs.add(node.name)

    missing_items: list[str] = []
    for name in sorted(n for n in dir(ext) if not n.startswith("_")):
        obj = getattr(ext, name)
        if inspect.isclass(obj):
            if name not in stub_classes:
                missing_items.append(f"class {name}")
                continue
            runtime_members = {n for n in dir(obj) if not n.startswith("_")}
            for member in sorted(runtime_members - stub_classes[name]):
                missing_items.append(f"{name}.{member}")
        elif callable(obj):
            if name not in stub_funcs:
                missing_items.append(f"def {name}")

    _emit_or_fail(
        "Missing PyO3 type stub entries",
        "python/survey_sim/survey_sim.pyi",
        missing_items,
        blocking=strict,
    )


if __name__ == "__main__":
    args = set(sys.argv[1:])
    warn_only = "--warn-only" in args
    strict_stubs = "--strict-stubs" in args and not warn_only
    test_compiled_extension_docstrings(warn_only=warn_only)
    test_pure_python_ast_docstrings(warn_only=warn_only)
    test_pyi_stub_completeness(strict=strict_stubs)
    print("Documentation and type stub coverage checks passed.")
