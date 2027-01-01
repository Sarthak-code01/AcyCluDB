"""Idempotent AST-guided integrator adding `--buffer-policy` cleanly into Phase 1 `streamlab/demo.py`.

Preserves 100% of Phase 1 `demo.py` functions, defaults, and tests:
  - Creates a backup `streamlab/demo.py.phase1.bak` before editing.
  - Adds `buffer_policy: str = "half"` to `run(...)` (defaulting to Phase 1 `HalfQueue`).
  - Routes `HalfQueue(...)` calls inside `run(...)` through `_make_demo_queue(...)` using AST spans
    (handles nested parentheses like `store=MemoryBlocks()` and multi-line calls safely).
  - Adds `--buffer-policy` CLI flag via `add_buffer_policy_arguments(parser)`.
  - Forwards `buffer_policy=args.buffer_policy` in the CLI `run(...)` invocation.
  - Validates resulting AST syntax before writing.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import shutil
import sys
from typing import List, Tuple


MARKER = "# [PHASE2-BUFFER-POLICY]"


def _line_col_to_offset(source: str, line: int, col: int) -> int:
    """Convert 1-based line and 0-based byte/char column from AST into string offset."""
    lines = source.splitlines(keepends=True)
    return sum(len(lines[i]) for i in range(line - 1)) + col


def _node_span(source: str, node: ast.AST) -> Tuple[int, int]:
    start = _line_col_to_offset(source, node.lineno, node.col_offset)
    end = _line_col_to_offset(source, node.end_lineno, node.end_col_offset)
    return start, end


def _apply_replacements(source: str, edits: List[Tuple[int, int, str]]) -> str:
    """Apply non-overlapping (start, end, replacement) edits from right to left."""
    out = source
    for start, end, repl in sorted(edits, key=lambda e: e[0], reverse=True):
        out = out[:start] + repl + out[end:]
    return out


def _append_kwarg_to_call_src(call_src: str, kwarg_text: str) -> str:
    """Append a keyword argument cleanly before the final closing ')' of a call expression."""
    close_idx = call_src.rfind(")")
    if close_idx == -1:
        return call_src
    open_idx = call_src.find("(")
    inner = call_src[open_idx + 1 : close_idx].strip()
    if not inner:
        return f"{call_src[:close_idx]}{kwarg_text}{call_src[close_idx:]}"
    prefix = call_src[:close_idx].rstrip()
    sep = " " if prefix.endswith(",") else ", "
    return f"{prefix}{sep}{kwarg_text}{call_src[close_idx:]}"


def patch_demo_source(source: str) -> str:
    """Apply idempotent `--buffer-policy` integration to a Phase 1 `streamlab/demo.py` source string."""
    if MARKER in source or "--buffer-policy" in source:
        return source

    updated = source

    # Pass 1: AST edits on original source (def run signature, HalfQueue calls inside run, CLI parser & run call)
    tree = ast.parse(updated)
    edits: List[Tuple[int, int, str]] = []

    # 1a. Insert Phase 2 helper imports after last top-level import
    last_import_end = 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _, end_off = _node_span(updated, node)
            last_import_end = max(last_import_end, end_off)

    import_snippet = (
        f"\n\n{MARKER}\n"
        "from streamlab.buffers.factory import (\n"
        "    BUFFER_POLICIES,\n"
        "    HalfQueueAdapter,\n"
        "    add_buffer_policy_arguments,\n"
        ")\n\n"
        "def _make_demo_queue(capacity: int = 128, store=None, buffer_policy: str = 'half'):\n"
        "    if buffer_policy == 'half':\n"
        "        from streamlab.half import HalfQueue\n"
        "        return HalfQueue(capacity=capacity, store=store)\n"
        "    return HalfQueueAdapter(policy=buffer_policy, capacity=capacity, store=store)\n"
    )
    edits.append((last_import_end, last_import_end, import_snippet))

    # 1b. Update `def run(...)` signature and any `HalfQueue(...)` calls inside `run`
    run_func = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            run_func = node
            break

    if run_func is not None:
        all_arg_names = [a.arg for a in run_func.args.args] + [a.arg for a in run_func.args.kwonlyargs]
        if "buffer_policy" not in all_arg_names:
            # Find the closing ')' of `def run(...):` before the first body statement
            fn_start, _ = _node_span(updated, run_func)
            body_start, _ = _node_span(updated, run_func.body[0])
            header = updated[fn_start:body_start]
            colon_idx = header.rfind(":")
            close_paren = header.rfind(")", 0, colon_idx)
            if close_paren != -1:
                abs_close = fn_start + close_paren
                open_paren = header.find("(")
                inner = header[open_paren + 1 : close_paren].strip()
                prefix_trim = header[:close_paren].rstrip()
                if not inner:
                    ins = "buffer_policy: str = 'half'"
                elif prefix_trim.endswith(","):
                    ins = " buffer_policy: str = 'half'"
                else:
                    ins = ", buffer_policy: str = 'half'"
                edits.append((abs_close, abs_close, ins))

        # Rewrite `HalfQueue(...)` instantiations inside `run`
        for sub in ast.walk(run_func):
            if isinstance(sub, ast.Call):
                is_hq = (
                    (isinstance(sub.func, ast.Name) and sub.func.id == "HalfQueue")
                    or (isinstance(sub.func, ast.Attribute) and sub.func.attr == "HalfQueue")
                )
                if is_hq:
                    c_start, c_end = _node_span(updated, sub)
                    call_src = updated[c_start:c_end]
                    f_start, f_end = _node_span(updated, sub.func)
                    replaced = "_make_demo_queue" + updated[f_end:c_end]
                    if "buffer_policy=" not in replaced:
                        replaced = _append_kwarg_to_call_src(replaced, "buffer_policy=buffer_policy")
                    edits.append((c_start, c_end, replaced))

    # 1c. Wire `--buffer-policy` into argparse parser (before `.parse_args(...)`) and forward in CLI `run(...)`
    parse_args_added = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "parse_args":
            if isinstance(node.func.value, ast.Name) and not parse_args_added:
                parser_var = node.func.value.id
                # Find the enclosing statement line to match indentation cleanly
                c_start, _ = _node_span(updated, node)
                line_start = updated.rfind("\n", 0, c_start) + 1
                indent = ""
                for ch in updated[line_start:c_start]:
                    if ch in (" ", "\t"):
                        indent += ch
                    else:
                        break
                ins_line = f"{indent}add_buffer_policy_arguments({parser_var}, default='half')\n"
                edits.append((line_start, line_start, ins_line))
                parse_args_added = True

    # Find CLI `run(...)` calls outside `def run` that pass `args.<attr>`
    for node in ast.walk(tree):
        if node is run_func:
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run":
            c_start, c_end = _node_span(updated, node)
            # Skip if inside def run itself
            if run_func is not None:
                rf_s, rf_e = _node_span(updated, run_func)
                if rf_s <= c_start <= rf_e:
                    continue
            call_src = updated[c_start:c_end]
            if "buffer_policy=" not in call_src and ("args." in call_src or "ns." in call_src):
                args_var = "args" if "args." in call_src else "ns"
                replaced = _append_kwarg_to_call_src(call_src, f"buffer_policy={args_var}.buffer_policy")
                edits.append((c_start, c_end, replaced))

    updated = _apply_replacements(updated, edits)

    # Verify syntax strictly before returning
    ast.parse(updated)
    return updated


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Integrate Phase 2 --buffer-policy into streamlab/demo.py")
    parser.add_argument(
        "--demo-path",
        default="streamlab/demo.py",
        help="Path to Phase 1 streamlab/demo.py (default: streamlab/demo.py)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Check patch without modifying file.")
    args = parser.parse_args(argv)

    demo_path = Path(args.demo_path)
    if not demo_path.exists():
        print(f"[patch_demo_phase2] File not found: {demo_path}", file=sys.stderr)
        return 1

    original = demo_path.read_text(encoding="utf-8")
    if MARKER in original or "--buffer-policy" in original:
        print(f"[patch_demo_phase2] {demo_path} already integrates --buffer-policy (no changes needed).")
        return 0

    patched = patch_demo_source(original)
    if args.dry_run:
        print(f"[patch_demo_phase2] Dry-run succeeded cleanly for {demo_path}.")
        return 0

    backup = demo_path.with_suffix(".py.phase1.bak")
    if not backup.exists():
        shutil.copy2(demo_path, backup)
        print(f"[patch_demo_phase2] Saved Phase 1 backup to {backup}")

    demo_path.write_text(patched, encoding="utf-8")
    print(f"[patch_demo_phase2] Successfully integrated --buffer-policy into {demo_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
