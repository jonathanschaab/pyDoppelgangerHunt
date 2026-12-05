#!/usr/bin/env python3
"""Quality Gates Runner for pyDoppelgangerHunt.

Reads quality gate specifications from gates.toml and executes them sequentially.
Serves as the single source of truth for CI workflows and local runner scripts.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


def _strip_toml_comment(line: str) -> str:
    """Strips an inline TOML comment outside single/double quotes."""
    in_quote: Optional[str] = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_quote == '"' and ch == "\\":
            escaped = True
            continue
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "#":
            return line[:idx]
    return line


def _parse_toml_string_literal(raw: str) -> str:
    """Unquotes a TOML basic or literal string."""
    text = raw.strip()
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1]
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        inner = text[1:-1]
        out: List[str] = []
        idx = 0
        escapes = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
        while idx < len(inner):
            ch = inner[idx]
            if ch == "\\" and idx + 1 < len(inner) and inner[idx + 1] in escapes:
                out.append(escapes[inner[idx + 1]])
                idx += 2
            else:
                out.append(ch)
                idx += 1
        return "".join(out)
    return text


def _split_toml_array_items(array_body: str) -> List[str]:
    """Splits comma-separated TOML array items while honoring quoted strings."""
    items: List[str] = []
    buf: List[str] = []
    in_quote: Optional[str] = None
    escaped = False
    for ch in array_body:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quote == '"' and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if in_quote is not None:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
        elif ch == ",":
            tok = "".join(buf).strip()
            if tok:
                items.append(_parse_toml_string_literal(tok))
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(_parse_toml_string_literal(tail))
    return items


def _fallback_parse_gates_toml(text: str) -> Dict[str, Any]:
    """Zero-dependency fallback TOML parser for gates.toml supporting multiline arrays."""
    data: Dict[str, Any] = {"gates": {}}
    current_section: Optional[str] = None
    lines = text.splitlines()
    idx = 0

    while idx < len(lines):
        line = _strip_toml_comment(lines[idx]).strip()
        idx += 1
        if not line:
            continue

        if line.startswith("["):
            section_match = re.match(
                r"^\[\s*([a-zA-Z0-9_\-]+(?:\s*\.\s*[a-zA-Z0-9_\-]+)*)\s*\]$", line
            )
            if not section_match:
                raise ValueError(f"Malformed or unsupported TOML section header: {line!r}")
            parts_sec = [p.strip() for p in section_match.group(1).split(".")]
            current_section = ".".join(parts_sec)
            cursor = data
            for part in parts_sec:
                if part not in cursor:
                    cursor[part] = {}
                cursor = cursor[part]
            continue

        if current_section and "=" in line:
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()

            if val.startswith("[") and not val.endswith("]"):
                parts = [val]
                closed = False
                while idx < len(lines):
                    next_line = _strip_toml_comment(lines[idx]).strip()
                    if next_line.startswith("[") and re.match(
                        r"^\[\s*[a-zA-Z0-9_\-]+(?:\s*\.\s*[a-zA-Z0-9_\-]+)*\s*\]$",
                        next_line,
                    ):
                        break
                    idx += 1
                    if next_line:
                        parts.append(next_line)
                    if next_line.endswith("]"):
                        closed = True
                        break
                if not closed:
                    raise ValueError(
                        f"Unterminated TOML array for key '{key}' in section [{current_section}]"
                    )
                val = " ".join(parts)

            parsed_val: Any
            if val.lower() == "true":
                parsed_val = True
            elif val.lower() == "false":
                parsed_val = False
            elif val.startswith("[") and val.endswith("]"):
                parsed_val = _split_toml_array_items(val[1:-1])
            else:
                parsed_val = _parse_toml_string_literal(val)

            cursor = data
            for part in current_section.split("."):
                cursor = cursor[part]
            cursor[key] = parsed_val

    return data


def _load_gates_toml(path: Path) -> Dict[str, Any]:
    """Parse gates.toml using tomllib/tomli or fallback parser."""
    if not path.is_file():
        raise FileNotFoundError(f"Gate specification not found: {path}")

    # 1. Try tomllib (Python 3.11+)
    try:
        import tomllib  # type: ignore[import-not-found]
        with open(path, "rb") as f:
            return dict(tomllib.load(f))
    except ModuleNotFoundError:
        pass

    # 2. Try tomli (Python < 3.11)
    try:
        import tomli  # type: ignore[import-not-found,import-untyped]
        with open(path, "rb") as f:
            return dict(tomli.load(f))
    except ModuleNotFoundError:
        pass

    # 3. Fallback parser supporting multiline arrays
    return _fallback_parse_gates_toml(path.read_text(encoding="utf-8"))


def _colorize(text: str, color_code: str) -> str:
    """Format text with ANSI escape codes if terminal supports it."""
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return text
    return f"\033[{color_code}m{text}\033[0m"


def _cyan(text: str) -> str:
    return _colorize(text, "0;36")


def _green(text: str) -> str:
    return _colorize(text, "0;32")


def _red(text: str) -> str:
    return _colorize(text, "0;31")


def _yellow(text: str) -> str:
    return _colorize(text, "1;33")


def _parse_version(v_str: str) -> Tuple[int, ...]:
    """Parse version string into tuple of ints for comparison."""
    return tuple(int(x) for x in v_str.split("."))


def _split_windows_command(cmd: str) -> List[str]:
    """Splits a command string preserving Windows backslashes while unwrapping paired quotes."""
    tokens: List[str] = []
    buf: List[str] = []
    has_token = False
    in_quote: Optional[str] = None
    idx = 0
    length = len(cmd)
    while idx < length:
        ch = cmd[idx]
        if in_quote == "'":
            if ch == "'":
                in_quote = None
            else:
                buf.append(ch)
            idx += 1
            continue
        if ch == "\\":
            bs_start = idx
            while idx < length and cmd[idx] == "\\":
                idx += 1
            bs_count = idx - bs_start
            has_token = True
            if idx < length and cmd[idx] == '"':
                buf.append("\\" * (bs_count // 2))
                if bs_count % 2 == 1:
                    buf.append('"')
                    idx += 1
            else:
                buf.append("\\" * bs_count)
            continue
        if in_quote == '"':
            if ch == '"':
                in_quote = None
            else:
                buf.append(ch)
            idx += 1
            continue
        if ch.isspace():
            if has_token:
                tokens.append("".join(buf))
                buf = []
                has_token = False
        elif ch == '"':
            in_quote = '"'
            has_token = True
        elif ch == "'" and (not has_token or (buf and buf[-1] == "=")):
            in_quote = "'"
            has_token = True
        else:
            buf.append(ch)
            has_token = True
        idx += 1
    if in_quote is not None:
        raise ValueError("No closing quotation")
    if has_token:
        tokens.append("".join(buf))
    return tokens


def _split_gate_command(cmd: str, *, is_windows: Optional[bool] = None) -> List[str]:
    """Parses a gate command string into argv tokens without invoking a shell."""
    use_windows = (os.name == "nt") if is_windows is None else is_windows
    if use_windows:
        return _split_windows_command(cmd)
    return shlex.split(cmd, posix=True)


def run_gates(
    spec_path: Path,
    target_gate: Optional[str] = None,
    list_only: bool = False,
) -> int:
    """Execute quality gates defined in gates.toml specification."""
    try:
        spec = _load_gates_toml(spec_path)
    except Exception as exc:
        print(_red(f"Error loading {spec_path}: {exc}"), file=sys.stderr)
        return 1

    gates_dict: Dict[str, Any] = spec.get("gates", {})
    if not gates_dict:
        print(_red("No gates found in specification."), file=sys.stderr)
        return 1

    sorted_gate_keys = sorted(
        gates_dict.keys(),
        key=lambda k: (0, int(k)) if str(k).isdigit() else (1, str(k)),
    )

    if list_only:
        print(_cyan("\nAvailable Quality Gates:"))
        print(_cyan("=" * 60))
        for k in sorted_gate_keys:
            g = gates_dict[k]
            gate_id = g.get("id", f"gate-{k}")
            name = g.get("name", "Unnamed Gate")
            desc = g.get("description", "")
            print(f" Gate {k} [{gate_id}]: {name}")
            if desc:
                print(f"   Description: {desc}")
            cmd = g.get("command") or g.get("commands", [])
            print(f"   Command: {cmd}\n")
        return 0

    py_ver_full = tuple(sys.version_info[:3])
    py_ver_str = f"{py_ver_full[0]}.{py_ver_full[1]}"
    python_exe = sys.executable
    spec_cwd = str(spec_path.resolve().parent)

    print(_cyan("\n========================================================"))
    print(_cyan(" pyDoppelgangerHunt Quality Gates (gates.toml)"))
    print(_cyan(f" Python {py_ver_str} | Single Source of Truth Runner"))
    print(_cyan("========================================================"))

    start_all = time.time()
    passed_count = 0
    skipped_count = 0
    total_selected = 0

    for k in sorted_gate_keys:
        g = gates_dict[k]
        gate_num = str(k)
        gate_id = g.get("id", f"gate-{gate_num}")
        name = g.get("name", f"Gate {gate_num}")
        min_python = g.get("min_python")

        if target_gate is not None and target_gate not in (gate_num, gate_id):
            continue

        total_selected += 1

        print(f"\n{_cyan('========================================================')}")
        print(_cyan(f" [GATE {gate_num}] {name}"))
        print(_cyan("========================================================"))

        # Check Python version constraint
        if min_python:
            req_ver = _parse_version(str(min_python))
            if tuple(sys.version_info[: len(req_ver)]) < req_ver:
                print(_yellow(f"[SKIPPED] Gate {gate_num}: {name} (Requires Python >={min_python}, current: {py_ver_str})\n"))
                skipped_count += 1
                continue

        if "commands" in g:
            raw_commands = g["commands"]
        elif "command" in g:
            raw_commands = [g["command"]]
        else:
            raw_commands = []
        commands = [raw_commands] if isinstance(raw_commands, str) else list(raw_commands)
        non_empty_commands = [str(c).strip() for c in commands if str(c).strip()]
        if not non_empty_commands:
            print(
                _red(f"\n[FAILED] Gate {gate_num}: {name} has no executable commands.\n"),
                file=sys.stderr,
            )
            return 1

        gate_failed = False
        for cmd in non_empty_commands:
            try:
                argv = _split_gate_command(cmd)
            except ValueError as exc:
                print(
                    _red(
                        f"\n[FAILED] Gate {gate_num}: {name} — invalid command syntax ({exc}): {cmd}\n"
                    ),
                    file=sys.stderr,
                )
                gate_failed = True
                break
            if not argv:
                continue
            if argv[0] in ("python", "python.exe"):
                argv[0] = python_exe

            try:
                proc = subprocess.run(argv, shell=False, check=False, cwd=spec_cwd)
            except OSError as exc:
                print(
                    _red(
                        f"\n[FAILED] Gate {gate_num}: {name} — failed to launch command ({exc}): {cmd}\n"
                    ),
                    file=sys.stderr,
                )
                gate_failed = True
                break
            if proc.returncode != 0:
                print(_red(f"\n[FAILED] Gate {gate_num}: {name}"))
                print(_red(f"Command failed with exit code {proc.returncode}: {cmd}\n"))
                gate_failed = True
                break

        if gate_failed:
            return 1

        print(_green(f"[PASSED] Gate {gate_num}: {name}\n"))
        passed_count += 1

    if total_selected == 0:
        print(
            _red(f"Error: No quality gate matched '--gate {target_gate}'."),
            file=sys.stderr,
        )
        return 1

    elapsed = time.time() - start_all
    print(_green("========================================================"))
    print(_green(f" ALL {passed_count} EXECUTED GATES PASSED CLEANLY in {elapsed:.1f}s! ({skipped_count} skipped)"))
    print(_green("========================================================\n"))
    return 0


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="pyDoppelgangerHunt Quality Gates Runner")
    parser.add_argument("--gate", "-g", default=None, help="Run specific gate by ID or number")
    parser.add_argument("--list", "-l", action="store_true", help="List all available gates")
    parser.add_argument(
        "--spec",
        default="gates.toml",
        help="Path to gates specification file (default: gates.toml)",
    )
    args = parser.parse_args()

    spec_path = Path(args.spec)
    if not spec_path.is_absolute():
        if spec_path.is_file():
            spec_path = spec_path.resolve()
        else:
            repo_root = Path(__file__).resolve().parent.parent
            spec_path = repo_root / args.spec

    exit_code = run_gates(
        spec_path=spec_path,
        target_gate=args.gate,
        list_only=args.list,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
