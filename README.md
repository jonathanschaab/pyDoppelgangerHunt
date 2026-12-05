# pyDoppelgangerHunt

AST structural code clone detector, redundancy gate, and refactoring patch synthesizer for Python.

[![CI](https://github.com/jonathanschaab/pyDoppelgangerHunt/actions/workflows/ci.yml/badge.svg)](https://github.com/jonathanschaab/pyDoppelgangerHunt/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-%E2%89%A585%25-brightgreen.svg)](https://github.com/jonathanschaab/pyDoppelgangerHunt/actions/workflows/ci.yml)
[![Code Quality](https://img.shields.io/badge/pylint-10.00%2F10-brightgreen.svg)](https://github.com/jonathanschaab/pyDoppelgangerHunt/actions/workflows/ci.yml)
[![Clones](https://img.shields.io/badge/clones-0%20(dual--tier)-brightgreen.svg)](https://github.com/jonathanschaab/pyDoppelgangerHunt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Dependencies: None](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-brightgreen.svg)](https://docs.python.org/3/)

`pyDoppelgangerHunt` analyzes Python Abstract Syntax Trees (AST) to detect Type-1 (exact), Type-2 (renamed identifiers), and Type-3 (gapped / modified statement) code duplicates. It operates with zero external runtime dependencies, relying exclusively on Python standard library modules.

---

## Technical Overview

### Detection Pipeline
1. **AST Extraction**: Parses functions, methods, compound blocks (`if`, `for`, `while`, `try`, `with`), and class bodies.
2. **Canonicalization & Normalization**:
   - Alpha-renaming of variables, attributes, and parameters (`VAR_0`, `VAR_1`) while preserving Python builtins.
   - Commutative operand sorting for symmetric operators (`a + b` $\to$ `b + a`, `x == y` $\to$ `y == x`).
   - Python idiom normalization (canonicalizing loops, comprehensions, and search idioms).
   - PEP 484/526 type annotation stripping.
3. **Similarity Metrics**:
   - $k$-shingle Jaccard similarity.
   - Multiset Jaccard (characteristic token vectors).
   - TF-IDF weighted token importance.
   - Longest Common Subsequence (LCS) alignment for gapped clone tolerance.
4. **Length & Prefix Bound Pruning**: Uses SourcererCC-style $O(1)$ upper-bound theorems to eliminate $>99\%$ of non-matching unit pairs prior to invoking dynamic programming.
5. **Clustering**: Groups transitive pairwise clone hits into connected component Clone Families using disjoint-set Union-Find with path compression.

---

## Installation

```bash
pip install pydoppelgangerhunt
```

Or clone directly as a git submodule:

```bash
git submodule add https://github.com/jonathanschaab/pyDoppelgangerHunt.git tools/pyDoppelgangerHunt
pip install -e ./tools/pyDoppelgangerHunt
```

---

## Usage Modes

### Command Line Interface

```bash
# Basic audit with 90% threshold and minimum 8 lines
pydoppelgangerhunt src/ --threshold 0.90 --min-lines 8

# Generate an interactive standalone HTML report
pydoppelgangerhunt src/ --html report.html --priority

# Sort clones by McCabe cyclomatic complexity priority score
pydoppelgangerhunt src/ --sort-by priority --top 10

# Audit git-modified lines only (PR diff gating)
pydoppelgangerhunt src/ --diff-only --since origin/main

# Include Jupyter Notebook (.ipynb) code cells
pydoppelgangerhunt notebooks/ --notebooks

# Detect divergent clones modified >90 days apart
pydoppelgangerhunt src/ --blame

# Cross-reference test coverage (SQLite .coverage or coverage.xml)
pydoppelgangerhunt src/ --coverage .coverage

# Generate git-apply compatible refactoring patch file
pydoppelgangerhunt src/ --patch refactor.patch

# Synthesize cross-file shared utility modules and replace duplicates
pydoppelgangerhunt src/ --patch refactor.patch --replace-clones --cross-file-strategy auto

# Emit OASIS SARIF 2.1.0 output for GitHub Code Scanning
pydoppelgangerhunt src/ --format sarif --output results.sarif
```

### GitHub Actions Integration

Add `pyDoppelgangerHunt` directly into your GitHub workflow:

```yaml
- name: Run pyDoppelgangerHunt Clone Gate
  uses: jonathanschaab/pyDoppelgangerHunt@v2
  with:
    target: "src/"
    threshold: "0.85"
    summary: true
    github_annotations: true
```

### Pre-Commit Hook

Add to your `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/jonathanschaab/pyDoppelgangerHunt
    rev: v2.0.0
    hooks:
      - id: pydoppelgangerhunt
        args: ["--diff-only"]
```

---

## Configuration

`pyDoppelgangerHunt` loads configuration from `pyproject.toml` or `.pydoppelgangerhunt.toml`:

```toml
[tool.pydoppelgangerhunt]
threshold = 0.85
min_lines = 8
min_tokens = 15
cross_file_strategy = "auto"
shared_module_name = "_common.py"
# closure_strictness = "strict"  # "strict" (reporting default), "pedantic" (--patch default), or "lenient"
# Prefer explicit dotted/bare names; use wildcards ("<module>.*.attr" or "*.attr") only as a last resort:
non_suppressing_ctx_managers = []
exclude = [
    "tests",
    "vendor",
    ".venv",
]
exemptions = [
    ["module_a.py:func_1", "module_b.py:func_2"],
]
```

Leaving `closure_strictness` unset (commented out) allows `--patch` (`generate_refactoring_patch`, for both `--replace-clones` / `replace_clones=True` and preview patches with `replace_clones=False`) to default automatically to `"pedantic"` while keeping reporting (`--suggest`, `--html`) on `"strict"`. Setting a canonical `closure_strictness` opts `--patch` / `generate_refactoring_patch` out of that automatic `"pedantic"` default. `pyproject.toml` also supports `format` (`"text"`, `"json"`, `"sarif"`), `sort_by` (`"similarity"`, `"priority"`, `"sloc"`), and `linkage` (`"single"`, `"complete"`, `"quasi_complete"`, `"average"`, `"medoid"`, or `"centroid"` alias); unrecognized enum values exit with CLI status `2`.

### Cross-Module Deduplication Strategies

When refactoring clones across different files with `--patch` and `--replace-clones`, `pyDoppelgangerHunt` uses directed dependency graph analysis to prevent circular imports:

- **`auto`** *(default)*: Uses `shared_module` when clones share an enclosing Python package directory; falls back to `host_module` when clones only share the repository or `src/` root.
- **`shared_module`**: Synthesizes a shared helper into a common utility module (e.g. `_common.py`) and wires module imports for each caller.
- **`host_module`**: Extracts the helper into the primary clone file and wires callers to import from it.
- **`skip`**: Skips cross-module clone pairs and focuses exclusively on intra-file deduplication.

If any proposed cross-module extraction would introduce a circular import or unresolvable path (including cycles through a package `__init__.py` whose runtime attribute bindings shadow a sibling submodule), `pyDoppelgangerHunt` records a descriptive advisory comment and keeps the refactoring transactional without emitting broken imports.

### Programmatic Refactoring API

`pyDoppelgangerHunt` exposes a programmatic API for AST unit inspection, byte-to-character column translation, reverse-order buffer replacement, and multi-file patch synthesis:

```python
from pydoppelgangerhunt import (
    AnalysisSession,
    NormalizedCoordinates,
    NormalizedSourceBuffer,
    NormalizedUnit,
    ReplacementItem,
    SCOPE_SCHEMA_VERSION,
    SourceLinesOrigin,
    UnitCollisionError,
    UnitDict,
    UnitSchema,
    UnitSpan,
    analysis_session,
    clear_dataflow_cache,
    compute_unit_byte_offsets,
    compute_unit_char_offsets,
    compute_unit_replacement_span,
    compute_unit_spans,
    console_main,
    count_physical_newlines,
    detect_line_ending,
    extract_unit_source_lines_with_state,
    generate_refactoring_patch,
    heuristic_ctx_manager_session,
    intervals_overlap,
    is_subroutine_unit,
    normalize_unit_boundary,
    refactor_module_units,
    resolve_unit_source_buffer,
    split_source_lines,
    validate_module_unit_replacements,
    validate_unit_schema,
)
```

- **`UnitCollisionError`**: Subclasses `ValueError`. Raised when candidate replacement units collide or overlap within the same source buffer (either during Tier 1 semantic AST coordinate checks or Tier 2 physical byte sweeps). Because it inherits from `ValueError`, standard exception handlers catch it transparently, while specialized handlers can differentiate collision conditions.
- **`compute_unit_spans(source_text, unit)`**: Calculates exact 0-indexed character and UTF-8 byte spans for an AST unit, returning a structured `UnitSpan(start_char, end_char, start_byte, end_byte, is_column_bounded, start_line, end_line, start_col_char, end_col_char)`.
- **`compute_unit_byte_offsets(source_text, unit)`** & **`compute_unit_char_offsets(source_text, unit)`**: Fast convenience helpers returning `(start_byte, end_byte)` or `(start_char, end_char)` coordinate tuples.
- **`compute_unit_replacement_span(source_text, unit, replacement_text, preserve_boundary_pragmas=True)`**: Resolves a replacement into a `(start_char, end_char, final_replacement_text)` tuple against the unmodified source text while preserving attached `# type: ignore` or `# noqa` boundary pragmas.
- **`split_source_lines(source_text)`**: Splits source code into physical lines with line terminators preserved. Unlike `str.splitlines()`, it splits strictly on physical Python newline sequences (`\r\n`, `\r`, `\n`) and never on form feeds (`\f`) or vertical tabs (`\v`), matching Python grammar and AST coordinate semantics.
- **`count_physical_newlines(text)`**: Accurately counts physical line endings (`\r\n`, `\r`, `\n`) across mixed and legacy lone-CR formats.
- **`detect_line_ending(*sources)`**: Detects predominant line ending format across source strings or iterables via majority vote (`\n`, `\r\n`, or `\r`), breaking ties in priority order (`\n` → `\r\n` → `\r`).
- **`intervals_overlap(s1, e1, s2, e2)`**: Fast primitive returning `True` if two half-open intervals `[s1, e1)` and `[s2, e2)` intersect; `False` otherwise.
- **`validate_unit_schema(unit, *, strict=False)`**: Validates a unit dictionary against `UnitSchema`, returning unrecognized keys (or raising `ValueError` under `strict=True`). Positionally consumed fields (`source_lines`, `inputs`, `outputs`, `precomputed_outputs`, `norm_tokens`, `calls`, list-valued `tokens`) must be ordered sequences—sets are rejected because they make helper parameter order and output pairing nondeterministic—while `non_suppressing_ctx_managers` and `shingles` also accept sets. `docstring_end` and `enclosing_class_start` are 1-based and reject `0`, aliased coordinates (`start`/`lineno`, `end`/`end_lineno`, `start_col`/`col_offset`/`start_col_offset`, `end_col`/`end_col_offset`) must agree, `"file"` accepts `str` or `os.PathLike` backed by `str`, `buffer_format` (when provided) must be `"python"` or `"nbformat"`, `closure_strictness` must be `"strict"`, `"pedantic"`, or `"lenient"`, and `non_suppressing_ctx_managers` rejects degenerate wildcards (`*`, `*.*`, or malformed `*` segments). **Schema validation is explicit**: only the high-level refactoring entrypoints (`generate_refactoring_patch`, `synthesize_shared_helper_code`, and `synthesize_refactoring_suggestion`) call `validate_unit_schema` automatically at entry; lower-level helpers (`inspect_single_unit_scope`, `extract_unit_source_lines_with_state`, `analyze_unit_variable_scope`, etc.) do not auto-validate external unit payloads unless callers invoke `validate_unit_schema` first.
- **Notebook cell sources & in-memory anchors**: Code-cell `source` fragments are concatenated per nbformat before physical line splitting (line endings normalized to `\n`); cells whose `source` is missing or contains non-string fragments, and non-code cells, are skipped during harvesting and resolve to a `SourceLinesOrigin.PLACEHOLDER` (failing closed) in `extract_unit_source_lines_with_state`. Malformed `.ipynb#<fragment>` anchors (such as `#cell_0` or `#bad`) always fail closed to `PLACEHOLDER`, and in-memory buffers resolve under `source_lines > source_text > file_source` precedence with explicit format disambiguation via `UnitSchema["buffer_format"]` (`"python"` for extracted plain-Python cell source or `"nbformat"` for raw nbformat JSON, where any non-JSON, non-code, out-of-range, or malformed payload fails closed). When `buffer_format` is omitted, `file_source` buffers starting with `{` are parsed strictly as nbformat JSON, while `source_text`/`source_lines` buffers starting with `{` are parsed as nbformat JSON only when they decode cleanly to a JSON object containing `"cells"` or `"nbformat"` (valid Python dict literals such as `{"nbformat": 4, "data": x}` and non-JSON cell text pass through as plain Python unless `buffer_format="nbformat"` is set). Plain-Python in-memory buffers alongside a syntactically valid `#cell_N` anchor are treated as authoritative unsaved cell buffers and override disk `.ipynb` anchor lookup.
- **`is_subroutine_unit(unit, source_text=None, tree=None)`**: Inspects unit metadata to
  determine if a clone unit represents an inner compound block, sliding window, or clause branch
  rather than an entire callable. Explicit `is_subroutine` boolean takes precedence; returns `True`
  for known subroutine kinds (`compound_block`, `sliding_window`, `clause_branch`), and `False`
  for whole callables, classes, and expressions (`function`, `method`, `async_function`,
  `async_method`, `closure`, `comprehension`, `complex_expr`, `class`, `data_table`). When
  `source_text` or `tree` is available, structural AST inspection
  determines whether the unit's line bounds strictly reside inside an enclosing function (`True`)
  or span the entire function definition (`False`), with kind-less units at module scope falling
  back to `True`.
- **`extract_unit_source_code(unit, repo_root=None)`**: Extracts the source lines corresponding to a code unit from memory or disk. When an AST unit is missing an `end` line coordinate, it safely falls back to returning the single line at `start` rather than slicing to the end of the file.
- **`refactor_module_units(source_text, replacements, lines=None, line_char_offsets=None, line_byte_offsets=None, dry_run=False, tier1=True, tier2=True, strict=True)`**: Applies multiple non-overlapping unit replacements in strict **reverse source order** (descending byte offsets) using single-pass buffer slicing, guaranteeing that downstream text expansions or contractions never invalidate upstream coordinates.
- **`validate_module_unit_replacements(source_text, replacements, lines=None, line_char_offsets=None, line_byte_offsets=None, tier1=True, tier2=True, strict=True)`**: Non-mutating validation helper that verifies candidate replacements for collisions across Tier 1 (AST coordinate overlap) and Tier 2 (physical byte interval sweep) without modifying or allocating new source string buffers.
- **`heuristic_ctx_manager_session(*, warn=None)`**: Context manager that isolates unproven context-manager heuristic diagnostics to the active `contextvars` execution context (propagating to worker threads via `contextvars.copy_context().run` without cross-session leakage) and emits a single consolidated summary on exit (`warn=None` defaults to `True` on outermost sessions and inherits the enclosing session's `warn` setting when nested; an explicit nested `warn=True` session with findings merges into and escalates an enclosing `warn=False` session's summary to `WARNING`).
- **`generate_refactoring_patch(clones, repo_root=..., replace_clones=..., ...)`**:
  Synthesizes a multi-file unified diff (`git apply` compatible) with dependency cycle detection
  and per-pair transactional snapshot rollback. For generator subroutines (within function or
  method definitions; module-level yields are a syntax error in Python), downstream variable
  liveness and reaching definitions ensure output parameters are paired safely; pre-unit closures,
  lambdas, and class methods treat captured variables as live to protect escaping callbacks.
  When an AST scope is analyzed at top-level module scope (e.g. in test suites), prior functions
  contribute their global reads, failing closed safely on un-definitely assigned candidates.

#### Dual-Tier Collision Validation & Pragma Preservation Example

```python
from pydoppelgangerhunt import (
    UnitCollisionError,
    check_units_overlap,
    refactor_module_units,
)

# 1. Tier 1 Semantic Overlap Rejection
# Two functions whose declared AST line spans overlap (lines 1-2 vs 2-3)
u1 = {"name": "fn1", "file": "mod.py", "start": 1, "end": 2}
u2 = {"name": "fn2", "file": "mod.py", "start": 2, "end": 3}

assert check_units_overlap(u1, u2) is True  # Fails fast before text resolution

# 2. Tier 2 Catch of Pragma-Expanded Collision
# In AST coordinates, u_stmt (col 0-5) and u_expr (col 7-21) do not overlap
src = "a = 1  # type: ignore\nb = 2\n"
u_stmt = {"name": "u_stmt", "file": "mod.py", "start": 1, "end": 1, "start_col": 0, "end_col": 5}
u_expr = {"name": "u_expr", "file": "mod.py", "start": 1, "end": 1, "start_col": 7, "end_col": 21}

assert check_units_overlap(u_stmt, u_expr) is False  # Tier 1 allows (disjoint columns)

# However, preserving the trailing '# type: ignore' pragma causes u_stmt's physical
# byte replacement span to expand across the full line, overlapping u_expr.
# Tier 2 catches the expanded byte interval collision:
try:
    refactor_module_units(src, [(u_stmt, "a = 10\n"), (u_expr, "val")])
except UnitCollisionError as exc:
    print(f"Tier 2 collision detected: {exc}")
```

#### Performance & Algorithmic Bounds

Refactoring executes in linear-logarithmic time with incremental validation:
- **Incremental Collision Checking**: Delegation checks candidate units incrementally (`O(K)` per unit against existing replacements and physical items), eliminating expensive `O(K log K)` buffer dry-runs per clone pair.
- **Micro-Benchmark**: For modules with 100+ replacements and 10,000+ lines, dual-tier validation and single-pass descending buffer slicing executes in under 5 ms on modern hardware.

##### Precision & Soundness Trade-off: Closure Scanning

> **Important (`strict` default caveat)**: Default `strict` mode uses a name-and-provenance heuristic for custom context managers and is **fail-open for neutrally named custom exception-suppressing context managers** (such as `Transaction()`, `Guard()`, or `SpanContext()`). To enforce sound fail-closed verification on every unproven context manager, run with `--closure-strictness pedantic` (or set `closure_strictness = "pedantic"` and list verified managers in `non_suppressing_ctx_managers = ["pkg.tx.atomic"]`).

When extracting generator subroutine clones that assign variables, `pyDoppelgangerHunt` conducts
a pre-unit AST walk within the enclosing scope to detect closures, lambdas, or nested classes
that capture candidate outputs prior to unit execution. Because such closures may escape into
callback tables or event loops, strict mode treats these captured names as live to defend against
escaping callbacks across lexical scopes.

- **Memoization, `AnalysisSession`, & Cache Invalidation**: Process-global memoization is
  restricted strictly to two immutable SHA-256 source-text caches: a parsed-AST cache keyed by
  full 256-bit source digest and character length, and a downstream-read liveness cache keyed by
  full 256-bit source digest, unit line/column coordinates, candidate outputs, closure strictness
  (`is_lenient`), enclosing unit inputs, subroutine classification, and unit source hash. All AST-keyed derived maps
  (parent maps, statement line indexes, closure/loop/try-with/cell-info tables, and registered
  tree source lines) live strictly inside a run-scoped `AnalysisSession` bound via
  `contextvars.ContextVar` (publicly exported as `AnalysisSession` and `analysis_session()` from
  `pydoppelgangerhunt` and `pydoppelgangerhunt.fixer`). Top-level entrypoints (`cli.main`,
  `generate_refactoring_patch`, `generate_html_report`, `synthesize_refactoring_suggestion`,
  `synthesize_shared_helper_code`, `inspect_single_unit_scope`, `analyze_unit_variable_scope`,
  and `collect_downstream_read_names`) automatically enter `with analysis_session():` so repeated
  lookups within a batch share cached maps and release every AST reference immediately when the
  session exits. Standalone calls outside an explicit session compute statelessly, so caller-owned
  `ast.AST` objects mutated between calls are observed immediately without manual eviction and
  never poison the immutable source-hash cache. Callers running custom multi-call pipelines over
  immutable ASTs can wrap their batch in `with analysis_session():` (and share sessions across
  worker threads via `contextvars.copy_context().run`). Long-running processes (such as IDE
  language servers or daemon file watchers) should call `clear_dataflow_cache()` at batch
  boundaries to release memoized parsed ASTs and source-hash liveness entries.
- **Precision vs. Soundness Trade-off**: Pre-unit closure and context-manager exception-suppression
  analysis is configured via the single `closure_strictness` knob
  (`--closure-strictness {strict,pedantic,lenient}`, or `closure_strictness = "strict"|"pedantic"|"lenient"`
  and `non_suppressing_ctx_managers = [...]` in `pyproject.toml` or per-unit `UnitSchema` dicts;
  applicable across text/`--suggest` reports, `--html` reports, and `--patch`). Precedence is uniform
  across CLI and programmatic APIs: explicit caller `closure_strictness` overrides per-unit
  `unit["closure_strictness"]`, which overrides the entrypoint default (`"pedantic"` for `--patch` /
  `generate_refactoring_patch`, `"strict"` for reporting). Unrecognized `closure_strictness` values
  in `pyproject.toml`, CLI flags, or per-unit `unit["closure_strictness"]` fields validated by
  `validate_unit_schema` (invoked automatically by `generate_refactoring_patch`,
  `synthesize_shared_helper_code`, and `synthesize_refactoring_suggestion`) raise `ValueError`, whereas passing an unrecognized string to the
  `closure_strictness=` keyword parameter logs a deduplicated warning and falls back to the
  entrypoint default in `resolve_closure_strictness_mode()`, or monotonically to
  `max(unit_mode, entrypoint_default)` in unit-aware APIs (`generate_refactoring_patch()`,
  `synthesize_shared_helper_code()`, etc.), so an unrecognized caller override never weakens the entrypoint default:
  - `strict` (default for reporting, `--suggest`, and `--html`): **Heuristic context-manager safety mode** with conservative closure-cell
    analysis. Treats pre-unit closures capturing candidate outputs as live escaping callbacks and
    enforces all closure-cell hazard checks. For `with` / `async with` blocks, calls to standard
    library non-suppressing context-manager factories (`open(...)`, `builtins.open(...)`,
    `__builtins__.open(...)`, `io.open`, `io.StringIO`, `io.BytesIO`, `io.TextIOWrapper`,
    `io.BufferedReader`, `io.BufferedWriter`, `io.BufferedRandom`, `io.BufferedRWPair`,
    `io.FileIO`, `tempfile.TemporaryDirectory`, `tempfile.NamedTemporaryFile`,
    `tempfile.SpooledTemporaryFile`, `tempfile.TemporaryFile`,
    `contextlib.nullcontext`, `contextlib.closing`, `contextlib.aclosing`, `contextlib.chdir`,
    `contextlib.redirect_stdout`, `contextlib.redirect_stderr`, `warnings.catch_warnings`,
    `threading.Lock`, `threading.RLock`, `threading.Condition`, `threading.Semaphore`,
    `threading.BoundedSemaphore`, `asyncio.Lock`, `asyncio.Condition`, `asyncio.Semaphore`,
    `asyncio.BoundedSemaphore`, `decimal.localcontext`, `unittest.mock.patch`, `mock.patch`,
    `os.scandir`, `sqlite3.connect`, `zipfile.ZipFile`, `tarfile.TarFile`, `tarfile.open`,
    `gzip.open`, `gzip.GzipFile`, `bz2.open`, `bz2.BZ2File`, `lzma.open`, `lzma.LZMAFile`,
    `mmap.mmap`, `socket.socket`, `socket.create_connection`), local variables bound to instances
    returned by those calls, and local classes with a strictly static class body whose
    `__exit__`/`__aexit__` returns only `False`/`None` are proven non-suppressing (whereas bare
    uncalled factory references such as `with open:` or `with contextlib.nullcontext:` and
    `pathlib.Path(...)` are never treated as non-suppressing context managers). Unproven context
    managers use a name-and-provenance heuristic:
    managers are treated as non-suppressing unless their terminal identifier/callee attribute
    matches—at `snake_case` or `CamelCase` token boundaries—one of the 41 case-insensitive
    suppression-idiom stems (`suppress`, `raises`, `ignor`, `subtest`, `exitstack`,
    `enter_context`, `enter_async_context`, `cancelscope`, `move_on_after`, `fail_after`, `catch`,
    `swallow`, `silen`, `quiet`, `toler`, `best_effort`, `absorb`, `trap`, `fallback`, `noop`,
    `no_op`, `shield`, `retry`, `attempt`, `skip`, `mute`, `muting`, `maybe`, `hush`, `discard`,
    `forgiv`, `squelch`, `quench`, `mask`, `handl`, `safe`, `failsafe`, `rescue`, `recover`,
    `allow`, `continue_on`, avoiding unrelated names such as `masked_array`,
    `commute`, `Mutex`, `bootstrap`, or `tolerance_ctx`) or their root
    receiver/class is proven suppressing via local/function/class `__exit__` provenance (intermediate
    attribute names on receiver chains such as `self.retry_budget.acquire()` are not scanned).
    **Note**: because this heuristic is name-based, `strict` mode is **fail-open for neutrally
    named custom exception-suppressing context managers** (such as `Transaction()`, `Guard()`,
    `SpanContext()`, `SessionScope()`, or `BatchContext()`). In units that read an enclosing
    `global` variable, `strict` mode rejects arbitrary calls, `with`/`async with` blocks,
    `import` statements, suspension points (`await`, `yield`, `yield from`, `async for`, and async comprehensions),
    attribute/subscript/descriptor mutations, deletions, and external or `@=` augmented assignments,
    while permitting C-level built-ins (`callable`, `id`, `ord`), dunder-invoking inspection/conversion
    built-ins (`bin`, `bool`, `chr`, `hex`, `int`, `isinstance`, `issubclass`, `len`, `oct`, `range`),
    implicit boolean truthiness, synchronous read-only AST expressions, and local primitive-initialized
    accumulator augmented assignments (`total = 0; total += x`) under the heuristic that user dunders
    (`__len__`, `__index__`, `__bool__`, `__radd__`, etc.) do not mutate module-level globals.
    Whenever an unproven context manager is accepted via the name heuristic or a wildcard
    allowlist pattern, `pyDoppelgangerHunt` logs a deduplicated `INFO` diagnostic and—for
    accepted/committed pairs across `--suggest`, `--html`, and `--patch` (omitting rejected or
    skipped pairs)—a session-scoped `WARNING` summary (or `INFO` when `warn=False` is passed
    explicitly) to `stderr`/logging (never polluting `stdout` or `--output` report files, while
    recording an advisory `# Note:` comment in `--suggest` / `--html` helper blocks and `--patch`
    unified diffs); `--patch` / `generate_refactoring_patch` (both `replace_clones=False` and
    `True`) defaults to `pedantic` unless `closure_strictness` is explicitly set.
    In every mode, positive non-suppression proofs (local class bodies and pure-Python stdlib
    managers such as `contextlib.nullcontext`) are withdrawn for the whole module when a finite
    single-pass syntactic guard detects direct runtime exit-protocol patching (`Cls.__exit__ = ...`,
    `del Cls.__aexit__`, `obj.__class__ = ...`, `Cls.__bases__ = ...`, direct
    `setattr`/`delattr`/`__setattr__`/`__delattr__` targeting `__exit__`/`__aexit__`/`__class__`/`__bases__`
    or a non-literal attribute name), direct `exec`/`eval` calls, or direct imported/stdlib module
    factory rebinds (`contextlib.nullcontext = ...`, `builtins.open = ...`, `mylib.Guard = ...`).
    Directly patched names are treated as suspicious (potentially suppressing) and override
    `non_suppressing_ctx_managers` for those names, while unshadowed, non-explicitly-rebound
    builtin `open(...)` and unpatched explicit `non_suppressing_ctx_managers` entries remain
    trusted. **Static trust boundary**: indirect dynamic reflection (builtin aliasing such as
    `f = setattr`, `sys.modules`/`importlib`/`vars()`/`globals()`/`dict` namespace mutations,
    metaclasses, and out-of-module monkey-patching) is intentionally outside single-file static
    AST analysis; use `closure_strictness = "pedantic"` (default for `--patch`) whenever unproven
    context managers must fail closed.
  - `pedantic` (default for `--patch` / `generate_refactoring_patch` when no explicit
    `closure_strictness` is set): **Stricter static conservative mode**
    that treats all unproven unknown `with` / `async with` context managers as potentially
    exception-suppressing unless explicitly allowlisted via `--non-suppressing-ctx-managers` or
    `non_suppressing_ctx_managers` (merged across global config and per-unit overrides), and inside
    global-reading units rejects dunder-invoking built-in calls (`len`, `bool`, `chr`, `int`, `bin`,
    `hex`, `oct`, `isinstance`, `issubclass`, `range`), all augmented assignments (`total += x`),
    and unproven implicit-dunder AST operations (binary/unary operators, non-identity comparisons and
    `in`/`not in` membership checks, attribute/`@property` and subscript reads, `for`/comprehension
    iteration, sequence/mapping unpacking, f-string formatting, `set`/`dict` key hashing, `match`
    class/value/mapping/sequence patterns on unproven subjects, non-builtin `raise`/`except`
    handlers, and boolean truth-value evaluations) unless operands are syntactic literals, literal
    containers, identity comparisons (`is` / `is not`), or unshadowed C-level built-ins (`callable`,
    `id`, `ord`)—untyped variable operands fail closed in `pedantic` mode without speculative
    local-variable type inference. Static analysis remains bounded by Python's dynamic runtime (e.g., runtime
    frame introspection via `sys._getframe()`, metaclasses, or out-of-module monkeypatching of a
    module's context-manager classes are not modeled). Prefer explicit dotted paths (e.g.,
    `pkg.tx.atomic` or `unittest.mock.patch.object`, which match absolute imports only and do not
    match relative imports such as `from ..pkg.tx import atomic`), relative imports (`.Name`
    matching any relative import ending in `Name`, such as `from . import Name` or
    `from .sub import Name`; use `.sub.Name` or `..sub.Name` to pin a specific relative module
    path and dot depth), and bare names
    (including locally defined classes); use wildcards (`<module>.*.attr` for resolvable receivers
    or, as a last resort, `*.atomic` matching `<any_receiver>.atomic(...)`) sparingly, because
    wildcard matches rely on attribute names alone without proving the receiver cannot suppress
    exceptions (accepted wildcard matches record an advisory `# Note:` comment and session summary
    warning). Bare `*`, `*.*`, Python keywords, and malformed wildcard patterns raise `ValueError`.
  - `lenient`: Precision-oriented mode that skips pre-unit
    closure liveness scanning for generator subroutines and relaxes speculative unreferenced-sibling
    closure checks, while still enforcing checks for unbound captured cells at the extraction point,
    externally mutated captured cells, intra-unit `nonlocal`/walrus mutator escapes, and sibling
    closures explicitly referenced as unit inputs.

#### Safety Model & Fail-Closed Refactoring Guarantees

When synthesizing refactoring patches and shared helpers, `pyDoppelgangerHunt` enforces
strict fail-closed safety invariants:
- **Unavailable Source Placeholders & Host-Caller Preview Semantics**: Units lacking backing source
  (including tree-only units without inline/file source) emit `"unavailable_source_placeholder"` and
  `is_control_flow_safe = False`. Because `u1` always supplies the extracted helper AST, a
  placeholder `u1` is unconditionally rejected across pair resolution, helper synthesis, and patch
  generation (preventing placeholder comment lines from ever entering a helper); for `u2`,
  subroutine extraction, `replace_clones=True`, explicit `source_text2` inputs, inline `u2`
  source buffers, readable `u2` disk files, and invalid notebook anchors/buffers reject
  placeholders, while whole-unit preview-only extraction (`replace_clones=False`, genuinely
  missing caller file) intentionally synthesizes the helper from `u1`'s verified AST and records
  a manual-import advisory comment.
- **Lexical Scope Containment & Pre-Unit Closure Isolation (Generator Subroutines)**: For generator
  subroutines, any closures, lambdas, generator expressions, or nested class definitions preceding a
  candidate unit within the enclosing lexical scope that capture potential output variables are
  conservatively treated as escaping reads. Even if a closure is not called directly within the
  unit's immediate block, it may have registered into callback tables or event loops. Candidate
  outputs captured by pre-unit closures are preserved or cause the pair to fail closed rather than
  risk silent state corruption. In `lenient` mode (`--closure-strictness lenient`), pre-unit
  closure scanning is skipped to reduce false-positive pair rejections where closures do not escape.
- **Abnormal Exit Loss Prevention**: Generator subroutines lexically enclosed in `try` blocks whose
  `except` or `finally` handlers read needed outputs are rejected. In Python, abnormal generator
  termination (`gen.close()`, `throw()`, or an exception) causes `yield from` to exit abruptly
  without returning, bypassing assignment to output variables (e.g. `total = (yield from ...)`
  never assigns `total`), leaving exception/cleanup handlers with unassigned or stale values.
  Similarly, any enclosing `with` or `async with` block whose outputs are read downstream fails
  closed, as context manager exit on premature termination or cleanup hazards cannot be assumed
  safe across arbitrary context managers (including locks, transactions, and streams).
- **Module-Level Units & Global Scope**: Intra-file AST analysis resolves downstream variable
  reads within the local module file. Because `yield` at module level is a Python `SyntaxError`,
  generator return propagation applies strictly to functions and methods. For non-generator
  module-level units, variables defined within the unit are module-level globals; ensure
  module-level refactorings do not alter globals exported as public module API. When a unit
  (subroutine, closure, comprehension, or complex expression) inside an enclosing function reads
  a variable declared `global` in that enclosing scope, calls to arbitrary functions,
  context-manager blocks (`with` / `async with`), import statements (`import` / `from ... import`),
  coroutine/generator suspension points (`await`, `yield`, `yield from`, `async for`, and
  `async` comprehensions), attribute/subscript assignments (`obj.attr = ...`, `obj[k] = ...`),
  non-static class-body attributes (`class C: attr = descriptor`,
  which can invoke `__set_name__` during class creation), external or non-primitive/`@=` augmented assignments
  (`counter += 1`, `obj.attr += 1`, `obj[k] += 1`, `total @= x`), and deletions (`del`) are
  rejected in both `strict` and `pedantic` modes as a `global_escape` hazard because they could
  rebind or mutate the module-level global mid-execution. Local arithmetic/bitwise augmented assignments on variables
  initialized inside the unit to a primitive constant (`total = 0; total += x`), implicit boolean truth-value tests,
  and read-only AST protocol operations (binary/unary/comparison operators, subscript reads, attribute/`@property`
  reads, synchronous `for`/comprehension iteration, unpacking, f-strings, and container literals) are permitted in
  `strict` mode (under the heuristic assumption that user operands do not mutate module-level globals inside protocol
  dunders such as `__radd__`, `__bool__`, `__getitem__`, `__getattr__`, `__iter__`, or `__format__`) and rejected in
  `pedantic` mode unless operands are syntactic immutable literals, literal containers, identity comparisons
  (`is` / `is not`), or unshadowed C-level built-ins (`callable`, `id`, `ord`); untyped local-variable operands fail
  closed in `pedantic` mode. C-level built-ins that do not
  invoke user-defined Python dunders (`callable`, `id`, `ord`) are permitted when unshadowed in both `strict` and
  `pedantic` modes; dunder-invoking inspection/conversion built-ins (`bin`, `bool`, `chr`, `hex`, `int`, `isinstance`,
  `issubclass`, `len`, `oct`, `range`) are permitted in `strict` mode under the heuristic assumption that user
  types do not mutate module-level globals inside `__len__`/`__bool__`/`__int__`/`__index__`/
  `__instancecheck__`/`__subclasscheck__`, and are rejected in `pedantic` mode.
- **Dynamic Scope Reflection & Opaque Callback Registry Limitations**: Downstream variable liveness
  analysis statically identifies dynamic local and global reads via `locals()`, `vars()`,
  `eval()`, `exec()`, `dir()`, and `globals()`. Dynamic reflection via runtime stack frame
  introspection (such as `sys._getframe()` or `inspect.currentframe().f_locals`) is not tracked
  statically. Likewise, anonymous closures passed directly into opaque external callback registries
  without a local binding are not tracked across synchronous calls inside non-generator
  subroutines. Functions relying on frame-inspection reflection or unregistered anonymous-closure
  callbacks should be refactored manually or marked with `# pragma: no-refactor` (which preserves
  clone detection and reporting visibility while preventing automated patch synthesis and
  refactoring).
- **Strict Coordinate Validation**: In patch generation (`--patch`), unit line coordinates must
  be strictly positive integers with `start <= end` (and `start_col < end_col` on the same line).
  Units with missing, zero, or inverted coordinates fail closed and are rejected rather than
  silently collapsing multi-line definitions into single lines. Permissive coordinate clamping is
  reserved for reporting, metrics, and visual displays.
- **Strict Positional Output Alignment & Permuted Output Rejection**: Subroutine outputs are
  paired 1:1 in strict first-store positional order. If clone candidates define matching outputs
  in differing positional orders (permuted outputs) or differing counts, the pair is rejected
  to prevent subtle tuple-unpacking bugs and preserve alpha-equivalent runtime semantics.
- **Definite Assignment Verification & Conditional Output Initialization**: Synthesized
  generator subroutines strictly require definite assignment along all internal execution paths
  for their outputs, failing closed if an output could remain unassigned before helper exit.
  For standard (non-generator) subroutines, conditionally assigned outputs are defensively
  initialized to `None` at helper entry, ensuring safe tuple-unpacking at call sites without
  triggering runtime `UnboundLocalError`.
- **Async Generator Delegation Hazard Prohibition**: In Python, asynchronous generators cannot
  combine `yield` with explicit `return <value>`. Furthermore, PEP 525 delegation via
  `async for ...: yield` loses `athrow()`/`aclose()` exception propagation semantics,
  bidirectional yield assignments, and try/with cleanup guarantees. Any clone pair where either
  unit is an async generator with return values, yield assignments, or try/with blocks is
  unconditionally skipped across both whole-function and subroutine extractions.
- **Dual-Tier Transactional Rollback**: If helper extraction or call replacement encounters
  semantic overlap, token collisions, or dependency graph cycles, the entire refactoring
  operation rolls back cleanly without leaving partial mutations or corrupting host source files.

### Troubleshooting: When the Patcher Refuses a Candidate Pair
If `pyDoppelgangerHunt` reports clones but does not propose extractions for a pair when running
with `--patch`, check verbose logs (`-v` or logging level `DEBUG`):
- **Pre-Unit Closure Escapes**: If candidate outputs are captured by closures or callbacks defined
  prior to the unit, extraction fails closed to prevent the closure from observing stale local
  state after subroutine extraction. If you have verified that the pre-unit closure is never
  invoked after the extracted unit executes, you can enable `--closure-strictness lenient`.
- **Abnormal Exit Handlers**: If a generator subroutine is enclosed in a `try` block whose `finally`
  or `except` handlers read needed outputs, extraction is rejected to protect cleanup integrity.
- **Indefinite Stores**: If an output variable in a generator subroutine lacks definite assignment
  along every internal path, extraction is rejected to protect against runtime `UnboundLocalError`.
- **Unpaired Outputs**: When duplicate variable names or arity mismatches prevent 1-to-1 output
  pairing, the pair fails closed safely.

To generate a starter configuration file in your project root:

```bash
pydoppelgangerhunt --init
```

---

## CLI Reference

| Flag | Argument | Description |
| :--- | :--- | :--- |
| `target` | `[path]` | Directory or package to scan (default: `pyproject.toml` `target`, else `pydoppelgangerhunt/` or `src/` if present, else `.`) |
| `--threshold` | `FLOAT` | Minimum similarity threshold between 0.0 and 1.0 (default: `0.90`) |
| `--min-lines` | `INT` | Minimum line count per code block (default: `8`) |
| `--min-tokens` | `INT` | Minimum normalized token count (default: `15`) |
| `--format` | `text\|json\|sarif` | Output report format (default: `pyproject.toml` `format` or `text`) |
| `--output`, `-o` | `PATH` | Output file path to save report |
| `--html` | `PATH` | Write standalone interactive HTML dashboard report |
| `--patch` | `PATH` | Write git-apply compatible unified patch file (defaults `--closure-strictness` to `pedantic` when unset) |
| `--replace-clones` | Flag | Replace duplicate clone bodies with calls delegating to extracted helpers |
| `--type-merge-strategy` | `fallback_any\|union` | Parameter typing strategy for helper synthesis (`fallback_any` or `union`) |
| `--method-binding` | `auto\|method\|module` | Target helper binding strategy (`auto`, `method`, or `module`) |
| `--cross-file-strategy` | `auto\|shared_module\|host_module\|skip` | Cross-module deduplication strategy (`auto`, `shared_module`, `host_module`, or `skip`; default: `auto`) |
| `--shared-module-name` | `FILENAME` | Target filename for shared utility extractions (default: `_common.py`) |
| `--closure-strictness` | `strict\|pedantic\|lenient` | Closure strictness mode (`strict` [heuristic `with`-suppression, default for reports/`--suggest`/`--html`], `pedantic` [all unproven `with`-managers treated as potentially suppressing, default for `--patch`], or `lenient` [relaxes speculative unreferenced-sibling closure checks while keeping unbound/mutated captured-cell, intra-unit `nonlocal`/walrus mutator, and referenced-sibling closure checks]) |
| `--non-suppressing-ctx-managers` | `NAMES` | Context manager dotted paths, `.Name` relative imports, bare names, or (as a last resort) `<module>.*.attr` / `*.attr` wildcards proven not to suppress exceptions (comma-separated or repeatable) |
| `--sort-by` | `similarity\|priority\|sloc` | Sort clone hits (default: `pyproject.toml` `sort_by` or `similarity`) |
| `--priority` | Flag | Sort clones by Priority score: $\text{Sim} \times \text{SLOC} \times \text{Complexity}$ |
| `--top` | `INT` | Truncate report to top $N$ clone pairs (does not truncate `--record-baseline`) |
| `--cluster` | Flag | Cluster pairwise hits into connected component Clone Families |
| `--diff` | Flag | Print unified line diffs between clone instances |
| `--suggest` | Flag | Synthesize shared helper function signatures |
| `--blame` | Flag | Audit git commit history and warn on divergent clones ($>90$ days) |
| `--coverage` | `PATH` | Path to `.coverage` (SQLite) or `coverage.xml` to detect asymmetric coverage |
| `--notebooks` | Flag | Parse and harvest code cells from Jupyter Notebooks (`.ipynb`) |
| `--diff-only` | Flag | Audit only lines modified in git (PR gating; incompatible with `--record-baseline` and `--prune-baseline`) |
| `--since` | `REF` | Git commit or branch reference to compare against for `--diff-only` |
| `--github-annotations` | Flag | Emit `::warning` workflow commands for GitHub PR diff tabs |
| `--stats` | Flag | Compute repository DRY score, SLOC, DLOC, and duplication metrics |
| `--summary` | `PATH` | Path to write GitHub Step Summary Markdown report |
| `--baseline` | `PATH` | Path to grandfathered baseline JSON file to suppress |
| `--record-baseline` | `PATH` | Path to record detected clones into baseline JSON file (cannot be combined with `--diff-only`) |
| `--prune-baseline` | Flag | Prune orphaned in-scope fingerprints from baseline JSON file (preserves out-of-scope records on subdirectory scans; cannot be combined with `--diff-only`) |
| `--min-calibration-frequency` | `INT` | Document frequency threshold to retain shingle in calibration (default: `1`; recommend >= 2 for monorepos > 100k units) |
| `--novel-pair-budget` | `INT` | Candidate pair budget cap for novel shingles in differential scans (default: `10000`) |
| `--sliding-window` | Flag | Enable sliding statement window scanner |
| `--harvest-closures` | Flag | Harvest nested closures and inner functions |
| `--idioms` | Flag | Canonicalize Python idioms (loops, comprehensions, search loops) |
| `--abstract-expressions`| Flag | Abstract arithmetic expressions and condition tests (NiCad Type-3-2) |
| `--gapped-tolerance` | Flag | Compute LCS alignment with length-bound pruning |
| `--preserve-docstrings` | Flag | Preserve docstrings during AST token extraction (docstrings stripped by default) |
| `--preserve-annotations`| Flag | Preserve PEP 484/526 type annotations (annotations stripped by default) |
| `--max-index-frequency` | `FLOAT` | Inverted index frequency threshold to prune ubiquitous shingles (default: `0.25`) |
| `--workers` | `INT` | Number of worker processes for parallel AST harvesting |

CLI exit codes: `0` when no clones (or only baselined clones) are found cleanly, `1` when clones are reported cleanly (or on `--strict-type4` violations or missing `--prune-baseline` path/file errors), `2` for invalid CLI or configuration usage (`argparse`), `3` when internal diagnostic errors occur without clones, and `4` when both clones and internal diagnostic errors occur.

During CLI execution (`pydoppelgangerhunt` via `console_main()`), Python compiler `SyntaxWarning` and invalid-escape `DeprecationWarning` messages emitted while parsing user repositories are suppressed at process startup. Programmatic calls to `cli.main()` and direct library callers do not mutate process-global `warnings.filters` and retain standard Python warning behavior unless wrapped explicitly by the caller.

### Baseline Calibration & Massive Monorepo Deployments

When running differential scans in CI pipelines (`--diff-only --baseline baseline.json`), `pyDoppelgangerHunt` reuses pre-computed corpus calibration metadata (shingle frequencies and corpus size) from the recorded baseline to provide fast, approximate IDF weighting and dynamic stop-shingle pruning bounds without having to recompute global repository frequency statistics from scratch. To guarantee that calibration never suppresses potentially valid clone candidates (preventing false negatives), candidate pruning is conservative when calibrated document frequencies are near the pruning cutoff. Baselines are portable across Windows and POSIX CI runners: matching Passes 1–4 recompute canonical paths from explicit `file_a`/`file_b` endpoints while preserving strict POSIX case sensitivity on Linux/macOS.

For massive monorepos (> 100k AST units), `compute_corpus_calibration` retains shingles across the entire codebase. By default, singleton shingles (appearing in only 1 unit) are indexed. Setting `--min-calibration-frequency 2` (or configuring `min_calibration_frequency = 2` in `pyproject.toml`) discards singleton shingles during `--record-baseline`, dramatically compressing baseline JSON file size and in-memory footprint while providing high stop-shingle pruning efficiency with approximate IDF weighting. When `--min-calibration-frequency` is specified during `--record-baseline`, `pyDoppelgangerHunt` records detailed shingle pruning counts, compression ratios, and estimated payload savings directly inside the `corpus_calibration` metadata and prints summary compression metrics upon baseline generation to facilitate CI compression benchmarking across diverse codebase topologies. In addition, `--novel-pair-budget 10000` (configurable via `novel_pair_budget` in `pyproject.toml`) bounds the pairwise candidate comparison budget for novel shingles introduced during differential scans.


---

## Quality Gates & Invariant Standards

All pull requests and releases are validated against 7 automated quality gates defined centrally in `gates.toml`:

| Gate | Target | Tool / Command | Invariant Threshold |
| :--- | :--- | :--- | :--- |
| **Gate 1** | Type Safety & Py3.9 Compat | `mypy` + `scripts/check_py39_compat.py` | 0 mypy errors & Python 3.9 syntax/runtime-API compatibility across all source, test, and script files |
| **Gate 2** | Code Quality | `pylint` | Strict **10.00 / 10.00** rating |
| **Gate 3** | Packaging Hygiene | `deptry` (Python >= 3.10) | 0 unused, missing, or transitive dependencies |
| **Gate 4** | AST Security | `bandit` | 0 security issues (`-ll`) |
| **Gate 5** | Supply Chain | `pip-audit` (Python >= 3.11) | 0 known CVEs in virtual environment |
| **Gate 6** | Unit Tests & Coverage | `pytest` + `pytest-cov` | 100% passing, **$\ge 85.0\%$ branch coverage** |
| **Gate 7** | Clone Barrier | `pydoppelgangerhunt` | 0 clones across Tier 1 ($\ge 70\%$, 8 lines) and Tier 2 ($\ge 80\%$, 6 lines) |

### Executing Quality Gates Locally

All gates can be executed locally in under 25 seconds via the shared runner or cross-platform wrappers:

```bash
# Python runner (driven by gates.toml)
python scripts/run_quality_gates.py

# Run a specific gate by ID or number
python scripts/run_quality_gates.py --gate type-safety
python scripts/run_quality_gates.py --gate tests-coverage

# POSIX shell wrapper (Linux / macOS)
./scripts/check_quality_gates.sh

# PowerShell wrapper (Windows)
pwsh -File .\scripts\check_quality_gates.ps1
```

For full quality gate metrics and verification logs, see [Pull Request #1](https://github.com/jonathanschaab/pyDoppelgangerHunt/pull/1).

---

## References & Acknowledgements

The design and detection pipeline of `pyDoppelgangerHunt` draw inspiration from foundational research in software clone detection and static code analysis:

- **SourcererCC** (Sajnani, H., Saini, V., Ossher, J., & Lopes, C. V., *SourcererCC: Scaling Code Clone Detection to Big-Code*, ICSE 2016): Inverted index candidate filtering, token frequency weighting, and length/prefix-bound pruning theorems that enable near-linear clone detection across large codebases.
- **NiCad** (Roy, C. K., & Cordy, J. R., *NICAD: Accurate Detection of Near-Miss Intentional Clones Using Flexible Pretty-Printing and Code Normalization*, ICPC 2008): AST structural normalization, blind identifier renaming, commutative operator canonicalization, and boilerplate statement filtering for Type-2 and Type-3 near-miss clones.
- **CCAligner** (Wang, P., Svajlenko, J., Wu, Y., Xu, Y., & Roy, C. K., *CCAligner: A Code Clone Detector for Finding Clones with Large Language Gaps*, ICSE 2018): Token-based sequence alignment algorithms using Longest Common Subsequence (LCS) with dynamic bound pruning for gapped clone tolerance.
- **McCabe Cyclomatic Complexity** (McCabe, T. J., *A Complexity Measure*, IEEE Transactions on Software Engineering, 1976): Complexity-weighted priority scoring ($\text{Similarity} \times \text{SLOC} \times \text{Cyclomatic Complexity}$) to elevate high-risk, cognitively complex clone pairs in refactoring workflows.
- **Non-Maximum Suppression (NMS)**: Geometric containment suppression of redundant sub-clones within larger compound clone blocks, adapted from spatial object detection.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
