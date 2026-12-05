# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] - 2026-11-11

### Added
- **Closure Strictness Modes (`--closure-strictness {strict,pedantic,lenient}`)**:
  Added CLI flag and configuration setting (`closure_strictness` in `pyproject.toml` and `UnitSchema`) across text/`--suggest`, `--html`, and `--patch` (full behavioral specification in `README.md`):
  - `strict` (default for reporting, `--suggest`, and `--html`): conservative closure-cell analysis plus a token-boundary name-and-provenance heuristic for unknown `with`/`async with` context managers (fail-open for neutrally named custom suppressors; logs a deduplicated `INFO` diagnostic and a session-scoped `WARNING` summary by default, or `INFO` when `warn=False` is passed explicitly).
  - `pedantic` (default for `--patch` and `generate_refactoring_patch` when no explicit `closure_strictness` is set): treats all unproven unknown context managers as potentially suppressing unless listed in `non_suppressing_ctx_managers`, and rejects unproven implicit-dunder operations inside global-reading units.
  - `lenient`: skips pre-unit closure liveness scanning for generator subroutines and relaxes unreferenced-sibling closure checks while retaining unbound-cell, external-mutation, and mutator-escape guards.
- **`non_suppressing_ctx_managers` Configuration**:
  Added `--non-suppressing-ctx-managers` CLI flag and `non_suppressing_ctx_managers` setting in `pyproject.toml` and `UnitSchema` (supporting absolute dotted module paths—which do not match relative imports—`.Name` relative imports matching any relative import ending in `Name` as well as dot-depth-pinned `.sub.Name` / `..sub.Name` paths, bare names, locally defined classes, and—as a last resort—`<module>.*.attr` / `*.attr` wildcard suffixes, rejecting degenerate wildcards and Python keywords with `ValueError`, including `frozenset` and `collections.abc.Set` inputs), union-merged across global config and per-unit overrides.
- **Public Scope Schema Checking, Source Origin, Boundary Normalization, & Schema APIs (`SCOPE_SCHEMA_VERSION`, `SourceLinesOrigin`, `NormalizedUnit`, `normalize_unit_boundary`, `resolve_unit_source_buffer`, `console_main`, `extract_unit_source_lines_with_state`, `inspect_single_unit_scope`, `scope_matches_closure_mode`, `ensure_unit_scope_closure_mode`, `UnitSchema`, `validate_unit_schema`)**:
  Exported `SCOPE_SCHEMA_VERSION = 2`, `SourceLinesOrigin` (`enum.auto()` `Enum` exposing `.is_placeholder`, `.is_pre_sliced`, and `.has_real_source`; non-`str` `source_lines` items fail closed to `SourceLinesOrigin.PLACEHOLDER`), `NormalizedCoordinates`, `NormalizedSourceBuffer`, `NormalizedUnit`, `normalize_unit_boundary`, `resolve_unit_source_buffer`, `console_main` (process-entrypoint wrapper that applies `SyntaxWarning` filtering only at process startup, leaving library calls to `cli.main()` free of process-global `warnings.filters` mutation), `extract_unit_source_lines_with_state`, `inspect_single_unit_scope`, `scope_matches_closure_mode`, `ensure_unit_scope_closure_mode`, `UnitSchema` (`allow_snippet_only`, `source_lines_is_col_sliced`, `buffer_format`, `closure_strictness`), `validate_unit_schema`, and context-isolated `heuristic_ctx_manager_session` (propagated via `contextvars`, using `contextvars.copy_context().run` for worker pools).
- **Distinct `stale_source_code` and `invalid_unit_columns` Control-Flow Hazards**:
  Scope inspection records `"stale_source_code"` when an explicit `source_code` snippet diverges from the underlying module AST/source, and `"invalid_unit_columns"` when `start_col` / `end_col` coordinates are inverted or exceed physical UTF-8 line byte bounds (including off-by-one `end_col > line_byte_len`).
- **Granular Closure Hazard Telemetry**:
  Added `closure_hazard_reasons` (`cell_severing`, `conditional_live_in`, `global_escape`, `unresolved_span_bounds`, `invalid_lexical_declaration`, `unavailable_source_for_closure_mode`, `unavailable_source_placeholder`, `snippet_only_missing_enclosing_context`) to scope inspection results while keeping the patch skip-reason key `"severed closure cell"`.
- **Async Generator Delegation Hazard Guard**: Added `has_async_generator_delegation_hazard`
  (aliasing `is_async_generator_with_return_value`) guarding against PEP 525 delegation hazards
  (`async for ...: yield` losing `athrow()`/`aclose()` propagation, return values, yield
  assignments, or try/with cleanup blocks) across both subroutine and whole-function extractions.
- **Run-Scoped `AnalysisSession` & Public Cache Clearing (`AnalysisSession`, `analysis_session`, `clear_dataflow_cache`)**: Added
  `AnalysisSession`, `analysis_session()`, and `clear_dataflow_cache()` in `pydoppelgangerhunt`
  and `pydoppelgangerhunt.fixer`. All AST-keyed derived maps (parent maps, statement indexes,
  closure/loop/try-with/cell-info tables) are isolated inside a run-scoped `AnalysisSession`
  bound to `contextvars` and garbage-collected automatically on session exit, while process-global
  caches hold only immutable SHA-256 source-text keys (`clear_dataflow_cache()` resets those
  immutable caches plus any active session).
- **Closure Warning Cache Reset**: Resetting closure warning deduplication state is included automatically when calling `clear_dataflow_cache()` in long-running processes.
- **Subroutine Unit Classification**: Added `is_subroutine_unit` to detect compound blocks,
  sliding windows, and clause branches while excluding whole functions, methods, classes, and
  data tables.
- **Pre-Unit Generator Expression Capture**: Extended closure detection to inspect
  `ast.GeneratorExp` within statements and class bodies alongside functions, classes, and lambdas.
- **Form-Feed Preserving Dedent**: Preserved leading and trailing form-feed characters (`\x0c`) during unit source dedentation without distorting relative block indentation.
- **Finite Syntactic Runtime Exit-Protocol Guard**: A bounded single-pass syntactic guard detects direct runtime patching of `__exit__`/`__aexit__`/`__class__`/`__bases__` (attribute assignment/deletion and direct `setattr`/`delattr`/`__setattr__`/`__delattr__` targeting those attributes or a non-literal attribute name), direct `exec`/`eval` calls, and direct imported/stdlib module factory attribute rebinds (`contextlib.nullcontext = ...`, `builtins.open = ...`, `mylib.Guard = ...`), withdrawing local class-body and pure-Python stdlib non-suppression proofs while keeping unshadowed builtin `open(...)` and unpatched explicit `non_suppressing_ctx_managers` entries trusted. Indirect reflection (`f = setattr`, `sys.modules`/`importlib`/`vars()`/`globals()`/`dict` namespace mutation, metaclasses, and out-of-module monkey-patching) is explicitly documented outside the single-file static trust boundary; callers requiring fail-closed safety against untrusted context managers use `closure_strictness = "pedantic"`.
- **Notebook Cell Source & Anchor Validation**: Code-cell `source` fragments are concatenated per nbformat before physical line splitting (normalizing line endings to `\n`), and cells with a missing `source`, non-string fragments, or a non-`code` cell type are skipped during harvesting and DRY metrics and resolve to `SourceLinesOrigin.PLACEHOLDER` (failing closed) instead of being coerced into Python source. Malformed `.ipynb#<fragment>` anchors fail closed even with populated in-memory source fields (including `source_code`), and active in-memory buffers resolve under `source_lines > source_text > file_source` precedence with explicit `buffer_format` (`"python"` | `"nbformat"`) disambiguation (failing closed on out-of-range, non-code, or corrupt JSON when `buffer_format="nbformat"`, when `file_source` starts with `{`, or when `source_text`/`source_lines` decodes cleanly to a JSON dict with `"cells"` or `"nbformat"`), while authoritative full-cell plain-Python buffers in `source_lines` or `source_text` paired with syntactically valid `#cell_N` anchors act as unsaved cell buffers overriding lower-precedence `file_source` and disk `.ipynb` lookup.
- **Package Initializer Export Tracking on `ModuleDependencyGraph`**: Added `mark_package_dynamic_exports`, `register_package_exports`, `package_exports_attribute`, and `add_source_imports` (plus optional `package_exported_attrs`, `dynamic_export_packages`, and `pending_from_attr_edges` keyword arguments on `ModuleDependencyGraph.__init__`) so dependency graphs record top-level runtime bindings inside package `__init__.py` files, migrate export metadata on `add_alias`, and promote previously queued internal attribute-import edges when exports are registered incrementally.

### Changed
- **Strict `UnitSchema` Field Validation & Authoritative TOML Config Loading**: `validate_unit_schema` now requires ordered sequences (rejecting sets) for positionally consumed fields (`source_lines`, `inputs`, `outputs`, `precomputed_outputs`, `norm_tokens`, `calls`, list-valued `tokens`), rejects `0` for the 1-based `docstring_end` and `enclosing_class_start`, rejects disagreeing coordinate aliases (`start`/`lineno`, `end`/`end_lineno`, `start_col`/`col_offset`/`start_col_offset`, `end_col`/`end_col_offset`), accepts `str` or `os.PathLike` (backed by `str`, honored via `os.fspath()` across path normalization, source extraction, baseline, git diff, matching, clustering, coverage, metrics, patching, and reporting) for `"file"`, validates canonical `buffer_format` (`"python"` | `"nbformat"`), `closure_strictness` values, and `non_suppressing_ctx_managers` wildcard patterns, and runs automatically once per unique unit at `generate_refactoring_patch`, `synthesize_shared_helper_code`, and `synthesize_refactoring_suggestion` entry (lower-level helpers require callers to invoke `validate_unit_schema` explicitly); `non_suppressing_ctx_managers` and `shingles` accept sequences or sets (with `UnitSchema` rejecting bare `str` for `non_suppressing_ctx_managers` on unit dicts, unlike `pyproject.toml`). TOML configuration loading treats stdlib `tomllib` / `tomli` as authoritative whenever importable (never falling through to the Python < 3.11 line scanner on absent sections or syntax errors) and enforces TOML 1.0 literal-string rules in the zero-dependency fallback. Migration note: pass lists/tuples rather than sets for positional `UnitSchema` fields, pass lists/tuples/sets (not a bare string) for `unit["non_suppressing_ctx_managers"]`, and fix any invalid TOML syntax in `pyproject.toml` rather than relying on fallback parsing.
- **Explicit Notebook `buffer_format` Disambiguation**: Replaced heuristic substring/AST sniffing of corrupt in-memory notebook buffers with the explicit `buffer_format` (`"python"` | `"nbformat"`) field on `UnitSchema` and `NormalizedUnit`. Migration note: callers passing raw or potentially corrupt nbformat JSON in `source_text` or `source_lines` for an anchored `.ipynb#cell_N` unit should set `buffer_format="nbformat"` so malformed JSON fails closed, and callers passing extracted cell code starting with a Python dict literal can set `buffer_format="python"` explicitly.
- **Syntactic Pedantic Global-Read Dunder Check**: Tightened `pedantic` global-reading unit checks to a closed single-pass syntactic proof over immutable literals, literal containers, identity comparisons (`is` / `is not`), and unshadowed C-level built-ins (`callable`, `id`, `ord`), failing closed on untyped local-variable operands instead of attempting local-variable type inference (`strict` mode continues to allow read-only expressions and primitive-initialized local accumulators).
- **BREAKING** - **Default `strict` Mode Tightened, `pedantic` Default for `--patch`, & Single-Knob `closure_strictness` Precedence**:
  Default `strict` mode now models `with`/`async with` exception suppression and rejects impure calls, `with` blocks, `import` statements, suspension points (including async comprehensions), and non-local mutations inside global-reading units; patch generation (`generate_refactoring_patch` and `--patch`, for both `replace_clones=False` and `replace_clones=True`) defaults to `pedantic` when no explicit `closure_strictness` is set in caller args, config files, or unit dicts. `closure_strictness` (`"lenient" | "strict" | "pedantic"`) is the single canonical strictness configuration knob across CLI, `pyproject.toml`, `UnitSchema`, and Python APIs. Invalid `closure_strictness` values in `pyproject.toml`, invalid per-unit `unit["closure_strictness"]` fields (via `validate_unit_schema`), or invalid CLI flags raise `ValueError` (exiting with CLI usage status `2`), while passing an unrecognized string via the `closure_strictness=` keyword parameter logs a deduplicated warning and falls back to the entrypoint default (`resolve_closure_strictness_mode()`) or monotonically to `max(unit_mode, entrypoint_default)` in unit-aware APIs (`generate_refactoring_patch()`, `synthesize_shared_helper_code()`, etc.).
- **Monotone Pair Strictness Resolution & `closure_strictness` Defaults**:
  `closure_strictness` defaults to `None` across scope, pairing, synthesis, patch, and HTML report APIs so per-unit `UnitSchema` and `pyproject.toml` settings apply when not overridden, and pair resolution uses the stricter of the two units' resolved modes.
- **BREAKING** - **Precomputed Scope Schema & Mode Compatibility Checking (`SCOPE_SCHEMA_VERSION == 2`) & Placeholder Safety**:
  In `analyze_unit_variable_scope`, `synthesize_shared_helper_code`, and `generate_refactoring_patch`, caller-supplied `scope`, `scope1`, `scope2`, and `unit["scope"]` dictionaries missing `scope_schema_version == 2` or mismatching active closure flags emit a once-per-run `WARNING`, discard manual overrides, and recompute from backing module source (or fail closed with `"unavailable_source_for_closure_mode"` when source is unavailable). Snippet-only subroutine/expression units without backing module context fail closed unless `allow_snippet_only=True` is set, tree-only units lacking inline/file source emit `"unavailable_source_placeholder"`, and placeholder `u1` units are unconditionally rejected (while placeholder `u2` units are rejected for subroutines, `replace_clones=True`, explicit `source_text2`, inline `u2` source buffers, readable `u2` disk files, or invalid notebook anchors/buffers, and permitted only in whole-unit preview mode for genuinely missing `u2` files where `u1`'s verified AST supplies the helper).
- **CLI Diagnostic Stream Routing, Exit Codes, & Report-Boundary Error Isolation**:
  Consolidated heuristic and wildcard context-manager summaries log exclusively to `stderr` / logging (`WARNING` by default, or `INFO` when `warn=False` is passed explicitly) rather than `stdout` or `--output` files (recording only accepted/committed pairs across `--suggest`, `--html`, and `--patch` so rejected or skipped pairs do not emit summary warnings), while `--suggest`, `--html`, and `--patch` synthesized outputs record inline `# Note:` comments for both heuristic and wildcard context-manager acceptances. At the CLI (`--suggest`, `--diff`) and `generate_html_report` boundaries, unexpected per-pair exceptions (other than `MemoryError`) log a warning with traceback, increment the diagnostic error counter (emitting a summary warning to `stderr`), and emit an inline diagnostic fallback without aborting the batch. In `generate_refactoring_patch` (`--patch`), upfront `validate_unit_schema` checks fail fast on malformed caller unit schemas, internal/environment errors (`AttributeError`, `NameError`, `RecursionError`, `ImportError`, `MemoryError`) propagate loudly, expected per-pair collision/delegation/syntax rejections (`UnitCollisionError`, delegation-call build errors, `SyntaxError`) roll back and skip at `DEBUG`, and other unexpected per-pair exceptions (including internal `TypeError` and `ValueError`) roll back the failing pair, log a warning with traceback, and invoke `on_diagnostic_error`. Direct calls to `synthesize_refactoring_suggestion` propagate `ValueError`, `TypeError`, and `MemoryError` (with genuine heap-OOM `MemoryError` propagating consistently across AST parsing, scope inspection, synthesis, and patch layers while CPython parser nesting-limit overflows fail closed). CLI exit codes distinguish clean runs (`0`), clean clone findings / `--strict-type4` violations / missing `--prune-baseline` file errors (`1`), `argparse`/configuration usage errors (`2`), internal diagnostic errors without clones (`3`), and clone findings with internal diagnostic errors (`4`).
- **Run-Scoped AST Memoization & Mutation Safety (`AnalysisSession`)**:
  Replaced process-global AST-identity caches with run-scoped `AnalysisSession` instances entered automatically by top-level entrypoints (`cli.main`, `generate_refactoring_patch`, `generate_html_report`, `synthesize_refactoring_suggestion`, `synthesize_shared_helper_code`, `inspect_single_unit_scope`, `analyze_unit_variable_scope`, and `collect_downstream_read_names`). Caller-supplied `ast.AST` objects passed via `tree=` / `tree1=` / `tree2=` are never stored in process-global caches, so in-place AST mutations between calls are observed immediately without manual eviction and never poison the immutable SHA-256 source-hash caches.
- **BREAKING** - **`--suggest` & `--html` Helper Synthesis Delegation & Unified Pair Evaluation**:
  `synthesize_refactoring_suggestion` (`--suggest`), `generate_html_report` (`--html`), and `generate_refactoring_patch` (`--patch`) share a single pair-evaluation pipeline for pair closure policy resolution, per-unit scope inspection, and core hazard classification (with shared per-file/per-notebook-cell source and AST caching in reports), distinguishing safety rejections (`rejected as unsafe`) from structural incompatibilities (`skipped as structurally incompatible`).
- **PEP 227 Lexical Class-Scope Filtering & Pattern Irrefutability**:
  Enforced PEP 227 class-scope visibility rules across scope and closure analysis and treated `None` patterns as refutable in pattern-binding analysis.
- **Scoped AST Interval & Synthetic Unit-AST Isolation**:
  Memoized AST scope intervals without stashing attributes on `ast.AST` nodes and isolated synthetic unit ASTs within `AnalysisSession` so detached or synthetic wrappers are never cached globally.
- **Explicit Column-Slicing Contract for Expression Units**:
  `comprehension` and `complex_expr` units undergo full closure-cell and control-flow hazard checks, relying on explicit `source_lines_is_sliced` and `source_lines_is_col_sliced` flags rather than indentation or expression-parsing heuristics and failing closed (`"invalid_unit_columns"`) when `end_col` exceeds physical UTF-8 line byte length.
- **Scoped Subroutine Colon Fallback**: Restricted colon detection in unit names to units with
  unspecified kind (`not kind`), preventing named functions containing colons from false
  subroutine classifications while maintaining support for legacy kind-less blocks.
- **Batch Boundary Dataflow Cache Clearance**: Clarified that `clear_dataflow_cache()` is exposed
  as a public API for callers to invoke at batch boundaries rather than running automatically
  within `generate_refactoring_patch`, avoiding cache thrashing during concurrent patch runs
  while allowing long-running runners to release memoized ASTs.
- **Loop-Carried Liveness for Unit Inputs**: Updated `collect_downstream_read_names` and
  `resolve_clone_generator_subroutine_outputs` to preserve unit inputs that are updated in
  enclosing loops across iterations, preventing accumulator variables from resetting across loop
  batches, and incorporated `unit_inputs` into immutable downstream cache keys while isolating
  caller-supplied `tree` analyses inside `AnalysisSession`.
- **BREAKING** - **Coordinate Failure Policy**: Required explicit, parseable `start` and `end`
  bounds in `compute_unit_spans` (with non-positive line coordinates clamped), while mutation APIs
  (`replace_unit_in_source`, `refactor_module_units`) strictly validate with
  `is_valid_unit_coordinates(u, strict=strict)` and raise `ValueError` on missing, zero,
  negative, or inverted coordinates rather than silently defaulting.
- **Subroutine Classification Scope**: Extended whole-unit kind classification in
  `is_subroutine_unit` with `class` and `data_table` (and `async_method`), preventing nested
  classes and data tables inside callables from being misclassified as subroutine blocks, and
  unified kindless-module heuristics during scope inspection.
- **BREAKING** - **Coordinate Validation Policy**: `is_valid_unit_coordinates` (when called with
  default `strict=False`) requires a positive `start` coordinate (`start > 0`) and rejects empty
  dictionaries `{}` as well as zero/negative/inverted coordinates (`end < start`).
- **Coordinate Parsing Function Evolution**: `parse_unit_coord` accepts composite line:column
  strings (e.g. `"12:0"` returning `12`), and returns `None` when `default=None` instead of
  raising `ValueError` or coercing to `0`.
- **PEP 604 Pipe Union Normalization**: Synthesized helper parameter and return type annotations
  normalize PEP 604 union pipes (`|`) to `typing.Union`, preserve `Annotated[T, ...]` metadata
  arguments, and convert `X | None` to `typing.Optional[X]` for Python 3.9 compatibility.
- **BREAKING** - **Subroutine Kind Pairing Enforcement**: Refactoring patch synthesis enforces
  that clone pairs must have matching subroutine kinds
  (`is_subroutine_unit(u1) == is_subroutine_unit(u2)`).
- **BREAKING** - **Strict Positional Output Alignment & Permuted Output Rejection**:
  `synthesize_shared_helper_code` and `generate_refactoring_patch` (via `resolve_clone_pair_outputs`) strictly pair subroutine outputs by first-store position and reject conflicting positional orders (permuted outputs) or unequal counts.
- **Downstream Read Analysis Cache Key**: Cache keys incorporate full 256-bit SHA-256 source
  content digests (hex string), line/column coordinates, candidate outputs, unit inputs,
  closure strictness flag (`is_lenient`), subroutine classification (`is_subroutine`), and unit
  source hash. By omitting file path and unit names, cache entries are cleanly shared across
  identical files and clones.
- **Liveness Model Dynamic Reads**: Added `globals()` to dynamic read detection alongside
  `locals()`, `vars()`, `eval()`, `exec()`, and `dir()`.
- **Intra-Unit Closure Output Capture Rejection**: Rejects generator subroutine extraction
  when an intra-unit closure captures candidate outputs, taking into account column offsets.
- **Enclosing `with` Block Exit Safety**: Any enclosing `with` or `async with` block whose
  outputs are read downstream causes generator subroutines to fail closed.
- **Lexical Yield Assignment Scoping**: Confined `has_yield_assignment` to the outer unit scope
  and excluded `yield from` expressions.
- **Context-Aware Async Classification**: Pure synchronous code inside `async def` remains a
  synchronous helper, allowing deduplication with synchronous twins.
- **Fail-Closed Async Status on Missing Source**: When source text cannot be loaded, async
  status for yield-containing units is marked unknown (`None`), failing closed in helper
  synthesis and patch generation.
- **Receiver Metadata Path Restriction**: Receiver metadata disk inspection is confined
  strictly to `.py` files inside the repository root or current working directory.
- **Line-Splitting & Source-Decoding Public API**: Exposed `split_source_lines`,
  `count_physical_newlines`, and `read_python_source_text` (single-open UTF-8 BOM and PEP 263
  coding-cookie decoding with optional `strict=True` fail-closed mode) in `source_lines`.
- **CLI Baseline Guardrails, Config Resolution, & `compute_repository_dry_stats(audit_tests=...)`**:
  - Rejected `--diff-only` combined with `--record-baseline` or `--prune-baseline` via CLI usage error (exit code `2`) to prevent differential scans from truncating or wiping grandfathered baseline records, and prevented `--top` from truncating clones saved by `--record-baseline`.
  - Resolved and validated `format`, `sort_by`, and `linkage` from `pyproject.toml` / `.pydoppelgangerhunt.toml` consistently with CLI flags (exiting `2` on invalid values, and accepting `"centroid"` as a `"medoid"` alias on both `--linkage` and config), while aligning differential calibration mismatch warnings with the active calibration matcher.
  - Added `audit_tests: bool = False` to `compute_repository_dry_stats()` and forwarded `audit_tests` and `include_notebooks` from CLI runs.
  - Preserved out-of-scope baseline records during subdirectory `prune_baseline()` runs (while relativizing absolute in-scope endpoints so dead in-scope records are pruned) and recomputed record fingerprints from explicit `file_a`/`file_b` endpoints across Passes 1–4 for Windows↔POSIX baseline portability.

### Removed
- **Legacy Scope Dispatcher (`dispatch_analyze_unit_variable_scope`) & Internal Package Re-Exports**: Removed legacy `dispatch_analyze_unit_variable_scope` dispatcher and removed private helper re-exports from `pydoppelgangerhunt.fixer` and top-level package exports (keeping all public API exports including `is_subroutine_unit`).

### Fixed
- **Concurrent Heuristic Session Isolation, Context-Manager Rebinding Invalidation, & Closure-Carrier Alias Propagation**:
  Isolated concurrent `heuristic_ctx_manager_session` contexts via `contextvars` without broadcasting unassociated thread diagnostics across active sessions, invalidated context-manager provenance across local and `global`/`nonlocal` rebinding without caching `strict`-mode heuristic classifications as `pedantic` proof, propagated escaped closure-carrier reads across post-aliasing container mutations, class attributes, and recursive factories, and ensured invalid notebook JSON or out-of-range `#cell_N` anchors return `SourceLinesOrigin.PLACEHOLDER` with normalized lone-`CR` line endings in `extract_unit_source_lines_with_state`.
- **Multi-Item `with` Header & Nested Context-Manager Provenance**:
  Items in multi-item `with`/`async with` statements following a suppressing or unknown item (or raising `as` target unpacking) mark their `as` targets and header `:=` walrus bindings as conditional rather than definite, while advancing provenance across `stmt.items` and `try`/`else`/`except`/`finally` blocks.
- **Write-Only Dead Conditional Store Pruning**:
  Write-only conditional stores are promoted to `inputs` only when live after the unit (in declared `outputs`, captured by an enclosing closure cell, or read downstream).
- **Global-Read Call Purity, Implicit-Dunder Hooks, & Wildcard Import Guards**:
  Restricted calls and implicit protocol hooks inside units reading an enclosing `global` variable (including rejecting async comprehensions in `strict` mode and unproven dunder operations in `pedantic` mode; see `README.md`), and rejected all calls when `from ... import *` is in scope.
- **Process-Entrypoint `SyntaxWarning` Suppression & Deep Notebook JSON Guard**:
  Removed library-level `warnings` mutation during AST parsing, symbol-table parsing, and programmatic `cli.main()` calls so library callers preserve standard Python `SyntaxWarning` diagnostics without process-global `warnings.filters` mutation, confining `SyntaxWarning` and invalid-escape `DeprecationWarning` suppression strictly to the console-script entrypoint `console_main()`. Guarded notebook `.ipynb` JSON loading against `RecursionError` with bounded caching and skipped JSON parsing for non-anchor `.ipynb` paths.
- **In-Memory Prioritized Unit Source Loading and Excerpt Slicing**: Prioritized in-memory unit
  source buffers (`source_text`, `file_source`, and non-sliced `source_lines`) before falling
  back to disk during unit source loading, and ensured line-1 excerpts are identified as sliced excerpts
  rather than full-file text.
- **End Column Key Precedence Alignment**: Aligned coordinate key lookup across dataflow analysis and source extraction
  to `("end_col", "end_col_offset")`, matching `start_col`.
- **Duplicate Skip Comment Prevention on Same-File Plans**: Prevented redundant skip comments during
  refactoring patch generation when clone pairs share the same file plan.
- **Defensive Type and Attribute Handling in Line Bound Resolution**: Added non-dict type guards
  and `AttributeError` handling during unit line-bound resolution, ensuring
  malformed unit inputs default safely to `(1, 1)`.
- **Renamed Input and Output Propagation in Clone Delegation**: Forwarded resolved secondary
  clone outputs across same-file and host-module delegations during patch generation, preventing clone 2
  from synthesizing delegation statements with clone 1's variable bindings.
- **Inclusive Column Boundary for End-of-Unit Closures**: Classified same-line closures beginning
  at the exclusive end column offset (`col_offset >= end_col`) as post-unit rather than intra-unit.
- **Enclosing With Block Downstream Read Analysis**: Evaluated enclosing `with` and `async with`
  block safety fail-closed against reads occurring downstream of the compound block where
  exception-handling context managers resume.
- **Single-Line Unit Whole-Line Containment Fallback**: Fell back to whole-line containment during
  downstream read analysis when the end column offset cannot be resolved, ensuring single-line units without
  precomputed inputs discover live-ins and loop-carried dependencies.
- **Sound Loop-Carried Kill Analysis**: Snapshotted pre-unit killed bindings (with branch merging
  across `if`/`try`/`with` blocks) upon first reaching the unit during downstream read analysis,
  preventing conditional resets prior to the unit from unsoundly pruning loop-carried accumulator
  dependencies.
- **Parse Cache Key Content Isolation**: Keyed the AST parse cache on `(content_hash, len(source_text))`
  and dropped unit-dict digest fallbacks, preventing AST cache collisions from unit-level snippets.
- **Indented Method Helper Compilation**: Replaced `textwrap.dedent` during helper compilation
  validation during helper synthesis and patch generation by wrapping indented method
  definitions in `if 1:\n`, preventing spurious `IndentationError` when helpers contain column-0
  triple-quoted strings.
- **AST-Based Subroutine Async Detection**: Replaced raw source text regex scanning during receiver/async metadata resolution
  with AST node traversal within unit bounds, and recognized async comprehensions at arbitrary
  nesting depths while honoring `unit["is_async"]`.
- **Pragma Refactoring Suppression**: Moved `# pragma: no-refactor` from harvesting suppression
  to refactoring patch generation, keeping units visible in clone detection and
  reporting while skipping them during automated patch synthesis with a diagnostic comment.
- **Eager Generator Expression Slot Validation**: Validated exact argument positions and arities
  for built-in consumers (`min`, `max`, `dict`, `sum`, `list`, `set`, `tuple`, `frozenset`, `any`,
  `all`, `sorted`, and `str.join`) with no starred arguments, preventing non-iterated keyword or
  start arguments from being misclassified as eagerly consumed.
- **Enclosing With/Try Loop Re-entry Detection**: Evaluated loop-carried live-ins across enclosing
  compound block spans so accumulator reads that re-enter `with`/`try` blocks on subsequent loop
  iterations are detected.
- **Compound Statement Branch State Isolation in Unit Live-Ins**: Maintained branch store isolation
  across `for`, `while`, `try`, `with`, and `match` blocks during unit live-in extraction even when
  the compound statement header begins before the unit, while guarding `ExceptHandler.name` and
  `match` pattern bindings by unit bounds.
- **Sub-Line Slicing & Unmapped Statement Validation in `complex_expr` Units**: Guarded whole-line
  target pruning against sub-line units and failed closed on multi-statement semicolon lines and
  unmapped statement kinds (`ast.Assert`, bare `ast.AnnAssign`) in whole-line `complex_expr` units.
- **Cached AST Propagation & Closure Traversal Optimization**: Reused parsed ASTs across helper synthesis,
  receiver binding, and patch generation, pre-checked `# pragma: no-refactor` on unit slices before
  full-file tokenization, deduplicated `ClassDef` body traversal, and isolated PEP 695 `TypeAlias`
  and `ClassDef` type parameters as well as `match`/`case` pattern bindings during closure analysis.
- **Whole-Line Comprehension Assignment Target & Indentation Preservation**: Unified whole-line
  `comprehension` and `complex_expr` delegation during patch generation so whole-line comprehension units
  retain their assignment target, leading indentation, trailing newline, and boundary pragmas.
- **Innermost Scope Selection & Subroutine Coinciding Bounds**: Tie-broke same-span inner definitions
  by column offset and excluded nested `def`/`class` nodes coinciding with subroutine bounds so
  nested generators do not pollute outer subroutine async/yield metadata.
- **Single-Line Enclosing Loop Retention for Sub-Line Units**: Retained single-line loops as
  enclosing loops when sub-line column offsets are present (`start_col` after the loop column),
  enabling loop-carried read detection on single-line loops without misclassifying whole-loop units.
- **Tree Resolution Alignment**: Unified effective AST resolution across downstream read analysis
  and closure collection in `resolve_clone_generator_subroutine_outputs`, preventing module-level
  shadowing mismatches.
- **Multi-line Import Header Support in Helper Validation**: Split synthesized helper import headers
  on triple newlines (`\n\n\n`) with CR/LF normalization during compilation validation, supporting
  multiline parenthesized imports and column-0 strings.
- **In-Memory Receiver Metadata Population**: Forwarded `source_text` and `tree` through
  `synthesize_shared_helper_code` so virtual units without disk files receive accurate async and
  receiver metadata.
- **Strict Coordinate Parameter in Module Replacements**: Added `strict: bool = True` to
  `validate_module_unit_replacements`, forwarding to `refactor_module_units`.
- **Missing `end` Single-Line Fallback**: Documented `extract_unit_source_code` returning a single
  line when `end` coordinate is omitted.
- **Downstream Cache Key Unit Inputs Normalization**: Normalized `unit["inputs"]` before building
  downstream read cache keys so populated vs. unpopulated unit inputs do not collide, and guarded
  against malformed or unhashable input elements in `collect_downstream_read_names`.
- **Re-entrant Synchronization for Downstream Caching**: Used a re-entrant lock for dataflow cache
  synchronization to guarantee deadlock-free nested cache lookups.
- **Alternative Column Offset Validation**: Extended `is_valid_unit_coordinates`
  to validate both canonical (`start_col`, `end_col`) and offset alias keys (`start_col_offset`,
  `end_col_offset`), rejecting negative or inverted column bounds across all aliases.
- **Sliced Excerpt Guard in File Loading**: Rejected unflagged partial file fragments during unit
  file text loading when line counts are shorter than `end` or `start > 1`.
- **Strict Assignment Operator Regex in Synthesis**: Prevented equality and relational comparisons
  (`==`, `!=`, `<=`, `>=`) from matching assignment target stripping during helper synthesis.
- **Word-Boundary Async and Yield Classification**: Used word-boundary matching for `yield`,
  `yield from`, `await`, `async for`, and `async with` during receiver metadata analysis to avoid false positives on
  identifiers such as `await_timeout` or `yield_step`.
- **Column-Aware Semicolon Statement Boundaries**: Extended downstream read checks
  with column offset bounds to detect same-line downstream reads in compound or semicolon-separated
  statements.
- **Lambda Body Scope Traversal**: Handled expression-bodied scopes (`ast.Lambda`) cleanly during
  local-name extraction without leaking inner comprehension targets or nested lambda bindings.
- **Normalized Path Cross-Checking in Patch Plans**: Canonicalized file paths via
  `normalize_path_string` when rendering file patch plans.
- **Scope Shadowing for Eager Built-ins**: Checked whether eager built-in consumers (`sum`, `min`,
  `max`, `any`, etc.) are shadowed by parameters or local bindings in the enclosing scope.
- **Multi-Type Union & Quoted Forward Reference Normalization**: Normalized multi-type PEP 604
  unions containing `None` (`int | str | None` -> `Optional[Union[int, str]]`), unions of quoted
  forward references (`'"NodeA" | "NodeB"'` -> `'Union["NodeA", "NodeB"]'`), and qualified
  `typing.Optional` / `typing_extensions.Optional` prefixes during helper synthesis.
- **Parser Unit Async Status (`is_async`)**: Populated `is_async` during AST harvesting for units
  containing asynchronous constructs, including top-level async comprehensions and sub-line column
  bounds while isolating nested synchronous scopes (`ClassDef` and `Lambda`).
- **Bracket-Stack Type Parsing**: Validated balanced bracket pairs when splitting delimited type
  annotation strings during helper synthesis.
- **Priority Score on Inverted Coordinates**: Restored `compute_priority_score` to return `0.0`
  when unit coordinates are inverted or non-positive.
- **Symlinked and Aliased Root Safe Path Resolution**: Permitted parent directories whose canonical
  paths match or are ancestors of `target_root` during safe unit file path resolution.
- **Type Annotation, Bare Target, and PEP 695 `TypeAlias` Live-In Analysis**: Visited
  `AnnAssign.annotation`, bare subscript/attribute targets (`arr[idx]: int`), and PEP 695
  `TypeAlias` statements (including type parameter bounds and defaults) while isolating lexical
  `type_params`.
- **Whole-Line Subscript, Attribute, and `AugAssign` LHS Load Pruning, RHS Operand Ordering & Arity Guard**:
  Pruned unreferenced LHS subscript/attribute loads, `AugAssign` targets, and receiver attributes
  across `Assign`, `AnnAssign`, `AugAssign`, `Return`, and `Expr` whole-line expression units,
  ordered surviving inputs by first free-load appearance on the RHS, mapped call-site arguments
  and helper parameter metadata positionally, preserved `method_binding="method"` on same-class
  whole-line expression units, and failed closed when pruned RHS input arities differ.
- **Sync vs. Async Iterator Return Annotation Cross-Check**: Preserved synchronous vs. asynchronous
  iterator return annotations (`Iterator`, `Generator`, `Iterable`, `AsyncIterator`, `AsyncGenerator`,
  including `typing.` / `collections.abc.` prefixes) according to helper async state during
  helper synthesis.
- **Expression Unit Kind Parity & `Return` Target Stripping**: Aligned `comprehension`/`complex_expr`
  kinds across kind-less twins while rejecting conflicting explicit kinds, unwrapped `ast.Return`
  alongside assignment statements, and cleared outputs on pruned expression scopes.
- **Downstream `For`/`With`/`Match` Target `Load` Traversal & Intra-Unit `Delete` / Walrus Scoping**:
  Recorded `Load` sub-expressions inside `for`, `with`, comprehension, and `match` targets, tracked
  `del` targets as live-ins while clearing prior stores, isolated branch-local `NamedExpr` (`:=`)
  bindings across comprehensions, `BoolOp`, and `IfExp`, and tightened sub-expression column end
  resolution on multi-statement lines.
- **PEP 695 Generic Function & Class `type_params` Handling**: Preserved top-level generic function
  `type_params` onto synthesized helper headers during helper synthesis (pruning unreferenced non-common
  type parameters), evaluated decorators and parameter defaults outside `type_params` scope,
  prevented recursive `TypeAlias` names from leaking into outer loads, permitted `global T` inside
  `def f[T]` while rejecting `nonlocal T` targeting type parameters across direct and nested scopes
  unless shadowed by a real parameter or local binding, scanned `type_params` bounds/defaults and
  runtime annotations for class-private mangled names, and failed closed with
  `type_param_closure_capture` when hoisting local or class-scoped type parameter bounds to module
  scope.
- **Multiline String, PEP 701 F-String, & PEP 750 T-String Continuation Preservation**: Preserved
  continuation lines inside multiline string, f-string, and Python 3.14 t-string literals (including
  multi-line `{...}` interpolations and lone-`\r` buffers) without zeroing block margins or injecting
  indentation prefixes during helper synthesis, and guarded inline pragma attachment against
  line-continuation backslashes and multiline string openings while preserving pragmas on
  comment-ending backslashes.
- **Shadowed Package Initializer Attribute Cycle Detection**:
  Updated `ModuleDependencyGraph.build_from_repository`, `check_cycle_if_imports_added`, and cross-module patch planning to stream repository files one at a time (`__init__.py` files first, parsing each AST once) and retain explicit `<from> -> <pkg>` dependency edges for `from <pkg> import <attr>` and aliased dotted `import <pkg>.<attr> as <name>` imports whenever `pkg/__init__.py` binds or re-exports `<attr>` at runtime (preventing partial-initialization import cycles that bind a submodule object instead of the exported attribute). Plain submodule imports (`from . import sub`, `from . import sub as sub`, `import pkg.sub as sub`) and `TYPE_CHECKING`-only branches are excluded so sibling shared-module extractions and self-imports do not raise false cycles, while unaliased `import pkg.sub` still records its top-level binding (`pkg`) to catch same-name submodule (`pkg/pkg.py`) shadowing. Package initializers fail closed as dynamically exporting on wildcard imports (`*`), any top-level binding form of `__getattr__` (functions, classes, assignments, tuple unpacking, imports, walrus expressions), module-level `globals`/`locals`/`vars`/`setattr`/`exec` calls (including inside `for`/`with` target expressions), or unreadable/unparseable files; reverse aliases are resolved automatically across `register_package_exports`, `add_source_imports`, and `check_cycle_if_imports_added`. Static trust boundary: indirect reflection (aliased builtins, `sys.modules[__name__]` mutation, inter-procedural helper calls mutating `globals()`, `eval()`), synchronous `class`-body `global`/`globals()` mutations, unaliased `import pkg.sub` top-level attribute reads, flow-sensitive `del`, and aliased `TYPE_CHECKING` guards remain outside the syntactic analysis boundary.
- **UTF-8 BOM & PEP 263 Decoding Parity, Receiver/Import/Ordering Safety, & Provenance Fixes**:
  Decoded UTF-8 BOM and PEP 263 Python files consistently across harvesting, source extraction, DRY
  metrics, dependency-graph analysis, and unified-diff patching (preserving leading UTF-8 BOM bytes
  on patched non-empty line 1, failing closed on lone-BOM existing files, undecodable bytes, stripped
  or altered PEP 263 coding cookies, and
  non-UTF-8 diff hunks whose bytes diverge from UTF-8 to preserve `git apply` fidelity without
  mojibake), decoded `.ipynb` and `baseline.json` files with
  `utf-8-sig`, forwarded `repo_root` in rejected refactoring suggestions, rejected empty-normalized
  paths in `CanonicalPathResolver.equivalent()`, backfilled blank `receiver_kind=""` while honoring
  explicit `None` opt-out, preserved non-attribute custom receiver loads, ordered module helpers
  after pre-clone top-level attribute/subscript and decorator/default/runtime-annotation setup without pushing helpers
  past clones on unshadowed builtins, treated quoted forward-reference typing names separately from
  unquoted runtime annotations, honored explicit `non_suppressing_ctx_managers` for suspicious-stem
  `from`-imports after suppressor/exit-patch/rebind checks, downgraded rebound stdlib factories
  during provenance binding, preserved loop fixpoint provenance for loop-enclosed deferred
  callables, and inspected `ast.YieldFrom` in `@contextmanager` classification.

## [1.0.0] - 2026-09-20
### Added
- Initial release of pyDoppelgangerHunt: AST-based code clone detection, redundancy gates,
  and refactoring patch generation.
