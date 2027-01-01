# Spec Delta

## ADDED Requirements

### Requirement: Opt-In Backend-Agnostic Code-Graph Explore Tool
The agent runtime and CLI SHALL expose an opt-in `explore` read tool with a backend-neutral JSON schema (`query: string`, optional `max_files: integer`) that auto-enables when the workspace contains `spannercg.json` or `.spannercg/`, supports explicit enable/disable overrides via runtime config and CLI flags (`--explore` / `--no-explore`), and preserves the zero-LSP tool registry boundary.

#### Scenario: Auto-detection enables explore when code-graph metadata is present
- **WHEN** `AgentRuntime` initializes against a workspace containing `spannercg.json` or `.spannercg/` under the default auto mode
- **THEN** the runtime registers the `explore` tool descriptor in `<tools>` and schema validation with backend-neutral parameters (`query`, optional `max_files`) and zero Spanner-, MCP-, or LSP-specific identifiers

#### Scenario: Auto-detection omits explore when workspace has no code-graph metadata
- **WHEN** `AgentRuntime` initializes against a workspace without `spannercg.json` or `.spannercg/` under the default auto mode
- **THEN** the `explore` tool descriptor is omitted from `<tools>` and tool schema validation

#### Scenario: Explicit CLI and config flags override auto-detection
- **WHEN** a user invokes `gorgon run` or `gorgon repl` with `--explore` on an unindexed workspace or `--no-explore` on an indexed workspace
- **THEN** `--explore` registers the `explore` tool regardless of marker files and `--no-explore` suppresses it regardless of marker files

#### Scenario: Expanded tool registry enforces zero live LSP primitives
- **WHEN** the agent runtime assembles its full tool descriptor list including `explore` and `run_command`
- **THEN** zero descriptors contain `lsp`, `tsserver`, `tsc`, `diagnostic`, `vocabtrie`, or `completionmasker`

### Requirement: Bounded Code-Graph Subprocess Execution and Graceful Fallback
When `explore` is invoked against a subprocess code-graph backend, the runtime SHALL execute inside the workspace root with strict wall-clock timeout and UTF-8-safe output byte capping, and SHALL degrade gracefully with an actionable `grep`/`read` fallback hint whenever the backend is unavailable, times out, or errors.

#### Scenario: Subprocess runs contained in workspace root with bounded output
- **WHEN** the model calls `explore` with a valid `query` and the configured code-graph CLI emits verbatim symbol and source output exceeding `max_output_bytes`
- **THEN** the adapter executes the command with its working directory set to the workspace root, truncates the output cleanly on a UTF-8 character boundary within the byte cap, sets `truncated: true`, and returns the bounded payload

#### Scenario: Missing binary, timeout, or non-zero exit degrades gracefully without aborting the loop
- **WHEN** the configured code-graph binary is missing, exits non-zero, or exceeds its wall-clock timeout during an `explore` call
- **THEN** the runtime terminates any timed-out child process, returns a non-fatal fallback observation (`fallback: true`) containing an actionable hint directing the agent to use `grep`, `glob`, and `read`, and allows the ReAct loop to continue on the next turn

#### Scenario: Invalid explore arguments are rejected by schema validation
- **WHEN** the model invokes `explore` with a missing or empty `query` or an out-of-range `max_files` value
- **THEN** the dispatcher rejects the call with a structured schema/argument validation error without spawning a subprocess

### Requirement: Optional Hashline Stamping and Read-Before-Write Integration for Explore
When Hashline stamping is enabled for `explore`, the runtime SHALL stamp `{line_number}:{hash}| {text}` content anchors onto returned verbatim line-numbered source blocks and register workspace-contained returned files in the session read registry so the agent can perform a next-turn anchored `edit`.

#### Scenario: Explore stamps Hashline anchors and unlocks next-turn anchored edit
- **WHEN** `explore` returns verbatim line-numbered source lines for a workspace-contained file with Hashline stamping enabled, and the model invokes `edit` on that file in the following turn using the stamped `(line_number, hash)` anchors
- **THEN** the `explore` output contains `{line_number}:{hash}| {text}` prefixes matching `read` hashes, the file is registered in the session SHA-256 read registry, and the next-turn Hashline `edit` succeeds atomically without a redundant `read`

#### Scenario: External or non-existent paths in explore output are never registered for editing
- **WHEN** `explore` output references a file path outside the workspace root or a path that does not exist on disk
- **THEN** the runtime refuses to register that path in the session read registry and workspace containment remains enforced on any subsequent `edit`
