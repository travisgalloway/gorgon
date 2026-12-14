"""Verifiable rewards package for RLVR / GRPO (#78, #444).

Standard acyclic package: core primitives live in `src.train.verifiers.core`,
domain verifiers live in `src.train.verifiers.<domain>`, and this package
re-exports the unified public surface.
"""

from __future__ import annotations

from src.train.verifiers.core import *  # noqa: F401, F403
from src.train.verifiers.core import _select_hatches  # noqa: F401

# --------------------------------------------------------------------------- #
# #341 -- Systems, native & mobile stack verifiers (Rust, C/C++, Swift, Kotlin)
# --------------------------------------------------------------------------- #
from src.train.verifiers.systems_mobile import (
    CppCompilerOracle,
    CppStaticVerifier,
    CppVerifier,
    KotlinCompilerOracle,
    KotlinStaticVerifier,
    KotlinVerifier,
    RustCompilerOracle,
    RustStaticVerifier,
    RustVerifier,
    SwiftCompilerOracle,
    SwiftStaticVerifier,
    SwiftVerifier,
    SystemsMobileVerifier,
    find_cpp_escape_hatches,
    find_kotlin_escape_hatches,
    find_rust_escape_hatches,
    find_swift_escape_hatches,
    parse_cpp_diagnostics,
    parse_kotlin_diagnostics,
    parse_rust_diagnostics,
    parse_swift_diagnostics,
    resolve_cpp_toolchain,
    resolve_kotlin_toolchain,
    resolve_rust_toolchain,
    resolve_swift_toolchain,
)

# --------------------------------------------------------------------------- #
# #342 -- Data Engineering, Contracts & Query Verifiers
# --------------------------------------------------------------------------- #
from src.train.verifiers.data_contracts import (
    ArchitectureBoundaryVerifier,
    BaseContractVerifier,
    CleanArchitectureOracle,
    CleanArchitectureVerifier,
    DataContractsVerifier,
    DataPipelineOracle,
    DataPipelineVerifier,
    GraphQLContractOracle,
    GraphQLVerifier,
    OpenApiContractOracle,
    OpenApiVerifier,
    ProtobufContractOracle,
    ProtobufVerifier,
    SqliteMemoryOracle,
    SqlStaticVerifier,
    SqlVerifier,
    find_architecture_escape_hatches,
    find_data_pipeline_escape_hatches,
    find_graphql_escape_hatches,
    find_openapi_escape_hatches,
    find_protobuf_escape_hatches,
    find_sql_escape_hatches,
    resolve_graphql_toolchain,
    resolve_openapi_toolchain,
    resolve_protobuf_toolchain,
    resolve_spectral_toolchain,
    resolve_sql_toolchain,
)

# --------------------------------------------------------------------------- #
# #343 -- Web & Backend Application Stack Verifiers
# --------------------------------------------------------------------------- #
from src.train.verifiers.web_backend import (
    BaseWebBackendVerifier,
    CSharpStaticVerifier,
    CSharpWebOracle,
    CSharpWebVerifier,
    GoStaticVerifier,
    GoWebOracle,
    GoWebVerifier,
    JavaStaticVerifier,
    JavaWebOracle,
    JavaWebVerifier,
    PhpStaticVerifier,
    PhpWebOracle,
    PhpWebVerifier,
    PythonStaticVerifier,
    PythonWebOracle,
    PythonWebVerifier,
    RubyStaticVerifier,
    RubyWebOracle,
    RubyWebVerifier,
    TypeScriptStaticVerifier,
    TypeScriptWebOracle,
    TypeScriptWebVerifier,
    WebBackendVerifier,
    find_csharp_web_escape_hatches,
    find_go_web_escape_hatches,
    find_java_web_escape_hatches,
    find_php_web_escape_hatches,
    find_python_web_escape_hatches,
    find_ruby_web_escape_hatches,
    find_ts_web_escape_hatches,
    parse_dotnet_diagnostics,
    parse_go_web_diagnostics,
    parse_javac_diagnostics,
    parse_php_web_diagnostics,
    parse_pyright_diagnostics,
    parse_ruby_web_diagnostics,
    parse_tsc_web_diagnostics,
    resolve_csharp_web_toolchain,
    resolve_go_web_toolchain,
    resolve_java_web_toolchain,
    resolve_php_web_toolchain,
    resolve_python_web_toolchain,
    resolve_ruby_web_toolchain,
    resolve_ts_web_toolchain,
)

# --------------------------------------------------------------------------- #
# #344 -- Cloud, Infra, Containers & Automation Verifiers
# --------------------------------------------------------------------------- #
from src.train.verifiers.cloud_infra import (
    BaseCloudInfraVerifier,
    CloudInfraVerifier,
    DockerfileOracle,
    DockerfileVerifier,
    HtmlTailwindOracle,
    HtmlTailwindVerifier,
    KubernetesOracle,
    KubernetesVerifier,
    ShellOracle,
    ShellVerifier,
    TerraformOracle,
    TerraformVerifier,
    find_docker_escape_hatches,
    find_html_tailwind_escape_hatches,
    find_kubernetes_escape_hatches,
    find_shell_escape_hatches,
    find_terraform_escape_hatches,
    resolve_docker_toolchain,
    resolve_html_tailwind_toolchain,
    resolve_kubernetes_toolchain,
    resolve_shell_toolchain,
    resolve_terraform_toolchain,
)

# --------------------------------------------------------------------------- #
# #345 -- Repository-Scale Symbol Grounding & Compiler Blast Radius Verifier
# --------------------------------------------------------------------------- #
from src.train.verifiers.repository_context import (
    BlastRadiusVerifier,
    CallSiteLocation,
    inprocess_blast_radius_diagnostics,
    parse_predicted_locations,
    resolve_blast_radius_toolchain,
    run_compiler_diagnostics,
    score_blast_radius_prediction,
)

# --------------------------------------------------------------------------- #
# #346 -- RLVR: Clean Architecture Boundary Linters & Dependency DAG Verifiers
# --------------------------------------------------------------------------- #
from src.train.verifiers.architecture import (
    ArchAnalysisResult,
    ArchRuleOracle,
    ArchRuleVerifier,
    ImportRecord,
    Layer,
    ModuleCoupling,
    classify_file_layer,
    detect_cycles_tarjan,
    find_architecture_escape_hatches as find_arch_rule_escape_hatches,
    parse_multi_file_source,
    parse_python_imports,
    parse_typescript_imports,
)

# --------------------------------------------------------------------------- #
# #347 -- RLVR/Eval: Behavioral-invariance refactoring & interface decoupling
# --------------------------------------------------------------------------- #
from src.train.verifiers.refactoring import (
    RefactoringAnalysisResult,
    RefactoringAstSummary,
    RefactoringInvariantVerifier,
    RefactoringOracle,
    RefactoringPattern,
    RefactoringTask,
    SandboxedExecutionGate,
    TestExecutionResult,
    analyze_refactoring_ast,
    find_refactoring_escape_hatches,
    parse_multi_file_source as parse_refactoring_source,
)

# --------------------------------------------------------------------------- #
# #348 -- RLVR: Non-destructive DB migration replay & API breaking-change verifiers
# --------------------------------------------------------------------------- #
from src.train.verifiers.schema_evolution import (
    ContractDiffOracle,
    ContractDiffVerifier,
    MigrationReplayOracle,
    MigrationReplayResult,
    MigrationReplayVerifier,
    ProtoSchema,
    SchemaSnapshot,
    check_zero_downtime_safety,
    diff_openapi_specs,
    diff_proto_schemas,
    find_contract_diff_escape_hatches,
    find_migration_escape_hatches,
    parse_migration_scripts,
    parse_proto_schema,
    resolve_contract_diff_toolchains,
)

# --------------------------------------------------------------------------- #
# #361 / #434 -- Sandboxed Execution, AST Mutation Engine & Composite RLVR Verifier
# --------------------------------------------------------------------------- #
from src.train.verifiers.execution import (
    CompositeRewardBreakdown,
    MutationExecutionLspVerifier,
    SandboxedCodeVerifier,
    analyze_python_static_diagnostics,
    compute_composite_rlvr_reward,
    find_python_escape_hatches,
    resolve_execution_toolchain,
)
from src.train.verifiers.mutations import (
    Mutant,
    MutationEngine,
    MutationScoreResult,
    score_mutation,
)

# --------------------------------------------------------------------------- #
# #497 -- RLCSF-Style Diagnostic-Delta Process Rewards (lazy exports; zero
# eager `src.lsp` top-level imports when importing `src.train.verifiers`).
# --------------------------------------------------------------------------- #
_LSP_PROCESS_REWARD_EXPORTS = {
    "DiagnosticEntry": "src.lsp.process_reward",
    "DiagnosticSnapshot": "src.lsp.process_reward",
    "EditSafetyReport": "src.lsp.process_reward",
    "ProcessRewardConfig": "src.lsp.process_reward",
    "SnapshotCache": "src.lsp.process_reward",
    "StepProcessReward": "src.lsp.process_reward",
    "aggregate_rollout_process_rewards": "src.lsp.process_reward",
    "assess_edit_safety": "src.lsp.process_reward",
    "build_diagnostic_snapshot": "src.lsp.process_reward",
    "compute_diagnostic_delta_reward": "src.lsp.process_reward",
    "extract_declared_symbols": "src.lsp.process_reward",
    "hash_source_content": "src.lsp.process_reward",
    "CLI_DIAGNOSTIC_COMMANDS": "src.lsp.cli_diagnostics",
    "format_execute_bash_observation": "src.lsp.cli_diagnostics",
    "parse_cli_diagnostics": "src.lsp.cli_diagnostics",
}


def __getattr__(name: str):
    mod_name = _LSP_PROCESS_REWARD_EXPORTS.get(name)
    if mod_name is not None:
        import importlib
        mod = importlib.import_module(mod_name)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
