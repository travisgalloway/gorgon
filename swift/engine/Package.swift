// swift-tools-version:6.0
// The Swift/MLX inference engine (#166, M13 epic #163) — Apple-only.
//
// TOOLCHAIN. mlx-swift 0.31.6 itself declares `swift-tools-version: 6.3;(experimentalCGen)`,
// so the toolchain that RESOLVES this package must be able to parse that manifest (verified
// on Apple Swift 6.3.3). If a CI image ever ships an older Xcode and resolution fails on the
// manifest version, the fallback is to pin mlx-swift `0.30.6` (tools-version 5.12) here and
// record the reason — not to vendor or work around it.
//
// TOKENIZER (#468). The BPE tokenizer lives in Rust (`harness/crates/gorgon-tok`, binary
// `gorgon-tokenize`). `gorgon-generate` shells out to `gorgon-tokenize` for `--tokenizer`
// encode/decode, keeping this Apple-only Swift package completely decoupled with only
// `mlx-swift` as an external dependency.
import PackageDescription

let package = Package(
    name: "GorgonEngine",
    platforms: [.macOS("14.0")],
    products: [
        .library(name: "GorgonEngine", targets: ["GorgonEngine"]),
        .executable(name: "gorgon-parity", targets: ["gorgon-parity"]),
        .executable(name: "gorgon-generate", targets: ["gorgon-generate"]),
        .executable(name: "gorgon-bench", targets: ["gorgon-bench"]),
        .executable(name: "gorgon-train", targets: ["gorgon-train"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.31.6")),
    ],
    targets: [
        .target(
            name: "GorgonEngine",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                // #195: AdamW for the Swift train step. `LossScaler.swift` deliberately
                // does NOT need this — it is pure-Swift policy, importable and testable
                // even where mlx-swift cannot execute.
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // Dependency-free-style runner: no XCTest, no `.testTarget`.
        .executableTarget(
            name: "gorgon-parity",
            dependencies: [
                "GorgonEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // The generation CLI (#167). Invokes Rust `gorgon-tokenize` for `--tokenizer`.
        .executableTarget(
            name: "gorgon-generate",
            dependencies: [
                "GorgonEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // The benchmark harness (#170). Deliberately depends on `GorgonEngine` + `MLX`
        // ONLY — no tokenizer edge, unlike `gorgon-generate`. The bench modes (prefill/
        // decode/memory) all operate on random token ids (see `Bench.swift`), so there
        // is nothing here for a tokenizer to do; keeping the edge off means
        // `gorgon-bench` never drags the `swift/` package's build graph in for a run
        // that never calls it.
        .executableTarget(
            name: "gorgon-bench",
            dependencies: [
                "GorgonEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // The training-step + optimizer parity runner (#195). Same dependency-free-runner
        // style as gorgon-parity/gorgon-bench: no tokenizer edge (it trains on the
        // fixtures' own token batches, never text), but does need MLXOptimizers for AdamW.
        .executableTarget(
            name: "gorgon-train",
            dependencies: [
                "GorgonEngine",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
