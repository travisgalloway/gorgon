// swift-tools-version:6.0
// The Swift/MLX inference engine (#166, M13 epic #163) — Apple-only.
//
// TOOLCHAIN. mlx-swift 0.31.6 itself declares `swift-tools-version: 6.3;(experimentalCGen)`,
// so the toolchain that RESOLVES this package must be able to parse that manifest (verified
// on Apple Swift 6.3.3). If a CI image ever ships an older Xcode and resolution fails on the
// manifest version, the fallback is to pin mlx-swift `0.30.6` (tools-version 5.12) here and
// record the reason — not to vendor or work around it.
//
// TOKENIZER (#468). The BPE tokenizer lives in Rust (`harness/crates/monica-tok`, binary
// `monica-tokenize`). `monica-generate` shells out to `monica-tokenize` for `--tokenizer`
// encode/decode, keeping this Apple-only Swift package completely decoupled with only
// `mlx-swift` as an external dependency.
import PackageDescription

let package = Package(
    name: "MonicaEngine",
    platforms: [.macOS("14.0")],
    products: [
        .library(name: "MonicaEngine", targets: ["MonicaEngine"]),
        .executable(name: "monica-parity", targets: ["monica-parity"]),
        .executable(name: "monica-generate", targets: ["monica-generate"]),
        .executable(name: "monica-bench", targets: ["monica-bench"]),
        .executable(name: "monica-train", targets: ["monica-train"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.31.6")),
    ],
    targets: [
        .target(
            name: "MonicaEngine",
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
            name: "monica-parity",
            dependencies: [
                "MonicaEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // The generation CLI (#167). Invokes Rust `monica-tokenize` for `--tokenizer`.
        .executableTarget(
            name: "monica-generate",
            dependencies: [
                "MonicaEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // The benchmark harness (#170). Deliberately depends on `MonicaEngine` + `MLX`
        // ONLY — no tokenizer edge, unlike `monica-generate`. The bench modes (prefill/
        // decode/memory) all operate on random token ids (see `Bench.swift`), so there
        // is nothing here for a tokenizer to do; keeping the edge off means
        // `monica-bench` never drags the `swift/` package's build graph in for a run
        // that never calls it.
        .executableTarget(
            name: "monica-bench",
            dependencies: [
                "MonicaEngine",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        // The training-step + optimizer parity runner (#195). Same dependency-free-runner
        // style as monica-parity/monica-bench: no tokenizer edge (it trains on the
        // fixtures' own token batches, never text), but does need MLXOptimizers for AdamW.
        .executableTarget(
            name: "monica-train",
            dependencies: [
                "MonicaEngine",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
