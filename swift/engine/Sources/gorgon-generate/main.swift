// gorgon-generate — native completion/chat CLI over the Swift/MLX engine (#167).
//
// Mirrors `scripts/generate.py`'s flag surface so the two are directly comparable. Wires:
// Rust `gorgon-tokenize` (encode/decode) -> `Generator.generate` (the port of
// `src/serve/generate.py`) -> `Sampler` (the port of `src/serve/sampling.py`), streaming
// tokens to stdout.
//
//   gorgon-generate --weights <w.safetensors> --prompt "..." [--temperature 0.8] [...]
//   gorgon-generate --weights <w.safetensors> --prompt-ids 1,2,3   # tokenizer-free debug path
//   gorgon-generate --weights <w.safetensors> --tokenizer <t.json> --chat
//   gorgon-generate --self-test [--tokenizer <t.json>] [--tokenizer-bin <gorgon-tokenize>]
//
// Style follows `gorgon-parity`: hand-rolled arg parsing (no swift-argument-parser
// dependency), a `failures` array for --self-test, `exit(1)` on failure.
//
// `GORGON_ENGINE_CPU=1` (honored exactly like `gorgon-parity`) is mandatory on a Command-
// Line-Tools-only Mac: mlx-swift's Metal path needs a compiled `default.metallib`, which
// needs Xcode's `metal` compiler.

import Foundation
import MLX
import GorgonEngine

// MARK: - external Rust tokenizer bridge (#468)

enum ExternalTokenizerError: Error, CustomStringConvertible {
    case invalidFormat(String)
    case processFailed(String)

    var description: String {
        switch self {
        case .invalidFormat(let m): return "invalid tokenizer format: \(m)"
        case .processFailed(let m): return "gorgon-tokenize failed: \(m)"
        }
    }
}

struct TokenizerFormatHeader: Decodable {
    let version: Int
    let digit_group: Int
    let special_tokens: [String]
    let merges: [[Int]]
}

final class ExternalTokenizer {
    let tokenizerPath: String
    let binaryPath: String?
    let vocabSize: Int
    let eosTokenId: Int = 0

    init(contentsOf url: URL, binaryPath explicitBin: String? = nil) throws {
        let data = try Data(contentsOf: url)
        let header = try JSONDecoder().decode(TokenizerFormatHeader.self, from: data)
        guard header.version == 1 else {
            throw ExternalTokenizerError.invalidFormat("unsupported version \(header.version)")
        }
        guard header.digit_group > 0 else {
            throw ExternalTokenizerError.invalidFormat("digit_group must be positive, got \(header.digit_group)")
        }
        guard header.special_tokens.first == "<|endoftext|>" else {
            throw ExternalTokenizerError.invalidFormat("special_tokens[0] must be \"<|endoftext|>\"")
        }
        self.tokenizerPath = url.path
        self.vocabSize = header.special_tokens.count + 256 + header.merges.count
        self.binaryPath = try ExternalTokenizer.resolveBinary(explicit: explicitBin)
    }

    static func resolveBinary(explicit: String?) throws -> String? {
        let fm = FileManager.default
        if let e = explicit, !e.isEmpty {
            guard fm.isExecutableFile(atPath: e) else {
                throw ExternalTokenizerError.processFailed("explicit --tokenizer-bin is not executable: \(e)")
            }
            return e
        }
        if let env = ProcessInfo.processInfo.environment["GORGON_TOKENIZE"],
           !env.isEmpty, fm.isExecutableFile(atPath: env) {
            return env
        }
        let candidates = [
            "harness/target/release/gorgon-tokenize",
            "harness/target/debug/gorgon-tokenize",
            "../../harness/target/release/gorgon-tokenize",
            "../../harness/target/debug/gorgon-tokenize",
        ]
        for c in candidates where fm.isExecutableFile(atPath: c) { return c }
        return nil
    }

    private func runTool(args: [String], stdin: String) throws -> String {
        let proc = Process()
        if let bin = binaryPath {
            proc.executableURL = URL(fileURLWithPath: bin)
            proc.arguments = args
        } else {
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            proc.arguments = ["gorgon-tokenize"] + args
        }
        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        inPipe.fileHandleForWriting.write(Data(stdin.utf8))
        try inPipe.fileHandleForWriting.close()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            let errText = String(decoding: errData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            throw ExternalTokenizerError.processFailed("exit \(proc.terminationStatus): \(errText)")
        }
        return String(decoding: outData, as: UTF8.self)
    }

    func encode(_ text: String) -> [Int] {
        do {
            let out = try runTool(args: ["encode", "--tokenizer", tokenizerPath, "--json"], stdin: text)
            let ids = try JSONDecoder().decode([Int].self, from: Data(out.utf8))
            return ids
        } catch {
            fail("encode failed: \(error)")
        }
    }

    func decode(_ ids: [Int]) -> String {
        if ids.isEmpty { return "" }
        let input = ids.map(String.init).joined(separator: " ")
        do {
            return try runTool(args: ["decode", "--tokenizer", tokenizerPath], stdin: input)
        } catch {
            fail("decode failed: \(error)")
        }
    }
}

// MARK: - arg parsing (hand-rolled; mirrors gorgon-tokenize's parseFlags)

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write(Data("error: \(msg)\n".utf8))
    exit(1)
}

func parseFlags(_ args: [String]) -> [String: String] {
    var out: [String: String] = [:]
    var i = 0
    while i < args.count {
        let a = args[i]
        guard a.hasPrefix("--") else { i += 1; continue }
        let key = String(a.dropFirst(2))
        if i + 1 < args.count && !args[i + 1].hasPrefix("--") {
            out[key] = args[i + 1]; i += 2
        } else {
            out[key] = ""; i += 1
        }
    }
    return out
}

func doubleFlag(_ flags: [String: String], _ name: String, default def: Double) -> Double {
    guard let raw = flags[name], !raw.isEmpty else { return def }
    guard let v = Double(raw) else { fail("--\(name) must be a number, got '\(raw)'") }
    return v
}

func intFlag(_ flags: [String: String], _ name: String, default def: Int) -> Int {
    guard let raw = flags[name], !raw.isEmpty else { return def }
    guard let v = Int(raw) else { fail("--\(name) must be an integer, got '\(raw)'") }
    return v
}

func optIntFlag(_ flags: [String: String], _ name: String) -> Int? {
    guard let raw = flags[name], !raw.isEmpty else { return nil }
    guard let v = Int(raw) else { fail("--\(name) must be an integer, got '\(raw)'") }
    return v
}

func optDoubleFlag(_ flags: [String: String], _ name: String) -> Double? {
    guard let raw = flags[name], !raw.isEmpty else { return nil }
    guard let v = Double(raw) else { fail("--\(name) must be a number, got '\(raw)'") }
    return v
}

func uint64Flag(_ flags: [String: String], _ name: String, default def: UInt64) -> UInt64 {
    guard let raw = flags[name], !raw.isEmpty else { return def }
    guard let v = UInt64(raw) else { fail("--\(name) must be a non-negative integer, got '\(raw)'") }
    return v
}

// MARK: - chat template (mirrors src/data/instruct_format.py — the single source of truth
// lives in Python; this reproduces its rendering exactly so the two never silently drift on
// the marker strings, which are load-bearing for both sides).

let INSTRUCTION_MARKER = "### Instruction:"
let RESPONSE_MARKER = "### Response:"
let SYSTEM_MARKER = "### System:"

struct ChatTurn { let role: String; let content: String }

/// Marker per role — mirrors `src/data/instruct_format.py`'s `ROLE_MARKERS` dict exactly
/// (system/user/assistant), rather than collapsing every non-assistant role onto
/// `INSTRUCTION_MARKER`. An unrecognized role is a caller bug, not a silent instruction turn.
func renderTurn(_ t: ChatTurn) -> String {
    let marker: String
    switch t.role {
    case "system": marker = SYSTEM_MARKER
    case "user": marker = INSTRUCTION_MARKER
    case "assistant": marker = RESPONSE_MARKER
    default: fail("renderTurn: unknown role '\(t.role)' (expected system/user/assistant)")
    }
    let c = t.content.trimmingCharacters(in: .whitespacesAndNewlines)
    return c.isEmpty ? marker : "\(marker) \(c)"
}

func render(_ turns: [ChatTurn]) -> String {
    turns.map(renderTurn).joined(separator: " ")
}

// MARK: - self-test (no weights needed; --self-test)

func runSelfTest(tokenizerPath: String?, tokenizerBin: String?) -> Never {
    var failures: [String] = []
    func check(_ cond: Bool, _ msg: String) { if !cond { failures.append(msg) } }
    func eq<T: Equatable>(_ a: T, _ b: T, _ msg: String) {
        if a != b { failures.append("\(msg): \(a) != \(b)") }
    }
    func throwsErr(_ body: () throws -> Void) -> Bool {
        do { try body(); return false } catch { return true }
    }

    // --- greedy argmax + first-tie ---
    do {
        var s = Sampler(temperature: 0)
        let id = (try? s.sample([1.0, 3.0, 3.0, 2.0])) ?? -1
        eq(id, 1, "greedy keeps the FIRST maximum on ties")
    }

    // --- temperature monotonicity: lower temperature concentrates mass on the argmax ---
    do {
        let logits: [Float] = [0.1, 0.2, 5.0, 0.3]
        var hot = Sampler(temperature: 5.0, seed: 1)
        var cold = Sampler(temperature: 0.1, seed: 1)
        var hotArgmaxCount = 0, coldArgmaxCount = 0
        for _ in 0..<200 {
            if (try? hot.sample(logits)) == 2 { hotArgmaxCount += 1 }
            if (try? cold.sample(logits)) == 2 { coldArgmaxCount += 1 }
        }
        check(coldArgmaxCount > hotArgmaxCount,
              "lower temperature draws the argmax more often (\(coldArgmaxCount) vs \(hotArgmaxCount))")
    }

    // --- tie-inclusive top-k: k=1 with a tied max keeps BOTH tied tokens live ---
    do {
        var s = Sampler(temperature: 1.0, topK: 1, seed: 7)
        var seen = Set<Int>()
        for _ in 0..<200 { seen.insert((try? s.sample([0.0, 5.0, 5.0, -1.0])) ?? -1) }
        check(seen.isSubset(of: [1, 2]), "top-k=1 with a tie only draws the tied indices: \(seen)")
        check(seen.count == 2, "top-k=1 with a tie keeps BOTH tied tokens live (tie-inclusive): \(seen)")
    }

    // --- nucleus keeps the crossing token ---
    do {
        // probs after softmax over [huge, 0, 0, 0] are ~[1, 0, 0, 0] before renorm; use a
        // gentler spread so top_p has a real crossing token to include.
        var s = Sampler(temperature: 1.0, topP: 0.5, seed: 3)
        var seen = Set<Int>()
        for _ in 0..<300 { seen.insert((try? s.sample([2.0, 1.0, 0.0, -5.0])) ?? -1) }
        check(seen.contains(0), "nucleus always keeps the top token")
        check(!seen.contains(3), "nucleus at p=0.5 excludes the far tail")
    }

    // --- repetition penalty sign handling (CTRL-style) ---
    do {
        var s = Sampler(temperature: 0, repetitionPenalty: 2.0)
        // positive logit divided by penalty, negative multiplied — both push DOWN. 3.0/2=1.5
        // drops below the unseen 2.9, flipping the argmax.
        let idPos = try? s.sample([3.0, 2.9], previousTokens: [0])
        eq(idPos, 1, "repetition penalty pushes a positive seen logit below an unseen one")
        var s2 = Sampler(temperature: 0, repetitionPenalty: 2.0)
        let idNeg = try? s2.sample([-1.0, -5.0], previousTokens: [0])
        eq(idNeg, 0, "repetition penalty on a negative seen logit still ranks below unseen (sanity)")
        var s3 = Sampler(temperature: 0, repetitionPenalty: 0.5)
        check(throwsErr { _ = try s3.sample([1.0, 2.0], previousTokens: [0]) },
              "repetitionPenalty < 1.0 throws")
    }

    // --- no-repeat-ngram bans ---
    do {
        var s = Sampler(temperature: 0, noRepeatNgramSize: 2)
        // prev = [0, 1, 0]; the trailing 1-gram [0] previously preceded token 1, so token 1
        // is banned as the next draw even though it has the highest logit.
        let id = try? s.sample([1.0, 5.0, 2.0], previousTokens: [0, 1, 0])
        eq(id, 2, "no-repeat-ngram bans the id that would repeat the n-gram")
    }

    // --- allowedIds never escaped, including on the all-banned fallback ---
    do {
        var s = Sampler(temperature: 0)
        for _ in 0..<50 {
            let id = try? s.sample([1.0, 9.0, 2.0, 8.0], allowedIds: [0, 2])
            check(id == 0 || id == 2, "allowedIds constrains greedy draws to the set")
        }
        // Every allowed id gets banned by repetition control -> all-non-finite fallback must
        // still draw only from allowedIds, never escape to the full vocab.
        var s2 = Sampler(temperature: 0, repetitionPenalty: 1.0, noRepeatNgramSize: 1)
        var escaped = false
        for _ in 0..<50 {
            let id = try? s2.sample([1.0, 9.0, 2.0, 8.0], previousTokens: [0, 2],
                                    allowedIds: [0, 2])
            if let id, id != 0 && id != 2 { escaped = true }
        }
        check(!escaped, "all-banned fallback never escapes allowedIds")
        var s3 = Sampler(temperature: 0)
        check(throwsErr { _ = try s3.sample([1.0, 2.0], allowedIds: []) },
              "empty allowedIds throws")
        var s4 = Sampler(temperature: 0)
        check(throwsErr { _ = try s4.sample([1.0, 2.0], allowedIds: [99, 100]) },
              "allowedIds with no in-range ids throws (treated as empty)")
    }

    // --- seeded draws reproducible across two independent runs ---
    do {
        var a = Sampler(temperature: 1.0, seed: 42)
        var b = Sampler(temperature: 1.0, seed: 42)
        let logits: [Float] = [1.0, 2.0, 0.5, 3.0, 1.5]
        var seqA: [Int] = [], seqB: [Int] = []
        for _ in 0..<20 {
            seqA.append((try? a.sample(logits)) ?? -1)
            seqB.append((try? b.sample(logits)) ?? -1)
        }
        eq(seqA, seqB, "same seed reproduces the same draw sequence")
    }

    // --- #169: flag parsing for the new prefill-related flags (no MLX involved, so this
    // runs fully outside CI's mlx-swift gate too) ---
    do {
        let f = parseFlags(["--weights", "w.safetensors", "--no-prefill"])
        check(f["no-prefill"] != nil, "--no-prefill parses as a present (valueless) flag")
        let f2 = parseFlags(["--bench-prefill", "--bench-prompt-len", "256",
                             "--bench-iterations", "3"])
        check(f2["bench-prefill"] != nil, "--bench-prefill parses as a present flag")
        eq(intFlag(f2, "bench-prompt-len", default: 512), 256,
           "--bench-prompt-len parses as an int")
        eq(intFlag(f2, "bench-iterations", default: 5), 3,
           "--bench-iterations parses as an int")
    }

    // --- #264: flag parsing for --dump-activations (no MLX involved) ---
    do {
        let f3 = parseFlags(["--dump-activations", "out.safetensors", "--prompt-ids", "1,2,3"])
        check(f3["dump-activations"] == "out.safetensors",
              "--dump-activations parses its path argument")
        check(f3["prompt-ids"] == "1,2,3", "--prompt-ids still parses alongside it")
    }

    // --- optional tokenizer round-trip ---
    if let path = tokenizerPath {
        do {
            let tok = try ExternalTokenizer(contentsOf: URL(fileURLWithPath: path), binaryPath: tokenizerBin)
            for s in ["function add(a, b) { return a + b; }", "", "hello world"] {
                eq(tok.decode(tok.encode(s)), s, "tokenizer round-trip: '\(s)'")
            }
        } catch {
            failures.append("could not load --tokenizer \(path): \(error)")
        }
    }

    if failures.isEmpty {
        print("gorgon-generate --self-test: OK — all checks passed")
        exit(0)
    } else {
        for f in failures { FileHandle.standardError.write(Data("FAIL: \(f)\n".utf8)) }
        FileHandle.standardError.write(Data("gorgon-generate --self-test: \(failures.count) failure(s)\n".utf8))
        exit(1)
    }
}

// MARK: - AC3: prefill latency bench (#169)

/// `--bench-prefill`: a thin printer over `Bench.prefill` (#170 moved the actual
/// sequential-vs-parallel-scan measurement into `GorgonEngine/Bench.swift` so
/// `gorgon-bench` and this CLI share one implementation). Prints the SAME two lines in
/// the SAME format as before #170, so the recorded 55.30x figure
/// (docs/design/14-inference-engine.md) stays comparable. Asserts the two paths' argmax
/// id AGREES — a correctness property, not a timing one. Informational: CI wires this as
/// a non-gating step (hosted-runner timing is noisy), so this never calls `exit(1)` on
/// timing alone.
func runBenchPrefill(model: GorgonModel, promptLen: Int, iterations: Int) {
    let r = Bench.prefill(model: model, promptLen: promptLen, iterations: iterations)
    print(String(format: "bench-prefill: prompt_len=%d iterations=%d  "
                 + "sequential=%.2fms  parallel-scan=%.2fms  speedup=%.2fx",
                 r.promptLen, r.iterations, r.sequentialMs, r.parallelMs, r.speedup))
    print("bench-prefill: sequential argmax=\(r.sequentialArgmax)  "
        + "parallel-scan argmax=\(r.parallelArgmax)")
    if r.sequentialArgmax != r.parallelArgmax {
        fail("bench-prefill: argmax DISAGREES between sequential and parallel-scan prefill "
            + "(\(r.sequentialArgmax) vs \(r.parallelArgmax)) — this is a correctness "
            + "failure, not noise")
    }
}

// MARK: - generation drivers

/// Streams a completion: incremental delta-decoding (decode the growing id array and emit
/// only the new suffix), because a byte-level BPE id can be a partial UTF-8 sequence and
/// per-token decoding would emit replacement characters mid-multibyte. A real improvement
/// over `scripts/generate.py`'s per-token `tok.decode([t])`.
func streamCompletion(model: GorgonModel, tok: ExternalTokenizer?, promptIds: [Int], sampler: Sampler,
                      maxNewTokens: Int, eosId: Int?, usePrefill: Bool = true,
                      allowedIdsFor: (([Int]) -> [Int]?)? = nil) throws {
    var generatedIds: [Int] = []
    var prevDecoded = ""
    _ = try Generator.generate(
        model: model, promptIds: promptIds, sampler: sampler, maxNewTokens: maxNewTokens,
        eosId: eosId,
        onToken: { t in
            generatedIds.append(t)
            guard let tok else {
                // Tokenizer-free debug path (--prompt-ids with no --tokenizer): print raw ids.
                print(t, terminator: " ")
                fflush(stdout)
                return
            }
            let full = tok.decode(generatedIds)
            let delta = String(full.dropFirst(prevDecoded.count))
            prevDecoded = full
            FileHandle.standardOutput.write(Data(delta.utf8))
            fflush(stdout)
        }, allowedIdsFor: allowedIdsFor, usePrefill: usePrefill)
    print()
}

/// Chat mode: buffers and prints once (the stop marker is only detectable after its tokens
/// exist, so streaming would leak it to stdout before it could be truncated) — same trade
/// `scripts/generate.py` documents. The M12 code model has no instruction SFT yet, so this is
/// a shell mirroring the Python CLI's shape, not a claim about the model's actual format.
func runChat(model: GorgonModel, tok: ExternalTokenizer, sampler: Sampler, maxNewTokens: Int,
            eosId: Int?, usePrefill: Bool = true) {
    print("chat mode — type a message (Ctrl-D to exit).", to: &standardError)
    var history: [ChatTurn] = []
    while true {
        FileHandle.standardOutput.write(Data(">>> ".utf8))
        fflush(stdout)
        guard let line = readLine() else { print(); break }
        if line.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { continue }
        history.append(ChatTurn(role: "user", content: line))
        let prompt = render(history + [ChatTurn(role: "assistant", content: "")])
        let promptIds = tok.encode(prompt)
        if promptIds.isEmpty { continue }
        var reply = ""
        do {
            let outIds = try Generator.generate(
                model: model, promptIds: promptIds, sampler: sampler, maxNewTokens: maxNewTokens,
                eosId: eosId,
                stopFn: { gen in tok.decode(gen).contains(INSTRUCTION_MARKER) },
                usePrefill: usePrefill)
            let out = tok.decode(outIds)
            if let range = out.range(of: INSTRUCTION_MARKER) {
                reply = String(out[out.startIndex..<range.lowerBound])
            } else {
                reply = out
            }
        } catch {
            FileHandle.standardError.write(Data("generation error: \(error)\n".utf8))
            continue
        }
        print(reply)
        history.append(ChatTurn(role: "assistant",
                                content: reply.trimmingCharacters(in: .whitespacesAndNewlines)))
    }
}

/// A `TextOutputStream` wrapper so `print(_:to:)` can target stderr, mirroring the
/// `scripts/generate.py` REPL's `file=sys.stderr` banners.
struct StandardError: TextOutputStream {
    mutating func write(_ string: String) { FileHandle.standardError.write(Data(string.utf8)) }
}
var standardError = StandardError()

// MARK: - dispatch

/// The whole checkpoint-load-through-generation path, run under whatever the current default
/// MLX device is. Split out so `GORGON_ENGINE_CPU=1` can scope it with `Device.withDefaultDevice`
/// (the same scoped-not-global convention `gorgon-parity` uses) rather than the deprecated
/// `Device.setDefault`.
/// `--dump-activations <file.safetensors>` (#264): writes `hidden.{i}` / `mixing.{i}`
/// (fp32) for the prompt batch, using the SAME key convention
/// `scripts/export_parity_fixture.py` uses for `reference.safetensors`, so a user can
/// diff a Swift dump against a Python one directly (e.g. with
/// `python -c "from safetensors.numpy import load_file; ..."`). Reuses the tokenizer-free
/// `--prompt-ids` path, so this surface needs no tokenizer.
func dumpActivations(model: GorgonModel, promptIds: [Int], to url: URL) {
    let tokens = MLXArray(promptIds.map { Int32($0) }).reshaped([1, promptIds.count])
    let hs = model.hiddenStates(tokens)
    let mixing = model.mixingMatrices(tokens)
    MLX.eval(hs)
    MLX.eval(mixing.map { $0.1 })
    var out: [String: MLXArray] = [:]
    for (i, h) in hs.enumerated() { out["hidden.\(i)"] = h.asType(.float32) }
    for (i, m) in mixing { out["mixing.\(i)"] = m.asType(.float32) }
    do {
        try MLX.save(arrays: out, url: url)
        print("wrote \(url.path): \(hs.count) hidden.*, \(mixing.count) mixing.*")
    } catch {
        fail("failed to write \(url.path): \(error)")
    }
}

func runMain(_ flags: [String: String]) {
    guard let weightsPath = flags["weights"] else {
        fail("--weights <weights.safetensors> is required (or pass --self-test)")
    }

    let (model, _): (GorgonModel, Set<String>)
    do {
        (model, _) = try Checkpoint.load(weights: URL(fileURLWithPath: weightsPath))
    } catch {
        fail("failed to load weights \(weightsPath): \(error)")
    }

    if flags["bench-prefill"] != nil {
        let promptLen = intFlag(flags, "bench-prompt-len", default: 512)
        let iterations = intFlag(flags, "bench-iterations", default: 5)
        runBenchPrefill(model: model, promptLen: promptLen, iterations: iterations)
        return
    }

    if let dumpPath = flags["dump-activations"] {
        guard let idsRaw = flags["prompt-ids"] else {
            fail("--dump-activations requires --prompt-ids 1,2,3 (the tokenizer-free "
                + "debug path)")
        }
        let promptIds = idsRaw.split(separator: ",").map { s -> Int in
            guard let v = Int(s.trimmingCharacters(in: .whitespaces)) else {
                fail("--prompt-ids must be a comma-separated list of integers, got '\(idsRaw)'")
            }
            return v
        }
        if promptIds.isEmpty { fail("--prompt-ids must be non-empty") }
        dumpActivations(model: model, promptIds: promptIds, to: URL(fileURLWithPath: dumpPath))
        return
    }

    // #169: `--no-prefill` forces the OLD per-token sequential prefill (the AC3 baseline
    // and the AC1 A/B reference); default is the new one-shot parallel-scan prefill.
    let usePrefill = flags["no-prefill"] == nil

    var tokenizer: ExternalTokenizer? = nil
    if let tp = flags["tokenizer"] {
        do {
            let t = try ExternalTokenizer(contentsOf: URL(fileURLWithPath: tp), binaryPath: flags["tokenizer-bin"])
            if t.vocabSize > model.config.vocabSize {
                fail("tokenizer vocab \(t.vocabSize) exceeds model vocab \(model.config.vocabSize) "
                    + "(\(weightsPath)) — use a tokenizer trained for this checkpoint")
            }
            tokenizer = t
        } catch {
            fail("failed to load tokenizer \(tp): \(error)")
        }
    }

    let temperature = doubleFlag(flags, "temperature", default: 0.8)
    let maxNewTokens = intFlag(flags, "max-new-tokens", default: 100)
    let sampler = Sampler(
        temperature: temperature,
        topK: optIntFlag(flags, "top-k"),
        topP: optDoubleFlag(flags, "top-p"),
        repetitionPenalty: doubleFlag(flags, "repetition-penalty", default: 1.0),
        noRepeatNgramSize: optIntFlag(flags, "no-repeat-ngram-size"),
        seed: uint64Flag(flags, "seed", default: 0))
    let eosId = tokenizer?.eosTokenId

    if flags["chat"] != nil {
        guard let tok = tokenizer else { fail("--chat requires --tokenizer <tokenizer.json>") }
        runChat(model: model, tok: tok, sampler: sampler, maxNewTokens: maxNewTokens,
               eosId: eosId, usePrefill: usePrefill)
    } else if let idsRaw = flags["prompt-ids"] {
        let promptIds = idsRaw.split(separator: ",").map { s -> Int in
            guard let v = Int(s.trimmingCharacters(in: .whitespaces)) else {
                fail("--prompt-ids must be a comma-separated list of integers, got '\(idsRaw)'")
            }
            return v
        }
        if promptIds.isEmpty { fail("--prompt-ids must be non-empty") }
        do {
            try streamCompletion(model: model, tok: tokenizer, promptIds: promptIds,
                                 sampler: sampler, maxNewTokens: maxNewTokens, eosId: eosId,
                                 usePrefill: usePrefill)
        } catch { fail("generation failed: \(error)") }
    } else if let prompt = flags["prompt"] {
        guard let tok = tokenizer else { fail("--prompt requires --tokenizer <tokenizer.json>") }
        let promptIds = tok.encode(prompt)
        if promptIds.isEmpty { fail("--prompt encoded to zero tokens") }
        FileHandle.standardOutput.write(Data(prompt.utf8))

        do {
            try streamCompletion(model: model, tok: tok, promptIds: promptIds, sampler: sampler,
                                 maxNewTokens: maxNewTokens, eosId: eosId, usePrefill: usePrefill)
        } catch { fail("generation failed: \(error)") }
    } else {
        fail("provide --prompt <text>, --prompt-ids 1,2,3, --chat, or --self-test")
    }
}

let argv = Array(CommandLine.arguments.dropFirst())
let flags = parseFlags(argv)

if flags["self-test"] != nil {
    runSelfTest(tokenizerPath: flags["tokenizer"], tokenizerBin: flags["tokenizer-bin"])
}

// `GORGON_ENGINE_CPU=1` runs generation on the MLX CPU device — mandatory on a Command-Line-
// Tools-only Mac, where mlx-swift's Metal path needs a compiled `default.metallib` that only
// Xcode's `metal` compiler can produce. Exactly the escape hatch `gorgon-parity` honors.
if ProcessInfo.processInfo.environment["GORGON_ENGINE_CPU"] == "1" {
    print("(GORGON_ENGINE_CPU=1 — running on the MLX CPU device)", to: &standardError)
    Device.withDefaultDevice(.cpu) { runMain(flags) }
} else {
    runMain(flags)
}
