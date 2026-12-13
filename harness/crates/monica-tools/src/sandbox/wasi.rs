//! Optional WASI sandbox runner gated behind the `wasi` Cargo feature (`wasmtime`).
//!
//! When built without `--features wasi`, constructing [`WasiSandboxRunner`] returns
//! `Err(ToolError::FeatureDisabled("wasi"))` without pulling in `wasmtime` or Cranelift.

use std::path::PathBuf;

use crate::error::ToolError;

/// Execution parameters for a WASI module.
#[derive(Debug, Clone)]
pub struct WasiExecSpec {
    /// Compiled `.wasm` binary or `.wat` text bytes.
    pub wasm_bytes: Vec<u8>,
    /// Optional command-line arguments passed to the WASI module.
    pub args: Vec<String>,
    /// Maximum Wasmtime execution fuel budget (prevents infinite loops).
    pub fuel_limit: u64,
    /// Optional host directory preopened read-only at `/workspace`.
    pub preopen_dir: Option<PathBuf>,
}

/// Captured output from executing a WASI module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasiExecResult {
    /// Process exit code (`0` for normal return or `proc_exit(0)`).
    pub exit_code: i32,
    /// Captured stdout bytes.
    pub stdout: Vec<u8>,
    /// Captured stderr bytes.
    pub stderr: Vec<u8>,
    /// Fuel consumed during execution.
    pub fuel_consumed: u64,
}

#[cfg(feature = "wasi")]
mod imp {
    use super::*;
    use wasmtime::{Config, Engine, Linker, Module, Store, Trap};
    use wasmtime_wasi::pipe::MemoryOutputPipe;
    use wasmtime_wasi::preview1::{self, WasiP1Ctx};
    use wasmtime_wasi::{DirPerms, FilePerms, I32Exit, WasiCtxBuilder};

    const MAX_CAPTURE_BYTES: usize = 1024 * 1024;

    /// Sandboxed WASI execution driver backed by Wasmtime.
    pub struct WasiSandboxRunner {
        engine: Engine,
    }

    impl WasiSandboxRunner {
        /// Initializes a fuel-metered Wasmtime engine.
        pub fn new() -> Result<Self, ToolError> {
            let mut config = Config::new();
            config.consume_fuel(true);
            let engine = Engine::new(&config).map_err(|err| {
                ToolError::SandboxError(format!("failed to init wasmtime: {err}"))
            })?;
            Ok(Self { engine })
        }

        /// Executes a WASI Preview 1 module (`_start`) with bounded fuel and captured stdio.
        pub fn run(&self, spec: &WasiExecSpec) -> Result<WasiExecResult, ToolError> {
            let module = Module::new(&self.engine, &spec.wasm_bytes)
                .map_err(|err| ToolError::SandboxError(format!("invalid WASI module: {err}")))?;

            let stdout_pipe = MemoryOutputPipe::new(MAX_CAPTURE_BYTES);
            let stderr_pipe = MemoryOutputPipe::new(MAX_CAPTURE_BYTES);

            let mut wasi_builder = WasiCtxBuilder::new();
            wasi_builder
                .stdout(stdout_pipe.clone())
                .stderr(stderr_pipe.clone());
            if !spec.args.is_empty() {
                wasi_builder.args(&spec.args);
            }
            if let Some(dir) = &spec.preopen_dir {
                wasi_builder
                    .preopened_dir(dir, "/workspace", DirPerms::READ, FilePerms::READ)
                    .map_err(|err| {
                        ToolError::SandboxError(format!("failed to preopen directory: {err}"))
                    })?;
            }

            let wasi_ctx = wasi_builder.build_p1();
            let mut store: Store<WasiP1Ctx> = Store::new(&self.engine, wasi_ctx);
            store
                .set_fuel(spec.fuel_limit)
                .map_err(|err| ToolError::SandboxError(format!("failed to set fuel: {err}")))?;

            let mut linker: Linker<WasiP1Ctx> = Linker::new(&self.engine);
            preview1::add_to_linker_sync(&mut linker, |ctx| ctx)
                .map_err(|err| ToolError::SandboxError(format!("failed to link WASI: {err}")))?;

            let instance = linker.instantiate(&mut store, &module).map_err(|err| {
                ToolError::SandboxError(format!("failed to instantiate WASI: {err}"))
            })?;

            let start = instance
                .get_typed_func::<(), ()>(&mut store, "_start")
                .map_err(|err| {
                    ToolError::SandboxError(format!("WASI module missing `_start` export: {err}"))
                })?;

            let exit_code = match start.call(&mut store, ()) {
                Ok(()) => 0,
                Err(err) => {
                    if let Some(exit) = err.downcast_ref::<I32Exit>() {
                        exit.0
                    } else if let Some(trap) = err.downcast_ref::<Trap>() {
                        if *trap == Trap::OutOfFuel {
                            return Err(ToolError::SandboxTimeout(format!(
                                "WASI module exceeded fuel budget ({})",
                                spec.fuel_limit
                            )));
                        }
                        return Err(ToolError::SandboxError(format!("WASI trap: {trap}")));
                    } else {
                        return Err(ToolError::SandboxError(format!(
                            "WASI execution failed: {err}"
                        )));
                    }
                }
            };

            let remaining = store.get_fuel().unwrap_or(0);
            let fuel_consumed = spec.fuel_limit.saturating_sub(remaining);

            drop(store);
            let stdout = stdout_pipe.contents().to_vec();
            let stderr = stderr_pipe.contents().to_vec();

            Ok(WasiExecResult {
                exit_code,
                stdout,
                stderr,
                fuel_consumed,
            })
        }
    }
}

#[cfg(not(feature = "wasi"))]
mod imp {
    use super::*;

    /// Stub WASI runner when compiled without `--features wasi`.
    #[derive(Debug, Default)]
    pub struct WasiSandboxRunner;

    impl WasiSandboxRunner {
        /// Returns [`ToolError::FeatureDisabled`] because the `wasi` feature is off.
        pub fn new() -> Result<Self, ToolError> {
            Err(ToolError::FeatureDisabled("wasi"))
        }

        /// Returns [`ToolError::FeatureDisabled`] because the `wasi` feature is off.
        pub fn run(&self, _spec: &WasiExecSpec) -> Result<WasiExecResult, ToolError> {
            Err(ToolError::FeatureDisabled("wasi"))
        }
    }
}

pub use imp::WasiSandboxRunner;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "wasi"))]
    #[test]
    fn wasi_runner_reports_feature_disabled_by_default() {
        assert!(matches!(
            WasiSandboxRunner::new(),
            Err(ToolError::FeatureDisabled("wasi"))
        ));
    }

    #[cfg(feature = "wasi")]
    #[test]
    fn wasi_executes_module_captures_stdout_and_enforces_fuel() {
        let runner = WasiSandboxRunner::new().unwrap();

        // Minimal WASI Preview 1 module writing "hello from wasi\n" to stdout (fd 1).
        let hello_wat = r#"
            (module
              (import "wasi_snapshot_preview1" "fd_write"
                (func $fd_write (param i32 i32 i32 i32) (result i32)))
              (memory 1)
              (export "memory" (memory 0))
              (data (i32.const 8) "hello from wasi\n")
              (func $start (export "_start")
                (i32.store (i32.const 0) (i32.const 8))
                (i32.store (i32.const 4) (i32.const 16))
                (drop (call $fd_write (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 32)))
              )
            )
        "#;

        let dir = tempfile::TempDir::new().unwrap();
        let res = runner
            .run(&WasiExecSpec {
                wasm_bytes: hello_wat.as_bytes().to_vec(),
                args: vec!["prog".to_string()],
                fuel_limit: 100_000,
                preopen_dir: Some(dir.path().to_path_buf()),
            })
            .unwrap();

        assert_eq!(res.exit_code, 0);
        assert_eq!(res.stdout, b"hello from wasi\n");
        assert!(res.stderr.is_empty());
        assert!(res.fuel_consumed > 0);

        // Infinite loop must terminate with SandboxTimeout when fuel is exhausted.
        let spin_wat = r#"
            (module
              (memory 1)
              (export "memory" (memory 0))
              (func $start (export "_start")
                (loop $forever
                  (br $forever)
                )
              )
            )
        "#;

        let err = runner
            .run(&WasiExecSpec {
                wasm_bytes: spin_wat.as_bytes().to_vec(),
                args: vec![],
                fuel_limit: 5_000,
                preopen_dir: None,
            })
            .unwrap_err();
        assert!(matches!(err, ToolError::SandboxTimeout(_)));
    }
}
