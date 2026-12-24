# tools/bench/

Build the benchmark and tuner from the repository root. Model benchmarks
use the public tfi API. Hardware calibration times the engine's kernels
directly. CMake builds the engine as needed and skips these tools by default.

```bash
make bench
build/tfi_bench --list
mkdir -p bench-results
build/tfi_bench model.safetensors --fp16 --json bench-results/model-fp16.json
build/tfi_bench model.safetensors --device cpu --only forward_16,forward_64
```

`make -C tools/bench` also runs `make bench`. For a direct CMake build, run
`cmake --build build-cmake --target tfi_bench tfi_tune` after configuration.

`tfi_bench` defaults to fp32 weights and `--device both`. It times model loading
and runs the selected workloads on seeded inputs. `--json FILE` writes to the
specified path. Create its parent directory first. Git ignores `bench-results/`.

Choose workloads that fit your model. The full suite includes a 1,024-token
forward pass and analyses that use token IDs 50 and 60. Use `--only` or `--skip`
with names from `--list`. The benchmark's `--quick` skips 128-token exact
patching and head ablation unless explicitly selected with `--only`.

## Compare the two loaders

After [compiling the tiny checkpoint](../../docs/api.md#offline-compiler),
run the same workloads with and without `--program` from the repository root.

```bash
mkdir -p bench-results
build/tfi_bench tiny.safetensors --device cpu --fp32 --threads 4 --warmup \
    --only forward_16,forward_last_128,patch_resid_32 --json bench-results/direct.json
build/tfi_bench tiny.safetensors --device cpu --fp32 --threads 4 --warmup \
    --only forward_16,forward_last_128,patch_resid_32 --json bench-results/program.json \
    --program tiny.tfi
```

The direct run reads the embedded program. The second run selects the
external program explicitly. Both verify and bind a compiled schedule during
`load`. Offline compilation is separate. Compare `per_ms` for the same workload and unit in each file.
Repeat the pair in alternating order to check how much timings vary. Only the
second JSON file includes the `program` path.

## Hardware calibration

Run on an otherwise idle machine. A full run uses seven timed repetitions
after warmup. `--quick` uses three and a smaller set of shapes. Use
`--dry-run` to print measurements without saving, or `--out FILE` to
keep a separate profile.

```bash
build/tfi_tune --profile
build/tfi_tune --calibrate --quick --dry-run
build/tfi_tune --calibrate --out bench-results/hardware.json
TFI_PROFILE=bench-results/hardware.json build/tfi_tune --profile
TFI_PROFILE=bench-results/hardware.json build/tfi_bench model.safetensors --fp16 --only forward_64
TFI_PROFILE=none build/tfi_bench model.safetensors --fp16 --only forward_64
```

`build/tfi_tune --calibrate` validates the measurements and atomically
replaces the selected cache file. The default is
`$XDG_CACHE_HOME/tfi/hardware.json` or `~/.cache/tfi/hardware.json`.
The current profile is ignored during measurement. Run with
`TFI_BACKEND=none` for a CPU-only profile and use the same backend setting
during inference. A new process or `reload_settings()` picks up the file.
The command leaves the user configuration alone.

The JSON records `measured_at` in Unix seconds and a hardware fingerprint.
The CPU and GPU sections include copy throughput in GB/s and the
`gemv`, `small` and `gemm` rates in billions of multiply-adds per second at
1, 8 and 256 rows for each precision. CPU measurements also select worker
count, causal block size, half-prefix tile size and the direct-query cutoff.
The optional GPU section records startup, a synchronized submission and
incremental dispatch in microseconds. It measures concurrency and submission
intervals. An alternative interval must improve the geometric mean across
1-, 32- and 256-row products in both precisions by at least 5%, with no
case more than 5% slower. Attention timings include shape, precision,
`window` and microseconds for each measured variant. Zero time means the
variant was skipped. An absent or zero window means global attention.
At width 256 the full run also measures a 512-token sliding window
on both short and clipped sequences. Widths 256 and 512 keep FP32
attention products in both model precisions.

`--profile` reports why a file was ignored. Profiles expire after 90 days.
Recalibrate after changing devices, OS versions, backend or CPU math library.
See [calibrated placement](../../docs/architecture.md#calibrated-placement)
for the decisions these measurements inform.

## Tuning

```bash
build/tfi_tune --plan
build/tfi_tune big.safetensors --fp16 --quick --dry-run
build/tfi_tune model.safetensors --from-defaults --out bench-results/preset.json
build/tfi_tune small.safetensors big.safetensors   # updates the user config
build/indra config --changed
```

`--plan` lists settings, candidates and workloads without timing them.
`--dry-run` runs the search and prints the proposed file. The tuner tries both
precisions by default. Its `--quick` skips head ablation and eight-step
attribution. Use `--knobs gpu_min_rows,batch_rows` to narrow the search.

The tuner searches one setting at a time, carrying earlier winners forward.
It runs each candidate in a fresh `tfi_bench --warmup` process per model and
precision. The default two rounds rotate candidate order and retain the fastest
time per workload. A candidate must reduce the geometric mean of time ratios
by at least 3% (`--min-gain 0.03`), with no workload more than 5% slower.

The default output is `$XDG_CONFIG_HOME/tfi/config.json` or, when that variable
is empty or unset, `~/.config/tfi/config.json`. The tuner ignores `TFI_CONFIG`.
Use `--from-defaults` with `--out` and a new file to ignore both the user file
and the hardware profile in the tuner and its benchmark subprocesses.
The tuner preserves hand-set keys in an existing output file unless you pass
`--overwrite`. It records its choices in `about.tuned`. With a profile,
the baseline uses the inherited policy and only explicit choices are
persisted. Without one, the tuner omits compiled defaults. See
[settings](../../docs/settings.md) for how the engine loads the result.
