# tools/bench/

Build the benchmark and tuner from the repository root. Both use the public
tfi API. CMake builds the engine as needed and skips these tools by default.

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
To tune independently of the user file, combine `--from-defaults` with `--out`
and choose a new file. The tuner preserves hand-set keys in an existing
output file unless you pass `--overwrite`. It omits default values for the
settings it tuned and records its choices in `about.tuned`. See
[settings](../../docs/settings.md) for how the engine loads the result.
