# Fuzzing

These fuzz targets feed corrupted files to the library, to find inputs that make it read or write out of bounds, divide by zero, leak, or hang. A model file is the library's main untrusted input: a device that receives model updates loads whatever it's sent, often with `nn_load_model_inplace()` straight from flash. Each input that loads successfully is also run forward once with `nn_predict()`, because a model that loads but disagrees with itself (a layer's config against its width, for example) fails there rather than in the loader.

| Target | Loader(s) | Seeds |
|---|---|---|
| `fuzz_ascii` | `nn_load_model_ascii()` | `seeds/ascii/*.txt` |
| `fuzz_binary` | `nn_load_model_memory()` (the binary format) | `seeds/binary/*.bin` |
| `fuzz_inplace` | `nn_load_model_inplace()` and `nn_load_model_inplace_copy()` | `seeds/inplace/*.inplace` |

All three are built from `fuzz_load.c`.

Three more targets go past loading:

| Target | What it runs | Seeds |
|---|---|---|
| `fuzz_ops` | On each binary model `nn_load_model_memory()` accepts: training, pruning, `nn_quantize()`, `nn_dequantize()`, and saving and reloading in the binary and inplace formats | `seeds/ops/*.ops` |
| `fuzz_wav` | `wav_load()`, the WAV decoder the wake word example reads its training audio with | `seeds/wav/*.wav` |
| `fuzz_csv` | `data_load()`, the CSV loader the examples read their training data with | `seeds/csv/*.csv` |

`fuzz_ops` is built from `fuzz_ops.c`. Its first input byte sets up training before the rest is loaded as a model: the optimizer, batch size, BPTT depth, and whether to prune a neuron before quantizing and after dequantizing (see the comment at the top of the file). It skips models over about a million weights, which would make every training step slow. `fuzz_wav` and `fuzz_csv` are built from `fuzz_files.c`. For `fuzz_csv`, the first two input bytes choose how many inputs (1 to 8) and outputs (0 to 3) `data_load()` expects on each line.

`make_seeds.c` writes the seeds: small valid models covering every layer type, float and quantized, in all three formats; the same binary models with a few different setup bytes for `fuzz_ops`; and small valid WAV and CSV files. Starting from real files lets the fuzzer reach deep into each parser.

Requirements: clang, which includes libFuzzer. The targets are built with AddressSanitizer and UndefinedBehaviorSanitizer, and `make msan` builds them again with MemorySanitizer (see below).

## Running

```
cd tools/fuzz
make fuzz                   # 10 minutes per target, an hour in all
make fuzz FUZZ_TIME=3600    # an hour per target
```

`make fuzz` runs the targets one after another and stops at the first finding, printing the sanitizer's report. The input that caused it is saved in `artifacts/<name>/` (`ascii`, `binary`, `inplace`, `ops`, `wav`, or `csv`) as `crash-*`, `leak-*`, `oom-*`, `timeout-*` or `slow-*`. Inputs that reach new code are kept in `corpus/<name>/`, so each run continues from where the last one stopped.

To run one target by hand:

```
ASAN_OPTIONS=allocator_may_return_null=1:max_allocation_size_mb=1024 \
  ./fuzz_binary -max_total_time=600 corpus/binary seeds/binary
```

The `ASAN_OPTIONS` matter. A fuzzed file can declare enormous layers, and the loaders are written to handle `malloc()` returning NULL. These options make allocations over 1 GB return NULL, as they would on a real device, so the out-of-memory paths are exercised instead of the process stopping or slowing to a crawl.

To use more cores, add `-jobs=N -workers=N`. Each job then writes its output to `fuzz-<n>.log`. Avoid `-fork=N`: with clang 23, libFuzzer's fork mode crashes in its own code when a worker finds a bug.

## Reproducing a finding

Run the target on the saved input. Set `NN_FUZZ_VERBOSE=1` to see the messages the loaders print to stderr, which the targets otherwise discard to keep fuzzing fast:

```
NN_FUZZ_VERBOSE=1 ASAN_OPTIONS=allocator_may_return_null=1:max_allocation_size_mb=1024 \
  ./fuzz_binary artifacts/binary/crash-<hash>
```

The report names the line in `nn.c`. `summary` in the repository root describes a model file, which often shows what's wrong with it.

## MemorySanitizer builds

AddressSanitizer catches reads and writes outside a buffer, but not reads of memory that was allocated and never written, which can make the same model give different results from run to run. MemorySanitizer catches those. It can't be combined with ASan, so `make msan` builds a second copy of each target, named with an `_msan` suffix (`fuzz_ops_msan` and so on).

```
make replay-msan            # every seed, corpus input, and saved finding, once
make fuzz-msan              # like make fuzz, with the MSan builds
```

`make replay-msan` is quick, a few minutes, and the most useful: the corpus the ASan targets have grown already reaches most of the code. Both stop at the first finding and save its input as `artifacts/<name>/msan-crash-*`. Run one by hand the same way as above, with `MSAN_OPTIONS` in place of `ASAN_OPTIONS`:

```
MSAN_OPTIONS=allocator_may_return_null=1:max_allocation_size_mb=1024 \
  ./fuzz_ops_msan artifacts/ops/msan-crash-<hash>
```

The report gives the line that used the uninitialized value, and, under "Uninitialized value was created by", the allocation it came from. MSan also prints "failed to allocate" when it refuses an allocation over the cap; that is expected, not a finding.

In these builds the library's allocations go through `fuzz_alloc.c`, which returns NULL once the library holds more than 256 MB at once. MSan writes to every page of every allocation as it marks it uninitialized, so a fuzzed model that declares huge layers without the weights to match costs real memory under MSan, where under ASan it costs only address space. Without the budget, a few such inputs need tens of GB and stop the run on out-of-memory.

## Cleaning up

`make clean` removes the binaries. `make distclean` also removes the seeds, the grown corpora, and saved findings.
