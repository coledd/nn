# Regression tests

Quick checks of the things that have broken before, or would break quietly: saving and loading models in every format, the CSV loader the examples read their data with, and the MNIST example's data preparation. They take a few seconds and need no datasets or downloads.

```
make test           # from the repository root, or from here
```

Each program prints one line, `<name>: N checks, M failed`, plus a `FAIL` line, with the file and line number, for each check that failed. `make test` runs them all even after one fails, and fails if any did. The library prints messages to stderr as it refuses bad input, which is what many of the tests do; those go to `<name>.log` here instead of the screen.

| Program | What it checks |
|---|---|
| `test_models` | **Round trips**: a model with every layer type (FC, DROPOUT, softmax; CNN, MAX and AVG POOL; RNN, LSTM, GRU), float and quantized, saved in each format and loaded every way that format can be. Every format must give back exactly the predictions the model made before saving, and saving a loaded ascii model again, directly or through binary, must give the same file, so every value came back. A file in the old ascii format, written with 6 decimal places, must still load and predict close to the original. A CNN layer's config fields that ascii files don't store (`weight_init`, `bias_init`) must load as zeros, since binary files store the struct byte for byte. **NaN and infinity**: every loader must refuse a model with a NaN or infinite weight, bias, or scale in any layer, and accept ±3.4e38, the smallest subnormal, and -0. `nn_add_layer()` must refuse a dropout rate outside [0, 1), NaN included, and `nn_quantize()` must turn a NaN weight into 0. **Read-only models**: a model `nn_load_model_inplace()` aliases into its buffer must refuse `nn_train()` (returning NaN) and `nn_quantize()`, and leave the buffer unchanged. |
| `test_models_clang` | The same, against `nn.c` built by clang, if clang is installed. Under `-Ofast`, clang deletes NaN and infinity tests that gcc keeps, so the library's checks are written to survive that, and this makes sure they still do. It's also built with `-ftrivial-auto-var-init=pattern`, which fills uninitialized locals with 0xAA bytes, so a value `nn.c` forgets to set shows up every run instead of only when the stack happens to hold something other than zero. |
| `test_alloc` | `nn_set_optimizer()` running out of memory. Each allocation Momentum and Adam make, on an FC, a CNN, and a recurrent model, is made to fail in turn: the call must return `NN_ERROR_OUT_OF_MEMORY` with the model switched to SGD and no optimizer buffers left, the model must then train exactly as one that never left SGD, and the same call must succeed once memory is back. It replaces `calloc()` with `-Wl,--wrap=calloc`, so it links against its own `nn.c` built without `-flto`. |
| `test_data` | `data_load()` accepts CRLF line endings, blank lines, spaces around fields, a missing final newline, and files bigger than its first allocation, and reads the values right. It refuses any line without exactly the expected number of fields: a trailing comma, an empty or non-numeric field, a header line. `data_shuffle()` keeps each row's targets with its inputs. |
| `test_mnist` | `examples/character_recognition/prepare_data`, run on a few made-up images in MNIST's file format: its CSVs must load with `data_load()` the way that example's trainers load them, holding each image's pixels scaled to 0-1 and its label one-hot. |

`nn.c`, `data_prep.c`, and `prepare_data.c` are compiled with the library's usual flags from `common.mk`, so they're tested as they ship. The test programs themselves are compiled without `-Ofast`, so that their own `isnan()` and float comparisons work.

The other examples' `prepare_data` programs need real photos, audio, or EMG recordings, so they aren't tested here. Run an example end to end after changing what its `prepare_data` writes or how `data_load()` reads it.

To add a test, use `CHECK(condition, "message", ...)` from `test.h`: it counts the check, prints the message on failure, and carries on. Programs that need files make a scratch directory with `test_make_dir()` and remove it with `test_remove_dir()`.
