# Benchmarks

`make bench` (here or in the repository root) times `nn_predict()` and `nn_train()` on models shaped like the examples', so a change's cost to speed can be measured, not guessed. It takes about 15 seconds. Timings vary from machine to machine and from run to run, so this isn't part of `make test`: run it before and after a change and compare.

```
make bench                                    # print the table
./bench_nn --save before.txt                  # save a baseline
./bench_nn --compare before.txt               # after the change: each figure's change from it
./bench_nn --filter lstm                      # only the benchmarks whose names contain "lstm"
./bench_nn --filter "lstm predict"            # only that one (an exact name selects just it)
```

| Models | Shaped like | Benchmarks |
|---|---|---|
| `fc` | `character_recognition/train_fc.c`: 784 → 128 → 64 → 10, GELU and softmax | predict, float and quantized; train with SGD, Momentum, and Adam; SGD and Adam in batches of 32 |
| `cnn` | `character_recognition/train_cnn.c`, without its DROPOUT layer: two 5×5 convolutions (8 and 16 channels) with 2×2 max pooling, then FC 120 → 20 → 10 | predict, float and quantized; train with SGD and Adam; Adam in batches of 32 |
| `rnn`, `lstm`, `gru` | `wake_word_detection/train_gru.c`: 20 inputs → 32 units → 3 outputs, over 16-step sequences | predict, float and quantized; train with Adam, one step at a time and with full backpropagation through time over the 16 steps |

Each figure is the time per call (per sample, or per timestep) of the fastest of 21 short runs. Anything else running on the machine can only add time, so the fastest run is the steadiest estimate of the code's own cost. The **spread** beside it is how much slower the median run was. Below a few percent, the machine was quiet; tens of percent means another process was competing for the CPU, and the figures from that run can't be trusted to better than that. `--compare` marks a change **slower** or **faster** only when it's at least 3% and more than twice the two runs' spreads put together, so on a busy machine it flags nothing rather than flagging noise.

On a machine too busy for timings to mean anything, instruction counts still do: other processes don't change how many instructions a call runs. `--calls N` skips the timing and just makes N calls of each selected benchmark, so under `perf stat` the difference between N and 2N calls is the instructions for N calls, without the setup:

```
perf stat -e instructions:u ./bench_nn --filter "lstm predict" --calls 2000
perf stat -e instructions:u ./bench_nn --filter "lstm predict" --calls 4000
```

Fewer instructions usually means faster, but not always (a cache miss costs more than many instructions), so confirm with timings when the machine is quiet. Cycle counts are no better than timings on a busy machine.

For figures worth comparing, run on an idle machine, both runs with the same compiler (the first line of the output records the CPU and compiler). On a CPU with performance and efficiency cores, such as Intel's 12th generation and later, pin it to one performance core, since the scheduler may otherwise move it between the two mid-run: `taskset -c 2 ./bench_nn`.

To time the library on a microcontroller (the STEVAL-STWINBX1), including whether quantized models are faster there and what reading weights from flash costs, see [`device/`](device/README.md).

nn.c and the benchmark are built with the library's usual flags from `common.mk` (`-Ofast -march=native -flto`), the way an application linking nn.c is. The figures are for the machine running them, not for a microcontroller, but the code is the same, so a change that slows it here will usually slow it there.
