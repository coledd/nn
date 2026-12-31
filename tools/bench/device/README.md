# Device benchmark

Times `nn_predict()` on a microcontroller, the [STEVAL-STWINBX1](https://www.st.com/en/evaluation-tools/steval-stwinbx1.html) (STWIN.box): an STM32U585 Cortex-M33, run at 160 MHz with its instruction cache on. It runs the models from the desktop benchmark (`tools/bench`), each float and quantized, with the weights read from flash (`nn_load_model_inplace()`, as a deployed model runs) and from a copy in RAM, loaded the same way, so the two differ only in where the weights are read from. That answers two questions the desktop can't: whether quantized models are faster on the device, and what reading weights from flash costs.

You need `arm-none-eabi-gcc` (on the PATH), [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html) (its `STM32_Programmer_CLI` on the PATH, or installed where its installer puts it), and an STLINK-V3MINIE (or other STLINK-V3) on the board's STDC14 connector, CN4.

```
make            # build bench_stwinbx1.elf
make monitor    # in one terminal: print the board's console (Ctrl-C to stop)
make flash      # in another: flash the board, which then runs the benchmark
```

`make monitor` reads the STLINK's virtual COM port, which it finds by its stable name, `/dev/serial/by-id/usb-STMicroelectronics_STLINK…`, rather than a `/dev/ttyACM` number, which depends on the order USB devices were plugged in and may be another device's port. With more than one STLINK, or to name the port yourself, set `SERIAL=`. It's 115200 baud, 8N1, and any terminal program works as well (`picocom -b 115200 /dev/serial/by-id/usb-STMicroelectronics_STLINK…`). If you start it after flashing, press the board's reset button to run the benchmark again. A run takes about 10 seconds and looks like this (figures elided):

```
# switching to 160 MHz
# nn device benchmark: STEVAL-STWINBX1 (STM32U585), 160 MHz, instruction cache on
# 16.2.0, -Ofast
benchmark                from    cycles/call    us/call  outputs
fc                       flash         ...         ...  ok
fc                       RAM           ...         ...  ok
fc quantized             flash         ...         ...  ok
...
# done: 0 of 20 models failed their checks
```

Each line is one model, with its weights in flash or in RAM: the fastest of 5 timed runs, in cycles and microseconds per call (per timestep, for the recurrent models). **outputs** says whether the model predicted what the desktop did, within 1e-4, before it was timed: `ok`, or `MISMATCH` and where. A mismatch means the device computes something different from the desktop, and the timing beside it isn't worth comparing.

The device is deterministic, so a second run gives the same figures, give or take a few cycles. To compare a change to `nn.c`, run before and after, and compare its effect with the models it didn't touch: where code lands in flash moves a model's time by up to about 10% from one build to the next, even when its own code didn't change, so a speedup ratio is only meaningful between two models from the same run. `OPT=-Os` (or `-O2`) builds `nn.c` with that optimization instead of `-Ofast`, the desktop's: `make clean && make OPT=-Os flash`. To take placement out of a before-and-after comparison, build both with every function and loop aligned: `make clean && make OPT="-Ofast -falign-functions=64 -falign-loops=32" flash`. That moves the figures themselves (the float FC model ran 11% faster that way, and the float CNN 9% slower), but the two builds then differ only where their code does.

## Results

One run of each build, with GCC 16.2.0 (`make flash`, then `make clean && make OPT=-Os flash`), in microseconds a call (a timestep, for the recurrent models). All 20 models predicted what the desktop did in both.

| Model | Weights in | `-Ofast` (µs) | `-Os` (µs) | `-Os` / `-Ofast` |
|---|---|---:|---:|---:|
| fc | flash | 5,133.0 | 5,412.5 | 1.05× |
| fc | RAM | 3,332.3 | 4,032.8 | 1.21× |
| fc quantized | flash | 2,291.3 | 2,518.0 | 1.10× |
| fc quantized | RAM | 1,940.9 | 2,019.9 | 1.04× |
| cnn | flash | 31,157.5 | 37,098.6 | 1.19× |
| cnn | RAM | 27,258.3 | 33,015.5 | 1.21× |
| cnn quantized | flash | 19,208.4 | 22,867.4 | 1.19× |
| cnn quantized | RAM | 18,171.7 | 21,495.8 | 1.18× |
| rnn | flash | 94.0 | 114.2 | 1.22× |
| rnn | RAM | 81.6 | 105.3 | 1.29× |
| rnn quantized | flash | 90.5 | 101.7 | 1.12× |
| rnn quantized | RAM | 86.9 | 96.5 | 1.11× |
| lstm | flash | 409.7 | 437.8 | 1.07× |
| lstm | RAM | 285.9 | 350.2 | 1.22× |
| lstm quantized | flash | 303.5 | 350.9 | 1.16× |
| lstm quantized | RAM | 282.0 | 320.3 | 1.14× |
| gru | flash | 306.8 | 328.7 | 1.07× |
| gru | RAM | 209.8 | 268.1 | 1.28× |
| gru quantized | flash | 216.6 | 246.1 | 1.14× |
| gru quantized | RAM | 202.3 | 227.1 | 1.12× |

`-Ofast` is what the desktop builds with. `-Os` gives up a little speed for code a third smaller: `nn.o` is 50.3 KB at `-Os` and 79.4 KB at `-Ofast`. The float models lose most there, up to 1.3× slower, and the quantized ones under 1.2×. Placement moves any of these figures by up to about 10% from one build to the next (see above), so compare small differences between models in the same run rather than between runs.

## Inner loops

`make flash-loops` flashes a second program, `loops.c`, which times one dot product's inner loop written several ways, over the same 32 × 784 weight matrix in flash and in RAM, in cycles per weight:

- **`nn.c`'s float loop**, and float × int8, which quantized models used before they quantized their layers' inputs too.
- **Variations on the float loop:** C with four running sums; assembly with one or four sums, fused or separate multiply-adds, and 4- or 8-wide loads; and a loop that only loads, the floor for any loop that reads every weight.
- **int8 × int8, which quantized models now use:** C with one sum, and the DSP extension's `SMLAD` (two 16-bit multiply-adds in one instruction) from C and from assembly. Quantizing the inputs, which int8 × int8 would add once per layer, is timed per input.

The C loops are compiled as `nn.c` is, so they show what the compiler makes of each form; the assembly ones show what the core does with exactly those instructions. Each loop's sum is checked against one computed in double (exact, for int8 × int8), and a wrong one is printed as `WRONG`. `make qemu-loops` checks them on QEMU, without timings.

## The examples' own models

The benchmark above times stand-in models with random weights. `make flash-examples` times the examples' trained models instead, as their READMEs' "Running on the device" sections report them. Each model loads from flash with `nn_load_model_inplace()`. Each test row is copied into a RAM input buffer, as a caller's would be, and run from a reset state: one call for a feed-forward model, every frame for a recurrent one. For each model it prints the heap the model takes once loaded and after predicting (newlib's bytes in use, from `mallinfo()`). For each row it prints the fastest of 3 runs, in cycles and milliseconds, and whether the outputs match the desktop's, within 1e-4.

`make_example_models` builds the firmware's input on the desktop: it takes exported int8 models and the first few rows of their test sets and writes them, with the outputs the desktop predicts, to `example_models.c`. It takes six arguments per model: a name, the inplace model, the test CSV, the number of rows, the inputs per call, and the calls per row. For image classification's reference model (seed 3) and wake word's GRU (seed 1):

```
make make_example_models
../../../quantize model.txt model_q.txt && ../../../export model_q.txt ic.inplace --inplace
../../../quantize gru.txt gru_q.txt && ../../../export gru_q.txt gru.inplace --inplace
./make_example_models ic ic.inplace ../../../examples/image_classification/test.csv 4 6912 1 \
    gru gru.inplace ../../../examples/wake_word_detection/test.csv 4 20 49 > example_models.c
make flash-examples      # with make monitor running
```

```
ic: 100484 bytes of flash; heap 198360 bytes once loaded
  row 0:   30444744 cycles   190.27 ms  outputs ok (largest difference 0 e-9)
  ...
  heap after predicting: 198360 bytes; rows 30444744 to 30457762 cycles, mean 30452633 =   190.32 ms
gru: 5852 bytes of flash; heap 2456 bytes once loaded
  row 0:    1702411 cycles    10.64 ms  outputs ok (largest difference 0 e-9)
  ...
```

The models and `example_models.c`, which holds them as C arrays, are generated, so they aren't committed; `example_models/` is ignored too, for keeping them. Any example whose inputs fit the firmware's 6,912-float buffer (`MAX_ROW_INPUTS` in `bench_examples.c`) can be timed the same way.

## If something goes wrong

- **Nothing on the console**: check the STLINK's ribbon cable is on CN4, and that `make monitor` found its port: it prints the `stty` command with the port's name (`ls /dev/serial/by-id` lists them). The first line, `# switching to 160 MHz`, is printed at the reset clock, before anything else is set up.
- **`# switching to 160 MHz` and then nothing**: the switch to the PLL hung. Please report it, with the board's revision.
- **`4 MHz: the PLL didn't start`**: a step of the switch timed out, and the benchmark ran at the reset clock instead. Cycle counts are still comparable among themselves, but flash is faster relative to the core at 4 MHz, so not to a 160 MHz run.
- **`FAULT`** and registers: the program crashed. `pc` is where; `arm-none-eabi-addr2line -e bench_stwinbx1.elf <pc>` names the line.

## Without the board

`make qemu` runs the same benchmark on QEMU's `mps2-an505`, an emulated Cortex-M33 (needs `qemu-system-arm`). QEMU doesn't count cycles, so there are no timings, but it checks that the firmware starts, every model loads from flash and from RAM, and each predicts what the desktop does. It exits with status 0 if every check passed.

## How it's built

`make_models` runs on the desktop: it builds the models with random weights (a model's speed doesn't depend on what it learned), saves each in the inplace format, and writes them, with the outputs it predicts, as C arrays in `models.c`. The firmware is that, `nn.c`, the benchmark (`bench_device.c`), startup code and a vector table (`startup.c`), newlib's system calls (`syscalls.c`), and the board's clock, console, and cycle counter (`board_stwinbx1.c`), all written against the registers directly, without ST's HAL. Another Cortex-M board needs only its own `board_*.c` and linker script: `board.h` lists the four functions.
