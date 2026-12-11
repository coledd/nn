# Device benchmark

Times `nn_predict()` on a microcontroller, the [STEVAL-STWINBX1](https://www.st.com/en/evaluation-tools/steval-stwinbx1.html) (STWIN.box): an STM32U585 Cortex-M33, run at 160 MHz with its instruction cache on. It runs the models from the desktop benchmark (`tools/bench`), each float and quantized, with the weights read from flash (`nn_load_model_inplace()`, as a deployed model runs) and from a copy in RAM, loaded the same way, so the two differ only in where the weights are read from. That answers two questions the desktop can't: whether quantized models are faster on the device, and what reading weights from flash costs.

You need `arm-none-eabi-gcc` (on the PATH), [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html) (its `STM32_Programmer_CLI` on the PATH, or installed where its installer puts it), and an STLINK-V3MINIE (or other STLINK-V3) on the board's STDC14 connector, CN4.

```
make            # build bench_stwinbx1.elf
make monitor    # in one terminal: print the board's console (Ctrl-C to stop)
make flash      # in another: flash the board, which then runs the benchmark
```

`make monitor` reads the STLINK's virtual COM port, `/dev/ttyACM0` unless you set `SERIAL=`: 115200 baud, 8N1. Any terminal program works as well (`picocom -b 115200 /dev/ttyACM0`). If you start it after flashing, press the board's reset button to run the benchmark again. A run takes about 10 seconds and looks like this (figures elided):

```
# switching to 160 MHz
# nn device benchmark: STEVAL-STWINBX1 (STM32U585), 160 MHz, instruction cache on
# 14.3.1 20250623, -Ofast
benchmark                from    cycles/call    us/call  outputs
fc                       flash         ...         ...  ok
fc                       RAM           ...         ...  ok
fc quantized             flash         ...         ...  ok
...
# done: 0 of 20 models failed their checks
```

Each line is one model, with its weights in flash or in RAM: the fastest of 5 timed runs, in cycles and microseconds per call (per timestep, for the recurrent models). **outputs** says whether the model predicted what the desktop did, within 1e-4, before it was timed: `ok`, or `MISMATCH` and where. A mismatch means the device computes something different from the desktop, and the timing beside it isn't worth comparing.

The device is deterministic, so a second run gives the same figures, give or take a few cycles. To compare a change to `nn.c`, run before and after. `OPT=-Os` (or `-O2`) builds `nn.c` with that optimization instead of `-Ofast`, the desktop's: `make clean && make OPT=-Os flash`.

## Inner loops

`make flash-loops` flashes a second program, `loops.c`, which times one dot product's inner loop written several ways, over the same 32 × 784 weight matrix in flash and in RAM, in cycles per weight:

- **The loops `nn.c` uses now:** float × float, and float × int8 for quantized models.
- **Variations on the float loop:** C with four running sums; assembly with one or four sums, fused or separate multiply-adds, and 4- or 8-wide loads; and a loop that only loads, the floor for any loop that reads every weight.
- **int8 × int8, which would need the activations quantized too:** C with one sum, and the DSP extension's `SMLAD` (two 16-bit multiply-adds in one instruction) from C and from assembly. Quantizing the inputs, which int8 × int8 would add once per layer, is timed per input.

The C loops are compiled as `nn.c` is, so they show what the compiler makes of each form; the assembly ones show what the core does with exactly those instructions. Each loop's sum is checked against one computed in double (exact, for int8 × int8), and a wrong one is printed as `WRONG`. `make qemu-loops` checks them on QEMU, without timings.

## int8 × int8 prototype

`int8_fc.h` is a prototype, not part of the library. It predicts with a fully-connected model's activations quantized to 8 bits as well as its weights, so each dot product is int8 × int8, which the Cortex-M33's `SMLAD` does two at a time. Its weights, row scales and biases are `nn_quantize()`'s. What's new is quantizing each layer's inputs once per call, with one scale for the layer, in one of two ways:

- **Symmetric:** int8, zero at 0.
- **Asymmetric:** uint8 with a zero point, so inputs that are never or barely negative, like pixels and GELU outputs, get all 256 levels.

It runs on `INT8_MODEL`, a float MNIST model from the character_recognition example (by default its `runs/F_fc_5.txt`; set `INT8_MODEL=` to use another, such as one `train_fc` wrote).

- `make int8-accuracy` scores it on the desktop on MNIST's 10,000 test digits, against `nn.c`'s float and quantized predictions. It needs the example's `test.csv`, which it makes.
- `make flash-int8` times it on the board, with the model's weights in flash, against `nn.c`'s float and quantized models. Each line is checked against the desktop's outputs first; speedups are over `nn.c`'s quantized model.
- `make qemu-int8` runs the same checks on QEMU, without timings.

## If something goes wrong

- **Nothing on the console**: check the STLINK's ribbon cable is on CN4, and `SERIAL` names its port (`ls /dev/ttyACM*`). The first line, `# switching to 160 MHz`, is printed at the reset clock, before anything else is set up.
- **`# switching to 160 MHz` and then nothing**: the switch to the PLL hung. Please report it, with the board's revision.
- **`4 MHz: the PLL didn't start`**: a step of the switch timed out, and the benchmark ran at the reset clock instead. Cycle counts are still comparable among themselves, but flash is faster relative to the core at 4 MHz, so not to a 160 MHz run.
- **`FAULT`** and registers: the program crashed. `pc` is where; `arm-none-eabi-addr2line -e bench_stwinbx1.elf <pc>` names the line.

## Without the board

`make qemu` runs the same benchmark on QEMU's `mps2-an505`, an emulated Cortex-M33 (needs `qemu-system-arm`). QEMU doesn't count cycles, so there are no timings, but it checks that the firmware starts, every model loads from flash and from RAM, and each predicts what the desktop does. It exits with status 0 if every check passed.

## How it's built

`make_models` runs on the desktop: it builds the models with random weights (a model's speed doesn't depend on what it learned), saves each in the inplace format, and writes them, with the outputs it predicts, as C arrays in `models.c`. The firmware is that, `nn.c`, the benchmark (`bench_device.c`), startup code and a vector table (`startup.c`), newlib's system calls (`syscalls.c`), and the board's clock, console, and cycle counter (`board_stwinbx1.c`), all written against the registers directly, without ST's HAL. Another Cortex-M board needs only its own `board_*.c` and linker script: `board.h` lists the four functions.
