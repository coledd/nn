<p align="center">
  <img src="figures/banner.svg" alt="Battery State of Charge: estimating a lithium-ion cell's remaining charge from its voltage, current and temperature, once a second." width="100%">
</p>

> **Abstract.** Every battery-powered product has to say how much charge is left, and the chip that says it measures only the cell's voltage, current and temperature. Counting the current in and out is exact with a perfect sensor and a known start, and drifts with a real one; the voltage says little while the cell is under load. This example trains a 4,001-parameter recurrent network (a GRU) to estimate the state of charge once a second from those three measurements, on real drive-cycle recordings of an LG 18650HG2 cell at six temperatures from −20 to 40 °C. On drive cycles it never trained on, with a current sensor up to 1% and 50 mA off, its error was 1.0% RMSE (0.99–1.21% over five training seeds), against 2.0% for an extended Kalman filter, the industry's standard method, and 1.8% for counting the current. Joining a discharge partway through, as after a reset, it was within 3% of the truth a median 11 seconds later, on every run. The Kalman filter never got there on two runs in five, and took a median 13 minutes on the rest; counting, on nine in ten, never did. What makes it work is training the network to remember on purpose: backpropagating 64 seconds back through time rather than 1 cut its error from 6.5% to 1.0%. It takes 181 µs a second on an STM32U585.

| | |
|---|---|
| **Task** | Estimate a lithium-ion cell's state of charge (0–100%) once a second from its terminal voltage, current and case temperature |
| **Data** | Real: an LG 18650HG2 cell (3 Ah) on 12 drive cycles at each of six temperatures, −20 to 40 °C, from McMaster University (Kollmeyer et al., 2020, CC BY 4.0). 63 hours to train, 12 to validate, 49 to test, on cycles never trained on |
| **Model** | Voltage, current, temperature → GRU 32 → FC 16 → state of charge; 4,001 parameters; trained with backpropagation through 64 seconds |
| **Hardware** | STM32U585 (Cortex-M33, 160 MHz), standing in for a battery-management microcontroller |
| **Result** | 1.0% RMSE with a realistic current sensor, against 2.0% (Kalman filter) and 1.8% (coulomb counting); back within 3% a median 11 s after a reset, on every run; 181 µs per second on the device |

## 1. The problem

A battery's state of charge is the fraction of its charge still in it. A phone shows it as a percentage, an electric car as range, and a battery-management system relies on it to stop a cell before it's overdrawn. It can't be measured directly. The chip that estimates it sees the cell's terminal voltage, the current through it and its temperature, and has two classic ways to use them:

- **Count the charge.** Integrate the current: every amp-second out is an amp-second less in the cell. With a perfect current sensor and a known starting point, this *is* the state of charge, and it's how the dataset's own labels are made. A real sensor has an offset and a gain error, and the count drifts with them, by 1.7 percentage points an hour for a 50 mA offset on a 3 Ah cell. And after a reset, the count has no starting point.
- **Read the voltage.** At rest, a cell's voltage maps to its state of charge through its open-circuit-voltage curve. Under load, the voltage sags by the current times the cell's resistance, and then keeps sagging for minutes as the chemistry catches up, by an amount that depends on the temperature and on what the load did before. Read naively, it's off by a sixth of the charge (section 5.1).

The industry's answer combines them: an **extended Kalman filter** on an equivalent-circuit model of the cell counts the charge and corrects the count with the voltage, by as much as it trusts each. Its accuracy is the circuit's: a cell is not a resistor and a capacitor, least of all in the cold.

This example asks whether a small recurrent network, which learns the cell's behaviour from recordings instead of a circuit, can do better on the same three measurements, on a microcontroller. The dataset's authors trained a feedforward network and an LSTM for the same task on the desktop [2, 3]; this one is sized and trained to run on the device, and is compared with the methods devices run today, under the conditions they run in.

## 2. The device

The estimate runs where the measurements are: in the battery-management microcontroller, once a second. That chip is typically a Cortex-M class part. This example times the estimator on the same **STM32U585** (Cortex-M33 at 160 MHz) as the other examples, on ST's STWIN.box kit. There's no instrumented cell on the board, so it replays a recorded drive cycle from flash (section 6).

## 3. The data

**The cell.** The *LG 18650HG2 Li-ion Battery Data* [1] from McMaster University: a new 3 Ah LG HG2 cell, a common high-power 18650, tested in a thermal chamber by a Digatron cycler whose voltage and current are accurate to 0.1% of full scale. At each of six chamber temperatures (−20, −10, 0, 10, 25 and 40 °C) it was fully charged and then discharged through a series of drive cycles: the four standard ones (UDDS, city driving; HWFET, highway; LA92, aggressive city; US06, aggressive highway) and eight random mixes of them, each scaled to what one cell in a compact electric car would see, with regenerative braking charging it back up. Each cycle runs until 95% of the cell's capacity at that temperature has come out, which at −20 °C is three fifths of what comes out at 25 °C. Recorded 10 times a second: terminal voltage, current, case temperature and the amp-hours counted since the full charge.

**Labels.** Each drive cycle starts from a full charge, so the state of charge at every moment is 1 + Ah / 3 Ah, the cycler's own count divided by the cell's nominal capacity, as the dataset's authors define it [2].

**Preparation** (`cell_data.[ch]`). Each recording is averaged to one sample a second, the rate a battery-management chip estimates at. A few recordings stop logging for up to 7 minutes; across those gaps the voltage and temperature are interpolated, and the current is the steady one that matches the amp-hours the cycler counted. Six recordings are left out, whatever their split would have been: the 25 °C HWFET recording has no current in it at all, and the 40 °C Mixed4–8 ran with the chamber off, at room temperature, for a fifth of an amp-hour. The rule is general: less than 0.5 Ah discharged, or the cell's mean temperature more than 8 °C from the chamber's.

**Split, by drive cycle.**

| | Cycles | Hours |
|---|---|---|
| Train | Mixed1 and Mixed3–8 at each temperature (35) | 62.8 |
| Validate (early stopping, and the Kalman filter's tuning) | Mixed2 at each temperature (6) | 11.6 |
| Test | UDDS, HWFET, LA92 and US06 at each temperature (23) | 48.9 |

The network never sees a standard cycle in training, so the test is on driving it hasn't seen, at every temperature.

## 4. Method

### 4.1 The estimator

`soc_estimator.[ch]` is the code that runs on the device. Each second it scales the three measurements to around ±1 (voltage about 3.7 V, current over 9 A, temperature about 10 °C) and steps the network one timestep:

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 3 | voltage, current, case temperature, scaled |
| 1 | GRU | 32 | its state, carried from second to second, is the estimator's memory |
| 2 | FC | 16 | GELU |
| 3 | Output | 1 | linear: the state of charge, clamped to 0..1 |

4,001 parameters, 3,456 of them in the GRU. There's no coulomb counter and no starting value. A freshly reset estimator knows nothing, and works out where the cell is from how its voltage responds to the current, which depends on the state of charge: the network has learned the cell's behaviour where a Kalman filter has a circuit.

### 4.2 Training: remembering on purpose

`train.c` steps the network through each training cycle a second at a time, exactly as the device will, with the GRU's state carried from one second to the next. Each second's error is backpropagated **64 seconds back through the GRU** (`nn_set_bptt_depth()`), with one weight update per 64 seconds so the weights hold still over the span the gradient covers, and gradient clipping at 1 (`nn_set_gradient_clip()`), as [fall detection](../fall_detection/README.md) found recurrent training at depth needs. Without it, at the library's default of one timestep, the network is never taught to carry anything forward from one second to the next, and section 5.4 measures what that costs.

Three quarters of the passes through a cycle start at a random point with the GRU's state cleared, as after a reset in the field. Otherwise every training sequence starts at full charge with an empty state, and the network can learn that an empty state means a full cell: an estimator that joins a discharge partway through would start out at 100%.

Adam at 3·10⁻⁴, four passes over the training cycles per epoch, the rate halved after 3 epochs without improvement on the validation cycles, and training stopped after 5 halvings: 39 epochs, 20 minutes on one desktop core, for the published seed.

### 4.3 The methods it's compared with

`test.c` runs four estimators on the same measurements:

- **Coulomb counting:** the starting estimate plus the integrated measured current.
- **The open-circuit-voltage curve**, inverted at the measured voltage. The curve comes from each temperature's C/20 test (a discharge and charge 20 hours long, slow enough to keep the cell near rest), averaging the two at each state of charge, and is interpolated in temperature.
- **An extended Kalman filter** (`ekf.[ch]`) on a one-RC equivalent circuit, the standard method in battery-management systems [4]: that open-circuit voltage in series with a resistance R0, and a resistance R1 in parallel with a capacitance. R0, R1 and the time constant are fitted, per temperature, to the same training cycles the network trains on (least squares, and a search over the time constant), and interpolated in the measured temperature. The filter counts the current to predict, and corrects with the voltage. How far it trusts each (its process and measurement noise) is chosen, for each test condition, on the validation cycles run the same way.
- **The network.**

Coulomb counting and the Kalman filter start from the open-circuit-voltage curve at the first voltage they see, which, at rest after a full charge, is right.

**Three conditions:**

- **Lab:** the cycler's own 0.1% measurements, from full charge. With these, coulomb counting is the label itself, so it can't lose; this is the network's and the Kalman filter's error with nothing in the way.
- **Field A:** a real current sensor. Each run draws a fixed offset (within ±50 mA) and gain error (within ±1%), assumed ranges for a battery-management chip's current measurement, and every estimator sees the same distorted current. Ten runs per test cycle, 230 in all. From rest at full charge.
- **Field B:** the same sensors, but each estimator joins the discharge partway through (10–60% of the way), as after a reset: the network with its state cleared, the others starting from the open-circuit-voltage curve at a voltage measured under load.

## 5. Results

`train` and `test` take a random seed (`NN_SEED`, see [`../README.md`](../README.md)). The results shown are the seed-1 model, tested with seed 1 (which draws the field conditions); [appendix B](#appendix-b-program-output) has their output. Every model was also trained with seeds 2–5, and the ranges are given.

### 5.1 The lab: exact measurements

State-of-charge error on the 23 test cycles, every second of each:

| | RMSE | Worst at the end of a cycle |
|---|---|---|
| Network | **1.00%** (0.98–1.21% over seeds 1–5) | 2.3% |
| Extended Kalman filter | 1.94% | 4.5% |
| Open-circuit voltage | 17.8% | 9.9% |
| Coulomb counting | 0.06%: the label itself (the 0.06% is the averaging to 1 Hz) | 0.2% |

Under load, the voltage alone is no guide: read through the open-circuit-voltage curve, it's off by a sixth of the charge on average. The Kalman filter's circuit captures most of what the load does to it, and the network more.

### 5.2 A real current sensor

| | Field A RMSE | Worst at the end of a cycle |
|---|---|---|
| Network | **1.01%** (0.99–1.21% over seeds 1–5) | **2.3%** (2.3–4.5%) |
| Extended Kalman filter | 2.00% | 5.2% |
| Coulomb counting | 1.79% | 7.3% |
| Open-circuit voltage | 17.8% | 9.9% |

The network's error barely moved: it doesn't integrate the current, so an offset in it doesn't accumulate. Coulomb counting's grows through each discharge, to 7.3% by the end of the worst. The Kalman filter, tuned on the validation cycles, chose to trust its count over its circuit, and inherited part of the count's drift along with its circuit's error.

<p align="center">
  <img src="figures/temperature.svg" alt="Grouped bars of field A state-of-charge RMSE at each temperature for the network, the extended Kalman filter and coulomb counting. The network's error is 0.85 to 1.37 percent at seed 1, with whiskers for seeds 1 to 5 from 0.72 to 1.75 percent. The Kalman filter's is 3.98 percent at minus 20 degrees, falling to 0.95 percent at 40. Coulomb counting's is 0.93 to 2.42 percent. Hollow diamonds mark the network trained without that temperature: 2.50 percent at minus 20, 1.15 at 10 and 2.86 at 40." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> Field A error at each temperature: UDDS, HWFET, LA92 and US06, 10 sensor draws each (25 °C has no HWFET). The network is the seed-1 model, with whiskers for seeds 1–5; diamonds, the seed-1 network trained without that temperature (section 5.5).</sub></p>

**By temperature** (figure 1), the Kalman filter's circuit is the problem in the cold: its error is 4.0% at −20 °C, where the fitted resistance R0 is almost six times what it is at 40 °C and its voltage takes minutes to settle, and 1.0% at 40 °C, where it ties the network. Coulomb counting does best at −20 °C (0.93%), which is no credit to it: the cell only discharges half way there, in half the time, so the count has half as long to drift. At −20 °C it beats the network (1.37–1.75% over the seeds), the one condition where it does.

### 5.3 After a reset

Joining each discharge 10–60% of the way through, with no memory:

| | Field B RMSE | Worst at the end | Back within 3% for good: median | slowest | never |
|---|---|---|---|---|---|
| Network | **1.02%** (1.02–1.35%) | **2.3%** | **11 s** (8–122 s) | 2.5 h | **0 of 230 runs** (0–20) |
| Extended Kalman filter | 4.69% | 29% | 13 min | 1.6 h | 91 of 230 |
| Coulomb counting | 18.5% | 71% | 0 s | 1.9 h | 209 of 230 |
| Open-circuit voltage | 16.6% | 9.9% | 52 min | 3.4 h | 130 of 230 |

The median and slowest are of the runs that got there. "For good" counts from the last second the error was above 3%, so a single excursion late in a discharge makes a run slow. Coulomb counting's 21 are mostly runs that started close enough by luck.

Coulomb counting carries its wrong start to the end: the voltage under load said one thing, and nothing ever corrects it. The Kalman filter does correct it, but slowly, because the same noise levels that make it trust its count in normal running make it slow to believe the voltage. The network has no count to be wrong, and reads where the cell is within seconds.

<p align="center">
  <img src="figures/trace.svg" alt="Two panels of state-of-charge error over the 0 degree UDDS discharge, about 3.9 hours. Top, from full charge with a current sensor error: coulomb counting drifts steadily up to 4.4 percent; the Kalman filter stays about 1 percent below the truth; the network wanders within about 3 percent and ends at 0.8. Bottom, joining two hours in: coulomb counting starts 5.3 percent low and stays there; the Kalman filter starts 5 percent low and recovers to about 2.5 to 3 percent low; the network starts 7 percent high and is within 2 percent within seconds, ending at 0.8 percent." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> One test cycle, the 0 °C UDDS discharge, with the first sensor draw of field A (top) and field B (bottom, joining two hours in): each estimator's error, second by second.</sub></p>

### 5.4 What backpropagating through time is worth

The same network and training, seed 1, backpropagating different spans of time (`./train --depth N`):

| Backpropagated through | Lab RMSE | Field A | Field B | Field B, median time back within 3% |
|---|---|---|---|---|
| 1 second (the library's default) | 6.54% | 6.54% | 7.60% | 29 min, and never on 162 of 230 runs |
| 16 seconds | 2.22% | 2.21% | 2.26% | 6.4 min, and never on 45 |
| **64 seconds** | **1.00%** | **1.01%** | **1.02%** | **11 s**, and never on 0 |

In [fall detection](../fall_detection/README.md) the evidence of a fall was strong and local, and backpropagating further back didn't help. Here it's everything. The state of charge can't be read from one second's voltage; it has to be inferred from how the voltage has been responding to the current over the last minutes, and a network trained one second back is never taught to keep that history. Its GRU state still carries something forward, by accident, and the result is worse than the Kalman filter.

### 5.5 Temperatures it wasn't trained on

The seed-1 network trained without one temperature's cycles (`./train --without T`), and tested at that temperature, field A:

| Left out | Trained on all six | Trained without it | Extended Kalman filter | Coulomb counting |
|---|---|---|---|---|
| 10 °C (between trained temperatures) | 0.90% | **1.15%** | 1.25% | 1.77% |
| −20 °C (colder than any trained) | 1.37% | 2.50% | 3.98% | 0.93% |
| 40 °C (hotter than any trained) | 0.95% | 2.86% | 0.95% | 1.85% |

Between temperatures it has seen, the network carries over: at 10 °C it lost a quarter of a point and still beat both alternatives. Beyond them it doesn't: at 40 °C, three times its error. The Kalman filter's circuit was fitted at every temperature, including the one left out, so this is not an even comparison at the extremes; it shows that the network should be trained across the whole range the cell will see.

## 6. Running on the device

`soc_estimator.[ch]` and `../../nn.[ch]` are the firmware; `train.c` and `test.c` call the same functions on the desktop. `make stm32` compiles them for the Cortex-M33 (`-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os`):

```
   text	   data	    bss	    dec	    hex	filename
  38301	      0	      0	  38301	   959d	stm32/nn.o
    272	      0	      0	    272	    110	stm32/soc_estimator.o
  38573	      0	      0	  38573	   96ad	(TOTALS)
```

**Model.** The trained model goes to flash in float (`../../export model.txt model.inplace --inplace`, 16,068 bytes).

**Measured on the board.** On an STM32U585 at 160 MHz (the STEVAL-STWINBX1), with the seed-1 model, replaying the 25 °C UDDS test cycle (4.4 hours, 15,966 seconds) from flash:

| | One second's estimate | Heap |
|---|---|---|
| Weights copied to RAM (`nn_load_model_inplace_copy()`), `-Ofast` | **181 µs** | 32 KB |
| Weights read from flash (`nn_load_model_inplace()`), `-Ofast` | 255 µs | **1.7 KB** |
| Weights copied to RAM, `-Os` | 226 µs | 32 KB |

Either way, about 0.02% of each second. Every estimate was within 5·10⁻⁷ of the desktop's, and the RMSE over the cycle the same, 0.906%. A battery-management chip short of RAM can leave the weights in flash and give up a quarter of a millisecond, a second, that it has plenty of.

**Firmware loop.** On the device, the estimator becomes:

```c
static soc_estimator_t estimator;
nn_t *nn = nn_load_model_inplace(model_inplace, model_inplace_len); // weights stay in flash
soc_estimator_init(&estimator, nn);
for (;;) {
  wait_for_next_second();
  const float soc = soc_estimator_step(&estimator, read_cell_voltage(), read_cell_current(), read_cell_temperature());
  report_state_of_charge(soc);
}
```

The GRU's state is 32 floats. A firmware that saves them across a sleep, with the cell at rest, resumes where it left off; one that doesn't recovers within seconds of the next load, as field B measures.

## 7. Limitations

- **One cell, and a new one.** Every recording is the same new cell. Cells of the same type differ slightly, and every cell loses capacity as it ages; the network has never seen either, and its state of charge is relative to the nominal 3 Ah. Tracking capacity fade is a separate, harder problem, and this data can't test it.
- **Discharges from full.** Every recording starts at full charge and ends at 95% of the capacity at that temperature. Charging, long rests and partial charges are what a real cell sees between drives, and none of it is in training or test. Field B starts partway through a discharge, not from a partial charge.
- **The chamber sets the temperature.** The cell's temperature is mostly the chamber's, and steady through each cycle. A cell in a pack warms by several degrees as it works, and is cooled unevenly.
- **The sensors are modelled, not measured.** Field A's offset and gain errors are drawn from assumed ranges, the same for every estimator, and the voltage and temperature are the cycler's exact ones. A worse current sensor helps the network relative to coulomb counting; a noisy voltage would cost it, and wasn't tested.
- **The Kalman filter is a standard one, not the best one.** A one-RC circuit, fitted by least squares, with its noise tuned on a grid. Two RC branches, a hysteresis term and online parameter estimation are the usual refinements, each more of the modelling the network does without.

## Appendix A. Build and run

The data is the *LG 18650HG2 Li-ion Battery Data* [1] on Mendeley Data (doi:10.17632/cp3473x7xv.3, CC BY 4.0, 820 MB). Mendeley serves it to a browser: open the dataset's page, choose **Download All**, and extract it. The programs take the extracted folder, or its `LG_HG2_Original_Dataset_McMasterUniversity_Jan_2020` folder; linking it as `data` here lets `make check-examples` find it:

```
cd examples/battery_state_of_charge
ln -s "/path/to/LG 18650HG2 Li-ion Battery Data and Example Deep Neural Network xEV SOC Estimator Script" data
make
```

| Command | What it does |
|---|---|
| `./train data model.txt` | trains the estimator on the training cycles — about 20 minutes |
| `./train --depth 16 data model.txt` | the same, backpropagating 16 seconds (section 5.4) |
| `./train --without 10 data model.txt` | the same, without one temperature's cycles (section 5.5) |
| `./test model.txt data` | every estimator on the test cycles, in the lab and in the field — about 10 seconds |
| `./test --offset 100 --gain 2 model.txt data` | the same, with a worse current sensor (±100 mA, ±2%) |
| `./test --trace trace.csv model.txt data` | also writes every estimate of the first draw of each test cycle |
| `make stm32 ARM_CC=/path/to/arm-none-eabi-gcc` | cross-compiles the on-device code for the STM32U585 and reports its size |

The figures in this document are generated by `tools/docs/battery_state_of_charge.py`. Figure 2 needs the dataset and a trained model: `--trace <data-dir> model.txt`.

## Appendix B. Program output

`NN_SEED=1 ./train data model.txt`:
```
Random seed: 1 (NN_SEED=1 repeats it)
Left out HWFET at 25 degC: 0.00 Ah discharged, cell at 23.8 degC.
Left out Mixed4 at 40 degC: 0.19 Ah discharged, cell at 23.2 degC.
Left out Mixed5 at 40 degC: 0.19 Ah discharged, cell at 24.2 degC.
Left out Mixed6 at 40 degC: 0.19 Ah discharged, cell at 24.2 degC.
Left out Mixed7 at 40 degC: 0.19 Ah discharged, cell at 23.8 degC.
Left out Mixed8 at 40 degC: 0.19 Ah discharged, cell at 23.6 degC.
Training on 35 drive cycles (62.8 hours), validating on 11.6 hours.
Creating new model.
epoch, train RMSE, validation RMSE, learning rate
1, 8.029%, 6.363%, 0.0003
2, 3.226%, 8.699%, 0.0003
3, 2.707%, 5.771%, 0.0003
4, 2.469%, 2.700%, 0.0003
5, 2.170%, 3.615%, 0.0003
6, 1.846%, 2.252%, 0.0003
7, 1.815%, 3.526%, 0.0003
8, 1.731%, 1.760%, 0.0003
9, 1.438%, 1.798%, 0.0003
10, 1.510%, 2.257%, 0.0003
11, 1.526%, 1.462%, 0.0003
12, 1.501%, 1.521%, 0.0003
13, 1.453%, 1.866%, 0.0003
14, 1.498%, 3.827%, 0.0003
15, 1.170%, 1.742%, 0.00015
16, 1.214%, 1.357%, 0.00015
17, 1.141%, 1.640%, 0.00015
18, 1.104%, 1.732%, 0.00015
19, 1.119%, 2.223%, 0.00015
20, 1.058%, 1.410%, 7.5e-05
21, 1.045%, 1.215%, 7.5e-05
22, 1.034%, 1.047%, 7.5e-05
23, 0.966%, 1.093%, 7.5e-05
24, 1.021%, 1.409%, 7.5e-05
25, 0.967%, 1.439%, 7.5e-05
26, 0.901%, 1.021%, 3.75e-05
27, 0.901%, 1.062%, 3.75e-05
28, 0.950%, 1.093%, 3.75e-05
29, 0.919%, 1.104%, 3.75e-05
30, 0.871%, 1.031%, 1.875e-05
31, 0.878%, 0.986%, 1.875e-05
32, 0.864%, 0.943%, 1.875e-05
33, 0.862%, 0.988%, 1.875e-05
34, 0.842%, 0.975%, 1.875e-05
35, 0.777%, 1.007%, 1.875e-05
36, 0.818%, 0.907%, 9.375e-06
37, 0.802%, 0.957%, 9.375e-06
38, 0.813%, 0.913%, 9.375e-06
39, 0.824%, 0.933%, 9.375e-06
Final (last epoch) train RMSE: 0.824%, validation RMSE: 0.933%
Best validation RMSE (the model saved to disk): 0.907%
Training epochs: 39
```

`NN_SEED=1 ./test model.txt data`:
```
Random seed: 1 (NN_SEED=1 repeats it)
Left out HWFET at 25 degC: 0.00 Ah discharged, cell at 23.8 degC.
Left out Mixed4 at 40 degC: 0.19 Ah discharged, cell at 23.2 degC.
Left out Mixed5 at 40 degC: 0.19 Ah discharged, cell at 24.2 degC.
Left out Mixed6 at 40 degC: 0.19 Ah discharged, cell at 24.2 degC.
Left out Mixed7 at 40 degC: 0.19 Ah discharged, cell at 23.8 degC.
Left out Mixed8 at 40 degC: 0.19 Ah discharged, cell at 23.6 degC.
Equivalent circuit, fitted to the training cycles:
  -20 degC: R0 116.7 mohm, R1 154.0 mohm, tau 750 s
  -10 degC: R0  61.7 mohm, R1 101.1 mohm, tau 150 s
    0 degC: R0  41.7 mohm, R1  71.7 mohm, tau 150 s
   10 degC: R0  32.2 mohm, R1  61.6 mohm, tau 500 s
   25 degC: R0  23.5 mohm, R1  67.0 mohm, tau 2000 s
   40 degC: R0  20.2 mohm, R1  53.7 mohm, tau 2000 s
Field current sensor: offset within +-50 mA, gain within +-1.0%, 10 draws per cycle.
EKF noise, chosen on the validation cycles: lab q 1e-12 r 1e-01, field A q 1e-12 r 1e-01, field B q 1e-12 r 1e-02.

State-of-charge error on the test cycles (UDDS, HWFET, LA92, US06 at each temperature):
RMSE over every second, and the worst error at the end of a cycle.
            lab                    field A                field B              
network      1.00%, end  2.28%      1.01%, end  2.31%      1.02%, end  2.33%   
EKF          1.94%, end  4.52%      2.00%, end  5.15%      4.69%, end 28.74%   
coulomb      0.06%, end  0.24%      1.79%, end  7.28%     18.51%, end 71.34%   
OCV         17.76%, end  9.87%     17.76%, end  9.87%     16.62%, end  9.87%   

Field B, time from joining until within 3% for the rest of the cycle:
  network  median    11 s, slowest  9079 s; never on 0 of 230 runs
  EKF      median   767 s, slowest  5841 s; never on 91 of 230 runs
  coulomb  median     0 s, slowest  6943 s; never on 209 of 230 runs
  OCV      median  3096 s, slowest 12166 s; never on 130 of 230 runs

By temperature, field A RMSE (network / EKF / coulomb):
  -20 degC:  1.37%  3.98%  0.93%
  -10 degC:  1.14%  2.62%  1.69%
    0 degC:  0.85%  1.73%  1.47%
   10 degC:  0.90%  1.25%  1.77%
   25 degC:  0.91%  1.07%  2.42%
   40 degC:  0.95%  0.95%  1.85%
```

## References

1. P. Kollmeyer, C. Vidal, M. Naguib and M. Skells, "LG 18650HG2 Li-ion Battery Data and Example Deep Neural Network xEV SOC Estimator Script," Mendeley Data, V3, 2020. doi:10.17632/cp3473x7xv.3
2. C. Vidal et al., "Robust xEV Battery State-of-Charge Estimator Design using Deep Neural Networks," SAE WCX, 2020.
3. C. Vidal et al., "Li-ion Battery State of Charge Estimation Using Long Short-Term Memory Recurrent Neural Network with Transfer Learning," IEEE Transportation Electrification Conference and Expo (ITEC), 2019.
4. G. L. Plett, "Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs: Part 3. State and parameter estimation," Journal of Power Sources, vol. 134, no. 2, pp. 277–292, 2004.
