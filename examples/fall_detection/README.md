<p align="center">
  <img src="figures/banner.svg" alt="Fall Detection: watching a live accelerometer stream for the free-fall, impact and stillness of a fall, with three recurrent layers." width="100%">
</p>

> **Abstract.** A fall-detection pendant watches its wearer's movement continuously and has to tell a real fall from everything else a body does. This example classifies a live 3-axis accelerometer stream one sample at a time with a small recurrent network, and runs it on a real microcontroller: ST's STWIN.box, an STM32U585 with an ISM330DHCX accelerometer, where one prediction takes 97 µs and the model is 5.2 KB. It starts on synthetic data, where a plain RNN, a GRU and an LSTM all detect every fall with no false alarms. Tested on 3,302 real recordings of 17 people performing 20 kinds of fall and 16 everyday activities, those same models fail: they catch 96.6-99.0% of falls but alert on 54-87% of everyday activities, every time someone sits or lies down. The synthetic data was too easy. Trained on the real recordings instead, and always tested on a person the model has never seen, the LSTM detects 89.6-92.5% of falls about half a second after the impact, and alerts on 6.2-7.9% of everyday activities — mostly getting into and out of bed, jogging and stumbling. That model is the one that runs on the board.

| | |
|---|---|
| **Task** | Continuous classification of a 3-axis accelerometer stream, one sample at a time: everyday activity, or a fall |
| **Data** | Real: the chest sensor of the UCI "Simulated Falls and Daily Living Activities" dataset (17 people, 3,302 recordings at 25 Hz). Synthetic: `fall_data.[ch]`, to introduce the method |
| **Model** | One recurrent layer of 16 units (GRU or LSTM; a plain RNN is enough on synthetic data, not on real recordings) → sigmoid; 977 / 1,297 parameters |
| **Hardware** | STEVAL-STWINBX1 (STWIN.box): STM32U585 Cortex-M33 at 160 MHz, ISM330DHCX accelerometer, resampled to 25 Hz. 97 µs and 5.2 KB of flash per prediction; 0.24% of the processor's time |
| **Result** | On people it never saw: 89.6-92.5% of falls detected, 6.2-7.9% of everyday activities alerted (LSTM, three training seeds) |

## 1. The problem

Fall-detection pendants and smartwatch fall alerts protect older and at-risk people who live alone. The device is always on, always watching a live accelerometer stream, and has to decide — continuously, on a battery-powered microcontroller — whether what just happened was a genuine fall worth raising an alarm for.

"Genuine" is the hard part. A fall isn't one instant; it's a pattern over time: the body drops, hits the ground, and ends up somewhere it wasn't before, often lying down. But sitting down hard, flopping onto a bed, jogging and stumbling all produce some of the same jolts and dips, and lying down on purpose ends in the same place. A detector that alarms on those gets switched off. That is a job for a network with memory, a recurrent layer, which carries a hidden state from one sample to the next, and for data that contains the hard cases.

## 2. The device

<p align="center">
  <img src="figures/device.svg" alt="A person wearing a pendant on a lanyard: standing during everyday activity with acceleration steady near 1 g, falling with a free fall and an impact, then lying on the floor while the pendant raises an alert. An inset shows the pendant's contents: a 3-axis accelerometer, a microcontroller running a 16-unit recurrent network, a battery and a radio." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> A fall-detection pendant. The accelerometer feeds the network one sample at a time; only an alert ever leaves the device. Schematic, not to scale.</sub></p>

The firmware in [`stwinbx1/`](stwinbx1) runs on ST's [STEVAL-STWINBX1](https://www.st.com/en/evaluation-tools/steval-stwinbx1.html) (STWIN.box), a sensor development kit: an STM32U585 Cortex-M33 microcontroller with 2 MB of flash and 786 KB of RAM, and an ISM330DHCX accelerometer and gyroscope, among other sensors. It reads the accelerometer at about 28 samples a second, resamples them to the 25 a second the network learned from, and makes one `nn_predict()` call per resampled sample (section 7).

## 3. The data

### 3.1 Synthetic

`fall_data.[ch]` synthesizes sequences of 150 timesteps of a 3-axis accelerometer, in g, on the fly:

- **Normal activity:** gentle, noisy motion with the magnitude of acceleration near 1 g (gravity) throughout, the device upright. Every timestep is labeled 0.
- **Fall:** the same, with one fall spliced in at a random onset: 5-8 timesteps of near-weightlessness (magnitude collapsing toward 0 g), a 1-2 timestep impact spike, then stillness for the rest of the sequence at a random new orientation. Labels are 0 before the onset and 1 from the onset to the end.

<p align="center">
  <img src="figures/stream.svg" alt="Two line charts of x, y and z acceleration and their magnitude over 150 timesteps. Normal activity: magnitude steady near 1 g. Fall: magnitude near 1 g until timestep 115, then near 0 g for several timesteps of free fall, a spike near 4 g at impact, then steady near 1 g with the axes at new constant values. The fall portion is shaded as labeled 1." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> One normal and one fall sequence from <code>fall_data.c</code>. The shaded span is labeled as a fall. After the impact, the magnitude returns to 1 g; what gives the fall away is the history: the free fall before it, and the axes holding still at a new orientation after.</sub></p>

### 3.2 Real recordings

The UCI "Simulated Falls and Daily Living Activities" dataset [3] is a set of recordings of 17 volunteers, 10 men and 7 women, each wearing six Xsens motion sensors. Each performed about five repetitions of 20 kinds of deliberate, simulated fall (forward, backward and sideways; onto the knees; recovering or not; rolling out of bed; fainting, and sliding down a wall) and 16 everyday activities chosen to be hard to tell from them (jogging, stumbling, tripping, sitting down hard on a chair, sofa or bed, lying down on a bed and getting up again, squatting, bending to pick something up). This example uses the chest sensor's accelerometer, the nearest of the six to a pendant: 3,302 recordings at 25 Hz, about 19 seconds each, 17.5 hours in all. `prepare_uci.py` converts them (appendix A).

<p align="center">
  <img src="figures/real.svg" alt="Three charts of the magnitude of acceleration. A synthetic fall: steady at 1 g, a drop to exactly 0 g for a few timesteps, a spike to almost 4 g, then 1 g again. A real forward fall from the dataset: steady at 1 g, then a few seconds of swings between 0.41 and 2.6 g, then 1 g. Real jogging: swings between 0.24 and 2.8 g twice a second." width="900">
</p>
<p align="center"><sub><b>Figure 3.</b> The synthetic fall beside a real one and a real jog (dataset volunteer 101, chest sensor). A real fall isn't free fall: the chest never got below 0.41 g, and jogging went lower, and higher, twice a second.</sub></p>

Figure 3 shows the problem with the synthetic data. Its free fall drops to 0 g, a level its normal activity never comes near, so any model that notices the magnitude collapsing catches every fall. Across the dataset's falls, the median lowest reading is 0.26-0.55 g depending on the kind of fall, while jogging reaches 0.17 g and a stumble 0.35 g, and their peaks overlap too.

## 4. Method: three recurrent layers, on synthetic data

### 4.1 Three recurrent layers

The library has three recurrent layer types, and the example trains each on the identical task, with one training program apiece and a shared `test.c`. All three read one accelerometer sample per call, carry their state to the next call, and output a fall probability every timestep; `nn_reset_state()` clears the state between independent sequences.

<p align="center">
  <img src="figures/architecture_rnn.svg" alt="RNN architecture: input of 3 accelerometer axes into a 16-unit tanh RNN layer with a recurrent self-loop carrying hidden state h, into a single sigmoid output for fall probability." width="760">
</p>
<p align="center"><sub><b>Figure 4.</b> RNN (<code>train_rnn.c</code>): one hidden state, passed through tanh at every step.</sub></p>

<p align="center">
  <img src="figures/architecture_gru.svg" alt="GRU architecture: input of 3 accelerometer axes into a 16-unit GRU layer with a recurrent self-loop carrying hidden state h, gated by reset and update gates, into a single sigmoid output." width="760">
</p>
<p align="center"><sub><b>Figure 5.</b> GRU (<code>train_gru.c</code>): one hidden state, with reset and update gates deciding how much of it to keep at each step.</sub></p>

<p align="center">
  <img src="figures/architecture_lstm.svg" alt="LSTM architecture: input of 3 accelerometer axes into a 16-unit LSTM layer with two recurrent loops, cell state c gated by forget and input gates, and hidden state h, into a single sigmoid output." width="760">
</p>
<p align="center"><sub><b>Figure 6.</b> LSTM (<code>train_lstm.c</code>): a hidden state plus a separately gated cell state, built to hold a signal over long gaps.</sub></p>

| | RNN | GRU | LSTM |
|---|---|---|---|
| Recurrent layer | 16 units, tanh | 16 units; reset and update gates | 16 units; input, forget and output gates |
| Persistent state | `h` | `h` | `h` and cell state `c` |
| Parameters | 337 | 977 | 1,297 |
| Optimizer | Adam, learning rate 0.005 | SGD, learning rate 0.05 | SGD, learning rate 0.05 |

Each layer is followed by one sigmoid output. A GRU has about three times an RNN's parameters, and an LSTM about four, because each gate has its own weights for every hidden unit (see `LAYER_TYPE_GRU` and `LAYER_TYPE_LSTM` in `nn.h`).

### 4.2 Training and testing

All three train with `nn_train()` once per timestep, against that timestep's own label, on 100 freshly synthesized sequences per epoch. After each epoch they score a fixed validation set of 200 sequences, 100 normal and 100 with a fall, the same way `test.c` does, and keep the epoch with the **fewest detection mistakes** — missed falls plus false alarms — using mean error only to break ties. Training stops after 10 epochs without a better one.

Selecting on detection mistakes rather than on mean error is the safer rule. A brief spike above 0.5 during normal activity costs a single timestep's worth of error but is a whole false alarm, so the epoch with the lowest error can be one that false-alarms. With a validation set this size it rarely comes up. Replaying both rules over the same training runs (seeds 1-60 per architecture), they chose the same epoch in 179 of 180. In the other, a GRU, the lowest-error epoch made one validation mistake, and on ten extra test sets (1,000 sequences) it missed 7 falls and false-alarmed 3 times; the epoch selecting on mistakes chose was perfect on all of them. `test.c` then evaluates a saved model on 100 new sequences, 50 normal and 50 with a fall, and reports:

- **per-timestep accuracy** over all 15,000 timesteps;
- **recall:** falls whose first detection (output at or above 0.5) came at or after the onset — a trigger before the onset counts as a miss;
- **false alarms:** normal sequences in which the output ever reached 0.5;
- **detection latency:** timesteps from the onset to the first detection, averaged over detected falls.

## 5. Results on synthetic data

On synthetic data, each architecture was trained and tested twenty times, with seeds 1-20 (`NN_SEED=<seed>` for both the training program and `test`; see [`../README.md`](../README.md)).

<p align="center">
  <img src="figures/runs.svg" alt="Dot plots of twenty runs per architecture. Training epochs before early stopping, on a log scale: RNN median 67 with three runs at the 500-epoch cap, GRU median 118.5 with one at the cap, LSTM median 53. Per-timestep test accuracy: RNN and GRU median 100 percent with lows of 99.3 and 99.7, LSTM median 99.97 percent with several runs between 98.6 and 99.3." width="900">
</p>
<p align="center"><sub><b>Figure 7.</b> Twenty training runs per architecture, each tested on 100 fresh sequences. Each dot is one run; the bar is the median. Every run of every architecture detected all 50 falls with no false alarms, so detection isn't plotted.</sub></p>

| | RNN | GRU | LSTM |
|---|---|---|---|
| Runs with every fall detected and no false alarms | 20 of 20 | 20 of 20 | 20 of 20 |
| Per-timestep accuracy, median (range) | 100.00% (99.31-100%) | 100.00% (99.69-100%) | 99.97% (98.65-100%) |
| Training epochs, median (range) | 67 (19-500) | 118.5 (40-500) | 53 (18-155) |
| Training time on a desktop, median (longest) | 0.5 s (3.6 s) | 1.8 s (7.3 s) | 1.0 s (3.0 s) |
| Mean detection latency | 0 timesteps | 0 timesteps | 0 timesteps |

**All three detect falls reliably.** Every saved model, in all 60 runs, caught all 50 test falls and raised no false alarms, and did the same on ten more test sets each (seeds 1001-1010, 1,000 more sequences). The free fall is unlike anything in normal activity, and every model flagged it at once: the mean time from onset to the first detection was 0.0 timesteps in every run, to the one decimal `test` prints.

**The plain RNN is enough for this task, and trains fastest** (median 0.5 seconds; its epochs are the cheapest, though it takes more of them than the LSTM). Its hidden state is pushed through tanh at every step, but the evidence it needs — the free fall, the impact, and a magnitude that settles at 1 g with the axes at new values — is strong enough to hold. In three runs its validation error kept creeping down at zero mistakes until the 500-epoch cap; it costs a few seconds. Its learning rate matters. Early in training its validation mistakes swing between 0 and 200 from one epoch to the next, and at Adam's 0.01, where it trained in half the epochs, early stopping now and then kept a lucky early epoch: 10 of 200 seeds gave a model that missed a fall or false-alarmed somewhere in 1,100 test sequences, though it made no mistakes on validation. At 0.005, 1 of 200 did. Longer patience or a minimum number of epochs didn't fix it.

**The GRU is the most accurate timestep by timestep** — 100.00% in 19 of 20 runs, against 17 for the RNN and 7 for the LSTM — but takes the longest to train, a median of 118.5 epochs with plain SGD, and one run reached the 500-epoch cap. **The LSTM** trains in the fewest epochs, a median of 53, and is the least exact timestep by timestep (median 99.97%, low 98.65%), without missing any detection. Per-timestep accuracy is the least important of these numbers: recall and false alarms are what a wearer would notice, and those are perfect for all three. Every run of all three trained in under 8 seconds on a desktop.

**Backpropagating through more timesteps doesn't help here.** All three train with the library's default of one timestep (`nn_set_bptt_depth()` in `nn.h`). Four runs each at a depth of 20 timesteps, and at the full 150 with one update per sequence (exact backpropagation through time), again caught every fall with no false alarms. Per-timestep accuracy moved by fractions of a point, mostly downward at depth 150, and at depth 20 most runs trained to the 500-epoch cap. In a trial RNN run through all 150 timesteps with an update every sample, training was unstable: validation error swung between zero mistakes and 200 from one epoch to the next. The evidence of a fall is strong and local, so there is little for a longer gradient to teach.

## 6. Results on real falls

### 6.1 The synthetic-data models

`replay` streams each real recording, with its axes turned so that standing upright reads +1 g on z as in the synthetic data, through a trained model sample by sample, and counts an alert as the firmware does: an output at or above 0.5 for 13 samples in a row, about half a second. The three seed-1 models from section 5 catch 96.6-99.0% of the real falls (RNN 99.0%, GRU 98.4%, LSTM 96.6%), and alert on 54-87% of the everyday activities (RNN 86.7%, GRU 55.1%, LSTM 54.2%). Every recording of sitting down on a chair, sofa or bed, lying down, getting up, and squatting raised an alert (figure 8): in the synthetic data, only a fall ever left the device at a new angle. A pendant like that would be switched off within a day.

### 6.2 Trained on real recordings

`crossval` trains on the real recordings instead, and tests each person with a model that never saw them: for each of the 17 volunteers, a model is trained on the other 16 (two of them held out to choose the epoch, as in section 4.2), then all of the left-out person's recordings are shuffled and streamed through it back to back, as a pendant would see them, with the network's state reset only after an alert, as it would be once the alert had been handled. The rest of the method:

- **Calibration.** Each person's recordings are turned so that their standing posture reads +1 g on z, using the first second of their walking recordings, as the device does when it's put on: it asks the wearer to stand still for two seconds (section 7).
- **Labels.** A fall is labeled 0 before its impact (the recording's largest acceleration) and 1 from there on; everyday activities are 0 throughout. A fall counts as detected if its first alert comes no more than half a second before the impact; an everyday activity counts as a false alert if it alerts at all.
- **Augmentation.** Each training recording is turned by a random angle about the vertical (a pendant can face any way), tilted by up to 10°, and stretched in time by up to 10% either way (a sensor's real sample rate is never its nominal one, and the dataset's is 25 Hz, the board's 26).
- **Choosing the epoch** by the fewest mistakes on the two validation people, missed falls plus alerted activities, under the same half-second alert rule.

| Leave-one-person-out, seeds 1-3 | GRU (977 parameters) | LSTM (1,297 parameters) |
|---|---|---|
| Falls detected (of 1,826) | 92.9-93.6% | 89.6-92.5% |
| Everyday activities that raised an alert (of 1,476) | 5.1-9.1% | 6.2-7.9% |
| Alerts per hour of these everyday activities | 9.2-16.4 | 11.0-14.2 |
| Alert after the impact, median | 0.48 s | 0.48 s |

<p align="center">
  <img src="figures/activities.svg" alt="Two bar charts by activity, comparing an LSTM trained on synthetic data with one trained on real recordings. Everyday activities, the share that raised an alert: the synthetic-data model alerted on 100% of squatting, sitting down hard on a chair, sofa or bed, lying down and rising from a bed, and 75% of picking something up; the real-data model on 1-22%, highest for rising from a bed (21.5%), lying down on a bed (11.8%) and jogging (9.8%). Falls, the share detected: the synthetic-data model 100% of every kind but falling onto the knees (32%); the real-data model 81-99% of most kinds, 64% of rolling out of bed." width="900">
</p>
<p align="center"><sub><b>Figure 8.</b> Real recordings, by activity, LSTM, seed 1. Grey: the model trained on synthetic data (<code>replay</code>, each recording on its own). Blue: models trained on real recordings, each person scored by the model that never saw them (<code>crossval run</code>, a continuous stream).</sub></p>

**Trained on real data, the model is usable, and its mistakes are specific.** Most kinds of fall are caught 83-99% of the time. The misses concentrate in rolling out of bed (64%), which starts lying down, so it ends somewhere the wearer already was, and falling onto the knees (81%), which ends upright. The false alerts concentrate in getting into and out of bed (12% and 22%), which end and start where falls do, and in jogging, stumbling and sitting down hard on soft furniture (7.5-10%). Walking, bending and sitting on a chair rarely alert (1-4%).

**People differ.** For eleven of the 17 volunteers, their everyday activities raised 0-2 alerts out of 80-96; for five, 6-15; for one, 28 (seed-1 LSTM, appendix C). With 17 people, how far that spread reaches in a larger population is unknown.

**What the alerts per hour mean.** They're per hour of these activities, which were chosen to look like falls, back to back. A day of real life is mostly sitting, standing and walking, which alert far less often (1-4% of recordings), but this dataset can't say how often per real day; that needs long recordings of people going about their lives.

**The GRU caught slightly more falls.** In each of the three seeds, the GRU detected 1-4 points more falls than the LSTM, and it is the smaller model (977 parameters against 1,297). Their false alerts overlap (GRU 5.1-9.1%, LSTM 6.2-7.9%). The board runs the LSTM because, of the two models trained on all 17 people, it made far fewer mistakes on its two validation people (10, against the GRU's 28); with only two people to judge by, that choice is close, and `make MODEL=` puts either on the board.

**A plain RNN learns, but not well enough.** Trained and scored the same way (`crossval run uci_chest.txt rnn`, seed 1), it detects 61.5% of falls, and alerts on 28.7% of everyday activities, 51 an hour: a single tanh layer of 16 units, updated one timestep back, doesn't hold enough of a fall's history. The gates are what make the GRU and LSTM work here.

**Backpropagating further back made it worse.** All of the above trains each timestep's error one timestep back, the library's default. Taking it back 25 timesteps, a second of history (`nn_set_bptt_depth(nn, 25)`), needs gradient clipping (`nn_set_gradient_clip(nn, 1)`): without it, the GRU's gradient summed over 25 timesteps grew with its weights until one update sent them to infinity, within 120 recordings. With both, seed 1, scored the same way:

| Seed 1 | 1 timestep back: falls / everyday alerted | 25 timesteps back, clipped |
|---|---|---|
| RNN | 61.5% / 28.7% | 75.4% / 13.9% |
| GRU | 93.4% / 7.7% | 87.1% / 15.3% |
| LSTM | 91.7% / 6.5% | 84.7% / 15.7% |

Only the RNN improved, and it stays far behind. On the two validation people, all three had looked better with 25 timesteps (the LSTM made 3 mistakes instead of 10): two people weren't enough to judge by, which is why every comparison here is on all 17.

## 7. Running on the STWIN.box

[`stwinbx1/`](stwinbx1) is the firmware, built on the device benchmark's startup code, clock and console ([`tools/bench/device`](../../tools/bench/device/README.md)) and written against the registers directly, without ST's HAL. `make flash` builds it and flashes it through an STLINK-V3 on the board's STDC14 connector; `make monitor` prints its console (the STLINK's virtual serial port, 115200 baud). It does what `crossval` does, one sample at a time:

1. **Boot.** Loads the model straight from flash (`nn_load_model_inplace()`, no copy in RAM), runs a fixed test sequence through it and compares the result with the desktop's, and times it. If the results differ, it stops there with the orange LED on: a model that doesn't compute what it was trained to can't be trusted to detect anything.
2. **Calibration.** The wearer stands still and upright for two seconds, with the orange LED on. The average acceleration is "up": every later sample is rotated so that up reads +1 g on z. The same samples, timed by the cycle counter, give the sensor's real sample rate. Two seconds whose average isn't within 0.15 g of 1 g, or that moved (a spread over 0.05 g; lying still, the sensor's is under 0.01 g), are rejected, and after the orange LED blinks for a second, calibration starts again: "up" taken from them would turn every later sample wrongly for as long as the device is worn.
3. **Resampling.** From the measured rate to the dataset's 25 Hz, by linear interpolation between the sensor's samples either side, so the network sees movement at the speed it learned it.
4. **Monitoring** (green LED blinking). Each resampled sample goes through `nn_predict()`; an output at or above 0.5 for 13 samples in a row raises an alert, which is printed and lights the orange LED for 10 seconds, and the network's state is reset. Every resampled sample, and the network's output, is printed too, so the console log is also a 25 Hz recording.

The accelerometer is the ISM330DHCX, on an SPI bus it shares with three other sensors. Its pins and bus settings come from ST's board support package for the STWIN.box; the firmware drives the bus by toggling the pins, which at 26 samples a second costs nothing. It's set to 26 Hz, its nearest rate to the dataset's 25, and ±16 g, enough for any impact.

```
# switching to 160 MHz
# fall monitor: STEVAL-STWINBX1 (STM32U585), 160 MHz, instruction cache on
# model: 5240 bytes in flash, check ok (board 0.002557, desktop 0.002557), 15583 cycles per prediction (97.4 us)
# ISM330DHCX set to 26 Hz (its trim register says +5.2% off)
# calibrating: stand still and upright for 2 seconds
# measured 28.27 samples/s (+8.7%); resampling to 25
# up is (-0.088, -0.135, 1.041) g in the sensor's axes; monitoring
# t x y z p
0 -0.000 0.000 1.054 0.025
1 0.000 -0.000 1.053 0.010
2 -0.000 0.000 1.054 0.005
...
```

| On the STWIN.box | |
|---|---|
| Model | LSTM, 16 units, 1,297 parameters: 5,240 bytes in flash (inplace format, 32-bit floats) |
| One prediction | 15,583 cycles: 97 µs at 160 MHz |
| Processor time at 25 predictions a second | 0.24% |
| Firmware | 56 KB of flash, including the model and the library |
| Board's result for the test sequence | the same as the desktop's, to 6 decimal places |

**The sensor runs fast.** Set to 26 Hz, this board's ISM330DHCX delivers 28.3-28.4 samples a second, 9% fast; the firmware measures it while calibrating. That's timed against the microcontroller's clock, which agrees with the board's 16 MHz crystal to within 0.05% (`probe` run both ways). The sensor's trim register (`INTERNAL_FREQ_FINE`) accounts for only +5.2% of it. Fed to the network directly, 28.3 samples a second would be 13% more samples per second of motion than it learned from, beyond the training augmentation's ±10% time stretch, and the 13-sample alert hold would last 0.46 seconds instead of 0.52. So the firmware resamples to 25 Hz at the rate it measured; its console then runs at 25.05 lines a second against the computer's clock, the rest being the sensor's drift since it was timed. The rate drifts a little with temperature (28.28-28.36 samples a second over an afternoon), well within the ±10% stretch.

**Not yet tested worn.** The firmware runs and computes what the desktop does, but how well it detects falls on someone wearing the board, with this board's sensor rather than the dataset's, hasn't been measured. `stwinbx1/logger.py` records a session from the console with timestamps for that: the console log, labeled with what the wearer did, is a recording `replay` can score.

## 8. Limitations

- **One dataset of volunteers falling on purpose.** The falls are staged, deliberately, by healthy volunteers. Real falls, mostly by older people, are slower, less practiced, and happen in places with furniture, and the people who wear these devices move differently every day. The results here are a measure on this dataset, not a medical claim.
- **The everyday activities are the hard ones.** They were chosen to resemble falls, so the alert rate per hour overstates what a real day would produce, by an unknown factor.
- **Chest-worn.** The dataset's sensor was strapped to the chest; a pendant on a lanyard swings, and a watch on a wrist sees much more motion. Either would need recordings from that position.
- **No confirmation step.** Commercial devices typically give the wearer a few seconds to cancel an alert before calling for help, and some check whether the wearer gets up; that logic belongs in the application around the model, and would cut the false alerts from activities that end on one's feet.
- **The synthetic results measure the generator.** Section 5 is a fair comparison of the three layer types on one task, but a task much easier than the real one.

## Appendix A. Build and run

```
cd examples/fall_detection
make
```

| Command | What it does |
|---|---|
| `./train_rnn model_rnn.txt` | trains the RNN on freshly synthesized sequences (section 5) |
| `./train_gru model_gru.txt` | the same for the GRU |
| `./train_lstm model_lstm.txt` | the same for the LSTM |
| `./test model_rnn.txt` | tests any of the three on 50 normal and 50 fall sequences, synthesized |
| `python3 prepare_uci.py <dataset>/Tests uci_chest.txt` | converts the real recordings (below) into the file the next three read |
| `./replay model_lstm.txt uci_chest.txt` | streams every real recording through a model, by activity (section 6.1) |
| `./crossval run uci_chest.txt lstm` | for each person: trains a model without them, scores it on them (section 6.2; about 25 minutes for the LSTM, half that for the GRU) |
| `./crossval deploy uci_chest.txt lstm model_deploy.txt` | trains the model for the device, on everyone |
| `cd stwinbx1 && make flash` | builds the firmware with the model in `model_data.c`, and flashes the board (section 7) |
| `cd stwinbx1 && make MODEL=../model_deploy.txt flash` | the same with another model, converted into `model_data.c` by `embed_model` |

**The dataset** is "Simulated Falls and Daily Living Activities" in the UCI Machine Learning Repository, [https://archive.ics.uci.edu/dataset/455](https://archive.ics.uci.edu/dataset/455), 1.2 GB, with no registration. It's a zip of RAR archives: unzip it, extract `Tests.rar`, then each volunteer's archive inside `Tests/` (about 4 GB in all):
```
unzip simulated+falls+and+daily+living+activities+data+set.zip
unrar x Tests.rar && cd Tests && for f in *.rar; do unrar x "$f"; done
```
Each volunteer's folder also holds a `Bilgi.txt` with their name and contact details, which nothing here reads.

**The firmware** needs `arm-none-eabi-gcc`, [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html) and an STLINK-V3 on the board's STDC14 connector (CN4), as for the device benchmark. The board is powered from its own USB-C socket (or its battery), not from the STLINK, which carries the console. `make probe-flash` flashes `probe.elf` instead, which only prints the accelerometer's samples and their rate.

`NN_SEED` repeats a run exactly (see [`../README.md`](../README.md)). The figures in this document are generated by `tools/docs/fall_detection.py`; figure 3 needs the converted recordings, `--uci uci_chest.txt`.

## Appendix B. Program output: synthetic data

Each training program prints its random seed, then one example sequence of each kind before training (every third timestep, as acceleration magnitude and label). An excerpt of the fall sequence around its onset:

```
Sample FALL sequence (|accel| in g, every 3rd timestep):
  ...
  t= 45: |a|=1.00  label=0
  t= 48: |a|=1.07  label=0
  t= 51: |a|=0.04  label=1      <- free fall: magnitude collapses toward 0
  t= 54: |a|=0.03  label=1
  t= 57: |a|=0.03  label=1
  t= 60: |a|=0.99  label=1      <- the impact came between t=57 and t=60 (not sampled at this stride)
  t= 63: |a|=1.00  label=1      <- stillness: label stays 1 to the end of the window
  ...
```

`NN_SEED=2 ./train_rnn model_rnn.txt`, then `NN_SEED=2 ./test model_rnn.txt` (seed 2 of the twenty in figure 7), with the sample sequences cut:

```
Random seed: 2 (NN_SEED=2 repeats it)
...
train error, validation error, validation mistakes, learning rate
0.01326, 0.01995, 0, 0.00500
0.00905, 0.07267, 200, 0.00500
0.00254, 0.04440, 200, 0.00500
...
0.00305, 0.00576, 0, 0.00500
0.00000, 0.00304, 0, 0.00500
No validation improvement for 10 epochs (best: 0 mistakes, error 0.00000) -- stopping early.
Final (last epoch) train error: 0.000002, validation error: 0.003038
Best validation (the model saved to disk): 0 mistakes, error 0.000005
Training epochs: 32
Validation set, last epoch's weights (./test evaluates the saved model on fresh data):
Per-timestep accuracy: 29806/30000 = 99.35%
Falls detected: 100/100
False alarms (normal sequences that ever triggered): 0/100
Average detection latency (timesteps after true onset): 0.0
```
```
Random seed: 2 (NN_SEED=2 repeats it)
Test sequences: 50 normal, 50 fall (150 timesteps each, freshly synthesized)
Per-timestep accuracy: 15000/15000 = 100.00%
Falls detected (recall): 50/50 = 100.0%
False alarms (normal sequences that ever triggered): 0/50 = 0.0%
Average detection latency (timesteps after true onset): 0.0
```

The training program's summary scores its last epoch on the validation set; `test` evaluates the saved model on sequences it has never seen.

## Appendix C. Program output: real recordings

`NN_SEED=1 ./crossval run uci_chest.txt lstm`:
```
Random seed: 1 (NN_SEED=1 repeats it)
Subject 101 (1 of 17): training without them... falls detected 93/100, daily activities alerted 2/96
Subject 102 (2 of 17): training without them... falls detected 95/100, daily activities alerted 1/80
Subject 103 (3 of 17): training without them... falls detected 95/100, daily activities alerted 1/80
Subject 104 (4 of 17): training without them... falls detected 100/100, daily activities alerted 1/80
Subject 105 (5 of 17): training without them... falls detected 91/100, daily activities alerted 0/80
Subject 106 (6 of 17): training without them... falls detected 89/100, daily activities alerted 2/80
Subject 107 (7 of 17): training without them... falls detected 106/117, daily activities alerted 8/95
Subject 108 (8 of 17): training without them... falls detected 110/119, daily activities alerted 6/95
Subject 109 (9 of 17): training without them... falls detected 110/118, daily activities alerted 1/96
Subject 110 (10 of 17): training without them... falls detected 91/121, daily activities alerted 28/96
Subject 203 (11 of 17): training without them... falls detected 88/100, daily activities alerted 15/80
Subject 204 (12 of 17): training without them... falls detected 99/100, daily activities alerted 0/80
Subject 205 (13 of 17): training without them... falls detected 105/111, daily activities alerted 0/86
Subject 206 (14 of 17): training without them... falls detected 93/100, daily activities alerted 2/80
Subject 207 (15 of 17): training without them... falls detected 84/100, daily activities alerted 12/80
Subject 208 (16 of 17): training without them... falls detected 107/118, daily activities alerted 15/96
Subject 209 (17 of 17): training without them... falls detected 118/122, daily activities alerted 2/96

                                                recordings  alerted
Daily activities (should never alert):
     801 walking forward                                92     4.3%
     802 walking backward                               92     1.1%
     803 jogging                                        92     9.8%
     804 squatting down, standing up                    90     7.8%
     805 bending 90 degrees                             92     3.3%
     806 bending to pick up an object                   92     2.2%
     807 walking with a limp                            92     4.3%
     808 stumbling, recovering                          92     7.6%
     809 tripping, walking on                           92     5.4%
     810 coughing or sneezing                           93     4.3%
     811 sitting down hard on a chair                   93     1.1%
     812 sitting down hard on a sofa                    93     8.6%
     813 squatting as if to sit                         92     3.3%
     814 sitting down hard on a bed                     93     7.5%
     815 lying down on a bed                            93    11.8%
     816 rising from a bed                              93    21.5%
Falls (should alert):
     901 forward, onto the floor                        90    96.7%
     902 forward, arms out to protect                   92    93.5%
     903 forward, onto the knees                        91    81.3%
     904 forward, knees then lying                      91    92.3%
     905 forward, quick recovery                        91    83.5%
     906 forward, slow recovery                         90    92.2%
     907 forward, ending on the right side              92    93.5%
     908 forward, ending on the left side               91    90.1%
     909 backward, ending sitting                       91    98.9%
     910 backward, ending lying                         91    96.7%
     911 backward, ending on the right side             92    97.8%
     912 backward, ending on the left side              92    96.7%
     913 sideways to the right                          92    94.6%
     914 sideways to the right, recovering              91    90.1%
     915 sideways to the left                           91    97.8%
     916 sideways to the left, recovering               90    92.2%
     917 rolling out of bed                             92    64.1%
     918 off a podium                                   92    95.7%
     919 fainting                                       92    97.8%
     920 fainting, sliding down a wall                  92    88.0%

Falls detected: 1674/1826 = 91.7%
Daily activities that raised an alert: 96/1476 = 6.5% (11.7 an hour, over 8.2 hours of them)
Alert after the impact: median 0.48 s, 90th percentile 0.52 s
```

## References

1. S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, 1997.
2. K. Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation," *EMNLP*, 2014 (the GRU).
3. A. T. Özdemir and B. Barshan, "Detecting falls with wearable sensors using machine learning techniques," *Sensors* 14(6), 2014. Dataset: "Simulated Falls and Daily Living Activities," UCI Machine Learning Repository.
