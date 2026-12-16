<p align="center">
  <img src="figures/banner.svg" alt="Fall Detection: watching a live accelerometer stream for the free-fall, impact and stillness of a fall, with three recurrent layers." width="100%">
</p>

> **Abstract.** A fall-detection pendant watches its wearer's movement continuously and has to tell a real fall from everything else a body does. A fall is a pattern over time — a brief free fall, a sharp impact, then a long stillness at an unusual orientation — so this example classifies a live 3-axis accelerometer stream one sample at a time with a recurrent network, and labels every timestep rather than a whole window. It trains three recurrent layer types on identical synthetic data: a plain RNN, a GRU and an LSTM, with 337 to 1,297 parameters. Over twenty training runs each, all three detected every test fall with no false alarms, every time. The plain RNN trains fastest, the GRU is the most accurate timestep by timestep but the slowest to train, and the LSTM is between them in training time and the least exact timestep by timestep, by fractions of a point. The data is simulated, so these numbers measure the method, not a product.

| | |
|---|---|
| **Task** | Per-timestep classification of a 150-sample, 3-axis accelerometer stream: normal activity, or a fall from its onset on |
| **Data** | Synthetic, generated on the fly by `fall_data.[ch]`: daily-activity motion, with one fall spliced in at a random point in half the sequences |
| **Model** | One recurrent layer of 16 units (RNN, GRU or LSTM) → sigmoid; 337 / 977 / 1,297 parameters |
| **Hardware** | Any low-power microcontroller with a 3-axis accelerometer; the largest model is under 6 KB of float weights |
| **Result** | All three: 100% of falls detected and 0 false alarms in 20 of 20 runs each |

## 1. The problem

Fall-detection pendants and smartwatch fall alerts protect older and at-risk people who live alone. The device is always on, always watching a live accelerometer stream, and has to decide — continuously, on a battery-powered microcontroller — whether what just happened was a genuine fall worth raising an alarm for.

"Genuine" is the hard part. A fall isn't one instant; it's a *pattern over time*: a brief free-fall dip, then a sharp impact, then the person doesn't get up normally. Confirming a real fall, and not the device being set down hard on a table, means remembering the free-fall dip once the impact arrives, and then continuing to watch for unusual stillness for a long stretch afterward. That is a job for a network with memory: a recurrent layer, which carries a hidden state from one sample to the next.

## 2. The device

<p align="center">
  <img src="figures/device.svg" alt="A person wearing a pendant on a lanyard: standing during everyday activity with acceleration steady near 1 g, falling with a free fall and an impact, then lying on the floor while the pendant raises an alert. An inset shows the pendant's contents: a 3-axis accelerometer, a microcontroller running a 16-unit recurrent network, a battery and a radio." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> A fall-detection pendant. The accelerometer feeds the network one sample at a time; only an alert ever leaves the device. Schematic, not to scale.</sub></p>

The network is small enough for any microcontroller that can read an accelerometer: the largest of the three models, the LSTM, has 1,297 parameters (under 6 KB as 32-bit floats), and each sample costs one `nn_predict()` call.

## 3. The data

There's no dataset to download: `fall_data.[ch]` synthesizes every training, validation and test sequence on the fly, so nothing the model is tested on was ever seen in training. Each sequence is 150 timesteps of a 3-axis accelerometer, in g.

- **Normal activity:** gentle, noisy daily-activity motion, with the magnitude of acceleration near 1 g (gravity) throughout. Every timestep is labeled 0.
- **Fall:** the same, with one fall spliced in at a random onset: 5-8 timesteps of near-weightlessness (magnitude collapsing toward 0 g), a 1-2 timestep impact spike, then stillness for the rest of the sequence at a random new orientation — the body, and the device, have been turned over. Labels are 0 before the onset and 1 from the onset to the end, so an alert, once raised, stays raised.

<p align="center">
  <img src="figures/stream.svg" alt="Two line charts of x, y and z acceleration and their magnitude over 150 timesteps. Normal activity: magnitude steady near 1 g. Fall: magnitude near 1 g until timestep 115, then near 0 g for several timesteps of free fall, a spike near 4 g at impact, then steady near 1 g with the axes at new constant values. The fall portion is shaded as labeled 1." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> One normal and one fall sequence from <code>fall_data.c</code>. The shaded span is labeled as a fall. After the impact, the magnitude returns to 1 g; what gives the fall away is the history: the free fall before it, and the axes holding still at a new orientation after.</sub></p>

A single sample can't tell these apart: the magnitude after a fall is the same 1 g as before it. The network has to carry the free fall and the impact in its hidden state for the rest of the sequence.

## 4. Method

### 4.1 Three recurrent layers

The library has three recurrent layer types, and the example trains each on the identical task, with one training program apiece and a shared `test.c`. All three read one accelerometer sample per call, carry their state to the next call, and output a fall probability every timestep; `nn_reset_state()` clears the state between independent sequences.

<p align="center">
  <img src="figures/architecture_rnn.svg" alt="RNN architecture: input of 3 accelerometer axes into a 16-unit tanh RNN layer with a recurrent self-loop carrying hidden state h, into a single sigmoid output for fall probability." width="760">
</p>
<p align="center"><sub><b>Figure 3.</b> RNN (<code>train_rnn.c</code>): one hidden state, passed through tanh at every step.</sub></p>

<p align="center">
  <img src="figures/architecture_gru.svg" alt="GRU architecture: input of 3 accelerometer axes into a 16-unit GRU layer with a recurrent self-loop carrying hidden state h, gated by reset and update gates, into a single sigmoid output." width="760">
</p>
<p align="center"><sub><b>Figure 4.</b> GRU (<code>train_gru.c</code>): one hidden state, with reset and update gates deciding how much of it to keep at each step.</sub></p>

<p align="center">
  <img src="figures/architecture_lstm.svg" alt="LSTM architecture: input of 3 accelerometer axes into a 16-unit LSTM layer with two recurrent loops, cell state c gated by forget and input gates, and hidden state h, into a single sigmoid output." width="760">
</p>
<p align="center"><sub><b>Figure 5.</b> LSTM (<code>train_lstm.c</code>): a hidden state plus a separately gated cell state, built to hold a signal over long gaps.</sub></p>

| | RNN | GRU | LSTM |
|---|---|---|---|
| Recurrent layer | 16 units, tanh | 16 units; reset and update gates | 16 units; input, forget and output gates |
| Persistent state | `h` | `h` | `h` and cell state `c` |
| Parameters | 337 | 977 | 1,297 |
| Optimizer | Adam, learning rate 0.005 | SGD, learning rate 0.05 | SGD, learning rate 0.05 |

Each layer is followed by one sigmoid output. A GRU has about three times an RNN's parameters, and an LSTM about four, because each gate has its own weights for every hidden unit (see `LAYER_TYPE_GRU` and `LAYER_TYPE_LSTM` in `nn.h`).

### 4.2 Training and testing

All three train with `nn_train()` once per timestep, against that timestep's own label, on 100 freshly synthesized sequences per epoch. After each epoch they score a fixed validation set of 200 sequences, 100 normal and 100 with a fall, the same way `test.c` does, and keep the epoch with the **fewest detection mistakes** — missed falls plus false alarms — using mean error only to break ties. Training stops after 10 epochs without a better one.

Selecting on detection mistakes rather than on mean error is the safer rule. A brief spike above 0.5 during normal activity costs a single timestep's worth of error but is a whole false alarm, so the epoch with the lowest error can be one that false-alarms. With a validation set this size it rarely comes up. Replaying both rules over the same training runs (seeds 1-60 per architecture), they chose the same epoch in 179 of 180. In the other, a GRU, the lowest-error epoch made one validation mistake, and on ten extra test sets (500 sequences) it missed 7 falls and false-alarmed 3 times; the epoch selecting on mistakes chose was perfect on all of them. `test.c` then evaluates a saved model on 100 new sequences, 50 normal and 50 with a fall, and reports:

- **per-timestep accuracy** over all 15,000 timesteps;
- **recall:** falls whose first detection (output at or above 0.5) came at or after the onset — a trigger before the onset counts as a miss;
- **false alarms:** normal sequences in which the output ever reached 0.5;
- **detection latency:** timesteps from the onset to the first detection, averaged over detected falls.

## 5. Results

Each architecture was trained and tested twenty times, with seeds 1-20 (`NN_SEED=<seed>` for both the training program and `test`; see [`../README.md`](../README.md)).

<p align="center">
  <img src="figures/runs.svg" alt="Dot plots of twenty runs per architecture. Training epochs before early stopping, on a log scale: RNN median 67 with three runs at the 500-epoch cap, GRU median 118.5 with one at the cap, LSTM median 53. Per-timestep test accuracy: RNN and GRU median 100 percent with lows of 99.3 and 99.7, LSTM median 99.97 percent with several runs between 98.6 and 99.3." width="900">
</p>
<p align="center"><sub><b>Figure 6.</b> Twenty training runs per architecture, each tested on 100 fresh sequences. Each dot is one run; the bar is the median. Every run of every architecture detected all 50 falls with no false alarms, so detection isn't plotted.</sub></p>

| | RNN | GRU | LSTM |
|---|---|---|---|
| Runs with every fall detected and no false alarms | 20 of 20 | 20 of 20 | 20 of 20 |
| Per-timestep accuracy, median (range) | 100.00% (99.31-100%) | 100.00% (99.69-100%) | 99.97% (98.65-100%) |
| Training epochs, median (range) | 67 (19-500) | 118.5 (40-500) | 53 (18-155) |
| Training time on a desktop, median (longest) | 0.5 s (3.6 s) | 1.8 s (7.3 s) | 1.0 s (3.0 s) |
| Mean detection latency | 0 timesteps | 0 timesteps | 0 timesteps |

**All three detect falls reliably.** Every saved model, in all 60 runs, caught all 50 test falls and raised no false alarms, and did the same on ten more test sets each (seeds 1001-1010, 500 more sequences). The free fall is unlike anything in normal activity, and every model flagged it at once: the mean time from onset to the first detection was 0.0 timesteps in every run, to the one decimal `test` prints.

**The plain RNN is enough for this task, and trains fastest** (median 0.5 seconds; its epochs are the cheapest, though it takes more of them than the LSTM). Its hidden state is pushed through tanh at every step, but the evidence it needs — the free fall, the impact, and a magnitude that settles at 1 g with the axes at new values — is strong enough to hold. In three runs its validation error kept creeping down at zero mistakes until the 500-epoch cap; it costs a few seconds. Its learning rate matters. Early in training its validation mistakes swing between 0 and 200 from one epoch to the next, and at Adam's 0.01, where it trained in half the epochs, early stopping now and then kept a lucky early epoch: 10 of 200 seeds gave a model that missed a fall or false-alarmed somewhere in 550 test sequences, though it made no mistakes on validation. At 0.005, 1 of 200 did. Longer patience or a minimum number of epochs didn't fix it.

**The GRU is the most accurate timestep by timestep** — 100.00% in 19 of 20 runs, against 17 for the RNN and 7 for the LSTM — but takes the longest to train, a median of 118.5 epochs with plain SGD, and one run reached the 500-epoch cap. **The LSTM** trains in the fewest epochs, a median of 53, and is the least exact timestep by timestep (median 99.97%, low 98.65%), without missing any detection. Per-timestep accuracy is the least important of these numbers: recall and false alarms are what a wearer would notice, and those are perfect for all three. Every run of all three trained in under 8 seconds on a desktop.

**Backpropagating through more timesteps doesn't help here.** All three train with the library's default of one timestep (`nn_set_bptt_depth()` in `nn.h`). Four runs each at a depth of 20 timesteps, and at the full 150 with one update per sequence (exact backpropagation through time), again caught every fall with no false alarms. Per-timestep accuracy moved by fractions of a point, mostly downward at depth 150, and at depth 20 most runs trained to the 500-epoch cap. In a trial RNN run through all 150 timesteps with an update every sample, training was unstable: validation error swung between zero mistakes and 200 from one epoch to the next. The evidence of a fall is strong and local, so there is little for a longer gradient to teach.

## 6. Running on the device

The firmware loop is one call per accelerometer sample: `nn_predict()` on the three axes, and an alert when the output crosses the threshold. The recurrent state lives inside the model, so the firmware keeps nothing between samples except the model itself; `nn_reset_state()` starts a new monitoring window. The weights, at 337-1,297 parameters, fit in a few kilobytes of flash, and the per-sample cost is a single small recurrent step. The repository's `quantize` and `export` tools convert a trained model to int8 and to the zero-copy inplace format for flash (see the top-level README).

## 7. Limitations

- **The data is simulated.** Real falls vary far more: slumping down a wall, falling onto furniture, falling slowly, or getting partway up. Real daily life includes events that look like falls — sitting down hard, dropping the device, a car going over a bump. A deployable detector needs training and testing on recorded falls and recorded daily activity.
- **The sample rate is unspecified.** `fall_data.c` works in timesteps, not seconds; the durations here (5-8 timesteps of free fall, 150-timestep windows) would need to be matched to a real accelerometer's rate.
- **One fall per window, and the label stays on.** A real monitor runs indefinitely and has to recover after the wearer gets up; this example's labels never return to 0 within a window.
- **No confirmation step.** Commercial devices typically wait for the wearer to cancel an alert before calling for help; that logic belongs in the application around the model.

## Appendix A. Build and run

```
cd examples/fall_detection
make
```

| Command | What it does |
|---|---|
| `./train_rnn model_rnn.txt` | trains the RNN on freshly synthesized sequences |
| `./train_gru model_gru.txt` | the same for the GRU |
| `./train_lstm model_lstm.txt` | the same for the LSTM |
| `./test model_rnn.txt` | tests any of the three on 50 normal and 50 fall sequences: per-timestep accuracy, recall, false alarms and latency |

Nothing is downloaded, and every run synthesizes new data from its random seed, so results vary a little from run to run; `NN_SEED` repeats a run exactly (see [`../README.md`](../README.md)). Use a different model file per architecture to keep all three.

The figures in this document are generated by `tools/docs/fall_detection.py`.

## Appendix B. Program output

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

`NN_SEED=2 ./train_rnn model_rnn.txt`, then `NN_SEED=2 ./test model_rnn.txt` (seed 2 of the twenty in figure 6), with the sample sequences cut:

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

## References

1. S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, 1997.
2. K. Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation," *EMNLP*, 2014 (the GRU).
