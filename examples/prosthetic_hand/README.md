<p align="center">
  <img src="figures/banner.svg" alt="Prosthetic Hand: decoding hand and wrist movements from forearm muscle signals, calibrated to each wearer on the device." width="100%">
</p>

> **Abstract.** A powered prosthetic hand has to know what its wearer is trying to do. This example reads it from the muscles left in the forearm: a ring of 8 surface electrodes inside the prosthesis socket, a 200 ms window of signal every 50 ms, four classic features per electrode, and a 4,423-parameter network that chooses between opening or closing the hand, rotating, flexing or extending the wrist, and rest. The network is trained on 28 people, then fine-tuned to each new wearer on the device itself from under a minute of calibration. Measured on 19 people it never saw — 8 intact subjects and 11 with a below-elbow amputation, all real recordings — it beats the linear classifier commercial controllers use by 1-7 points for intact subjects, and is within a few points of it for amputees. Confidence-based rejection cuts the hand's wrong movements by more than half. The numbers are reported as measured, including how far they still are from good enough for the amputees.

| | |
|---|---|
| **Task** | 7-way classification of movement intent every 50 ms: rest, open/close hand, wrist pronation/supination, flexion/extension |
| **Data** | Ninapro DB2 (40 intact subjects) and DB3 (11 transradial amputees): surface EMG, 2 kHz, downloaded by the Makefile |
| **Model** | Hudgins features (32 inputs) → FC 64 → FC 32 → softmax 7; 4,423 parameters; fine-tuned per wearer on the device |
| **Hardware** | STM32U585 (Cortex-M33, 160 MHz) with a TI ADS1298 8-channel biopotential front end |
| **Result** | 65-68% / 77-78% window accuracy for new intact subjects after 1 / 4 calibration repetitions (LDA: 64% / 71%); wrong movements 26-28% → 9-11% with rejection; ranges over five training runs |

## 1. The problem

Most powered prosthetic hands are still driven by *direct control*: two electrodes, one over a muscle that opens the hand and one over a muscle that closes it. Each muscle drives one motor direction, and to rotate the wrist instead the wearer switches modes, typically with a quick co-contraction of both. It is reliable and slow, and it gets slower with every degree of freedom a modern hand adds.

*Pattern-recognition control* reads the whole forearm instead. Every movement the wearer attempts — even with the hand missing, the muscles that used to move it still contract — produces its own pattern of activity around a ring of electrodes, and a classifier maps that pattern to a motor command. Commercial systems (Coapt's, Ottobock's Myo Plus) have offered this for transradial prostheses since the 2010s. The classifier in the myoelectric-control literature, and the baseline here, is linear discriminant analysis (LDA) on four simple features per electrode [1, 2].

It has to run inside the prosthesis: on a battery, within about 100-150 ms of the muscle contracting (users notice longer delays [3]), with no network. And it has to be **calibrated to its wearer** every time the prosthesis is put on: skin contact, sweat and the socket's exact position change from one donning to the next, and one person's muscle patterns barely resemble another's.

## 2. The device

<p align="center">
  <img src="figures/device.svg" alt="Side view of a transradial myoelectric prosthesis: the socket over the residual forearm holds a ring of 8 dry electrodes and the controller (ADS1298 analog front end and STM32U585); a wrist rotator and a powered hand are attached at the end. A cross-section shows the 8 electrodes spaced evenly around the forearm, over the extensor muscles on top and the flexors below." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> The prosthesis this example targets. Electrodes in the socket touch the skin of the residual forearm; the controller decodes their signals into commands for the wrist rotator and the hand. Schematic, not to scale.</sub></p>

| Component | Part | Role |
|---|---|---|
| MCU | **STM32U585** | Cortex-M33 at 160 MHz with single-precision FPU, 2 MB flash, 786 KB SRAM (the same part as [`predictive_maintenance`](../predictive_maintenance/README.md)) |
| Analog front end | **TI ADS1298** | 8 channels of 24-bit biopotential ADC, here at 2 kHz each |
| Electrodes | 8 dry surface electrodes | spaced evenly around the forearm, inside the socket |

Any Cortex-M4F/M7/M33 with ~250 KB of free RAM would do; see [section 6](#6-running-on-the-device).

## 3. The data

Ninapro [4] recorded 12 Delsys Trigno electrodes at 2 kHz while subjects copied movements shown on a screen. Eight electrodes form a ring around the forearm just below the elbow; two more sit over the finger flexor and extensor muscles, and two on the biceps and triceps. This example uses:

- **DB2**: 40 intact subjects. 28 train the shared model, 4 are its validation set, and 8 are held out for testing.
- **DB3**: 11 transradial amputees, all held out for testing, who performed the movements with their phantom hand.

Of Ninapro's 17 exercise-1 movements, the six that drive a hand and wrist rotator are used, plus rest between movements: 5 "abduction of the fingers" (`HAND_OPEN`), 6 "fingers flexed together" (`HAND_CLOSE`), 10 and 9 wrist pronation and supination, 13 and 14 wrist flexion and extension [5]. Each movement is held for 5 seconds and repeated 6 times, with 3 seconds of rest between. Labels are Ninapro's *refined* ones (`restimulus`), which mark when each subject actually moved rather than when the cue appeared — worth about 10 percentage points of accuracy over the cue labels.

<p align="center">
  <img src="figures/emg_traces.png" alt="Raw EMG on the 8 ring electrodes for four movements by one held-out subject: each movement activates a different subset of electrodes, for example channel 4 during wrist flexion and channels 6 to 8 during extension." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> Raw surface EMG from the ring of 8 electrodes, one held-out intact subject (DB2 subject 33), one repetition of four movements. The shaded span is the labeled movement. Each electrode is drawn at its own scale; the pattern across the ring, not any one signal, identifies the movement.</sub></p>

Only the **ring of 8** electrodes is used by default, because that's what a transradial socket can hold and what fits one ADS1298. `make CHANNELS=10` adds the two targeted forearm electrodes, and `CHANNELS=12` the upper-arm pair; [section 5.3](#53-electrodes) measures what they buy.

The Makefile downloads only exercise 1 from each subject's archive: `fetch_ninapro.py` uses HTTP range requests to pull one ~100-170 MB file out of each 250-470 MB zip, about 7 GB in all instead of 22 GB. Ninapro asks that work using the data cite its papers; its site gives no other license terms for DB2 and DB3. The data isn't redistributed here.

## 4. Method

### 4.1 Features

`emg_features.[ch]` runs on the device. Every 50 ms it looks at the last 200 ms (400 samples) on each electrode and computes the four features of Hudgins, Parker and Scott [1]:

| Feature | What it measures |
|---|---|
| MAV, mean absolute value (log) | how hard the muscle under the electrode is contracting |
| WL, waveform length (log) | intensity and frequency together |
| ZC, zero crossings | the signal's dominant frequency, cheaply |
| SSC, slope sign changes | the same, weighted toward higher frequencies |

That makes 32 numbers per decision. `intent_decoder.[ch]` then standardizes each one by its mean and spread in the wearer's latest calibration, so the model never sees electrode gain, skin impedance or how strong the wearer is.

<p align="center">
  <img src="figures/activation.svg" alt="Heatmap of mean standardized electrode activity for each intent across the training subjects: rest is uniformly low, wrist flexion peaks on channels 3 to 5, extension on channels 6 to 8 and 1, a fist on channels 1 to 3; open hand and the two rotations are faint." width="640">
</p>
<p align="center"><sub><b>Figure 3.</b> How active each electrode is, on average, for each intent across the 28 training subjects — mean log MAV in standard deviations from each subject's calibration mean, as <code>train</code> prints it. Red is more active than average, blue less.</sub></p>

Wrist flexion and extension light up opposite sides of the forearm, and a fist the flexor side. An open hand and the two wrist rotations are much fainter: spreading the fingers takes little force, the muscles that rotate the forearm lie deep, and the strongest supinator, the biceps, is above the elbow. Those three turn out to be the hardest to tell apart.

### 4.2 Calibration and the shared model

A prosthesis is calibrated each time it's put on: the wearer is prompted through each movement in turn while the controller records. Here, **calibration with 1 repetition** means one 5-second hold of each movement plus the rest between them — under a minute. `intent_decoder.[ch]` uses it two ways:

1. **Standardization.** The mean and spread of each feature during calibration (64 floats, kept in flash until the next calibration).
2. **Fine-tuning.** The calibration data trains the network itself, on the device: 10 passes with Adam, updating the weights once per 16 windows (`intent_decoder_fine_tune()`), starting from a **shared model** that `train.c` trained on 28 other people.

`test.c` compares four decoders on the same calibration data:

| Decoder | Trained on |
|---|---|
| **LDA** | the calibration data alone, as commercial controllers do |
| **NN, from scratch** | the calibration data alone, starting from random weights |
| **NN, shared model as is** | 28 other people; only the standardization comes from the calibration |
| **NN, shared model fine-tuned** | 28 other people, then the calibration data — what the firmware does |

### 4.3 Network

<p align="center">
  <img src="figures/architecture.svg" alt="Pipeline: 8 surface electrodes around the forearm sampled at 2 kHz by an ADS1298, into Hudgins features per electrode every 50 ms over the last 200 ms, standardized with the wearer's calibration mean and spread. Calibration at each donning also fine-tunes the network. The input layer takes 32 values, then FC 64 GELU, FC 32 GELU, 7-way softmax output, then the motor command: rest if confidence is below 0.8, majority of the last 5 decisions, speed from contraction effort." width="900">
</p>
<p align="center"><sub><b>Figure 4.</b> The decoding pipeline. Everything shown runs on the STM32; calibration (yellow) supplies the standardization and fine-tunes the network's weights.</sub></p>

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 32 | 4 standardized features × 8 electrodes |
| 1 | FC | 64 | GELU |
| 2 | FC | 32 | GELU |
| 3 | Output | 7 | Softmax over the seven intents |

4,423 trainable parameters. Like `predictive_maintenance`'s, it's a plain fully-connected network behind a signal-processing front end: the features already summarize the signal, and each window is classified on its own.

### 4.4 From classification to motor command

What turns the network's output into a motor command matters as much as the network. The decoder treats any classification with a softmax probability below **0.8 as rest**, because a hand that pauses is a much smaller problem than a hand that does the wrong thing [7]. It then takes the **majority of the last 5 decisions** (250 ms). The speed comes from how hard the wearer is contracting relative to their calibration (proportional control).

## 5. Results

`test.c` and `replay.c` use fixed random seeds, so the LDA and from-scratch results are identical on every run. The shared model depends on `train`'s random seed (`NN_SEED`, see [`../README.md`](../README.md)). Across five of them (seeds 1-5), the tuned network's accuracy varied by up to about 2.5 points (intact, 1 rep: 65.1-67.5%; amputee, 1 rep: 43.5-44.8%), and the comparisons below held in every one except two, which the text points out: the amputees at one repetition, where the network and LDA trade places from seed to seed, and the shared model against training from scratch. The figures show seed 1 (`NN_SEED=1 ./train model.bin`); [appendix B](#appendix-b-program-output) has its full output.

### 5.1 Accuracy and calibration

<p align="center">
  <img src="figures/calibration.svg" alt="Line charts of window accuracy against 1, 2 and 4 repetitions of calibration. Intact subjects: LDA 64, 69, 71 percent; network from scratch 65, 73, 77; shared model fine-tuned 67, 74, 77; shared model as is about 50. Amputees: all three calibrated decoders between 44 and 58 percent; shared model as is 24 to 26." width="900">
</p>
<p align="center"><sub><b>Figure 5.</b> Mean window accuracy on held-out repetitions 2 and 5, against the amount of calibration data. The dashed line is the shared model with no fine-tuning.</sub></p>

**Window accuracy.** For the intact subjects, the fine-tuned network beats LDA by 1-4 points with one repetition of calibration and by 6-7 points with four — real, but not transformative. For the amputees, the network is within 1 point of LDA at one repetition and leads by up to 3 points with more; the three calibrated decoders are within 3 points of each other.

**What the shared model is worth.** Without fine-tuning, a model trained on 28 other people gets 49-52% on a new intact person and 23-27% on an amputee, even with the features standardized to them: people's muscle patterns differ too much to share a decoder. As a *starting point* for fine-tuning it does about as well as training the same network from scratch on the same calibration data — from 0.8 points worse to 2.4 points better, depending on the seed and the amount of calibration — but it gets there in 10 passes over the data instead of 40, less work for a battery-powered device. Its validation curve during `train` shows why it can't do more: fine-tuned accuracy peaks within the first few epochs and stays flat while the model keeps learning the training subjects. What transfers between people is the general shape of the problem, and the network learns that fast.

**Calibration time** is the biggest lever available to the wearer. Going from one repetition of the movements to two (about 50 seconds more) is worth 5-8 points to every decoder, two more add another 2.5-6, and the curve hasn't flattened at four.

### 5.2 Continuous control

Window accuracy scores clean windows in the middle of movements. `replay.c` measures what the wearer would feel: it streams each held-out session through the firmware decoder sample by sample, transitions included, and scores every 50 ms decision.

<p align="center">
  <img src="figures/timeline.svg" alt="Colored strips comparing labeled and decoded intent over time for each of six movements by one subject: close hand is decoded almost exactly; extension after a delay; flexion begins and ends as extension; pronation starts late and ends early; supination is decoded as pronation, then briefly as supination, then as open hand; open hand is late and mixed with supination." width="900">
</p>
<p align="center"><sub><b>Figure 6.</b> Labeled (top) and decoded (bottom) intent for one repetition of each movement, DB2 subject 33, one strip cell per 50 ms decision of the firmware decoder.</sub></p>

A fist is decoded within 100 ms and held without a break. Wrist extension is decoded from about a second in, then holds to the end. Pronation is slow: flickers after 0.55 s and 1.25 s, held from about 2 s, and gone more than a second before its label ends. Flexion starts and ends as extension. The end is explainable: Ninapro's labels span the whole movement, the return to neutral included, and returning from a flexed wrist *is* an extension, made by the extensor muscles. The pronation decoded before supination is the same effect from the previous repetition's return. Some of the decoder's "errors" are muscle activity the labels don't describe. The open hand is late and mixed with supination, and supination itself is this subject's weakest movement: decoded as supination for about a second of its four.

<p align="center">
  <img src="figures/rejection.svg" alt="Line charts of the share of decisions that are correct, a wrong movement, or movement during rest, as the rejection threshold rises from none to 0.9. Intact: wrong movements fall from 27 to 7 percent, correct from 60 to 42 percent. Amputees: wrong movements fall from 50 to 11 percent, correct from 40 to 20 percent. Response time rises with the threshold." width="900">
</p>
<p align="center"><sub><b>Figure 7.</b> What confidence rejection trades, over all held-out subjects: decisions below the threshold become rest. Under each threshold, the mean time from a movement's labeled onset to the first decision naming it.</sub></p>

With every window decoded as is, an intact subject's hand would do the wrong thing in about a quarter of the decisions during a movement, and an amputee's in almost half. Majority voting alone barely changes that: the errors last longer than 250 ms, so they aren't the flicker voting is meant to remove. Confidence rejection does change it. With the decoder's settings (rejection at 0.8, then voting), wrong movements fall by about three-fifths for intact subjects (26.6% → 9.2% for seed 1; 59-65% fewer across seeds 1-5) and by more than two-thirds for amputees (49.6% → 15.2%; 68-70% fewer), and unintended movement during rest falls by about half and by two-thirds (17.2% → 8.2%, 47.3% → 13.2%; 50-55% and 65-72% less). The cost is a more hesitant hand: fewer correct decisions, and a slower start — 300-450 ms more for intact subjects and 750-950 ms for amputees (about 800 ms and 1.3-1.5 s from the labeled onset). The threshold is a per-wearer setting, and figure 7 is the trade-off a clinician would tune it on. It also depends on how the model was fine-tuned: fine-tuning in mini-batches (section 6) left the model less sure of itself than fine-tuning one window at a time had, on the same curve, so 0.8 now sits a little further toward caution. On the validation subjects, over seeds 1-5, 0.75 now gives what 0.8 gave before (49% correct and 14% wrong against 48% and 13%), and 0.8 gives 46% and 12%.

### 5.3 Electrodes

<p align="center">
  <img src="figures/electrodes.svg" alt="Grouped bars of window accuracy after 4 calibration repetitions for 8, 10 and 12 electrodes. Intact LDA 71, 73, 78; network 77, 78, 82. Amputee LDA 55, 57, 63; network 58, 58, 64." width="900">
</p>
<p align="center"><sub><b>Figure 8.</b> Window accuracy with 4 repetitions of calibration as electrodes are added: the two targeted forearm electrodes (10), then the biceps and triceps pair (12). Built with <code>make CHANNELS=10</code> / <code>12</code>.</sub></p>

Electrodes are the biggest lever available to the designer. The two upper-arm electrodes help most, presumably through the biceps, the forearm's strongest supinator. With all 12, LDA catches up with the network: the network's advantage is largest when its input is poorest, which is the realistic case for a socket. With one repetition of calibration (the network over seeds 1-5):

| Electrodes | Intact, LDA | Intact, NN tuned | Amputee, LDA | Amputee, NN tuned |
|---|---|---|---|---|
| 8 (forearm ring) | 63.8% | 65.1-67.5% | 44.1% | 43.5-44.8% |
| 10 (+ finger flexor, extensor) | 65.0% | 65.4-68.6% | 45.0% | 43.4-46.5% |
| 12 (+ biceps, triceps) | 69.2% | 67.8-70.3% | 48.3% | 45.4-48.7% |

### 5.4 The amputees

Per-subject accuracy runs from 80% (subject 11, after four repetitions) down to 17-21% (subject 7) — not far above chance for seven classes. Ninapro's records explain subject 7: no forearm is left below the elbow (0% remaining), so the muscles that moved the hand and wrist aren't under the electrodes at all. For the others, how much forearm remains doesn't predict much: subject 5, with 90% remaining, is among the weakest, and subject 3, with 30%, among the strongest. A real fitting would also train the wearer, with feedback, to make each phantom movement more consistent. Ninapro's subjects had none of that.

## 6. Running on the device

`emg_features.[ch]`, `intent_decoder.[ch]` and `../../nn.[ch]` are the firmware. `prepare_data.c`, `train.c`, `test.c` and `replay.c` call the same functions on the desktop; `ninapro.[ch]` and `mat_reader.[ch]` stand in for the electrodes. `make stm32` compiles the firmware half for the Cortex-M33 (`-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os`):

```
   text	   data	    bss	    dec	    hex	filename
    492	     16	  12800	  13308	   33fc	stm32/emg_features.o
   1371	     28	      0	   1399	    577	stm32/intent_decoder.o
  36723	      0	      0	  36723	   8f73	stm32/nn.o
  38586	     44	  12800	  51430	   c8e6	(TOTALS)
```

Unlike the other examples, this firmware trains: fine-tuning needs `nn_train()`, so linking with `--gc-sections` drops less of `nn.c` (mostly model file I/O).

**Model.** The shared model goes to flash in float (`../../export model.bin model.inplace --inplace`, 17.8KB). At calibration, `nn_load_model_inplace_copy()` copies it into RAM, where fine-tuning can change it. The fine-tuned model can stay in float — inference is 4,423 multiply-adds every 50ms — or be quantized in place with `nn_quantize()`. Quantization cost nothing measurable here: across seeds 1-5, int8 was within 0.15 points of float (seed 1: 67.24% → 67.27% intact, 44.51% → 44.63% amputee, 1 rep).

**RAM.** The calibration data is the largest buffer: one repetition is at most 810 feature vectors in this data (104KB). On the board, the model loaded into RAM took 37,080 bytes of heap (its weights and their gradient buffer, 18KB each), and fine-tuning added 53,268 bytes, freed when it returns: Adam's state (35KB) and the mini-batch's gradient sums (18KB), a peak heap of 90.3KB. The stack never went past 2KB. `intent_decoder_t` is 13.4KB, most of it `emg_features_t`'s 200ms ring of samples, plus 12.8KB of static scratch. That's about 200KB of the U585's 786KB during calibration, and about 60KB once the calibration buffer is released.

**Calibration time.** Measured on an STM32U585 at 160MHz (the STEVAL-STWINBX1), with amputee subject 1's recorded features: fine-tuning on one repetition, 668 feature vectors and so 6,680 training steps, took **5.7 seconds**, 0.85ms a step, during which the hand stays still. At this data's largest repetition, 810 vectors, that's about 7 seconds. Four repetitions (2,708 vectors) took 23 seconds, on top of the extra minutes of prompting they need. `intent_decoder_calibrate()` takes 39ms, and one decision afterwards 0.22ms of the 50ms between windows. Those times are with `-Ofast`, as the library builds on the desktop; with `make stm32`'s `-Os`, fine-tuning took 8.3 seconds and a decision 0.42ms. Updating the weights once per 16 vectors rather than after every one is what makes it this fast: with Adam, the update costs a square root and a divide per weight, and one vector at a time it was 70% of the time (15.1 seconds in all).

**Firmware loop.** On the device, `replay.c`'s calibration and control loop becomes:

```c
static intent_decoder_t id;
static float cal_features[MAX_CALIBRATION][EF_FEATURES]; // ~100KB
static int cal_labels[MAX_CALIBRATION];
static float scratch[EF_FEATURES + INTENT_COUNT];
nn_t *nn = nn_load_model_inplace_copy(shared_model, shared_model_len); // RAM copy, so it can be fine-tuned
intent_decoder_init(&id);

// Calibration: prompt each movement in turn, keep the windows of the steady hold.
int n = 0;
for (int k = 0; k < INTENT_COUNT; k++) {
  prompt_wearer(k);                            // "Now open your hand and hold it..."
  while (prompt_active()) {
    float sample[EF_CHANNELS], features[EF_FEATURES];
    read_ads1298(sample);                      // DRDY interrupt, 2kHz, SPI DMA
    if (emg_features_add_sample(&id.ef, sample, features) && in_steady_hold() && n < MAX_CALIBRATION) {
      memcpy(cal_features[n], features, sizeof(features));
      cal_labels[n++] = k;
    }
  }
}
intent_decoder_calibrate(&id, cal_features[0], cal_labels, n);
intent_decoder_fine_tune(&id, nn, cal_features[0], cal_labels, n, ID_FINE_TUNE_EPOCHS, ID_FINE_TUNE_RATE, ID_FINE_TUNE_BATCH,
                         scratch);
save_calibration_to_flash(&id.cal);            // so an unchanged fit survives a reset

// Control.
for (;;) {
  float sample[EF_CHANNELS];
  read_ads1298(sample);
  id_report_t report;
  if (intent_decoder_add_sample(&id, nn, sample, &report))
    drive_motors(report.intent, report.speed); // every 50ms
}
```

The functions not defined in this repository are the board-specific parts: the ADS1298 driver, the prompting user interface (an app, or tones and vibration in the socket), and the motor drivers. `in_steady_hold()` drops the first and last half-second of each prompt, so calibration doesn't learn the transitions as the movement.

The sizes above come from the cross-compiler. Calibration, fine-tuning and decisions have been run on the board, from recorded features, and agree with the desktop: given the same random order of calibration vectors (newlib's `rand()` isn't glibc's, so the harness supplied its own on both), the shared model fine-tuned there made the same decision as the one fine-tuned on the desktop on all 1,423 of subject 1's test windows (with one repetition or four), its probabilities within 0.0001. The live half, the ADS1298 and `emg_features` fed sample by sample, hasn't been run on hardware.

## 7. Limitations

- **Not a medical device.** This is a demonstration of the signal processing and machine learning, measured offline on recorded data. Controlling a real prosthesis takes clinical validation, safety interlocks (a hand that can crush must not close on a decoding error), and a regulatory pathway.
- **Offline accuracy isn't usability.** The numbers above score decisions against labels. How well someone can actually use a hand is measured with the wearer in the loop — task completion, time and effort — and users adapt to a decoder as much as it adapts to them. Offline accuracy and usability are known to correlate only loosely [6].
- **One session per person.** Calibration and testing come from the same sitting. Over a day of wear, electrodes shift, skin sweats and muscles tire, and accuracy falls. Recalibrating at each donning, as assumed here, covers some of that; the rest is why research systems add adaptation during use.
- **Ninapro's subjects are not prosthesis users.** They copied on-screen movements without practice or feedback, and the amputees had no myoelectric training. Experienced users of pattern-recognition prostheses produce more consistent patterns.
- **Six movements and rest.** Real hands add grips (key grip, pinch, point), and a classifier only offers one movement at a time. Ninapro's other exercises include grasps, which would be a natural next step, as would simultaneous control (regressing each degree of freedom separately rather than classifying one at a time).

## Appendix A. Build and run

```
cd examples/prosthetic_hand
make
```

The first `make` downloads the 51 recordings (about 7 GB; a few minutes on a fast connection) and turns them into `features.csv` (184,000 feature rows, about 2 minutes).

| Command | What it does |
|---|---|
| `./train model.bin` | trains the shared model (seconds) |
| `./test model.bin` | calibrates, fine-tunes and tests it on the 19 held-out people, alongside LDA and a network trained from scratch |
| `./replay model.bin` | streams all 19 held-out sessions through the firmware decoder and summarizes continuous control |
| `./replay model.bin 2 33` | the same for one person (DB2 subject 33), with a timeline of each movement |
| `make CHANNELS=12` | rebuilds everything, `features.csv` included, for 12 electrodes (or 10) |
| `make stm32 ARM_CC=/path/to/arm-none-eabi-gcc` | cross-compiles the on-device code for the STM32U585 and reports its size |

The figures in this document are generated by `tools/docs/prosthetic_hand.py`.

## Appendix B. Program output

Training log (`train.c` early-stops on what the model is for: validation accuracy after each validation subject has been calibrated and the model fine-tuned on their first repetition):
```
Random seed: 1 (NN_SEED=1 repeats it)
Training on 98091 windows from 28 subjects, validating on 14112 windows from 4 others.
...
train error, validation error, validation accuracy (shared), validation accuracy (fine-tuned on 1 rep)
1.11975, 1.60374, 46.9%, 61.7%
0.99110, 1.60696, 47.4%, 61.8%
0.95536, 1.62934, 45.9%, 62.1%
...
No validation improvement for 10 epochs (best: 62.3%) -- stopping early.
Best fitted validation accuracy (the model saved to disk): 62.3%
Training epochs: 17
```

`test model.bin`:
```
Intact (DB2 subjects 33-40): mean window accuracy on repetitions 2 and 5, by calibration data
                  1 rep   2 reps   4 reps
  LDA             63.8%    68.7%    71.2%
  NN, scratch     65.2%    73.0%    76.6%
  NN, shared      51.2%    50.4%    50.3%
  NN, tuned       67.2%    73.5%    77.4%
  NN, tuned, per subject (1 / 2 / 4 reps):
    s33 68/74/80   s34 71/75/76   s35 63/66/75   s36 66/70/71
    s37 71/79/83   s38 59/70/72   s39 51/65/71   s40 89/90/92
Intact (DB2 subjects 33-40), NN tuned on 1 rep: confusion matrix (rows: actual, columns: decoded, % of row):
                      REST HAND_O HAND_C PRONAT SUPINA FLEXIO EXTENS
  REST                84.5    0.8    4.0    4.5    2.6    1.5    2.3
  HAND_OPEN           18.9   43.4   13.2    4.2    9.3    5.1    5.9
  HAND_CLOSE           7.4    6.3   71.9    4.3    6.3    1.7    2.1
  WRIST_PRONATION     13.9    3.5    1.3   62.2   13.6    4.6    0.9
  WRIST_SUPINATION     7.8    3.8    2.7   18.4   63.4    3.1    0.8
  WRIST_FLEXION        1.9    2.2    0.8    4.4    4.1   75.1   11.5
  WRIST_EXTENSION     14.0    4.2    2.3    5.7    3.4    8.9   61.4
Amputee (DB3 subjects 1-11): mean window accuracy on repetitions 2 and 5, by calibration data
                  1 rep   2 reps   4 reps
  LDA             44.1%    50.2%    55.2%
  NN, scratch     44.3%    51.0%    55.6%
  NN, shared      23.8%    25.3%    25.8%
  NN, tuned       44.5%    52.4%    58.0%
  NN, tuned, per subject (1 / 2 / 4 reps):
    s1 50/59/63   s2 47/59/67   s3 55/69/69   s4 34/42/49
    s5 31/40/50   s6 50/56/56   s7 17/20/21   s8 52/62/69
    s9 66/67/73   s10 26/35/42   s11 62/67/80
```

`replay model.bin`, the firmware decoder run continuously over each held-out session, transitions included (calibrated on repetition 1; scored on repetitions 2 and 5):
```
Intact (DB2 subjects 33-40), calibrated on repetition 1, continuous decoding of repetitions 2 and 5:
                                    response   named  correct  wrong  drift
  raw                                  426ms   96/96    59.8%  26.6%  17.2%
  voted                                570ms   96/96    61.3%  24.2%  17.7%
  rejected < 0.7                       571ms   95/96    51.1%  14.9%  10.2%
  rejected < 0.8                       646ms   95/96    47.3%  11.2%   7.9%
  rejected < 0.9                       739ms   95/96    42.0%   7.1%   5.0%
  decoder (rejected < 0.8, voted)      815ms   95/96    47.5%   9.2%   8.2%
Amputee (DB3 subjects 1-11), calibrated on repetition 1, continuous decoding of repetitions 2 and 5:
                                    response   named  correct  wrong  drift
  raw                                  534ms 125/132    39.9%  49.6%  47.3%
  voted                                711ms 126/132    41.6%  47.9%  47.8%
  rejected < 0.7                       899ms 122/132    29.0%  24.2%  21.7%
  rejected < 0.8                      1050ms 120/132    25.1%  18.2%  15.2%
  rejected < 0.9                      1406ms 118/132    19.8%  11.4%   8.7%
  decoder (rejected < 0.8, voted)     1325ms 113/132    24.2%  15.2%  13.2%
```

*Response* is the time from a movement's labeled onset to the first decision naming it. *Correct* and *wrong* are the shares of decisions during a movement that name it, or name a different movement (a decision of rest is neither). *Drift* is the share of decisions during rest that name any movement.

`replay model.bin 2 33` — one intact subject, one character per 50ms decision of the firmware decoder, from 1 second before each movement's labeled onset to 1 second after its end:
```
  . rest  O open  C close  P pronation  S supination  F flexion  E extension

  HAND_OPEN         actual   ....................OOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO....................
                    decoded  .................................................OOOOOOOOOOOO...S.SS.....O..SSSSSS..............OOOOO..............SSSS.........................................

  HAND_CLOSE        actual   ....................CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC....................
                    decoded  ......................CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC...................

  WRIST_PRONATION   actual   ....................PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP....................
                    decoded  ...............................PPP.......S...PPPP..............PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP............................................

  WRIST_SUPINATION  actual   ....................SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS....................
                    decoded  P.........PPPPPPPPPPPPPPPPP.S................SSSSSS....SSSSSSSSSSSSSS.OOOOOOOOO............................PPPP.........P

  WRIST_FLEXION     actual   ....................FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF....................
                    decoded  ................................EEEEEEE...FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF..EEEEEEEEEEEE......................

  WRIST_EXTENSION   actual   ....................EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE....................
                    decoded  .......................................EEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEE...................
```

A fist is decoded within 100ms and held without a break. Wrist extension is decoded from about a second in, then holds to the end. Pronation is slow: flickers after 0.55s and 1.25s, held from about 2s, and gone more than a second before its label ends. Flexion starts and ends as extension. The end is explainable: Ninapro's labels span the whole movement, the return to neutral included, and returning from a flexed wrist *is* an extension, made by the extensor muscles. The pronation decoded before supination is the same effect from the previous repetition's return. Some of the "wrong" and "drift" decisions in the summary are the decoder reporting a muscle pattern the labels don't describe. The open hand is late and mixed with supination, and supination itself is this subject's weakest movement: decoded as supination for about a second of its four.

## References

1. B. Hudgins, P. Parker and R. N. Scott, "A new strategy for multifunction myoelectric control," *IEEE Transactions on Biomedical Engineering*, 1993.
2. K. Englehart and B. Hudgins, "A robust, real-time control scheme for multifunction myoelectric control," *IEEE Transactions on Biomedical Engineering*, 2003.
3. T. R. Farrell and R. F. Weir, "The optimal controller delay for myoelectric prostheses," *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 2007.
4. M. Atzori et al., "[Electromyography data for non-invasive naturally-controlled robotic hand prostheses](https://www.nature.com/articles/sdata201453)," *Scientific Data*, 2014.
5. M. Atzori et al., "[Building the NINAPRO database: a resource for the biorobotics community](https://elib.dlr.de/79298/1/inProc.2012.Atzori.Ninapro.pdf)," IEEE BioRob, 2012.
6. E. Scheme and K. Englehart, "Electromyogram pattern recognition for control of powered upper-limb prostheses: state of the art and challenges for clinical use," *Journal of Rehabilitation Research & Development*, 2011.
7. E. Scheme, B. Hudgins and K. Englehart, "Confidence-based rejection for improved pattern recognition myoelectric control," *IEEE Transactions on Biomedical Engineering*, 2013.
