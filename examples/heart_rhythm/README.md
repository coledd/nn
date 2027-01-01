<p align="center">
  <img src="figures/banner.svg" alt="Heart Rhythm Monitor: labelling every heartbeat of a single-lead ECG, fine-tuned to each wearer on the device." width="100%">
</p>

> **Abstract.** A wearable ECG monitor has to say, beat by beat, which heartbeats are normal and which are ectopic, starting too early from somewhere other than the heart's own pacemaker. Ectopic beats are rare, and every heart's normal beat looks different, so a classifier trained on some people does badly on others: the usual measure, sensitivity and positive predictivity on 22 patients a model never saw, is where published methods struggle. This example runs the whole monitor on the device: a Pan-Tompkins detector finds each beat in the ECG, and a 10,140-parameter one-dimensional convolutional network classifies it from its shape, its difference from the wearer's usual beat, and its timing, into the four AAMI EC57 classes. Trained on 18 patients of the MIT-BIH Arrhythmia Database and tested on 22 others, it caught 90.5% of ventricular ectopic beats (85.1% of its calls right) but only 42% of supraventricular ones (37–82% over five training seeds). Fine-tuned on the device on each patient's first 5 minutes of labelled beats, it caught 95.5% of ventricular (90.9% right) and 91.4% of supraventricular beats over the remaining 25 minutes, on every seed within 3 points. Half its supraventricular calls were still wrong, and more than 90% of those wrong calls came from two patients whose atrial fibrillation began after the first 5 minutes. On an STM32U585 it takes 4.7 ms a beat, and the whole monitor about 1.2% of the processor; the fine-tuning takes 42 seconds.

| | |
|---|---|
| **Task** | Find every heartbeat in a single-lead ECG and classify it as normal (N), supraventricular ectopic (S), ventricular ectopic (V) or fusion (F), as it arrives |
| **Data** | Real: the MIT-BIH Arrhythmia Database [1, 2, 3], 44 half-hour recordings from 43 people, every beat labelled by cardiologists. Split by patient: 18 to train, 4 to validate, 22 to test (de Chazal's DS1/DS2 [4]) |
| **Model** | The beat (0.7 s), its difference from the wearer's usual beat, and four timing features → three 1-D convolutions (1×7, 1×5, 1×5) → FC 32 → N/S/V/F; 10,140 parameters |
| **Hardware** | STM32U585 (Cortex-M33, 160 MHz), standing in for the microcontroller in an ECG patch or Holter monitor |
| **Result** | On patients it never saw: V caught 90.5%, S 42%. Fine-tuned on the device to each patient's first 5 minutes: V 95.5%, S 91.4%. 4.7 ms per beat on the device; fine-tuning 42 s |

## 1. The problem

The heart's own pacemaker, the sinus node, starts every normal beat. An **ectopic** beat starts somewhere else, early: in the atria or the junction above the ventricles (**supraventricular**, S), or in the ventricles themselves (**ventricular**, V). A few a day are harmless and nearly universal. Many, or runs of them, are a sign of heart disease, a risk of the arrhythmias that kill, and something a cardiologist wants counted. That's the job of a Holter monitor or an ECG patch: wear it for a day or two, and report every beat. A **fusion** beat (F) is a ventricular beat that collides with a normal one, and looks like a blend.

The two kinds of ectopic beat look different on an ECG:

- **A V beat** spreads through the ventricles the slow way, muscle to muscle, so its QRS complex is wide and oddly shaped. Its shape gives it away.
- **An S beat** reaches the ventricles through the normal wiring, so it looks almost exactly like a normal beat. What gives it away is **timing**: it comes early, then a pause. Sometimes its P wave, before the QRS, is a different shape, or hidden.

What makes it hard is that every heart's normal beat looks different. Electrode placement, body shape, bundle branch blocks and the heart's own anatomy change the shape from one person to the next more than an ectopic beat changes it within one person. A classifier trained on some people meets new shapes on everyone else. The standard test, ANSI/AAMI EC57 [5], scores sensitivity (Se, how many of a class's beats were caught) and positive predictivity (+P, how many of the beats called that class were that class), and the common protocol trains and tests on different patients [4]. Published methods do far better on the patients they trained on than on new ones, worst on S beats.

EC57 also allows the other way: a **patient-specific** classifier, adapted to each patient with a few minutes of their own labelled beats [6]. That's a natural fit for a device that can train: the monitor records the first minutes, a technician confirms its labels, and it fine-tunes itself to the wearer.

## 2. The device

The classifier runs where the ECG is: in the patch or recorder, on the microcontroller that samples it. This example times it on the same **STM32U585** (Cortex-M33 at 160 MHz) as the other examples, on ST's STWIN.box kit. The board has no ECG front end, so it replays a recording from flash (section 6); a real monitor would add an analog front end for the electrodes.

## 3. The data

**The MIT-BIH Arrhythmia Database** [1, 2] (PhysioNet, Open Data Commons Attribution License): 48 half-hour excerpts of two-lead ambulatory ECG recordings from 47 people, made at Boston's Beth Israel Hospital between 1975 and 1979, digitized at 360 samples a second with 11-bit resolution over ±5 mV. Two or more cardiologists labelled every beat independently and resolved their disagreements. It's the database EC57 names, and nearly every published beat classifier is tested on it. This example uses the **MLII lead** (a modified limb lead), which every record used here has, and maps the database's beat labels to the four AAMI classes [5]:

| Class | Database labels |
|---|---|
| N | normal, left and right bundle branch block, atrial and nodal escape |
| S | atrial premature, aberrated atrial premature, nodal premature, supraventricular premature |
| V | premature ventricular contraction, ventricular escape |
| F | fusion of ventricular and normal |

The four records with pacemakers (102, 104, 107, 217) are left out, as EC57 recommends, and so are the database's few unclassifiable beats (AAMI's fifth class, Q).

**Split, by patient** (de Chazal et al. [4]): DS1, 22 records, to train; DS2, the other 22, to test. Four DS1 patients are held out to choose when to stop training and how to fine-tune:

| | Records | N | S | V | F |
|---|---|---|---|---|---|
| Train | DS1 less the four below | 37,434 | 676 | 3,604 | 395 |
| Validate | 118, 124, 205, 220 | 8,206 | 223 | 126 | 16 |
| Test (DS2) | 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234 | 44,259 | 1,837 | 3,221 | 388 |

(Training and validation counts are of the beats the monitor found and matched to a label; the test counts are of every labelled beat in the records, found or missed, including the first seconds before the monitor classifies anything.) The classes are badly unbalanced: normal beats outnumber the rest 9 to 1, and S beats are spread unevenly. Record 232 alone has 1,382 of the test set's 1,837 S beats, and record 208 has 373 of DS1's 415 F beats. Records 201 and 202 are the same patient, one in each set, as in every study that uses this split.

## 4. Method

### 4.1 The front end: finding each beat

`ecg_monitor.[ch]` is the code that runs on the device. It takes the ECG one sample at a time, in millivolts:

1. **Halve the rate** to 180 Hz (a [1 2 1]/4 low-pass, then every other sample). Nothing a beat classifier needs is above 90 Hz.
2. **Remove the baseline**, which wanders with breathing and movement: subtract a 600 ms running median of a 200 ms running median, as de Chazal et al. did [4]. The first median removes the QRS complex and P waves, the second the T wave, leaving the baseline. Each running median is a sorted window updated one sample at a time.
3. **Detect each QRS complex** with the Pan-Tompkins algorithm [7]: a 5–15 Hz band-pass (two second-order Butterworth sections), a derivative, its square, and a 150 ms moving integral, whose peaks are QRS complexes when they clear an adaptive threshold set between the running signal and noise levels. A peak within 200 ms of the last beat is ignored; within 360 ms, it's a T wave if its steepest slope is less than half the last beat's. When no beat comes for 1.66 times the recent beat interval, the detector searches back for the largest peak it passed over, at half the threshold.
4. **Locate the R peak** as the largest deflection of the baseline-free signal within 55 ms of where the band-passed signal peaked.

A beat is classified once the next one has been found, so its following interval is known, and the baseline-free signal has caught up with the end of its window: about 0.9 s after the beat.

### 4.2 What the network sees

Each beat becomes a 1-D signal, one row of 126 samples, in six channels:

1. **The beat:** 0.25 s before the R peak to 0.45 s after (the P wave, the QRS complex and the T wave), divided by the size (largest absolute value) of the wearer's usual beat, so a person with small or large beats looks the same.
2. **Its difference from the wearer's usual beat**, on the same scale. The usual beat is a template the monitor keeps: the running mean of recent beats (a time constant of 32 beats), which a beat joins only if it's within 0.3 RMS of it, so a patient's frequent V beats don't become their template. After 32 unlike beats in a row, the template starts again from the latest beat. A V beat shows up here as a large difference; an S beat as almost none.
3. **Four timing features**, each a channel holding one value along the row: the intervals from the previous beat and to the next one (the RR intervals), and the mean of the last 8, each relative to the wearer's long-run mean interval (a time constant of 256 beats), and that long-run mean itself. An S beat comes early relative to the patient's own rhythm, which differs from one person to the next.

The first convolution is unpadded, so it sees each timing channel as a constant added at every position: the beat's shape and timing are weighed together from the first layer on, without a second input path the library doesn't have.

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 6 × 1 × 126 | beat, difference, 4 timing features |
| 1 | CNN | 8 × 1 × 120 | 1×7 kernel, unpadded, GELU |
| 2 | Max pool | 8 × 1 × 60 | 1×2 |
| 3 | CNN | 16 × 1 × 60 | 1×5 kernel, GELU |
| 4 | Max pool | 16 × 1 × 30 | 1×2 |
| 5 | CNN | 16 × 1 × 30 | 1×5 kernel, GELU |
| 6 | Max pool | 16 × 1 × 15 | 1×2 |
| 7 | FC | 32 | GELU |
| 8 | Dropout | 32 | 0.2, training only |
| 9 | Output | 4 | softmax: N, S, V, F |

10,140 parameters, 7,712 of them in the FC layer. The convolutions use the library's rectangular kernels: one row high, they slide along the signal as a 1-D convolution.

### 4.3 Training

`train.c` runs the monitor over every DS1 record exactly as the device will, and matches each beat it finds to the cardiologists' label for the beat within 150 ms (EC57's matching window). Each training step draws a class first (N 55%, S 20%, V 20%, F 5%), then a beat of that class, then varies it: its amplitude by 0.7–1.3 (on top of the scaling to the usual beat, as electrode contact varies), a baseline offset and tilt of up to 0.1 mV, 0.02 mV of noise, and its timing by up to 5%. Without the balancing, the network does well by calling nearly everything normal.

Cross-entropy, Adam at 3·10⁻⁴ in mini-batches of 32, 4,096 beats an epoch. The rate halves after 5 epochs without improvement on the validation patients, and training stops after 4 halvings: 35 epochs, 9 seconds on one desktop core, for seed 1. The validation error averages each class's cross-entropy, so each counts the same, over N, S and V. The four validation patients have only 16 F beats, too few to steer by, and they swung the stopping point at random when F was included.

The network learns the training patients far faster than it learns anything that carries over to new ones: validation error is usually lowest within the first few epochs. The low rate and small epochs give early stopping a fine enough grain to catch it.

### 4.4 Fine-tuning on the device

`ecg_monitor_fine_tune()` adapts the network to one wearer. The firmware keeps every beat it finds in the first 5 minutes (in 16-bit fixed point, 514 bytes a beat), and labels from a technician's review of them; here, the cardiologists' labels stand in. It then trains on them, varied as in training, mixed with **48 beats from other people** kept in flash (16 each of S, V and F from the training patients, evenly spaced through each class), for 5 passes at a rate of 2·10⁻⁴ with Adam in mini-batches of 16.

The schedule was chosen on the four validation patients, from 2 to 20 passes and rates of 10⁻⁴ to 2·10⁻³: short and gentle won. A patient's first 5 minutes are nearly all normal beats, and longer or faster fine-tuning teaches the network that nearly everything is. The kept beats were chosen there too: on validation, 16 a class drawn at random raised V sensitivity on all three models tried (from 58–85% to 74–86%), and more didn't help further. The evenly spaced set the firmware keeps, so that every build keeps the same beats, did less (66–81%, one model lower than without). On the test patients they don't help, as section 5.5 shows.

### 4.5 Scoring

`test.c` runs the monitor over each DS2 record and scores every beat as EC57 does: a beat found within 150 ms of a labelled one is scored as that class; a labelled beat the monitor missed counts against its class's sensitivity; a beat it found where there was none counts against the positive predictivity of whatever it was called. With `--adapt`, each record's first 5 minutes fine-tune a fresh copy of the model, and both models are scored on the remaining 25.

## 5. Results

`train` and `test` take a random seed (`NN_SEED`, see [`../README.md`](../README.md)). The results shown are the seed-1 model, tested with seed 1 (which drives the fine-tuning's draws and variations); [appendix B](#appendix-b-program-output) has their output. Every model was also trained with seeds 2–5, and the ranges are given.

<p align="center">
  <img src="figures/ecg.svg" alt="Nine seconds of record 223 with each beat's label above it: normal beats, one V beat, wide and misshapen, and one S beat that looks normal but comes early. Below, the patient's usual beat with the S and V beats overlaid, and each one's difference from it: the S beat's is almost flat, the V beat's large." width="100%">
</p>

**Figure 1.** Record 223 (a training patient), as the monitor's front end sees it. The S beat at 8 s has a normal shape and comes early; the V beat at 5.8 s is wide and misshapen. Below: the patient's usual beat (the mean of their first two minutes' normal beats) against both, and each one's difference from it, the network's second channel.

### 5.1 Finding the beats

Over the 22 test records, the Pan-Tompkins detector found **99.81%** of the 49,522 labelled beats, and 99.75% of what it found were beats. 125 false detections were mostly in record 105, whose recording is very noisy (87), and 35 of the 93 missed beats in record 210. Pan and Tompkins reported 99.3% of beats found on the whole database with their own detector [7]. Every result below includes the detector's mistakes; many published classifiers are scored on the cardiologists' beat positions instead.

### 5.2 The shared model, on patients it never saw

Every beat of every test record:

| | Se | +P |
|---|---|---|
| N | 95.0% (93.2–95.0% over seeds 1–5) | 97.1% (97.1–98.8%) |
| S | 42.4% (37.3–82.2%) | 29.1% (22.6–40.3%) |
| V | **90.5%** (87.7–92.3%) | **85.1%** (83.2–87.9%) |
| F | 23.5% (17.5–29.9%) | 25.4% (15.3–25.4%) |
| Accuracy | 92.2% (91.0–93.1%) | |

V beats generalize: their shape is unlike the wearer's usual beat in every patient. De Chazal et al.'s linear discriminants on two leads, scored the same way on the same split but on the cardiologists' beat positions, caught 77.7% of V beats with 81.9% of their calls right [4]. S beats don't. Sensitivity swings from 37% to 82% between seeds because one record, 232, holds three quarters of them: its patient's S beats outnumber their normal ones 3 to 1, and their rhythm is so slow, with pauses of up to 6 seconds, that an S beat often isn't early relative to the patient's mean interval. Whether a model calls 232's S beats S is close to a coin toss, and it decides the total. F beats barely carry over at all: nearly all of the training set's come from one patient (208).

### 5.3 Fine-tuned to the wearer

Each test record's last 25 minutes, by the shared model and by a copy fine-tuned on that record's first 5:

<p align="center">
  <img src="figures/results.svg" alt="Bar charts of sensitivity and positive predictivity for S, V and F beats, shared model against fine-tuned. Fine-tuning raises S sensitivity from 42% to 91%, V from 90% to 95%, F from 24% to 65%; positive predictivity from 27% to 54% for S, 84% to 91% for V, and 30% to 53% for F." width="100%">
</p>

**Figure 2.** Sensitivity and positive predictivity on DS2's last 25 minutes, seed 1, with the range over seeds 1–5.

| | Shared: Se | Shared: +P | Fine-tuned: Se | Fine-tuned: +P |
|---|---|---|---|---|
| N | 94.6% | 97.1% | **96.1%** (95.8–96.3%) | **99.5%** (99.4–99.5%) |
| S | 41.6% (38.5–81.1%) | 27.3% (22.4–39.0%) | **91.4%** (90.2–93.4%) | **54.3%** (52.8–54.5%) |
| V | 90.1% (87.4–91.9%) | 84.3% (83.2–87.4%) | **95.5%** (93.7–95.6%) | **90.9%** (89.3–93.3%) |
| F | 24.0% (18.1–30.6%) | 30.3% (14.6–30.3%) | **64.6%** (57.6–67.0%) | **52.8%** (41.9–60.0%) |
| Accuracy | 91.8% (90.7–92.7%) | | **95.6%** (95.3–95.8%) | |

Five minutes of the wearer's own beats lift every class, and the seeds agree: the fine-tuned models' S sensitivity spans 3 points where the shared models' spanned 43. The network has learned what an ectopic beat is relative to a patient's usual beat; the patient's own normal beats tell it what usual is. Record 232's S beats, the shared model's coin toss, are 99.8% caught once it has seen the patient's first 5 minutes.

### 5.4 Where the false S calls come from

Half the fine-tuned model's S calls are wrong, and nearly all of those are in two patients. Of the 1,187 normal beats called S, **1,126** are in records 202 and 222. Both patients go into atrial fibrillation or flutter after their first 5 minutes: the atria stop beating in order, and the ventricles follow at irregular intervals. In an irregular rhythm, many normal beats come early, and early is what the network has learned an S beat is. The fine-tuning data, from before the fibrillation began, has nothing to correct it with, and the shared model makes the same mistake (202 and 222 hold 51–64% of the normal beats it calls S, over whole records). Outside those two records, the fine-tuned model called 61 normal beats S, against 1,469 S beats caught.

A fifth timing feature, how irregular the last 8 intervals were before the beat, was tried to tell the two apart. Over three seeds it raised S's positive predictivity on two and lowered it on one, cost 4–6 points of S sensitivity, and left 310–580 false S calls in each of 202 and 222, so it's not in the final model. Recognizing atrial fibrillation is a rhythm-level question, over many beats, which a beat classifier is the wrong tool for; a monitor would run a separate detector and not count early beats as S during fibrillation.

### 5.5 What each part is worth

Each part of the method, removed in turn, seeds 1–3 (`./train --without`, `./test --without`, `./test --kept 0`):

| | Shared: S Se / +P | Shared: V Se / +P | Fine-tuned: S Se / +P | Fine-tuned: V Se / +P | Fine-tuned: accuracy |
|---|---|---|---|---|---|
| Everything | 37–82% / 23–38% | 89–91% / 83–88% | 90–91% / 54–55% | 94–95% / 89–93% | 95.6–95.8% |
| Without the difference from the usual beat | 50–70% / 29–35% | 89–90% / **69–78%** | 91–92% / 54–56% | 94% / 90–93% | 95.2–95.8% |
| Without the timing features | **2–3%** / 5–8% | 80–85% / 74–78% | 74% / **69–70%** | 88–90% / 91–95% | **96.1–96.3%** |
| Without the 48 kept beats (seeds 1–5) | — | — | 78–90% / 59–74% | 95–96% / 90–93% | **96.2–97.2%** |

- **The difference from the usual beat** is worth most to the shared model: without it, 22–31% of its V calls are wrong rather than 12–17%. Fine-tuning makes up for it, since the patient's own beats teach the network their usual shape directly.
- **The timing features** are the only way the shared model finds S beats at all: without them it catches 2–3%. Fine-tuned without them, it learns some patients' S beats by shape, and catches three in four, with far fewer false S calls: early beats in atrial fibrillation no longer look like S beats, as section 5.4 explains, and the accuracy is higher. It's a trade: a fifth fewer S beats caught, and more V beats missed, for S calls that are right 70% of the time instead of 54%.
- **The kept beats** were chosen on the validation patients, where they looked worth their 25 KB (section 4.4). On the test patients they didn't: V comes out the same without them, S sensitivity 1–14 points higher with them, and S's positive predictivity 6–20 points lower. Changing the choice after looking at the test set would be fitting to it, so they stay, and this is what they cost.

## 6. Running on the device

`ecg_monitor.[ch]` and `../../nn.[ch]` are the firmware; `train.c` and `test.c` call the same functions on the desktop. `make stm32` compiles them for the Cortex-M33 (`-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os`):

```
   text	   data	    bss	    dec	    hex	filename
   4710	      0	      0	   4710	   1266	stm32/ecg_monitor.o
  51030	      0	      0	  51030	   c756	stm32/nn.o
  55740	      0	      0	  55740	   d9bc	(TOTALS)
```

**Measured on the board.** On an STM32U585 at 160 MHz (the STEVAL-STWINBX1), `-Ofast`, with the seed-1 model loaded from flash into RAM (`nn_load_model_inplace_copy()`, since fine-tuning changes the weights), replaying the first 10 minutes of test record 233 from flash. The monitor found the same 512 beats in the first 5 minutes as the desktop, at the same R peaks, and every probability agreed with the desktop's to within 10⁻⁶.

| | |
|---|---|
| Front end, per sample (360 a second) | 10.6 µs |
| One beat's classification (`nn_predict()`) | **4.7 ms** |
| The whole monitor, on this record (about 100 beats a minute) | 1.2% of the processor |
| Fine-tuning on 512 beats and the 48 kept, 5 passes | **42 s** (15 ms a step) |
| The monitor's state (`ecg_monitor_t`) | 12.9 KB |
| The model, in flash | 40.8 KB |
| The kept beats, in flash | 24.7 KB |
| Heap, with the model loaded | 100 KB |
| Heap, at its peak during fine-tuning | 223 KB |
| The first 5 minutes' beats (512 here; room for 640) | 263 KB |

Built `-Os`, as `make stm32` builds it, a beat takes 5.2 ms, the whole monitor 1.3% of the processor, and fine-tuning 49 s, with the same beats and scores.

After fine-tuning, the board classified minutes 5–10 of the record: 368 of 369 normal beats, 129 of 131 V beats, and called both F beats V, as the desktop did.

The classification is where the time goes: 4.7 ms for about 124,000 multiply-adds, about 6 cycles each with the activations and pooling included. The three convolution layers take 90% of it, and their 2,400 GELUs a fifth of that. This core's floating-point multiply-add takes 3 cycles, 4 if it needs the last one's result, and can't overlap a load, so the library's convolution keeps 16 sums in registers at a time, 4 output channels by 4 positions, and loads each weight and input once for four of them: just under 5 cycles a multiply-add. It computes GELUs two at a time, each one's polynomial interleaved with the other's: 61 cycles a GELU, most of it a 14-cycle divide and the multiply-adds. Fine-tuning takes 42 s; the firmware has to keep sampling meanwhile (into a buffer, from an interrupt) or run it at a lower priority. Once fine-tuned, the 263 KB of beats can be freed.

**Firmware loop.** On the device, the monitor becomes:

```c
static ecg_monitor_t monitor;
static ecg_example_t first_minutes[640];
nn_t *nn = nn_load_model_inplace_copy(model_inplace, model_inplace_len); // writable: it will be fine-tuned
ecg_monitor_init(&monitor, nn);
int n = 0;
for (;;) {
  ecg_beat_t beat;
  if (ecg_monitor_step(&monitor, read_ecg_millivolts(), &beat)) {
    report_beat(beat.r, beat.label);
    if (n < 640 && collecting_first_minutes())
      ecg_example(beat.window, beat.feature, beat.label, &first_minutes[n++]); // relabelled from the review
  }
  if (review_received()) // a technician's labels for the first 5 minutes
    ecg_monitor_fine_tune(nn, first_minutes, n, kept_beats, ECG_KEPT, ECG_FINE_TUNE_EPOCHS, ECG_FINE_TUNE_RATE);
}
```

## 7. Limitations

- **Old recordings, few people.** The database is 44 half-hours from 43 people, recorded on analog Holter tape in the late 1970s. Today's patches record different leads, through different electrodes, with different noise, and from far more varied patients. A real product would be trained and validated on its own device's recordings.
- **Fine-tuning needs labels.** The 5 minutes' labels here are the cardiologists'. In practice someone has to review the monitor's first minutes: the monitor's own calls, corrected. A review that misses ectopic beats teaches the network to miss them too.
- **Atrial fibrillation.** As section 5.4 shows, normal beats in atrial fibrillation are called S. A monitor needs a rhythm-level detector to recognize fibrillation and stop counting early beats as ectopic during it.
- **F beats.** Too few, and nearly all from one patient in training. Even fine-tuned, a third of fusion beats are missed.
- **One test set, scored once per seed.** The fine-tuning schedule and the kept beats were chosen on four validation patients, which section 5.5 shows didn't carry over for the kept beats. Twenty-two test patients, one of whom holds most of the S beats, is a small sample.
- **Not a medical device.** This is an example of the library, not a diagnostic tool.

## Appendix A. Build and run

The data is the *MIT-BIH Arrhythmia Database* [1, 2, 3] on PhysioNet (doi:10.13026/C2F305, Open Data Commons Attribution License v1.0). `make` downloads it (a 77 MB zip) and keeps the 48 records' header, signal and annotation files in `dataset/`:

```
cd examples/heart_rhythm
make
```

| Command | What it does |
|---|---|
| `./train dataset model.txt` | trains the classifier on DS1 — about 10 seconds |
| `./train --without template dataset model.txt` | the same, without the difference from the usual beat (or `rhythm`: without the timing features) |
| `./test model.txt dataset` | the shared model on every DS2 beat |
| `./test --adapt model.txt dataset` | fine-tunes to each DS2 record on its first 5 minutes, and scores both models on the rest — about 5 seconds |
| `./test --adapt --kept 0 model.txt dataset` | the same, fine-tuning without the 48 kept beats |
| `./test --adapt --validation model.txt dataset` | the same, on the four validation patients |
| `./test --adapt --epochs 10 --rate 0.0001 model.txt dataset` | the same, with another fine-tuning schedule |
| `make stm32 ARM_CC=/path/to/arm-none-eabi-gcc` | cross-compiles the on-device code for the STM32U585 and reports its size |

A model trained `--without` something must be tested `--without` it too. The figures in this document are generated by `tools/docs/heart_rhythm.py`.

## Appendix B. Program output

`NN_SEED=1 ./train dataset model.txt`, first and last lines:
```
Random seed: 1 (NN_SEED=1 repeats it)
Training beats (18 DS1 records): N 37434, S 676, V 3604, F 395
Validation beats (records 118 124 205 220): N 8206, S 223, V 126, F 16
Creating new model.
epoch, train error, validation error, learning rate
1, 1.1718, 1.0360, 0.0003
...
35, 0.1688, 0.8089, 1.875e-05
Final (last epoch) train error: 0.1688, validation error: 0.8089
Best validation error (the model saved to disk): 0.5899
Training epochs: 35
```

`NN_SEED=1 ./test --adapt model.txt dataset`:
```
Random seed: 1 (NN_SEED=1 repeats it)
Each record's beats found, and the fine-tuned model's sensitivity per class (%), and normal beats called S and V:
record   beats   missed  false      N      S      V      F   N->S   N->V
100       2264        0      0  100.0  100.0  100.0      -      0      0
103       2076        1      0   99.8   50.0      -      -      2      0
105       2563       20     87   93.3      -   93.1      -     39     80
111       2116        1      1   99.7      -  100.0      -      1      3
113       1787        0      0   99.5  100.0      -      -      8      0
117       1529        0      0  100.0  100.0      -      -      0      0
121       1855        1      0   99.7  100.0  100.0      -      1      2
123       1512        3      0  100.0      -    0.0      -      0      0
200       2591        2      2   99.8   39.3   97.9    0.0      2      1
202       2129        5      0   68.0   81.8   93.3    0.0    542      1
210       2639       35      5   99.8   50.0   79.3    0.0      1      1
212       2738        0      0  100.0      -      -      -      0      0
213       3238        2      0   98.5   44.4   80.0   69.1      0      0
214       2253        3      0  100.0      -   98.1    0.0      0      0
219       2146        0      0   99.8    0.0   90.2      -      2      0
221       2419        2      0   99.9      -   99.1      -      0      0
222       2473        7      6   65.9   77.0      -      -    584     18
228       2045        8     20   99.4   33.3   98.7      -      3      0
231       1564        0      0  100.0      -      -      -      0      0
232       1775        0      4   98.1   99.8      -      -      1      5
233       3068        2      0   99.9   50.0   98.6    0.0      0      1
234       2742        1      0  100.0   52.0   66.7      -      1      0

Beat detection: Se 99.81%, +P 99.75% (93 of 49522 beats missed, 125 false detections)

Shared model, after each record's first 5 minutes:
            called N  called S  called V  called F    missed      Se
  N beats     34899      1600       219       127        34   94.63%
  S beats       820       668       108         2         9   41.57%
  V beats        33       170      2419        30        32   90.13%
  F beats       186         1        28        69         4   23.96%
  no beat        12         7        96         0          
  +P         97.08%    27.31%    84.29%    30.26% 
  Accuracy (of annotated beats): 91.79%

Fine-tuned to each patient on their first 5 minutes, scored on the rest:
            called N  called S  called V  called F    missed      Se
  N beats     35432      1187       112       114        34   96.08%
  S beats        72      1469        43        14         9   91.41%
  V beats        26        25      2563        38        32   95.49%
  F beats        77         1        20       186         4   64.58%
  no beat        10        23        82         0          
  +P         99.48%    54.31%    90.89%    52.84% 
  Accuracy (of annotated beats): 95.64%
```

## References

1. G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Engineering in Medicine and Biology Magazine, vol. 20, no. 3, pp. 45–50, 2001.
2. G. B. Moody and R. G. Mark, "MIT-BIH Arrhythmia Database" (version 1.0.0), PhysioNet, 2005. doi:10.13026/C2F305
3. T. Pollard et al., "PhysioNet," Nature Health, 2026. doi:10.1038/s44360-026-00096-z
4. P. de Chazal, M. O'Dwyer and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Transactions on Biomedical Engineering, vol. 51, no. 7, pp. 1196–1206, 2004.
5. ANSI/AAMI EC57, "Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms," Association for the Advancement of Medical Instrumentation.
6. S. Kiranyaz, T. Ince and M. Gabbouj, "Real-time patient-specific ECG classification by 1-D convolutional neural networks," IEEE Transactions on Biomedical Engineering, vol. 63, no. 3, pp. 664–675, 2016.
7. J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," IEEE Transactions on Biomedical Engineering, vol. BME-32, no. 3, pp. 230–236, 1985.
