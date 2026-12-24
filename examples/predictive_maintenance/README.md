<p align="center">
  <img src="figures/banner.svg" alt="Predictive Maintenance: naming the fault developing in a motor and gearbox from its vibration, months before it fails." width="100%">
</p>

> **Abstract.** Motors, pumps and gearboxes rarely fail without warning, but the warning is in the *pattern* of their vibration long before it shows in the overall level a traditional alarm watches. This example puts the pattern analysis on the sensor node: every few seconds of accelerometer data becomes a 64-band frequency fingerprint — the vibration spectrum plus the envelope spectrum that reveals bearing and gear impacts — and a 4,792-parameter network compares it with the fingerprint the same machine had when the sensor was installed. On 140 simulated machines run to failure it named the developing fault while it was still 3–7% of the way to failure, a median of 71 to 81 days' warning. Two traditional alarms watched the same machines: one on the machine's own vibration level, one on a fixed ISO 10816 limit. On bearing, gear and lubrication faults, they waited until the fault was nearly 90% developed, about 6 days before failure, or never fired at all. None of the three raised a false alarm in 5,858 days of healthy running. Training and test data come from a physics-based simulator, and those results should be read as a measure of it, not of a factory floor. On real run-to-failure bearings (the IMS dataset), a model trained on other bearings' healthy running plus synthetic faults warned about two days ahead of both outer-race failures, where overall-vibration alarms gave hours or nothing. It also drifted into false alerts on one of the eight bearings that never failed.

| | |
|---|---|
| **Task** | 8-way classification per snapshot: healthy, or one of seven developing faults; alert after 3 faulty snapshots in a row |
| **Data** | Physics-based simulator of a motor and gearbox (`machine_sim.c`): 400 training machines, every one slightly different; nothing to download |
| **Model** | 64-band spectral fingerprint + change from the machine's own baseline (128 inputs) → FC 32 → FC 16 → softmax 8; 4,792 parameters |
| **Hardware** | STM32U585 (Cortex-M33, 160 MHz) with an IIS3DWB wideband vibration sensor — ST's STWIN.box kit |
| **Result** | 99.38% snapshot accuracy; on 140 machines run to failure, alerts at 3–7% of failure severity (71–81 days' median warning, against 6–49 for a vibration-trend alarm); no false alarms in 5,858 healthy machine-days |

## 1. The problem

Motors, pumps, fans, compressors and gearboxes rarely fail without warning. A bearing defect, a loosening mount or a drying lubricant changes how a machine vibrates weeks or months before anything breaks — but in the *pattern* of frequencies first, not the overall level. The traditional vibration monitor watches one number, the RMS vibration velocity of ISO 10816 (now ISO 20816) [1], against a threshold. That number barely moves until damage is advanced, and for bearing, gear and lubrication faults it often moves only in the last few days.

Predictive maintenance closes that gap by analyzing the whole spectrum, and doing it on the sensor node itself pays off in practice. A vibration sensor sampling at kilohertz rates produces megabytes per hour per machine. A plant has hundreds of machines, many of them running on battery-powered or low-bandwidth wireless nodes. A node that reduces each snapshot to "healthy" or "inner-race bearing defect, 100%" sends a few bytes instead, and it keeps working when the network is down.

## 2. The device

<p align="center">
  <img src="figures/device.svg" alt="A motor coupled to a gearbox on a base plate, with a sensor node stud-mounted on the motor's drive-end bearing housing. The node sends a diagnosis wirelessly to a plant maintenance system, which shows an inner-race bearing alert while the ISO 10816 velocity still reads zone A." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> The machine and the node this example targets. The node does all the signal processing and inference itself and reports a diagnosis, not raw vibration. Schematic, not to scale.</sub></p>

| Component | Part | Role |
|---|---|---|
| MCU | **STM32U585** | Cortex-M33 at 160 MHz with single-precision FPU and DSP instructions, 2 MB flash, 786 KB SRAM, low-power modes for battery operation |
| Sensor | **IIS3DWB** | ST's wideband vibration accelerometer: 3-axis, flat frequency response to 6 kHz, fixed 26.667 kHz output data rate. One axis is used; the firmware decimates by 4 to 6.67 kHz |
| Reference hardware | **STWIN.box** (STEVAL-STWBXCORE) | ST's industrial condition-monitoring kit, which pairs exactly these two parts |

Any Cortex-M4F/M7/M33 with ~100 KB of free RAM would do; nothing here is specific to the U5 beyond the compiler flags in the Makefile's `stm32` target.

## 3. The data

There's nothing to download. Public run-to-failure vibration datasets each cover one or two failure modes on one test rig; this example needs seven, at every severity from barely started to about to fail, on many different machines. So `machine_sim.[ch]` synthesizes them: raw acceleration samples, in g, at the rate the firmware reads them, from the physics of each fault's vibration signature.

The simulated machine is a common one: a 4-pole induction motor on 50 Hz mains (running at about 1,460 rpm, or 24.4 Hz, depending on load) driving a gearbox, with 6206 ball bearings. The seven failure modes are the ones listed in the article that motivated this example [2], each with a well-known vibration signature:

| Condition | What's physically happening | Where it shows up in the fingerprint |
|---|---|---|
| `IMBALANCE` | an off-center mass on the rotor | 1× running speed (24 Hz) grows |
| `MISALIGNMENT` | motor and gearbox shafts not collinear; the coupling flexes twice a revolution | 2× and 3× running speed grow |
| `LOOSENESS` | a loose foot or bearing fit; the response clips and rattles | a long comb of harmonics, plus half-orders (12 Hz, 37 Hz, ...) |
| `BEARING_OUTER` | a spall on the outer race; each passing ball strikes it | envelope spectrum: lines at the outer-race defect frequency (3.58×, ~87 Hz) |
| `BEARING_INNER` | a spall on the inner race, rotating in and out of the load zone | envelope spectrum: the inner-race defect frequency (5.42×, ~132 Hz), plus 1× from the modulation |
| `GEAR_TOOTH` | one cracked or chipped tooth on the pinion | sidebands around the gear-mesh frequency (23 teeth × 24 Hz = ~560 Hz); envelope line at 1× |
| `LUBRICATION` | a thinning oil film; metal-to-metal friction | the broadband high-frequency floor rises, with *no* periodicity in the envelope |

No two machines vibrate alike, even two of the same model off the same production line. The simulator varies every one: running speed (motor slip), residual imbalance (a 2.5× range), residual misalignment, gear-mesh level, the frequencies and damping of its structural resonances, noise floor, and sensor mounting gain.

<p align="center">
  <img src="figures/raw.svg" alt="Quarter-second traces of raw acceleration from one simulated machine: healthy, with an imbalance (a strong slow oscillation at running speed), with an outer-race bearing defect (sharp spikes from ball impacts), and with poor lubrication (a slightly rougher trace)." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> A quarter-second of raw acceleration from one simulated machine, healthy and with three faults at severity 0.5, all on the same scale — the input the node sees. An imbalance is obvious by eye; the bearing defect shows only as occasional spikes, and poor lubrication as a slightly rougher trace.</sub></p>

## 4. Method

### 4.1 The fingerprint

`vibration_features.[ch]` runs on the device. Each snapshot is 8 frames of 4,096 samples (about 4.9 seconds), and each frame passes through three FFTs (`../../fft.[ch]`):

1. **Vibration spectrum.** Hann window, 4,096-point FFT: 1.63 Hz per bin, 0 to 3.3 kHz. The shaft-rate faults (imbalance, misalignment, looseness), the gear-mesh tone and the friction floor all live here.
2. **Envelope.** A bearing defect makes a tiny impact every time a ball passes over it. Each impact rings the machine's structural resonances at 1–3 kHz, and in the ordinary spectrum that's just a rise in the high-frequency floor, which looks the same as friction from poor lubrication. The information that tells them apart is *how often* the impacts happen. So the same FFT output is band-passed to 1–3.2 kHz with the negative frequencies removed, and an inverse FFT turns it into the analytic signal, whose magnitude is the envelope of the resonance ringing.
3. **Envelope spectrum.** The FFT of that envelope has a line at the impact repetition rate: the outer-race (~87 Hz) or inner-race (~132 Hz) defect frequency, or 1× for a damaged gear tooth that strikes once per revolution. Friction stays flat. This is the classic *envelope analysis* technique of vibration-based condition monitoring [3].

<p align="center">
  <img src="figures/spectra.svg" alt="Left: vibration spectra of one machine, healthy, with an outer-race bearing defect and with poor lubrication; both faults raise the 1 to 3.2 kilohertz resonance region. Right: envelope spectra of the same snapshots; the bearing defect shows sharp lines at 88 hertz and its second and third harmonics, 15 to 30 decibels above the floor, while lubrication and healthy stay flat." width="900">
</p>
<p align="center"><sub><b>Figure 3.</b> Why the envelope is needed. In the vibration spectrum (left) a bearing defect and poor lubrication both mostly raise the resonance region. In the envelope spectrum of that region (right) the bearing defect's impacts show as lines at its defect frequency and harmonics; friction has no repetition rate and stays flat. One simulated machine, severity 0.5, computed by <code>vibration_features.c</code>.</sub></p>

The two power spectra are averaged across the 8 frames (Welch's method [4]) and reduced to log energy in logarithmically spaced bands. The vibration spectrum gets 48 bands from 8 Hz to 3.2 kHz: single-bin bands around the shaft harmonics, ~13% wide up by the resonances. The envelope spectrum gets 16 bands from 8 Hz to 500 Hz. Each set is shifted to zero mean, so the sensor's mounting gain cancels out. The result is **64 numbers per snapshot**: the machine's fingerprint. The same pass also produces the ISO 10816 RMS velocity (10 Hz–1 kHz, integrated from the spectrum), which is used only for comparison.

### 4.2 Past and present: the baseline

A machine whose 1× peak is 50% higher than average may be developing an imbalance, or it may simply have been built that way. `health_monitor.[ch]` (also on-device) resolves that the way a vibration analyst would: by comparing the machine with itself. The first 4 snapshots after installation are averaged into a **baseline fingerprint**, 64 floats that the firmware keeps in flash. After that, the model gets 128 inputs: the present fingerprint, and the present fingerprint minus the baseline — how far this machine has moved from its own past. An alert is raised once snapshots have been classified as faulty 3 times in a row, so a single noisy snapshot never sends anyone out to the machine.

<p align="center">
  <img src="figures/fingerprint.svg" alt="Heatmap of the change in each of the 64 fingerprint bands from one machine's baseline for each condition at severity 0.5. Imbalance raises the bands around 24 hertz, misalignment those around 50 and 75 hertz, looseness a wide low-frequency range, the bearing faults specific envelope bands and the resonance region, the gear tooth the mesh region, lubrication the high-frequency bands. The ISO 10816 velocity stays between 1.37 and 1.44 millimeters per second for the bearing, gear and lubrication faults, the same as healthy." width="900">
</p>
<p align="center"><sub><b>Figure 4.</b> What the network sees: the change in each fingerprint band from one simulated machine's commissioning baseline, for each condition at severity 0.5 (mean of 4 snapshots). Each half of the fingerprint is shifted to zero mean, so energy gained in some bands shows as a small loss in the rest. In brackets, the ISO 10816 velocity of the same snapshots: for the bearing, gear and lubrication faults it hasn't moved from healthy.</sub></p>

`train --present-only` trains the same network on the present fingerprint alone (64 inputs), so what the baseline is worth is measured rather than assumed ([section 5.3](#53-what-the-baseline-is-worth)).

### 4.3 Network

<p align="center">
  <img src="figures/architecture.svg" alt="Pipeline: IIS3DWB accelerometer at 26.7 kHz decimated to 6.67 kHz, into a Hann-windowed 4096-point FFT, splitting into a 48-band vibration spectrum and a 16-band envelope spectrum (1-3.2 kHz band, inverse FFT, magnitude of analytic signal, FFT), combined into a 64-value fingerprint. The first 4 fingerprints are averaged into a baseline kept in flash. The input layer takes 128 values: the present fingerprint and present minus baseline. Then FC 32 GELU, FC 16 GELU, 8-way softmax output, and an alert after 3 faulty snapshots in a row." width="900">
</p>
<p align="center"><sub><b>Figure 5.</b> The pipeline, all of it on the STM32. The baseline (yellow) is captured once, at commissioning, and kept in flash.</sub></p>

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 128 | 64-band present fingerprint + 64-band change from the machine's baseline (64 with `--present-only`) |
| 1 | FC | 32 | GELU |
| 2 | FC | 16 | GELU |
| 3 | Output | 8 | Softmax over {HEALTHY, IMBALANCE, MISALIGNMENT, LOOSENESS, BEARING_OUTER, BEARING_INNER, GEAR_TOOTH, LUBRICATION} |

4,792 trainable parameters, one of the simplest networks in this repository's examples, and the reason is worth noting: the hard part — turning 33,000 raw samples into a few dozen numbers that capture what matters — is done by signal processing that's been understood for decades, and the history the problem needs is supplied by the baseline rather than learned by a recurrent layer. What's left for the network is drawing boundaries in a 128-dimensional space that's already well organized.

## 5. Results

`train` and `test` each simulate their machines from a random seed (`NN_SEED`, see [`../README.md`](../README.md)), so `test` scores machines that weren't in training. The run shown is seed 1 for both, and [appendix B](#appendix-b-program-output) has its full output. Over seeds 1–20, each training a model and testing it on its own draw of machines, snapshot accuracy was 99.38–99.88%, every model warned in time on all 140 machines, its diagnosis at the first alert was right on 129–140 of them, and none raised a false alarm.

### 5.1 Snapshot accuracy

On 1,600 snapshots of 100 unseen machines, at fault severities from 0.05 to 1, accuracy is **99.38%** overall. At the earliest severities in the test (0.05–0.10, where the fault's energy is a small fraction of what it will be at failure) it's 91%, and 99.7–100% above that.

<p align="center">
  <img src="figures/confusion.svg" alt="Confusion matrix of actual condition against the model's answer for 1,600 snapshots. Nearly every snapshot is on the diagonal. The 10 mistakes: one healthy snapshot called imbalance and two called gear tooth, two imbalance, one looseness and two inner-race snapshots called healthy, and two lubrication snapshots called inner race." width="560">
</p>
<p align="center"><sub><b>Figure 6.</b> Snapshot confusion matrix, 1,600 snapshots of 100 unseen machines. The model doesn't just flag a problem, it names it. Eight of its ten mistakes are between healthy and a fault. The other two confuse the two faults that look most alike, lubrication and an inner-race defect.</sub></p>

### 5.2 Run to failure

Run to failure is the result that matters: each simulated machine is commissioned, runs healthy, then develops a fault that grows until it fails on day 120, with one snapshot a day through the firmware's alert logic. Two traditional alarms on the overall RMS velocity watch the same machines on the same days, each held for the same 3 days as the model's alert:

- **ISO alarm:** a fixed limit, 2.8 mm/s. That's the ISO 10816-3 / 20816-3 zone B/C boundary for medium-sized machines on rigid foundations [1], and the usual setpoint for a threshold monitor.
- **Trend alarm:** the machine's own normal level, learned over its first week, doubling. This is how a trending vibration monitor is commonly set up. Healthy machines here run at about 0.5 mm/s, so this alarm fires at about a third of the ISO limit, and it's the tougher comparison.

<p align="center">
  <img src="figures/life.svg" alt="Two simulated machines followed from installation to failure on day 120. Top, an imbalance developing from day 25: the model alerts on day 55, the trend alarm on day 73, the ISO alarm on day 116. Bottom, an inner-race bearing defect developing from day 25: the model alerts on day 43, 77 days before failure, while it is still wavering between the inner race and lubrication; the velocity stays flat at about 0.5 millimeters per second until about day 105, so the trend alarm fires on day 115 and the ISO alarm never does." width="900">
</p>
<p align="center"><sub><b>Figure 7.</b> Two machines from installation to failure (<code>monitor model.txt IMBALANCE 42</code> and <code>monitor model.txt BEARING_INNER 42</code>). The black line is the overall vibration the two traditional alarms watch; the gray area is how far the fault has developed. An imbalance raises the overall level from the start, so the alarms get there eventually. A bearing defect doesn't, until the last two weeks.</sub></p>

<p align="center">
  <img src="figures/warning.svg" alt="Horizontal bars of median warning before failure, in days, for the model, the trend alarm and the ISO alarm on each fault. Model: imbalance 71, misalignment 79, looseness 81, outer race 74, inner race 72, gear tooth 73, lubrication 75, warning on all 20 machines each. Trend alarm: 49, 36, 40, then 6 days for each of the bearing, gear and lubrication faults, warning on all 20 machines each. ISO alarm: 21, 17, 27, 2, 3, 2 and 2 days, warning on 16, 15, 16, 9, 8, 5 and 7 of 20 machines." width="900">
</p>
<p align="center"><sub><b>Figure 8.</b> Median warning before failure, 20 simulated machines per fault. The model and the trend alarm warned on every machine; the ISO alarm's median is over the machines it warned on at all, given in brackets.</sub></p>

Over 140 simulated machines run to failure, the model raised an alert on every one, with a median of **71 to 81 days' warning** depending on the fault. Its diagnosis at the first alert was right 134 times out of 140. The six misses were adjacent conditions at the very first alert: three outer-race bearing defects first called lubrication and two lubrication faults first called an inner-race defect, which at the earliest stage are all mostly a rise in high-frequency energy, the defect's repetition rate only standing out in the envelope a few days later; and one inner-race defect first called a gear tooth, another fault that shows as repeated impacts. The model then corrected itself. Across 5,858 days of healthy running (160 machines), it raised **no false alarms**, and neither did either traditional alarm.

The trend alarm does well on the faults that raise low-frequency vibration (imbalance, misalignment, looseness): it warned on every machine, a month or more before failure, but still 22–43 days after the model. The ISO alarm, with its fixed limit, comes weeks later still and misses a fifth to a quarter of these failures. On the four faults whose early signature is high-frequency or periodic-impact energy, the overall level barely moves until the last two weeks. The trend alarm gives 6 days' notice, and the ISO alarm misses most failures outright. That matches what condition-monitoring practice says about overall-level alarms and rolling-element bearings.

**How many days of warning depends on how fast faults grow.** The simulator grows each fault quadratically from onset to failure; real wear often spends longer near zero and accelerates harder at the end. So `test --exponential` reruns the same machines with exponential growth (severity 0.08 halfway to failure). The model's median warning drops to 51–68 days, the trend alarm's to 17–27 days on the low-frequency faults and 1 day on the rest (and it misses 4–6 of 20), and the ISO alarm misses 6–8 of 20 low-frequency failures and all but 1–2 of the rest. The number that doesn't depend on the curve is **how far the fault had developed when each alarm fired**:

<p align="center">
  <img src="figures/detection.svg" alt="Dot plot of the fault severity when each alarm first warned, from 0 (no fault) to 1 (failure), per fault, with filled dots for quadratic growth and hollow for exponential. The model fires at 2 to 7 percent of failure severity on every fault under both curves. The trend alarm fires at 25 to 44 percent on imbalance, misalignment and looseness and at 88 to 95 percent on the bearing, gear and lubrication faults. The ISO alarm fires at 63 to 87 percent on the low-frequency faults and, on the others, most machines failed first." width="900">
</p>
<p align="center"><sub><b>Figure 9.</b> Fault severity when each alarm first warned (median of 20 machines; 0 = no fault, 1 = failure), with quadratic (filled) and exponential (hollow) fault growth. "Failed first" means most of the 20 machines failed before that alarm fired.</sub></p>

The model fires at 2–7% of failure severity on every fault, under both curves: the stage where the bearing defect is a pit, not a crater. The trend alarm waits for 25–44% on the low-frequency faults and 88–95% on the others. In days, that's whatever a given machine's wear curve makes it. In maintenance terms, it's the difference between ordering a bearing for the next planned shutdown and stopping the line.

### 5.3 What the baseline is worth

<p align="center">
  <img src="figures/baseline.svg" alt="Grouped bars comparing the model with and without the baseline. Accuracy at severity 0.05 to 0.10: 91 versus 61 percent; at 0.10 to 0.20: 100 versus 87; overall: 99.38 versus 96; diagnosis right at first alert: 96 versus 93 percent. Machines falsely alarmed: 0 versus 8 of 160." width="900">
</p>
<p align="center"><sub><b>Figure 10.</b> The same network trained and tested with the baseline (128 inputs) and on the present fingerprint alone (<code>train --present-only</code>, 64 inputs), both with seed 1, so on the same test machines.</sub></p>

| | With baseline (128 inputs) | Present fingerprint only (64 inputs) |
|---|---|---|
| Snapshot accuracy, overall | 99.38% | 95.81% |
| Snapshot accuracy, severity 0.05–0.10 | 91.4% | 61.4% |
| Snapshot accuracy, severity 0.10–0.20 | 100.0% | 87.0% |
| Diagnosis right at first alert (run to failure) | 134 / 140 | 130 / 140 |
| Median warning, imbalance | 71 days (severity 0.07) | 55 days (severity 0.24) |
| Median warning, lubrication | 75 days (severity 0.06) | 61 days (severity 0.14) |
| False alarms, healthy running | **0** machines | **8 of 160** machines (125 alert-days in 5,858) |

Without the baseline, the model has to decide whether a machine's 1× level or high-frequency floor is abnormal by comparing it with every other machine it trained on. Machines legitimately differ by more than an early fault changes them. So it waits until imbalance and lubrication faults are about two and a half (lubrication) to three (imbalance) times as advanced, takes other faults for imbalance more often, and occasionally decides a healthy machine with an unusually strong 1× or a lively resonance is faulty: 8 machines falsely alarmed where the baseline model had none, and 2–25 for every one of seeds 1–20. A false alarm sends a technician to a healthy machine, and after a few of them people start ignoring the alerts, so this is the cost that matters most in practice. Faults that add something new rather than changing the size of something already there — envelope-spectrum lines, half-orders, gear-mesh sidebands — are caught about as early either way.

Comparing a machine's frequency fingerprint now with the one it had when healthy is cheap: 64 floats of flash per machine and one subtraction per input.

### 5.4 Real bearings: the IMS run-to-failure tests

Everything above is simulated. The IMS bearing dataset [5] is real: four bearings on one shaft, turned at a nominal 2,000 rpm by a belt-driven AC motor under a 6,000 lb radial load, each with an accelerometer on its housing, recorded for one second every 10 minutes until bearings failed. Three tests ran for 7 to 44 days. Two ended in an outer-race failure (test 2, bearing 1; test 3, bearing 3). One ended with an inner-race defect on bearing 3 and a roller defect on bearing 4 (test 1); the model has no class for a roller defect. `ims.c` runs the recordings through the same `vibration_features.[ch]` and `health_monitor.[ch]` as the firmware. Each recording is resampled from 20 kHz to the device's 6.67 kHz and gives two overlapping frames, and four consecutive recordings (40 minutes) make one 8-frame snapshot. Each bearing's first 4 snapshots are its baseline, and an alert again needs 3 faulty snapshots in a row, here 2 hours. The same two traditional alarms watch the same snapshots.

The IMS results in this document (this section, figure 11, appendix B, and the real-bearing statements in the abstract and section 7) were measured before `../../fft.c`'s twiddle factors were made more accurate. The simulated results above were re-run after that change, which moved them slightly; these have not been re-run yet, so their exact counts may differ by a little.

**Trained on the simulator alone, the model failed.** The rig was configured in `machine_sim.c` (built with `MACHINE_IMS_RIG`, see `machine_sim.h`): its running speed, bearing geometry, no gearbox, 60 Hz mains. The resulting model alerted on 2–89% of the snapshots of bearings that never failed. Two features of the real rig weren't in the simulator, and both were set from the recordings, where they show in any healthy hour. The belt slips: the shaft turns at about 1,930 rpm, not 2,000, which puts its 1× right on the edge of a fingerprint band. And the drive motor's own 1×, at about 29 Hz, reaches the bearings as strongly as the shaft's and swings in level from one snapshot to the next. Both now vary in the simulated rig. Neither change was enough. A real machine's healthy spectrum, and how it drifts, is something a simulator gets only roughly right.

**Trained with real healthy running, it caught both outer-race failures about two days ahead.** That's what a deployment on a new kind of machine would actually have: weeks of healthy running from a few machines of that type, and no failures. So `ims crossval` trains, for each test, a model that has never seen any of that test's recordings. Half its training snapshots are the other two tests' bearings that never failed, up to 96 hours before each test's end so that no failure's early signs leak in, each compared with its own baseline. Each one is used as is (healthy), or with a synthetic fault added to its raw samples: defect impacts at the bearing's outer- or inner-race rate ringing a random resonance, friction bursts, or shaft-rate tones (`inject_fault()`). The other half are simulated rig machines.

<p align="center">
  <img src="figures/ims.svg" alt="The last seven days of the two real outer-race failures. Test 2, bearing 1: the ISO velocity stays around 0.7 millimeters per second until the last hours, so neither the ISO alarm nor the trend alarm fires; the model mostly says healthy until about 55 hours before the end, then another fault for a few hours, then outer race, with its alert held from 49 hours before the end. Test 3, bearing 3: the velocity stays near 0.6 until the last 10 hours; the trend alarm fires 2.5 hours before the end and the ISO alarm never; the model's alert is held from 58 hours before the end, first naming lubrication, then outer race for the last day." width="900">
</p>
<p align="center"><sub><b>Figure 11.</b> The two real outer-race failures' last week (<code>NN_SEED=1 ./ims crossval</code>; each scored by the model trained without its test). The black line is the overall vibration both traditional alarms watch. The strip is the model's answer for each 40-minute snapshot.</sub></p>

| Seeds 1–3 | Test 2, bearing 1 (outer race) | Test 3, bearing 3 (outer race) | Test 1, bearing 3 (inner race) |
|---|---|---|---|
| Model: first alert | 46–55 h before the end | 58 h (seed 1: a stray alert at 1,028 h) | throughout the run |
| Model: false alerts before the last 96 h | 0 of 98 snapshots | 0–10 of 1,444 | 59–227 of 429 |
| Model: last 48 h | alert on 69–72 of 72 snapshots, 67–69 of them naming the outer race | alert on 69–72 of 72, about 40 naming the outer race and the rest lubrication | alert on 35–41 of 41, nearly all naming lubrication |
| Trend alarm (2× its early level) | never | 2.5 h before the end | 9.4 h |
| ISO alarm (2.8 mm/s) | never | never | never |

On the outer-race failures, the overall vibration barely moved until the last few hours, so the ISO alarm never fired and the trend alarm gave 2.5 hours' notice at best. The model held its alert for the last two days on both, and named the right fault for most of them. On test 3 it called the fault lubrication for its first day: early on, an outer-race defect is mostly a rise in high-frequency energy, the same confusion as in section 5.2 on simulated machines.

The bearings that never failed show the cost. Before each test's last 96 hours, seven of the eight raised 0.1–2.4% false alerts between them. Test 3's bearing 4 alerted on 36–48% of its snapshots, from about 40% of the way into its 44 days, mostly calling it lubrication: its high-frequency floor drifted up. Test 1 is the ambiguous one. Its failing bearings alerted through much of the run. The dataset's documentation records only how each test ended, so it can't say whether those bearings were already damaged or just unusual. In the last day or two of a test, the bearings next to a failing one often alert too; they share its shaft.

So on two real run-to-failure bearings, with no data from the machine being monitored and no real failure in training, the model warned about two days ahead where the overall level gave hours or nothing, and named the right fault. It also showed what a deployment has to manage. A real bearing's healthy spectrum can drift by more than the model allows, so the baseline needs refreshing or the drift needs learning, and a few weeks of a machine type's own healthy running matter more than anything the simulator does. This rig ran its bearings far past their rated life under heavy load, which makes the warning hours to days rather than the simulated months.

## 6. Running on the device

`vibration_features.[ch]`, `health_monitor.[ch]`, `../../fft.[ch]` and `../../nn.[ch]` are the firmware. `train.c`, `test.c` and `monitor.c` call the same functions on the desktop; `machine_sim.[ch]` stands in for the machine and the sensor. `make stm32` compiles the firmware half for the Cortex-M33 (`-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os`):

```
   text	   data	    bss	    dec	    hex	filename
    442	      0	      0	    442	    1ba	stm32/fft.o
    418	     32	      0	    450	    1c2	stm32/health_monitor.o
  38301	      0	      0	  38301	   959d	stm32/nn.o
   1070	      0	      0	   1070	    42e	stm32/vibration_features.o
  40231	     32	      0	  40263	   9d47	(TOTALS)
```

Those are object sizes; linking with `--gc-sections` drops the parts of `nn.c` an inference-only device doesn't use (training, model file I/O). The example-specific code is under 2KB.

**Model in flash.** Quantize to int8 and export in the zero-copy inplace format (see the top-level README), then embed it with `xxd -i`:
```
../../quantize model.txt model_q.txt
../../export model_q.txt model_q.inplace --inplace
xxd -i model_q.inplace > model_q_inplace.h
```
That's **5,248 bytes** (19,232 as float32), and `nn_load_model_inplace()` runs it straight out of flash with no RAM copy of the weights. Quantization cost almost nothing here. Scored on the same test machines as float (`NN_SEED=1 ./test model_q.inplace`), `model_q.inplace` gave the same 99.38% snapshot accuracy as float, the same median warnings, the right diagnosis at the first alert on 134 of 140 machines, as float (one more outer-race machine right, one more lubrication machine wrong), and still no false alarms.

**RAM.** One `health_monitor_t` is about 67KB, almost all of it `vibration_features_t`'s FFT buffers and the two accumulated spectra (4,096 x 3 + 2,049 x 2 floats). Add one frame of samples per DMA buffer (16KB; double-buffered, 32KB) and the network (1,480 bytes of heap from `nn_load_model_inplace()`, measured, plus about 0.8KB of stack for the whole monitor). That's around 100KB of the U585's 786KB. A smaller part would need a smaller FFT (2,048 points halves it, at 3.3Hz resolution) or fixed-point buffers.

**Firmware loop.** `monitor.c`'s main loop is shaped like the firmware's. On the device it becomes:

```c
static health_monitor_t hm;                 // ~67KB, in .bss
nn_t *nn = nn_load_model_inplace(model_q_inplace, model_q_inplace_len);
health_monitor_init(&hm, nn->width[0]);
if (baseline_saved_in_flash())              // commissioned on an earlier boot
  health_monitor_set_baseline(&hm, saved_baseline);
for (;;) {
  sleep_until_next_snapshot();              // e.g. hourly; the MCU and sensor sleep in between
  for (int f = 0; f < VF_FRAMES_PER_SNAPSHOT; f++)
    health_monitor_add_frame(&hm, wait_for_accelerometer_frame()); // IIS3DWB FIFO -> SPI DMA, decimated by 4
  health_report_t report;
  health_monitor_end_snapshot(&hm, nn, &report);
  if (report.commissioning && hm.baseline_snapshots == HM_COMMISSIONING_SNAPSHOTS)
    save_baseline_to_flash(hm.baseline);
  else if (report.alert)
    transmit(report.condition, report.confidence, report.velocity_rms);  // a few bytes
}
```

The three functions not defined in this repository (`wait_for_accelerometer_frame()`, the flash helpers and `transmit()`) are the board-specific parts: the IIS3DWB driver (ST publishes one in its `STMems_Standard_C_drivers` repository), a decimating low-pass filter ahead of `health_monitor_add_frame()` (CMSIS-DSP's `arm_fir_decimate_f32()`), and whatever radio or bus the node reports over.

**Faster FFTs.** `../../fft.c` is portable C. With CMSIS-DSP available, `arm_rfft_fast_f32()` computes the same real-input transform several times faster, and it's a drop-in replacement at `vibration_features.c`'s three call sites. Either way the work runs once per snapshot (24 transforms of 4,096 points every few seconds at most), so for a node that takes one snapshot an hour, speed matters for battery life rather than for keeping up. Measured on the STM32U585 at 160 MHz (arm-none-eabi-gcc 16.2, `-Ofast`), `health_monitor_add_frame()` takes 22.7 ms a frame, about 20 ms of it the three 4,096-point FFTs, against the 614 ms the accelerometer takes to fill the next frame: under 4% of the core even when sampling without a break. Ending a snapshot, the int8 network included, takes 1.05 ms.

The firmware as a whole hasn't been run on hardware: the sizes above come from the cross-compiler, and the times from the library's functions run on the STM32U585 on their own.

## 7. Limitations

The numbers above measure a simulator, not a factory floor, and should be read that way:

- **The physics is textbook, and the levels are guesses.** Each fault's signature (which frequencies, which modulation, which resonances) follows the vibration-analysis literature. How strongly a fault shows at a given severity, how noisy real machines are, and the 0-to-1 severity scale itself are this simulator's choices. So does how fast a fault grows from onset to failure, which sets how many days any alarm's warning is worth (section 5.2 tries two curves). The size of the gap between the model and the traditional alarms depends on those choices. That a gap exists, and that it's largest for bearing, gear and lubrication faults, is well established in practice.
- **One fault at a time, on one machine type.** Real machines can develop two faults at once (misalignment often causes bearing wear), and other machine types have other speeds, bearings and gear ratios. A model for a different machine needs training on its own fault frequencies, or order-normalized fingerprints (bands at multiples of a measured running speed rather than fixed Hz) to generalize across speeds.
- **The baseline assumes a healthy start.** If a machine is commissioned with a fault already present, the baseline absorbs it. The present-fingerprint half of the input still sees the fault, but only as well as the `--present-only` model does.
- **Real data, so far, is one rig.** Section 5.4 is three run-to-failure tests of four bearings on one test rig: two outer-race failures caught, one inner-race failure and one healthy bearing unclear or wrong. A simulator-only model didn't carry over to it, and the version that did needed weeks of healthy running from bearings of the same type. More machines, and other datasets (FEMTO/PRONOSTIA run-to-failure, Case Western Reserve University's seeded faults), would say how far that generalizes.

## Appendix A. Build and run

```
cd examples/predictive_maintenance
make
```

| Command | What it does |
|---|---|
| `./train model.txt` | simulates 400 training and 80 validation machines (20 snapshots each) and trains — under a minute |
| `./test model.txt` | evaluates on 100 more unseen machines, then runs 160 more, 140 of them to failure, against the trend and ISO alarms |
| `./test --exponential model.txt` | the same, with faults growing exponentially rather than quadratically |
| `./monitor model.txt BEARING_INNER 42` | follows one machine from installation to failure, day by day (any condition name; the optional seed replays the same machine) |
| `./train --present-only model_present.txt` then `./test model_present.txt` | the no-baseline comparison model |
| `./ims crossval <data-dir>` | the real-bearing test (section 5.4): for each IMS test, trains a model without it and scores its bearings (needs the dataset, below; about 4 minutes) |
| `./ims score model_ims_test2.txt <data-dir> 2 1` | one bearing's run, snapshot by snapshot |
| `./train_ims model_rig.txt` then `./ims score model_rig.txt <data-dir>` | the simulator-only model for the IMS rig, which section 5.4 starts from (`./test_ims model_rig.txt` scores it on simulated rig machines) |
| `make stm32 ARM_CC=/path/to/arm-none-eabi-gcc` | cross-compiles the on-device code for the STM32U585 and reports its size (needs only `arm-none-eabi-gcc` — STM32CubeIDE bundles one) |

**The IMS dataset** (1 GB) is the NASA prognostics data repository's "IMS Bearings", [https://data.nasa.gov/dataset/ims-bearings](https://data.nasa.gov/dataset/ims-bearings). Download `IMS.zip`, unzip it, and extract the three `.rar` archives inside into one directory, which is `<data-dir>` (about 6 GB):
```
unzip IMS.zip && cd IMS && for t in 1st 2nd 3rd; do unrar x ${t}_test.rar; done
```
That gives `1st_test/`, `2nd_test/` and `4th_test/txt/`; the last is the third test, despite its name.

The figures in this document are generated by `tools/docs/predictive_maintenance.py`, which runs the example's own simulator and feature extractor (and, for figure 7, trains the seed-1 model). Figure 11 needs the dataset: `--ims <data-dir>`.

## Appendix B. Program output

Training log (`NN_SEED=1 ./train model.txt`; the per-condition fingerprint changes come first, the "look at your data" step):
```
Random seed: 1 (NN_SEED=1 repeats it)
Largest fingerprint changes from one machine's baseline, at severity 0.5
(spectrum = vibration spectrum band, envelope = envelope spectrum band; change in log10 energy):
  HEALTHY        (1.02 mm/s):  spectrum 20-23Hz +0.38  spectrum 41-47Hz +0.32  spectrum 11-13Hz +0.28
  IMBALANCE      (3.73 mm/s):  spectrum 560-635Hz +1.67  spectrum 24-28Hz +1.07  spectrum 23-24Hz +0.99
  MISALIGNMENT   (3.67 mm/s):  spectrum 47-52Hz +2.29  spectrum 67-76Hz +2.27  spectrum 41-47Hz +1.55
  LOOSENESS      (2.39 mm/s):  spectrum 11-13Hz +3.07  spectrum 13-15Hz +2.78  spectrum 36-41Hz +2.44
  BEARING_OUTER  (1.01 mm/s):  envelope 83-107Hz +1.71  envelope 138-179Hz +1.44  spectrum 1945-2202Hz +1.29
  BEARING_INNER  (0.98 mm/s):  envelope 107-138Hz +1.61  envelope 23-29Hz +1.59  spectrum 1945-2202Hz +1.24
  GEAR_TOOTH     (1.05 mm/s):  envelope 23-29Hz +1.27  spectrum 436-495Hz +1.13  spectrum 386-436Hz +0.98
  LUBRICATION    (1.09 mm/s):  spectrum 560-635Hz +0.91  spectrum 1945-2202Hz +0.88  spectrum 2495-2826Hz +0.84

Simulating 400 training machines and 80 validation machines (20 snapshots each)...
Creating new model.
train error, validation error, learning rate
0.23363, 0.10891, 0.01000
0.10010, 0.07108, 0.01000
0.07580, 0.23229, 0.01000
...
0.00584, 0.02919, 0.01000
No validation improvement for 10 epochs (best: 0.02636) -- stopping early.
Final (last epoch) train error: 0.005835, validation error: 0.029191
Best validation error (the model saved to disk): 0.026361
Validation accuracy (last epoch): 1270/1280 = 99.2%
Training epochs: 36
```

`NN_SEED=1 ./test model.txt`:
```
Model inputs: present fingerprint + change from baseline

Random seed: 1 (NN_SEED=1 repeats it)
Snapshot accuracy: 100 unseen machines, 16 snapshots each, fault severity 0.05-1.00
Confusion matrix (rows = actual, columns = predicted):
              HEALTH IMBALA MISALI LOOSEN BEARIN BEARIN GEAR_T LUBRIC 
HEALTHY          213      1      0      0      0      0      2      0  ( 98.6%)
IMBALANCE          2    183      0      0      0      0      0      0  ( 98.9%)
MISALIGNMENT       0      0    189      0      0      0      0      0  (100.0%)
LOOSENESS          1      0      0    207      0      0      0      0  ( 99.5%)
BEARING_OUTER      0      0      0      0    188      0      0      0  (100.0%)
BEARING_INNER      2      0      0      0      0    212      0      0  ( 99.1%)
GEAR_TOOTH         0      0      0      0      0      0    201      0  (100.0%)
LUBRICATION        0      0      0      0      0      2      0    197  ( 99.0%)
Overall accuracy: 1590/1600 = 99.38%

Fault accuracy by severity (0 = no fault, 1 = failing):
  0.05-0.10:   64/70   =  91.4%
  0.10-0.20:  162/162  = 100.0%
  0.20-0.40:  306/307  =  99.7%
  0.40-0.70:  419/419  = 100.0%
  0.70-1.00:  426/426  = 100.0%

Run to failure: 20 unseen machines per condition, failing on day 120 (onset day 10-40), one snapshot a day, quadratic fault growth.
Each alarm fires once its condition has held 3 days, and counts as a warning at least a day before failure.
  2x trend: RMS velocity >= 2x its day 1-7 average.  ISO: RMS velocity >= 2.8 mm/s.
                   Model diagnosis      Model   2x trend   2x trend        ISO        ISO
                  warned   correct    warning     warned    warning     warned    warning
IMBALANCE          20/20     20/20    71 days      20/20    49 days      16/20    21 days
MISALIGNMENT       20/20     20/20    79 days      20/20    36 days      15/20    17 days
LOOSENESS          20/20     20/20    81 days      20/20    40 days      16/20    27 days
BEARING_OUTER      20/20     17/20    74 days      20/20     6 days       9/20     2 days  (3 first called LUBRICATION)
BEARING_INNER      20/20     19/20    72 days      20/20     6 days       8/20     3 days  (1 first called GEAR_TOOTH)
GEAR_TOOTH         20/20     20/20    73 days      20/20     6 days       5/20     2 days
LUBRICATION        20/20     18/20    75 days      20/20     6 days       7/20     2 days  (2 first called BEARING_INNER)

Fault severity when each alarm first warned (0 = no fault, 1 = failing; median over all 20 machines,
"failed" = most of them failed before it warned):
                    Model   2x trend        ISO
IMBALANCE           0.074      0.250      0.707
MISALIGNMENT        0.034      0.408      0.755
LOOSENESS           0.028      0.353      0.629
BEARING_OUTER       0.054      0.884     failed
BEARING_INNER       0.061      0.892     failed
GEAR_TOOTH          0.056      0.879     failed
LUBRICATION         0.056      0.877     failed

False alarms (fired before any fault existed), over 5858 machine-days of healthy running on 160 machines:
  Model     0 machines, 0 alarm-days
  2x trend  0 machines, 0 alarm-days
  ISO       0 machines, 0 alarm-days
```

`monitor model.txt BEARING_INNER 42` — printed weekly, plus every day the model's output or the ISO alarm state changes:
```
Machine (seed 42): BEARING_INNER develops from day 25, fails on day 120.

Commissioned: baseline fingerprint averaged over 4 snapshots.

day  severity  ISO 10816 velocity       model says            model alert
  1     0.000   0.52 mm/s zone A         HEALTHY        100%  
  7     0.000   0.57 mm/s zone A         HEALTHY        100%  
...
 41     0.028   0.48 mm/s zone A         LUBRICATION     59%  
 42     0.032   0.53 mm/s zone A         BEARING_INNER   83%  
 43     0.036   0.50 mm/s zone A         LUBRICATION     63%  ALERT raised
 44     0.040   0.53 mm/s zone A         BEARING_INNER   63%  ALERT
 45     0.044   0.56 mm/s zone A         LUBRICATION     46%  ALERT
 47     0.054   0.50 mm/s zone A         BEARING_INNER   75%  ALERT
 49     0.064   0.50 mm/s zone A         BEARING_INNER  100%  ALERT
 56     0.106   0.49 mm/s zone A         BEARING_INNER  100%  ALERT
...
105     0.709   0.65 mm/s zone A         BEARING_INNER  100%  ALERT
112     0.839   1.06 mm/s zone A         BEARING_INNER  100%  ALERT
119     0.979   1.79 mm/s zone B         BEARING_INNER  100%  ALERT
120     1.000   2.01 mm/s zone B         BEARING_INNER  100%  ALERT
```

On this machine the alert was raised on day 43, 77 days before failure, while the model was still wavering between the inner-race defect and lubrication as the defect emerged; from day 47 it named the inner race every day. The ISO 10816 velocity never left the "acceptable" zones A and B, so a fixed-threshold monitor would have stayed silent until the bearing seized; a trend alarm would have fired on day 115 (figure 7).

`NN_SEED=1 ./ims crossval <data-dir>` (section 5.4; "hours before end" counts back from each test's last recording; measured with the earlier, less accurate FFT, see section 5.4):
```
Random seed: 1 (NN_SEED=1 repeats it)
Model for test 1: healthy recordings from 2.2 2.3 2.4 3.1 3.2 3.4 (test.bearing), plus simulated rig machines
  9600 training snapshots, 44 epochs, best validation error 0.0440: model_ims_test1.txt
IMS bearing dataset: 4 recordings per snapshot (8 frames), baseline = first 4 snapshots.
Alarms held 3 snapshots. Trend: RMS velocity >= 2x its average over the 7 snapshots after the baseline. ISO: >= 2.8 mm/s.

Test 1: 2156 recordings, 829 hours, 539 snapshots
  bearing 1 (no failure)              model: 538.5h before end  first said LUBRICATION     trend: never               ISO: never
                                      alert on 34 of 535 snapshots, naming LUBRICATION 34
  bearing 2 (no failure)              model: 649.0h before end  first said LUBRICATION     trend: never               ISO: never
                                      alert on 8 of 535 snapshots, naming BEARING_INNER 5 LUBRICATION 3
  bearing 3 inner race                model: 655.7h before end  first said LUBRICATION     trend: 9.4h before end     ISO: never
                                      alert on 327 of 535 snapshots, naming IMBALANCE 1 BEARING_INNER 1 LUBRICATION 325
  bearing 4 roller (no model class)   model: 816.3h before end  first said LUBRICATION     trend: never               ISO: never
                                      alert on 489 of 535 snapshots, naming LUBRICATION 489

Model for test 2: healthy recordings from 1.1 1.2 3.1 3.2 3.4 (test.bearing), plus simulated rig machines
  9600 training snapshots, 28 epochs, best validation error 0.0391: model_ims_test2.txt
IMS bearing dataset: 4 recordings per snapshot (8 frames), baseline = first 4 snapshots.
Alarms held 3 snapshots. Trend: RMS velocity >= 2x its average over the 7 snapshots after the baseline. ISO: >= 2.8 mm/s.

Test 2: 984 recordings, 164 hours, 246 snapshots
  bearing 1 outer race                model: 54.5h before end   first said LUBRICATION     trend: never               ISO: never
                                      alert on 77 of 242 snapshots, naming BEARING_OUTER 67 LUBRICATION 10
  bearing 2 (no failure)              model: 12.5h before end   first said BEARING_OUTER   trend: never               ISO: never
                                      alert on 19 of 242 snapshots, naming BEARING_OUTER 19
  bearing 3 (no failure)              model: never                                         trend: never               ISO: never
  bearing 4 (no failure)              model: 41.2h before end   first said LUBRICATION     trend: never               ISO: never
                                      alert on 53 of 242 snapshots, naming BEARING_OUTER 20 LUBRICATION 33

Model for test 3: healthy recordings from 1.1 1.2 2.2 2.3 2.4 (test.bearing), plus simulated rig machines
  9600 training snapshots, 24 epochs, best validation error 0.0555: model_ims_test3.txt
IMS bearing dataset: 4 recordings per snapshot (8 frames), baseline = first 4 snapshots.
Alarms held 3 snapshots. Trend: RMS velocity >= 2x its average over the 7 snapshots after the baseline. ISO: >= 2.8 mm/s.

Test 3: 6324 recordings, 1072 hours, 1581 snapshots
  bearing 1 (no failure)              model: 930.3h before end  first said IMBALANCE       trend: never               ISO: never
                                      alert on 7 of 1577 snapshots, naming IMBALANCE 1 BEARING_OUTER 6
  bearing 2 (no failure)              model: 286.8h before end  first said MISALIGNMENT    trend: never               ISO: never
                                      alert on 40 of 1577 snapshots, naming MISALIGNMENT 1 BEARING_OUTER 38 LUBRICATION 1
  bearing 3 outer race                model: 1027.7h before end first said MISALIGNMENT    trend: 2.5h before end     ISO: never
                                      alert on 97 of 1577 snapshots, naming IMBALANCE 1 MISALIGNMENT 10 BEARING_OUTER 40 LUBRICATION 46
  bearing 4 (no failure)              model: 671.5h before end  first said LUBRICATION     trend: never               ISO: never
                                      alert on 604 of 1577 snapshots, naming BEARING_OUTER 39 LUBRICATION 565
```

## References

1. ISO 20816-3:2022, "Mechanical vibration — Measurement and evaluation of machine vibration — Part 3: Industrial machinery with a power rating above 15 kW and operating speeds between 120 r/min and 30 000 r/min," International Organization for Standardization. It replaced ISO 10816-3:2009, whose zone boundaries it keeps; the ISO 10816 name is still the one most monitors and datasheets use.
2. "[Industrial predictive maintenance maximizes AI at the edge](https://embeddedcomputing.com/technology/ai-machine-learning/predictive-maintenence/industrial-predictive-maintenance-maximizes-ai-at-the-edge)," *Embedded Computing Design*.
3. R. B. Randall and J. Antoni, "Rolling element bearing diagnostics — A tutorial," *Mechanical Systems and Signal Processing*, 2011.
4. P. Welch, "The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms," *IEEE Transactions on Audio and Electroacoustics*, 1967.
5. J. Lee, H. Qiu, G. Yu, J. Lin and Rexnord Technical Services, "IMS Bearing Data Set," NSF I/UCR Center for Intelligent Maintenance Systems, University of Cincinnati, NASA Prognostics Data Repository, NASA Ames Research Center, 2007. Described in H. Qiu, J. Lee, J. Lin and G. Yu, "Wavelet filter-based weak signature detection method and its application on rolling element bearing prognostics," *Journal of Sound and Vibration* 289, 2006.
