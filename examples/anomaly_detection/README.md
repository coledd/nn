<p align="center">
  <img src="figures/banner.svg" alt="Anomaly Detection: learning one machine's normal vibration on the sensor itself, and flagging any change, with no fault data." width="100%">
</p>

> **Abstract.** [Predictive maintenance](../predictive_maintenance/README.md) names a developing fault, but only one it was trained on, and training takes examples of every fault on the kind of machine being monitored, which almost nobody has. This example needs none. The sensor node learns what its own machine's vibration looks like during its first days of running, then flags anything that doesn't look like that. It reuses predictive maintenance's 64-band fingerprint. An autoencoder, a 4,744-parameter network trained to reproduce its input through an 8-number bottleneck, is pretrained on 300 simulated healthy machines and fine-tuned to its own machine on the device, in 2.5 seconds on an STM32U585. On simulated machines run to failure, at the device's real rate of one snapshot every 40 minutes, it caught every one of 140 developing faults while they were 2–26% of the way to failure, with no false alarm in 5,777 healthy machine-days. A classifier trained on these exact faults warns earlier, at 2–5%. Trained without the fault it then met, the same classifier never warned on any of the imbalance or misalignment machines, and warned 1.2 to 10 times later on the rest. On the real IMS run-to-failure bearings, the monitor caught all three failures 49–70 hours ahead, where overall-vibration alarms gave hours or nothing. Getting there took two detectors rather than one. Real machines drift, so a monitor that only remembers its first days ends up alarming on the drift. A monitor that keeps relearning normal absorbs any fault that grows slowly enough. So one detector relearns daily and catches changes over hours to days, and a second, much simpler one never relearns and catches slow wear.

| | |
|---|---|
| **Task** | Flag any change from one machine's own normal vibration, with no fault data; alert after 3 abnormal snapshots in a row |
| **Data** | Healthy running only: 300 simulated machines to pretrain, and each machine's own first 200 snapshots on the device. Tested on simulated faults (`../predictive_maintenance/machine_sim.c`) and the real IMS run-to-failure bearings |
| **Model** | 64-band fingerprint, standardized per machine → FC 32 → FC 8 → FC 32 → 64 (autoencoder); 4,744 parameters; fine-tuned and refreshed on the device. Plus a z-score against the commissioning statistics, never refreshed |
| **Hardware** | STM32U585 (Cortex-M33, 160 MHz) with an IIS3DWB wideband vibration sensor — ST's STWIN.box kit |
| **Result** | 140 of 140 simulated faults caught at 2–26% of failure severity, no false alarms in 5,777 healthy machine-days; all three IMS failures caught 49–70 hours ahead; commissioning 2.5 s and a daily refresh 0.6 s on the device |

## 1. The problem

A classifier that names faults has to be shown them first. [Predictive maintenance](../predictive_maintenance/README.md) gets its seven faults from a simulator, and it showed what that costs on real bearings: a model trained on the simulator alone failed, and the one that worked needed weeks of healthy running from bearings of the same type. A plant with a new pump, fan or gearbox has neither a fault library nor a simulator for it. It does have the machine, running healthy, from the day the sensor goes on.

Anomaly detection asks a smaller question: *is this machine still vibrating the way it did when it was healthy?* It can't say which fault is developing, only that something changed and roughly where in the spectrum. But it can be set up on any machine with no data beyond the machine's own first days, which is what makes condition monitoring practical on the long tail of machines nobody will ever build a fault library for. Doing it on the sensor node keeps predictive maintenance's advantages: a few bytes per snapshot instead of megabytes, and a node that keeps working when the network is down.

## 2. The device

The same node as [predictive maintenance](../predictive_maintenance/README.md#2-the-device): an **STM32U585** (Cortex-M33 at 160 MHz, 2 MB flash, 786 KB SRAM) and an **IIS3DWB** wideband accelerometer, as on ST's **STWIN.box** kit, stud-mounted on a bearing housing. The difference is what the node does after installation. This one trains: it fine-tunes its network to its machine during commissioning, and again for under a second each day.

## 3. The data

**Pretraining: healthy simulated machines only.** `train.c` simulates 300 machines with predictive maintenance's `machine_sim.c`, every one built slightly differently, and commissions each as the firmware would (section 4.2). No fault is ever shown to it. It learns how a healthy machine's fingerprint varies from one snapshot to the next as its load and speed change, which is much the same on every machine.

**On the device: the machine's own first 200 snapshots.** About 5½ days at one snapshot every 40 minutes, on a machine assumed healthy, as predictive maintenance assumes.

**Testing: faults the monitor never saw.** `test.c` runs predictive maintenance's run-to-failure test: 20 simulated machines for each of seven faults (imbalance, misalignment, looseness, outer- and inner-race bearing defects, a damaged gear tooth, poor lubrication), each failing on day 120 from an onset on day 10–40, plus 20 that stay healthy. `ims.c` runs the real IMS run-to-failure bearings ([predictive maintenance, section 5.4](../predictive_maintenance/README.md#54-real-bearings-the-ims-run-to-failure-tests)).

## 4. Method

### 4.1 The fingerprint

Predictive maintenance's `vibration_features.[ch]`, unchanged: each snapshot is 8 frames of 4,096 samples at 6.67 kHz (about 4.9 seconds), reduced to 48 bands of the vibration spectrum and 16 of the envelope spectrum, which reveals bearing and gear impacts ([its section 4.1](../predictive_maintenance/README.md#41-the-fingerprint)). The same pass gives the ISO 10816 RMS velocity, used only for the comparison alarms.

### 4.2 Commissioning: this machine's normal

`anomaly_monitor.[ch]` keeps the first 200 fingerprints. The first 150 give each of the 64 bands this machine's own mean and spread, and every fingerprint from then on is **standardized** with them: each band becomes "how many of its normal spreads from its normal level". A machine that was built with a strong 1× or a lively resonance is normal for that machine, and standardizing makes it look like every other machine's normal, so that one pretrained network fits all of them.

The last 50 snapshots are held out from everything, and set the alarm thresholds (section 4.4).

### 4.3 Two scores

- **Autoencoder.** A network trained to reproduce its input through a narrow middle layer: 64 standardized bands in, the same 64 out, through 8 numbers. Normal variation is a few patterns (load up, speed down), which fit through 8 numbers; what a fault adds doesn't, so it comes out of the network missing. The **score is the mean squared difference** between the fingerprint and its reconstruction. The network is pretrained on the 300 simulated machines (`train.c`), then fine-tuned on the device to the machine's 150 training snapshots: 20 passes with Adam, one weight update per 16 snapshots, the way [prosthetic hand](../prosthetic_hand/README.md) fine-tunes to its wearer.
- **z-score.** The mean squared standardized band, with no network at all: how far the fingerprint is from this machine's normal mean, measured in its normal spread. It's the baseline the autoencoder has to beat to be worth its flash.

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 64 | standardized fingerprint: 48 vibration-spectrum bands, 16 envelope bands |
| 1 | FC | 32 | GELU |
| 2 | FC | 8 | GELU: the bottleneck |
| 3 | FC | 32 | GELU |
| 4 | Output | 64 | linear: the reconstruction. Trained on mean squared error, which is the score |

Neither score names a fault. What each can say is **where most of the change is**: the vibration spectrum below 1 kHz (shaft harmonics and gear mesh: imbalance, misalignment, looseness, gears), above it (the resonances that impacts and friction excite: bearings, lubrication), or the envelope spectrum (periodic impacts: bearing races, a damaged tooth). The firmware reports the part with the largest mean per band.

### 4.4 Thresholds

Each threshold is the highest score among the 50 held-out commissioning snapshots, times a margin: **1.5** for the autoencoder, **2.1** for the z-score, whose healthy scores spread wider. Both margins were set on simulated machines that none of the published runs use (`test.c`'s `NN_SEED=101`): 1.1 times the smallest margin that kept every one of 5,858 healthy days under the threshold, without counting on the alert streak. As in predictive maintenance, an alert needs 3 abnormal snapshots in a row.

### 4.5 Drift: one detector that refreshes, one that never does

Real machines drift. Belts wear in, bearings run in, oil ages, foundations settle, and the seasons change the temperature. On the IMS bearings (section 5.4), a monitor that only remembered its first day and a half ended up alerting on half or more of the snapshots of four of the eight bearings that never failed. So after commissioning, the firmware keeps going: the commissioning buffer becomes a ring of the 200 most recent snapshots taken while no alert was raised, and **once a day** (every 36 snapshots) it recalibrates from them as at commissioning, with 5 passes of fine-tuning from its current weights. An alert stops the ring from taking in new snapshots, so a fault that's already been caught isn't learned as normal.

Refreshing has a cost that the simulated run to failure makes plain (section 5.2): a fault that grows slowly enough, below the threshold, is learned as normal too. At one snapshot every 40 minutes, the refreshed autoencoder never warned on any fault that grew over 100 days. So the firmware has a **third detector that never refreshes**: the z-score against the statistics commissioning set, with a wider threshold, **4×** the highest held-out score, to ride out the drift. It's 64 more means and spreads (512 bytes), and a few hundred floating-point operations per snapshot.

| Detector | Compared with | Refreshed | Catches |
|---|---|---|---|
| Autoencoder | the last 5½ days of running | daily | changes over hours to days: IMS's failures |
| z-score | the last 5½ days of running | daily | the same; the baseline for the autoencoder |
| Frozen z-score | commissioning | never | wear that grows over weeks to months |

Simulated machines don't drift, and the frozen z-score never came closer than 0.63 of its threshold on them, so its margin was set on the real IMS bearings: going from 3× to 4× cut the alerts the two noisiest bearings raised before their last 96 hours from 150 snapshots to 38, and 5× would have let simulated imbalance grow about a quarter further before warning. That makes IMS less than an independent test for the frozen detector.

## 5. Results

`train` and `test` each simulate their machines from a random seed (`NN_SEED`, see [`../README.md`](../README.md)). The runs shown are seed 1 for both, which isn't the seed the thresholds were set on, and [appendix B](#appendix-b-program-output) has their output. To show how much the numbers depend on the seed, the network was also trained and tested with seeds 2–5 at one snapshot a day, and seeds 2 and 3 at the real rate (the classifier left out); each section gives the ranges. Each detector is compared on the very same snapshots with predictive maintenance's classifier (its published seed-1 model, trained on all seven faults) and its two overall-vibration alarms: a **trend alarm** at twice the machine's own first-week level, and an **ISO alarm** at ISO 10816's 2.8 mm/s. Every alarm is held for the same 3 snapshots.

### 5.1 One snapshot a day: what pretraining and fine-tuning are worth

`test` without options takes one snapshot a day, as predictive maintenance's test does, and never refreshes. That isolates the network: where each fault was when each detector first warned (median of 20 machines; 0 = no fault, 1 = failure):

| Fault | Autoencoder | Pretrained, not fine-tuned | Trained on the device from scratch | z-score | Classifier trained on these faults | Trend alarm | ISO alarm |
|---|---|---|---|---|---|---|---|
| Imbalance | 0.107 | 0.107 | 0.155 | 0.201 | 0.068 | 0.250 | 0.566 |
| Misalignment | **0.020** | 0.020 | 0.028 | 0.033 | 0.039 | 0.411 | 0.770 |
| Looseness | **0.016** | 0.016 | 0.015 | 0.018 | 0.030 | 0.334 | 0.678 |
| Bearing, outer race | 0.057 | 0.057 | 0.065 | 0.077 | 0.060 | 0.882 | failed first |
| Bearing, inner race | 0.064 | 0.064 | 0.076 | 0.083 | 0.054 | 0.886 | failed first |
| Gear tooth | 0.061 | 0.060 | 0.068 | 0.082 | 0.061 | 0.886 | failed first |
| Lubrication | 0.055 | 0.057 | 0.073 | 0.079 | 0.051 | 0.873 | failed first |
| Median warning | 65–85 days | 67–85 | 59–85 | 54–84 | 71–78 | 6–48 | 2–30, on 6–17 of 20 |

Every detector warned on all 140 machines, except the ISO alarm, and none raised a false alarm in 5,910 healthy machine-days. With no fault data at all, the autoencoder warned as early as the classifier trained on these exact faults, or earlier, on four of the seven, twice as early on misalignment and looseness, and within 0.01 of it on the inner race and lubrication. It needed imbalance half again as developed (0.107 against 0.068): healthy machines' 1× level already swings with load, so a growing one has to stand out from that.

- **Pretraining is what matters.** Trained from scratch on the device, on its machine's 150 snapshots alone (200 passes rather than 20), the same network needed faults 11–45% further along on six of the seven (looseness about the same), and on healthy days its score reached 1.35 times its threshold, where the pretrained network's reached 0.95. Learning normal variation from 300 machines generalizes; learning it from one machine's 5½ days leaves gaps. At the real snapshot rate (section 5.2), with 36 times as many healthy snapshots, its worst healthy score reached 1.78 times its threshold; only the 3-snapshot streak kept that from being a false alarm.
- **Fine-tuning adds almost nothing here.** The pretrained network as is, standardized to the machine but never fine-tuned, warned at the same severities to within 0.002. Standardizing does the work of adapting to the machine; simulated machines differ mostly in what standardizing removes. Fine-tuning stays in the firmware because a real machine can differ in ways the simulator doesn't, and because the daily refresh is fine-tuning: it's how the network follows drift.
- **The network earns its place** over the z-score: faults 11–47% less developed at the first warning, on every fault. A fault adds energy in a few bands in a pattern that normal variation never produces; the autoencoder sees the pattern, and the z-score only the total.

**Over seeds 1–5** every detector again warned on all 140 machines with no false alarm (5,733–5,983 healthy machine-days per seed), and the autoencoder warned at 0.107–0.114 on imbalance, 0.020–0.021 on misalignment, 0.014–0.016 on looseness, 0.052–0.057 on the outer race, 0.061–0.072 on the inner race, 0.061–0.067 on the gear tooth and 0.051–0.055 on lubrication. Against the seed-1 classifier, that's earlier on misalignment, looseness and the outer race on every seed, and on the gear tooth only on seed 1. All three conclusions hold on every seed. From scratch, the network needed faults up to 32–45% further along on its worst fault, and its worst healthy score reached 1.06–1.35 times its threshold, against 0.86–0.95 pretrained. The network without fine-tuning stayed within 0.003. The autoencoder warned 6–54% earlier than the z-score, on every fault and every seed.

### 5.2 At the device's real rate

A node takes a snapshot about every 40 minutes, not once a day, and refreshes daily. `test --refresh 36 --per-day 36` runs the same test that way: 36 snapshots a day, 4,320 per machine, with every detector refreshing once a day except the frozen z-score.

<p align="center">
  <img src="figures/detection.svg" alt="Dot plot of the fault severity when each alarm first warned, per fault, at 36 snapshots a day with daily refreshing, with filled dots for quadratic fault growth and hollow for exponential. The frozen z-score fires at 2 to 26 percent of failure severity on every fault under both curves. The refreshed autoencoder never fires before failure on most machines, except for the bearing inner race and gear faults under exponential growth, at 80 to 95 percent. The classifier trained on these faults fires at 2 to 5 percent. The trend alarm fires at 19 to 32 percent on imbalance, misalignment and looseness and at 84 to 85 percent on the others. The ISO alarm fires at 43 to 97 percent or not before failure." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> Fault severity when each alarm first warned, at the device's snapshot rate (36 a day) and refreshing daily (median of 20 machines; 0 = no fault, 1 = failure), with quadratic (filled) and exponential (hollow) fault growth. "Failed first" means most of the 20 machines failed before that alarm fired.</sub></p>

| Fault | Frozen z-score | Refreshed autoencoder | Classifier trained on these faults | Trend alarm | ISO alarm |
|---|---|---|---|---|---|
| Imbalance | 20/20, at 0.262, 48 days ahead | never | 0.040, 79 days | 0.192, 55 days | 0.439 |
| Misalignment | 20/20, 0.039, 79 days | never | 0.024 | 0.320 | 0.709 |
| Looseness | 20/20, 0.017, 86 days | never | 0.017 | 0.239 | 0.472 |
| Bearing, outer race | 20/20, 0.084, 68 days | never | 0.044 | 0.837 | failed first |
| Bearing, inner race | 20/20, 0.091, 64 days | never | 0.045 | 0.835 | 0.932 |
| Gear tooth | 20/20, 0.091, 72 days | 1 of 20 | 0.042 | 0.837 | failed first |
| Lubrication | 20/20, 0.107, 64 days | never | 0.035 | 0.838 | 0.961 |
| False alarms, 5,777 healthy machine-days | **0** | 0 | 9 machines, 62 snapshots | 0 | 0 |

**Refreshing absorbs slow faults completely.** A fault growing over 100 days changes the fingerprint by a sliver a day, and each daily refresh learns the sliver as normal. With faults that grow exponentially (`--exponential`, most of the damage in the last few weeks), the refreshed autoencoder caught the final surge of the bearing, gear and lubrication faults on 7–13 of 20 machines, 4–5 days before failure: a fast change, like IMS's. The z-score refreshed alongside it did the same on 1 machine or none.

**The frozen z-score caught everything**, at 2–26% of the way to failure, 48–86 days ahead, and under exponential growth at the same severities, 25–73 days ahead. It needs faults further along than the autoencoder did without refreshing at one snapshot a day (section 5.1: imbalance 0.262 against 0.107, lubrication 0.107 against 0.055), the price of a margin wide enough for real drift, and of a z-score rather than a network. Its worst healthy score was 0.63 of its threshold: 4,320 snapshots per machine gave it no trouble. Predictive maintenance's classifier, at this rate, false-alarmed on 9 of 160 machines: 36 chances a day instead of one.

**Seeds 2 and 3** agree. The frozen z-score caught all 140 faults on both, at 0.280–0.281 on imbalance and 0.014–0.101 on the rest, 44–88 days ahead. The refreshed autoencoder never warned. No detector false-alarmed in 6,077 and 5,971 healthy machine-days. But at 36 snapshots a day, single healthy snapshots did cross the refreshed detectors' thresholds: the autoencoder's worst reached 1.19, 1.05 and 1.30 times its threshold on seeds 1–3, and the refreshed z-score's 1.11–1.21. The margins of section 4.4 were set on one snapshot a day, and at the real rate only the 3-snapshot streak keeps these from being false alarms. The frozen z-score's worst stayed at 0.55–0.70. Setting the margins the same way at the real rate, on seed 101, would make them 1.70 and 2.38 (`--margin-ae`, `--margin-z`). That still wouldn't keep seed 3's healthy snapshots under the threshold, and on IMS it cut the autoencoder's warning of test 1's inner-race failure from 70 hours to 11.5. So the margins stay at 1.5 and 2.1, and the streak is part of the design.

### 5.3 A fault nobody trained for

The classifier wins wherever its training covered the fault. The question anomaly detection exists for is what happens when it didn't. `train_classifier FAULT` trains predictive maintenance's classifier, same network and recipe, with one fault left out of its training data, and `test --only FAULT` runs that fault's 20 machines (plus the 20 healthy ones) against it, one snapshot a day, no refreshing. `--only` draws its own machines, so the full classifier and the autoencoder were run on the same ones:

<p align="center">
  <img src="figures/holdout.svg" alt="Horizontal bars of the fault severity at first warning for each fault: the autoencoder, the classifier trained on all seven faults, and the same classifier trained without the fault it is tested on. Without imbalance or misalignment in its training, the classifier never warned on any machine with that fault; without each of the others, it warned later than the autoencoder." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> The autoencoder against predictive maintenance's classifier, trained with all seven faults and without the one it's tested on, on the same 20 machines per fault (median, one snapshot a day, seed 1; lower is earlier).</sub></p>

| Fault | Autoencoder | Classifier, all seven faults | Classifier, trained without this fault |
|---|---|---|---|
| Imbalance | 0.107 | 0.068 | never warned, on any of the 20 |
| Misalignment | 0.021 | 0.035 | never warned, on any of the 20 |
| Looseness | 0.014 | 0.026 | 0.139 |
| Bearing, outer race | 0.055 | 0.051 | 0.073 |
| Bearing, inner race | 0.071 | 0.060 | 0.087 |
| Gear tooth | 0.062 | 0.057 | 0.092 |
| Lubrication | 0.054 | 0.042 | 0.152 |

Trained on every fault, the classifier warns earlier than the autoencoder on five of the seven. **Trained without the fault, it never raised an alert on a single imbalance or misalignment machine**, all the way to failure. Both faults grow a peak that every healthy machine already has (1×, or 2× and 3× running speed), and a classifier that has never been told a growing peak means trouble reads it as an unusually strong but healthy machine. The faults that add something new (half-orders, envelope lines, a rising friction floor) it still caught on all 20 machines, because to a classifier they look like some other fault it knows, but only once they were 1.2 to 10 times as far along as when the autoencoder warned: looseness at 0.139 against 0.014, lubrication at 0.152 against 0.054. None of the runs raised a false alarm.

That's the case for anomaly detection in one table. A classifier is only as good as its fault library, and on a machine type nobody has a fault library for, the faults it wasn't shown are the ones that will happen. The autoencoder warned on everything, at about the same stage, without having been shown anything.

### 5.4 Real bearings: the IMS run-to-failure tests

The IMS dataset [1] is four bearings on one shaft, run under a 6,000 lb radial load until bearings failed, recorded for one second every 10 minutes ([predictive maintenance, section 5.4](../predictive_maintenance/README.md#54-real-bearings-the-ims-run-to-failure-tests)). `ims.c` resamples each recording to the device's rate, as predictive maintenance's does, and makes one snapshot of four recordings (40 minutes). Each bearing's monitor commissions on that bearing's own first 203 recordings, one sliding 4-recording snapshot each, and the autoencoder starts from the simulator-pretrained network. Nothing else about these bearings, and no fault, is ever shown to it.

<p align="center">
  <img src="figures/ims.svg" alt="Score divided by threshold over the 1,072 hours of IMS test 3, log scale, for two bearings. Bearing 4, which never failed: the never-refreshed autoencoder hovers around and above the threshold from about 700 hours before the end; refreshed daily, it stays below the threshold except for a spike at 670 hours and the last two days; the frozen z-score stays below the threshold apart from a few excursions and the last day. Bearing 3, the outer-race failure: the never-refreshed autoencoder sits just above the threshold for the last 550 hours; refreshed daily and the frozen z-score both stay well below it until about 58 hours before the end, then rise past it." width="900">
</p>
<p align="center"><sub><b>Figure 3.</b> IMS test 3 (<code>NN_SEED=1 ./ims [--refresh 36] model.txt &lt;data-dir&gt; 3 &lt;bearing&gt;</code>): each detector's score as a multiple of its threshold, for the 40-minute snapshots after commissioning. Without refreshing, the autoencoder alerts through most of the test on a bearing that never failed. Refreshed daily, it waits for the failure.</sub></p>

| | Test 2, bearing 1 (outer race) | Test 3, bearing 3 (outer race) | Test 1, bearing 3 (inner race) |
|---|---|---|---|
| Autoencoder, refreshed daily | from 49 h before the end; alert on 71 of the last 71 snapshots | from 58 h; 57 of the last 72 | from 70 h; 7 of the last 41 |
| Frozen z-score | from 45 h | from 58 h; 72 of the last 72 | from 10 h |
| Autoencoder, never refreshed | from 55 h, then all 71 | from 836 h, alerting on 396 of 1,397 snapshots before the last 96 h | from 398 h, on 221 of 383 |
| Classifier with the bearing type's healthy running ([predictive maintenance](../predictive_maintenance/README.md#54-real-bearings-the-ims-run-to-failure-tests), seeds 1–3) | 46–48 h | 47–58 h | on and off from 656 h |
| Trend alarm (2× its early level) | 0.7 h | 2.7 h | never |
| ISO alarm (2.8 mm/s) | never | never | never |

**Refreshed daily, the monitor caught all three failures 49–70 hours ahead**, as early on the outer races as predictive maintenance's classifier did with weeks of healthy running from bearings of the same type, and with nothing but each bearing's own first day and a half. The overall vibration gave hours of warning or none.

**The bearings that never failed show what refreshing is for.** Never refreshed, the autoencoder alerted on 52–72% of the snapshots of four of them (test 1's bearing 2 and test 3's three) before their last 96 hours, and the z-score on up to 39%: their vibration drifted away from their first day and a half. Refreshed daily, the autoencoder's false alerts fell to 0–2% (test 1 bearing 1: 7 of 383; test 3 bearing 4: 8 of 1,397, the first 728 hours before the end; its vibration stepped at about 670 hours, figure 3). The frozen z-score at 4× alerted on test 3 bearing 4 for 10 snapshots and, among the bearings that never failed, nowhere else. Test 1's bearing 4, whose roller later failed, alerted on 56 of 383 snapshots from 156 hours before the end. That may be its failure starting; the dataset's documentation records only how each test ended.

**On a shared shaft, a failing bearing sets off its neighbors.** In the last two days of every test, the bearings that never failed alerted too: on test 2, all three, from 38–46 hours before the end. They share the failing bearing's shaft and housing, and the monitor flags change, not its cause. Which bearing is failing, the monitor can't say; predictive maintenance's classifier, which names faults, alerted on the neighbors too.

**Where the change was.** At the alerts on the outer-race failures, the autoencoder put most of the change in the high spectrum on test 2 (72 of 74 alert snapshots), where outer-race impacts ring the resonances, and in the low spectrum on test 3 (53 of 72). On simulated machines it was right more consistently (appendix B): the low spectrum for every imbalance, misalignment and looseness machine, the high spectrum or envelope for every bearing and lubrication machine, and gears split.

## 6. Running on the device

`anomaly_monitor.[ch]`, predictive maintenance's `vibration_features.[ch]`, `../../fft.[ch]` and `../../nn.[ch]` are the firmware. `train.c`, `test.c` and `ims.c` call the same functions on the desktop. `make stm32` compiles the firmware half for the Cortex-M33 (`-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os`):

```
   text	   data	    bss	    dec	    hex	filename
   1720	     12	      0	   1732	    6c4	stm32/anomaly_monitor.o
    442	      0	      0	    442	    1ba	stm32/fft.o
  38301	      0	      0	  38301	   959d	stm32/nn.o
   1070	      0	      0	   1070	    42e	stm32/vibration_features.o
  41533	     12	      0	  41545	   a249	(TOTALS)
```

Like the prosthetic hand's, this firmware trains, so linking with `--gc-sections` drops less of `nn.c` (mostly model file I/O).

**Model.** The pretrained model goes to flash in float (`../../export model.txt model.inplace --inplace`, 19,052 bytes). At commissioning, `nn_load_model_inplace_copy()` copies it into RAM, where fine-tuning and the daily refreshes change it. It stays in float: quantizing after each refresh would work, but the network's 4,700 multiply-adds every 40 minutes aren't worth saving.

**Measured on the board.** On an STM32U585 at 160 MHz (the STEVAL-STWINBX1), with the seed-1 model and one simulated machine's 200 commissioning snapshots, built with `-Ofast` as the library is on the desktop:

| | Time | With `-Os` |
|---|---|---|
| Commissioning: 20 passes of fine-tuning over 150 snapshots, plus statistics and thresholds | **2.52 s** | 3.34 s |
| A daily refresh: 5 passes, plus statistics and thresholds | **0.64 s** | 0.85 s |
| One snapshot's fingerprint (8 frames, 24 FFTs of 4,096 points) | 183 ms | 172 ms |
| Scoring it with all three detectors | **0.20 ms** | 0.25 ms |

The board computed the same thresholds as QEMU's Cortex-M33. Its pseudo-random order of training snapshots comes from newlib's `rand()`, not glibc's, so they aren't the desktop's to the bit, as no fine-tuned network on a different C library would be.

**RAM.** One `anomaly_monitor_t` is 119 KB: the 200 commissioning snapshots, kept as the refresh ring afterwards (51 KB), and `vibration_features_t`'s FFT buffers (about 67 KB). The model in RAM takes 21.6 KB of heap. Fine-tuning adds Adam's state and the mini-batch's gradient sums for as long as it runs, a peak of 79 KB of heap in all, freed when it returns. With one frame of samples per DMA buffer, double-buffered (32 KB), that's about 230 KB of the U585's 786 KB at the peak, and about 175 KB between refreshes.

**Firmware loop.** On the device, the monitor becomes:

```c
static anomaly_monitor_t am;                // ~119KB, in .bss
static float scratch[2 * VF_FINGERPRINT_LEN];
nn_t *nn = nn_load_model_inplace_copy(model_inplace, model_inplace_len); // RAM copy, so it can be fine-tuned
anomaly_monitor_init(&am);
am.refresh_interval = 36;                   // a day, at one snapshot every 40 minutes
const am_calibration_t cal = {.epochs = 20, .rate = 0.001f, .batch = 16,
                              .margin = {AM_MARGIN_AE, AM_MARGIN_Z, AM_MARGIN_FROZEN}, .refresh_epochs = 5};
for (;;) {
  sleep_until_next_snapshot();              // every 40 minutes; the MCU and sensor sleep in between
  for (int f = 0; f < VF_FRAMES_PER_SNAPSHOT; f++)
    anomaly_monitor_add_frame(&am, wait_for_accelerometer_frame()); // IIS3DWB FIFO -> SPI DMA, decimated by 4
  anomaly_report_t report;
  anomaly_monitor_end_snapshot(&am, nn, &report);
  if (anomaly_monitor_ready(&am))           // the 200th commissioning snapshot
    anomaly_monitor_commission(&am, nn, &cal, scratch);
  else if (!report.commissioning && (report.alert[AM_DETECTOR_NN] || report.alert[AM_DETECTOR_FROZEN]))
    transmit(report.score, report.group, report.velocity_rms);  // a few bytes
}
```

A production firmware would also save the commissioning results (the band statistics, the frozen ones, the thresholds and the fine-tuned weights) to flash, so a reset doesn't start commissioning over. The board-specific functions are predictive maintenance's ([its section 6](../predictive_maintenance/README.md#6-running-on-the-device)).

## 7. Limitations

- **It says that something changed, not what.** A pump whose operator doubled its flow looks as abnormal as one with a cracked impeller. The part of the spectrum that changed narrows it down, but someone has to look.
- **The healthy-start assumption is stronger than predictive maintenance's.** A fault present at commissioning is learned as normal, and nothing in this monitor would see it.
- **Refreshing trades slow faults for drift, and the frozen detector only partly buys them back.** The refreshed detectors can't see wear that grows over weeks. The frozen z-score can, but its wide margin, set on IMS's drift, makes it need faults 1–2½ times further along than the unrefreshed autoencoder did on simulated machines. A machine that drifts more than IMS's healthy bearings did would need it wider still. Neither detector can tell slow wear from benign drift; that takes fault data, or a person.
- **The refresh interval counts snapshots.** "Daily" is 36 snapshots at one every 40 minutes, and was chosen on IMS: refreshing twice as often started absorbing the failures themselves (test 1's inner race caught only 11.5 hours ahead). A node with a different snapshot rate needs the interval scaled to the same span of time.
- **Simulated machines, and one real rig.** The simulated results measure predictive maintenance's simulator: its fault signatures and growth curves, and healthy machines that don't drift. IMS is three tests of four bearings on one rig, and it was used to choose the refresh interval and the frozen margin.
- **The thresholds come from 50 snapshots.** Their highest score sets each threshold, so a quiet commissioning week makes a sensitive monitor and a noisy one a deaf one. The margins were set for 50 held-out snapshots; fewer would need them wider. They were also set at one snapshot a day. At 36 a day, single healthy snapshots reach up to 1.3 times the refreshed detectors' thresholds (section 5.2), so the 3-snapshot streak is part of what keeps the monitor from false alarms, not a spare. Margins wide enough not to need it cost IMS test 1's warning of its failure.

## Appendix A. Build and run

```
cd examples/anomaly_detection
make
```

| Command | What it does |
|---|---|
| `./train model.txt` | simulates 300 training and 60 validation machines, healthy, and pretrains the autoencoder — about 10 minutes |
| `./test model.txt [pm-model.txt]` | runs 160 simulated machines to failure, one snapshot a day, against every detector (optionally predictive maintenance's classifier too) — about 4 minutes |
| `./test --refresh 36 --per-day 36 model.txt [pm-model.txt]` | the same at the device's snapshot rate, refreshing daily (section 5.2) — about 50 minutes |
| `./test --exponential ...` | either, with faults growing exponentially rather than quadratically |
| `./train_classifier BEARING_INNER pm_no_inner.txt` then `./test --only BEARING_INNER model.txt pm_no_inner.txt` | predictive maintenance's classifier trained without one fault, and tested on it (section 5.3) |
| `./ims [--refresh 36] model.txt <data-dir>` | the IMS real-bearing test (section 5.4; the dataset is described in [predictive maintenance's appendix A](../predictive_maintenance/README.md#appendix-a-build-and-run)) — about 2 minutes |
| `./ims [--refresh 36] model.txt <data-dir> 3 4` | one bearing, snapshot by snapshot |
| `make stm32 ARM_CC=/path/to/arm-none-eabi-gcc` | cross-compiles the on-device code for the STM32U585 and reports its size |

`test` and `ims` also take `--margin-ae`, `--margin-z` and `--margin-frozen` to try other thresholds, and `--trace FILE` writes every snapshot's frozen z-score, for choosing its margin.

The figures in this document are generated by `tools/docs/anomaly_detection.py`. Figure 3 needs the dataset and a trained model: `--ims <data-dir> model.txt`.

## Appendix B. Program output

Pretraining (`NN_SEED=1 ./train model.txt`). The error is half the summed squared reconstruction error over the 64 standardized bands, so 18.05 means the network explains 44% of a healthy snapshot's variation around its machine's normal:
```
Random seed: 1 (NN_SEED=1 repeats it)
Simulating 300 training machines and 60 validation machines, healthy, 200 snapshots each...
Creating new model.
train error, validation error, learning rate
21.14454, 18.95187, 0.001000
18.63139, 18.61513, 0.001000
18.44571, 18.49832, 0.001000
...
17.90027, 18.05029, 0.000016
Final (last epoch) train error: 17.900269, validation error: 18.050287
Best validation error (the model saved to disk): 18.049690
Training epochs: 72
```

`NN_SEED=1 ./test model.txt pm-model.txt`, with predictive maintenance's `NN_SEED=1 ./train` model:
```
Random seed: 1 (NN_SEED=1 repeats it)
Run to failure: 20 machines per condition, failing on day 120 (onset day 10-40), 1 snapshot a day, quadratic fault growth.
Thresholds: 1.50x (AE), 2.10x (z-score) and 4.00x (z frozen) the highest of 50 held-out commissioning snapshots.

warned, median days of warning
                       AE     AE pre     AE own    z-score   z frozen         PM   2x trend        ISO
IMBALANCE      20/20  65d 20/20  67d 20/20  59d 20/20  54d 20/20  40d 20/20  71d 20/20  48d 17/20  30d
MISALIGNMENT   20/20  80d 20/20  80d 20/20  77d 20/20  76d 20/20  72d 20/20  76d 20/20  36d 14/20  20d
LOOSENESS      20/20  85d 20/20  85d 20/20  85d 20/20  84d 20/20  82d 20/20  78d 20/20  40d 16/20  24d
BEARING_OUTER  20/20  73d 20/20  74d 20/20  72d 20/20  70d 20/20  67d 20/20  73d 20/20   6d 10/20   3d
BEARING_INNER  20/20  71d 20/20  71d 20/20  71d 20/20  69d 20/20  63d 20/20  75d 20/20   6d  6/20   2d
GEAR_TOOTH     20/20  69d 20/20  71d 20/20  68d 20/20  66d 20/20  63d 20/20  71d 20/20   6d  9/20   3d
LUBRICATION    20/20  75d 20/20  75d 20/20  73d 20/20  71d 20/20  64d 20/20  75d 20/20   6d 10/20   4d

Fault severity when each first warned (median over all 20 machines; "failed" = most failed first):
                       AE     AE pre     AE own    z-score   z frozen         PM   2x trend        ISO
IMBALANCE           0.107      0.107      0.155      0.201      0.357      0.068      0.250      0.566
MISALIGNMENT        0.020      0.020      0.028      0.033      0.058      0.039      0.411      0.770
LOOSENESS           0.016      0.016      0.015      0.018      0.022      0.030      0.334      0.678
BEARING_OUTER       0.057      0.057      0.065      0.077      0.090      0.060      0.882     failed
BEARING_INNER       0.064      0.064      0.076      0.083      0.109      0.054      0.886     failed
GEAR_TOOTH          0.061      0.060      0.068      0.082      0.109      0.061      0.886     failed
LUBRICATION         0.055      0.057      0.073      0.079      0.114      0.051      0.873     failed

False alarms (fired before any fault existed), over 5910 machine-days of healthy running on 160 machines:
  AE        0 machines, 0 alarm snapshots
  AE pre    0 machines, 0 alarm snapshots
  AE own    0 machines, 0 alarm snapshots
  z-score   0 machines, 0 alarm snapshots
  z frozen  0 machines, 0 alarm snapshots
  PM        0 machines, 0 alarm snapshots
  2x trend  0 machines, 0 alarm snapshots
  ISO       0 machines, 0 alarm snapshots

Highest healthy-day score, as a multiple of its threshold: AE 0.95, AE pre 0.92, AE own 1.35, z-score 0.77, z frozen 0.41

Where the score came from at the first alert (low spectrum / high spectrum / envelope), AE then z-score:
  IMBALANCE      20/ 0/ 0   17/ 3/ 0
  MISALIGNMENT   20/ 0/ 0   20/ 0/ 0
  LOOSENESS      20/ 0/ 0    2/18/ 0
  BEARING_OUTER   0/17/ 3    0/19/ 1
  BEARING_INNER   0/15/ 5    0/18/ 2
  GEAR_TOOTH     11/ 4/ 5    9/ 6/ 5
  LUBRICATION     0/20/ 0    0/20/ 0
```

`NN_SEED=1 ./test --refresh 36 --per-day 36 model.txt pm-model.txt`:
```
Random seed: 1 (NN_SEED=1 repeats it)
Run to failure: 20 machines per condition, failing on day 120 (onset day 10-40), 36 snapshots a day, quadratic fault growth.
Refreshing every 36 snapshots from the last 200 without an alert.
Thresholds: 1.50x (AE), 2.10x (z-score) and 4.00x (z frozen) the highest of 50 held-out commissioning snapshots.

warned, median days of warning
                       AE     AE pre     AE own    z-score   z frozen         PM   2x trend        ISO
IMBALANCE               -          -          -          - 20/20  48d 20/20  79d 20/20  55d 20/20  34d
MISALIGNMENT            -          -          -          - 20/20  79d 20/20  84d 20/20  43d 16/20  27d
LOOSENESS               -          -          -          - 20/20  86d 20/20  85d 20/20  49d 18/20  31d
BEARING_OUTER           -          -          -          - 20/20  68d 20/20  75d 20/20   8d 10/20   3d
BEARING_INNER           -          -          -          - 20/20  64d 20/20  77d 20/20   8d 14/20   5d
GEAR_TOOTH      1/20   9d          -          -          - 20/20  72d 20/20  80d 20/20   9d 10/20   4d
LUBRICATION             -          -          -          - 20/20  64d 20/20  80d 20/20   8d 14/20   3d

Fault severity when each first warned (median over all 20 machines; "failed" = most failed first):
                       AE     AE pre     AE own    z-score   z frozen         PM   2x trend        ISO
IMBALANCE          failed     failed     failed     failed      0.262      0.040      0.192      0.439
MISALIGNMENT       failed     failed     failed     failed      0.039      0.024      0.320      0.709
LOOSENESS          failed     failed     failed     failed      0.017      0.017      0.239      0.472
BEARING_OUTER      failed     failed     failed     failed      0.084      0.044      0.837     failed
BEARING_INNER      failed     failed     failed     failed      0.091      0.045      0.835      0.932
GEAR_TOOTH         failed     failed     failed     failed      0.091      0.042      0.837     failed
LUBRICATION        failed     failed     failed     failed      0.107      0.035      0.838      0.961

False alarms (fired before any fault existed), over 5777 machine-days of healthy running on 160 machines:
  AE        0 machines, 0 alarm snapshots
  AE pre    0 machines, 0 alarm snapshots
  AE own    0 machines, 0 alarm snapshots
  z-score   0 machines, 0 alarm snapshots
  z frozen  0 machines, 0 alarm snapshots
  PM        9 machines, 62 alarm snapshots
  2x trend  0 machines, 0 alarm snapshots
  ISO       0 machines, 0 alarm snapshots

Highest healthy-day score, as a multiple of its threshold: AE 1.19, AE pre 1.22, AE own 1.78, z-score 1.17, z frozen 0.63

Where the score came from at the first alert (low spectrum / high spectrum / envelope), AE then z-score:
  IMBALANCE       0/ 0/ 0    0/ 0/ 0
  MISALIGNMENT    0/ 0/ 0    0/ 0/ 0
  LOOSENESS       0/ 0/ 0    0/ 0/ 0
  BEARING_OUTER   0/ 0/ 0    0/ 0/ 0
  BEARING_INNER   0/ 0/ 0    0/ 0/ 0
  GEAR_TOOTH      1/ 0/ 0    0/ 0/ 0
  LUBRICATION     0/ 0/ 0    0/ 0/ 0
```

`NN_SEED=1 ./ims --refresh 36 model.txt <data-dir>`:
```
Random seed: 1 (NN_SEED=1 repeats it)
IMS bearing dataset: each bearing commissions on its own first 203 recordings, then 4 recordings per snapshot.
Refreshing every 36 snapshots from the last 200 without an alert.
Alerts held 3 snapshots. Trend: RMS velocity >= 2x its average over the first 7 monitored snapshots. ISO: >= 2.8 mm/s.

Test 1: 2156 recordings, 829 hours; commissioning on the first 179.2 hours, then 488 snapshots.
  first alert (hours before the end); alert snapshots before the last 96h / in the last 48h
                                        AE              AE own             z-score            z frozen            2x trend                 ISO
  bearing 1 (no failure)   538.6h 7/383 7/41  538.0h 13/383 7/41    10.9h 0/383 6/41    never 0/383 0/41    never 0/383 0/41    never 0/383 0/41   AE alerts by part: 7/7/0
  bearing 2 (no failure)    71.4h 0/383 7/41   439.6h 6/383 7/41    11.5h 0/383 7/41    77.4h 0/383 7/41    never 0/383 0/41    never 0/383 0/41   AE alerts by part: 1/7/0
  bearing 3 inner race    70.0h 0/383 7/41    66.7h 0/383 6/41     8.9h 0/383 3/41     9.5h 0/383 4/41    never 0/383 0/41    never 0/383 0/41   AE alerts by part: 5/9/0
  bearing 4 roller     155.9h 56/383 41/41  153.9h 45/383 7/41 118.6h 15/383 26/41 123.2h 28/383 41/41    never 0/383 0/41    never 0/383 0/41   AE alerts by part: 0/161/0

Test 2: 984 recordings, 164 hours; commissioning on the first 33.7 hours, then 195 snapshots.
  first alert (hours before the end); alert snapshots before the last 96h / in the last 48h
                                        AE              AE own             z-score            z frozen            2x trend                 ISO
  bearing 1 outer race    49.3h 0/52 71/71    48.0h 0/52 71/71    46.0h 0/52 69/71    45.3h 0/52 68/71      0.7h 0/52 1/71     never 0/52 0/71   AE alerts by part: 2/72/0
  bearing 2 (no failure)    38.0h 0/52 44/71    23.3h 0/52 35/71    18.0h 0/52 27/71    18.0h 0/52 27/71     never 0/52 0/71     never 0/52 0/71   AE alerts by part: 0/44/0
  bearing 3 (no failure)    45.3h 0/52 68/71    44.0h 0/52 66/71    37.3h 0/52 56/71    35.3h 0/52 53/71     never 0/52 0/71     never 0/52 0/71   AE alerts by part: 68/0/0
  bearing 4 (no failure)    46.0h 0/52 69/71    44.0h 0/52 66/71    42.7h 0/52 61/71    42.7h 0/52 64/71     never 0/52 0/71     never 0/52 0/71   AE alerts by part: 0/69/0

Test 3: 6324 recordings, 1072 hours; commissioning on the first 33.6 hours, then 1530 snapshots.
  first alert (hours before the end); alert snapshots before the last 96h / in the last 48h
                                        AE              AE own             z-score            z frozen            2x trend                 ISO
  bearing 1 (no failure)  58.0h 0/1397 57/72  58.0h 0/1397 56/72  58.0h 0/1397 53/72  27.3h 0/1397 41/72   never 0/1397 0/72   never 0/1397 0/72   AE alerts by part: 58/14/0
  bearing 2 (no failure)  58.0h 0/1397 62/72  58.0h 0/1397 62/72  57.3h 0/1397 57/72  51.3h 0/1397 53/72   never 0/1397 0/72   never 0/1397 0/72   AE alerts by part: 54/23/0
  bearing 3 outer race  58.0h 0/1397 57/72  58.0h 0/1397 57/72  58.0h 0/1397 56/72  58.0h 0/1397 72/72    2.7h 0/1397 4/72   never 0/1397 0/72   AE alerts by part: 53/19/0
  bearing 4 (no failure) 727.6h 8/1397 69/72 671.7h 7/1397 69/72 671.7h 6/1397 49/72 671.7h 10/1397 57/72   never 0/1397 0/72   never 0/1397 0/72   AE alerts by part: 14/67/10
```

## References

1. J. Lee, H. Qiu, G. Yu, J. Lin and Rexnord Technical Services, "IMS Bearing Data Set," NSF I/UCR Center for Intelligent Maintenance Systems, University of Cincinnati, NASA Prognostics Data Repository, NASA Ames Research Center, 2007.
