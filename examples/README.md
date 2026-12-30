<p align="center">
  <img src="figures/banner.svg" alt="Embedded Neural Networks: eleven complete applications, from handwritten digits to heart monitors, each built to run on a microcontroller." width="100%">
</p>

Eleven self-contained examples of building, training and evaluating a network with this library, each written up as a short technical paper: the application, the device it would run on, the data, the method, measured results, how it fits on a microcontroller, and its limitations. Each has its own Makefile (`cd examples/<name> && make`, which builds the shared library from the top-level Makefile as needed) and generates, simulates or downloads its own training data.

Training starts from a random seed, which each training and test program prints when it starts. Results vary from seed to seed, which is why the papers report several runs. To repeat a run exactly, set `NN_SEED` to its seed, as in `NN_SEED=12345 ./train model.txt`: with the same data and build, the model comes out the same to the bit.

Read in order, they also tell a story. Each example needs a little more memory, or a little more realism, than the last, and the layer type tracks that escalation. The last two turn it around: their networks are among the simplest in the set, because the work has moved into a signal-processing front end and into what each input is compared against — the same machine's own past, or the same wearer's own calibration. Anomaly detection drops the labels altogether: it learns only what normal looks like, on the device, and flags anything else. The battery gauge goes back to a recurrent network, and finds the recurrence doing the real work: a battery's state of charge can't be read from any one moment, only from how the cell has been behaving, and the network has to be trained to remember it. The last one brings the threads together: a convolutional network on a 1-D signal, a classic front end that finds each heartbeat, each beat compared with the wearer's own usual beat, and fine-tuning on the device that does more for it than anything else.

| # | Example | Layer type | Task | Parameters |
|---|---|---|---|---|
| 1 | [Character recognition](character_recognition/README.md) | CNN, with a plain FC baseline | Read a handwritten digit from a 28×28 image | 100K (CNN) / 109K (FC) |
| 2 | [Gesture recognition](gesture_recognition/README.md) | RNN | Tell four gestures apart from a 32-sample burst of accelerometer readings | 388 |
| 3 | [Fall detection](fall_detection/README.md) | RNN, GRU and LSTM; real recordings; runs on an STM32U585 | Watch a continuous accelerometer stream and flag a fall, sample by sample | 337 / 977 / 1,297 |
| 4 | [Wake word detection](wake_word_detection/README.md) | CNN, with a GRU baseline | Decide whether a second of real speech is the wake word | 14.8K (CNN) / 5,121 (GRU) |
| 5 | [Image classification](image_classification/README.md) | CNN | Tell a cat from a dog in an ordinary photo | 98K |
| 6 | [Object detection](object_detection/README.md) | Fully convolutional CNN | Find and count every red cell, white cell and platelet in a blood smear | 16K |
| 7 | [Predictive maintenance](predictive_maintenance/README.md) | FC, behind an FFT front end | Name the fault developing in a machine from its vibration, months before it fails | 4,792 |
| 8 | [Prosthetic hand](prosthetic_hand/README.md) | FC, behind an EMG front end, fine-tuned on the device | Decode hand and wrist movements from forearm muscle signals | 4,423 |
| 9 | [Anomaly detection](anomaly_detection/README.md) | FC autoencoder, fine-tuned and refreshed on the device | Flag any change from one machine's own normal vibration, with no fault data | 4,744 |
| 10 | [Battery state of charge](battery_state_of_charge/README.md) | GRU, trained through 64 seconds; real cell recordings | Estimate how much charge is left in a lithium-ion cell, once a second, from its voltage, current and temperature | 4,001 |
| 11 | [Heart rhythm monitor](heart_rhythm/README.md) | 1-D CNN, behind a QRS detector, fine-tuned on the device; real patient recordings | Find every heartbeat in an ECG and say whether it's normal or ectopic | 10,140 |

---

<a href="character_recognition/README.md"><img src="character_recognition/figures/banner.svg" alt="Example 01, Character Recognition" width="100%"></a>

Recognizes handwritten digits (MNIST), the "hello world" of embedded vision and the network behind this library's own STM32H7 hardware demo. It trains a convolutional network and a plain fully-connected one on the same data and scores both with the same test program, so what convolution buys is measured rather than assumed: **99.40% against 98.78%** (the median of five training runs each: 99.38–99.44% and 98.66–98.84%) on MNIST's standard 10,000-digit test set, with about the same number of parameters.

<a href="gesture_recognition/README.md"><img src="gesture_recognition/figures/banner.svg" alt="Example 02, Gesture Recognition" width="100%"></a>

Classifies a short burst of 3-axis accelerometer readings as still, shake, tilt left or tilt right — the model behind flick-to-wake and tilt-to-control features on wearables and remotes. A recurrent layer carries what it has seen in a hidden state, one sample at a time, so the window never has to be stored. Training data is synthesized on the fly; a **388-parameter** network classifies **all 200 test windows** correctly, in most training runs each by its eighth sample.

<a href="fall_detection/README.md"><img src="fall_detection/figures/banner.svg" alt="Example 03, Fall Detection" width="100%"></a>

Watches a chest-worn accelerometer for a fall, one sample at a time, and runs on a real microcontroller, ST's STWIN.box, in **97 µs per sample** from a 5.2 KB model. Three recurrent layers (RNN, GRU, LSTM) all catch every fall on synthetic data, and then fail on real recordings of 17 people, alerting every time someone sits or lies down. Trained on the real recordings instead and tested on people it never saw, an LSTM **detects 89.6-92.5% of falls about half a second after impact, and alerts on 6.2-7.9% of fall-like everyday activities**, with every mistake broken down by activity.

<a href="wake_word_detection/README.md"><img src="wake_word_detection/figures/banner.svg" alt="Example 04, Wake Word Detection" width="100%"></a>

The always-on listener in front of a voice-controlled device: each second of real speech from Google's Speech Commands becomes 49 frames of log-mel energies (`audio_features.[ch]`, shared and firmware-ready), which a small CNN reads as one 49 × 20 image to decide whether it was the wake word, "marvin". Tested on speakers it never trained on, with its threshold set on validation data, it **misses about 4% of wake words at about 1% false triggers** per clip. On a continuous 5.7-hour stream of the same test speech, scanned every 100 ms the way a listener runs, four runs in five catch about 90% of wake words at 4–8 false wake-ups per hour, after training on windows cut from runs of words; trained on whole clips alone, it woke falsely dozens to hundreds of times an hour. Confirming with a small GRU over three windows in a row brings every run under one false wake-up per hour on the 20 dB stream, catching about four wake words in five. A GRU baseline a third its size misses about 8% at 1% false triggers per clip.

<a href="image_classification/README.md"><img src="image_classification/figures/banner.svg" alt="Example 05, Image Classification" width="100%"></a>

The decision a camera-equipped pet door makes on its own microcontroller: cat or dog. A 98K-parameter CNN trained on about 23,000 ordinary photos from two public datasets, preprocessed by the same code that would run on the device, scores **91% on a balanced test set** — and fits in 100 KB of flash quantized to int8, or 88% in 26 KB at a quarter the size. Accuracy is broken down per breed, all 37 of them.

<a href="object_detection/README.md"><img src="object_detection/figures/banner.svg" alt="Example 06, Object Detection" width="100%"></a>

Finds and counts the red cells, white cells and platelets in a microscope photo of a blood smear, the job of a handheld blood analyzer. Instead of boxes, the network outputs one coarse heatmap per class whose peaks mark cell centers, so detection needs no change to the library. It finds **every labeled white cell** in the test set, with F1 of 77% on red cells and 72% on platelets against labels that themselves miss many cells.

<a href="predictive_maintenance/README.md"><img src="predictive_maintenance/figures/banner.svg" alt="Example 07, Predictive Maintenance" width="100%"></a>

Watches a motor and gearbox through an accelerometer and names which of seven faults is developing — imbalance, misalignment, looseness, two bearing defects, a damaged gear tooth, failing lubrication — while a traditional vibration alarm still reads normal. FFTs turn each snapshot into a frequency fingerprint, compared with the one the machine had when installed. On 140 simulated machines run to failure: **a median 71 to 81 days' warning**, and no false alarms.

<a href="prosthetic_hand/README.md"><img src="prosthetic_hand/figures/banner.svg" alt="Example 08, Prosthetic Hand" width="100%"></a>

Turns the electrical activity of the forearm muscles, picked up by 8 electrodes in a prosthesis socket, into commands for a powered hand and wrist. A shared model trained on 28 people is fine-tuned to each new wearer **on the device** from under a minute of calibration, and tested on real recordings from 8 intact subjects and 11 amputees against the classifier commercial controllers use. Confidence-based rejection **cuts the hand's wrong movements by more than half**.

<a href="anomaly_detection/README.md"><img src="anomaly_detection/figures/banner.svg" alt="Example 09, Anomaly Detection" width="100%"></a>

Predictive maintenance's machine and fingerprint, with no fault data at all: an autoencoder learns one machine's normal vibration on the sensor itself, fine-tuned in 2.7 seconds on the STM32U585, and flags anything else. Refreshed daily, it follows the machine's drift; a z-score against the first days, never refreshed, catches the slow wear the refreshes would learn as normal. On 140 simulated machines run to failure, at one snapshot every 40 minutes, **every fault was caught, with no false alarms**, while a classifier trained without the fault it met missed every imbalance and misalignment. On the real IMS bearings it caught **all three failures 49–70 hours ahead**.

<a href="battery_state_of_charge/README.md"><img src="battery_state_of_charge/figures/banner.svg" alt="Example 10, Battery State of Charge" width="100%"></a>

Estimates how much charge is left in a lithium-ion cell, once a second, from the three things a battery-management chip measures: its voltage, current and temperature. A 4,001-parameter GRU, trained on real drive-cycle recordings of an LG 18650HG2 cell from −20 to 40 °C, is compared with what such chips run today. With a realistic current sensor it's off by **1.0% RMSE on drive cycles it never trained on**, half the extended Kalman filter's 2.0%, and after a reset it's back within 3% a median **11 seconds** later, where the Kalman filter takes 13 minutes when it gets there at all. Backpropagating 64 seconds through time is what makes it work: at the library's default of one, its error is 6.5%. **196 µs a second** on the STM32U585.

<a href="heart_rhythm/README.md"><img src="heart_rhythm/figures/banner.svg" alt="Example 11, Heart Rhythm Monitor" width="100%"></a>

Watches a single-lead ECG, finds every heartbeat with a classic Pan-Tompkins detector, and labels each one normal, supraventricular ectopic, ventricular ectopic or fusion, the job of a Holter monitor or ECG patch. A 10,140-parameter 1-D CNN reads the beat, its difference from the wearer's usual beat, and its timing. On 22 MIT-BIH patients it never saw, it catches 90.5% of ventricular ectopic beats but only 42% of supraventricular ones, the classic problem of classifiers that meet new hearts. Fine-tuned on the device to each patient's first 5 minutes of labelled beats, in 16.5 seconds on the STM32U585, it catches **95.5% and 91.4%** over the next 25, on every training seed. Half its supraventricular calls are still wrong, nearly all in two patients whose atrial fibrillation started later. **10.3 ms a beat** on the device.

---

The figures throughout are generated by the scripts in [`tools/docs/`](../tools/docs/README.md).
