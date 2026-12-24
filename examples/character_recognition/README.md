<p align="center">
  <img src="figures/banner.svg" alt="Character Recognition: reading handwritten digits on a microcontroller, and measuring what convolution buys over a plain network." width="100%">
</p>

> **Abstract.** Turning a small handwritten image into a digit is the "hello world" of embedded vision, and the same model shape reads handwritten amounts, form fields and dials on devices with no network connection. This example trains two networks on the same MNIST digits — a convolutional network (CNN) and a plain fully-connected one — and evaluates both with the same test program on MNIST's standard 10,000-digit test set, written by different people than the training digits, so what the convolution layers buy is measured rather than assumed. Over five training runs each, the CNN scores a median of 99.40% (99.38–99.44%) and the fully-connected network 98.78% (98.66–98.84%): about half the mistakes, with about the same number of parameters (100K and 109K) but eight times the arithmetic per digit for the CNN. Quantized to 8-bit integers, neither loses measurable accuracy, and the CNN takes 102 KB of flash. The library behind it has run this task live on an STM32H7 microcontroller.

| | |
|---|---|
| **Task** | 10-way classification of a 28 × 28 handwritten digit |
| **Data** | MNIST: 60,000 training digits (54,000 to train, 6,000 to validate) and its standard 10,000-digit test set; 8-bit grayscale scaled to 0–1 |
| **Model** | CNN: 2 × (5 × 5 conv + GELU + 2 × 2 max pool) → FC 120 → FC 20 → softmax 10 (100,254 parameters). Baseline: FC 128 → FC 64 → softmax 10 (109,386) |
| **Hardware** | STM32H7 microcontroller (the library's own demonstration); 101,680 bytes of flash for the int8 CNN |
| **Result** | Test accuracy, median of five runs: CNN 99.40% (99.38–99.44%), fully connected 98.78% (98.66–98.84%) |

## 1. The problem

Handwritten-digit recognition is the "hello world" of embedded computer vision, but it's not just a toy: the same shape of model runs behind a smart pen digitizing handwritten forms, a point-of-sale device reading a handwritten amount, a meter reader recognizing a dial, or a postal sorter reading a ZIP code — anywhere a small, fixed-size image has to become a class label on the device, without a round trip to a server.

The question this example answers with numbers is the one every such project faces: what does the *shape* of a network cost and buy, beyond its raw size? A convolutional network shares a small set of weights across the whole image and keeps its spatial structure; a fully-connected one gives every pixel its own weight to every unit. Both are trained here on identical data and scored by the identical `test` program.

## 2. The device

<p align="center">
  <img src="figures/device.svg" alt="A handwriting pad with a stylus and a handwritten 8; the image is scaled and centered to a 28 by 28 grayscale grid and passed to an STM32H7 microcontroller running the 100K-parameter CNN, which outputs the digit 8 with its confidence." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> A representative device: the handwritten input is scaled and centered to the 28 × 28 grayscale form MNIST digits come in, and the microcontroller classifies it. The digit shown is <code>predict.c</code>'s built-in sample. Schematic, not to scale.</sub></p>

The library has powered exactly this application — a handwritten character recognizer running live on an STM32H7 microcontroller [3]. Quantized to 8-bit integers, the CNN's 100,254 weights take 101,680 bytes of flash; the STM32H743, for example, has 2 MB of flash and 1 MB of RAM. [Section 6](#6-running-on-the-device) covers fitting and running the model.

## 3. The data

MNIST [1, 2] is 70,000 grayscale digits, 28 × 28 pixels, size-normalized and centered in the frame: 60,000 for training, written by about 250 people, and 10,000 for testing, written by a different set of people. The Makefile downloads the four original files, and `prepare_data` converts them straight into three CSVs, each pixel's gray level scaled to 0–1 and followed by a one-hot label:

| File | Digits | From |
|---|---|---|
| `train.csv` | 54,000 | MNIST's training set, all but the last 6,000 |
| `validation.csv` | 6,000 | the training set's last 6,000, for early stopping |
| `test.csv` | 10,000 | MNIST's own test set |

Keeping MNIST's own test set means the test digits come from writers the networks never trained on, and the results are directly comparable with published ones.

<p align="center">
  <img src="figures/mnist_samples.png" alt="A grid of real MNIST test digits, fourteen of each digit from 0 to 9, shown in grayscale as black on white; handwriting styles vary widely, for example open and closed 4s and slanted 1s." width="640">
</p>
<p align="center"><sub><b>Figure 2.</b> Real MNIST test digits as the networks see them: fourteen of each class, in the grayscale <code>prepare_data</code> writes.</sub></p>

## 4. Method

### 4.1 `train_cnn.c`: convolution and pooling ahead of the fully-connected layers

<p align="center">
  <img src="figures/architecture_cnn.svg" alt="CNN architecture: input 28 by 28 by 1; 5 by 5 convolution with 8 filters, GELU and same padding to 28 by 28 by 8; 2 by 2 max pool to 14 by 14 by 8; 5 by 5 convolution with 16 filters and GELU to 14 by 14 by 16; 2 by 2 max pool to 7 by 7 by 16; flatten into a 120-unit GELU layer; 30% dropout; a 20-unit GELU layer; 10-way softmax output." width="100%">
</p>
<p align="center"><sub><b>Figure 3.</b> The CNN. Two convolution and pooling stages turn the 28 × 28 image into 7 × 7 × 16 feature maps before the fully-connected layers.</sub></p>

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 28 × 28 × 1 | one channel, gray level 0–1 |
| 1 | CNN | 28 × 28 × 8 | 5 × 5 kernel, 8 filters, stride 1, "same" padding, so strokes near the border are seen by every kernel position; GELU |
| 2 | Pool | 14 × 14 × 8 | 2 × 2 max pool, stride 2 |
| 3 | CNN | 14 × 14 × 16 | 5 × 5 kernel, 16 filters, "same" padding, GELU — features of features: strokes, then shapes |
| 4 | Pool | 7 × 7 × 16 | 2 × 2 max pool, stride 2 |
| 5 | FC | 120 | GELU |
| 6 | Dropout | 120 | 30%, training only |
| 7 | FC | 20 | GELU |
| 8 | Output | 10 | Softmax (cross-entropy loss) |

100,254 trainable parameters. The two convolutions contribute only 3,424 of them (208 + 3,216); the first fully-connected layer, reading the 784 flattened values the second pooling stage leaves, holds 94,200. The convolutions are where the arithmetic goes instead: about 880,000 multiply-accumulates per digit, against about 109,000 for the fully-connected network.

### 4.2 `train_fc.c`: a plain fully-connected network

<p align="center">
  <img src="figures/architecture_fc.svg" alt="Fully-connected architecture: 784 flattened input pixels, dense all-to-all into a 128-unit GELU layer, then a 64-unit GELU layer, then a 10-way softmax output." width="820">
</p>
<p align="center"><sub><b>Figure 4.</b> The fully-connected baseline: every pixel connects to every unit of the first layer.</sub></p>

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 784 | flattened 28 × 28 pixels, no spatial structure |
| 1 | FC | 128 | GELU |
| 2 | FC | 64 | GELU |
| 3 | Output | 10 | Softmax (cross-entropy loss) |

109,386 trainable parameters. Every input pixel connects directly to every unit in the first layer: no shared weights, no spatial locality, no translation invariance. This is the baseline a CNN is normally justified against.

### 4.3 Training and testing

Both programs train the same way:

- **Plain SGD**, one digit at a time, at a learning rate of 0.005 multiplied by 0.9 after each epoch, stopping once validation error hasn't improved for 5 epochs and keeping the best model.
- **Random shifts.** Every training digit is moved by up to 2 pixels in each direction, a fresh random amount every epoch (`augment.h`). MNIST's digits are centered by their center of mass, but real input never sits exactly where theirs do. Validation and test digits are scored as they are.

`test` scores the training and test sets the same way for either model: a digit counts as correct when the network's most probable class is its label.

## 5. Results

Five runs of each network, with seeds 1–5 (`NN_SEED`, see [`../README.md`](../README.md)), each scored on the same 10,000 test digits. Random initialization and shuffling make every run a little different. The rest of this document uses one *reference model* of each, its median run: seed 2 for the CNN and seed 5 for the fully-connected network.

| | Parameters | Multiply-adds per digit | Test accuracy, all runs | Median | Reference model (mistakes) | Training time per epoch |
|---|---|---|---|---|---|---|
| `train_cnn` | 100,254 | ~880K | 99.38–99.44% (5 runs) | 99.40% | **99.40%** (60) | 5.4 s |
| `train_fc` | 109,386 | ~109K | 98.66–98.84% (5 runs) | 98.78% | 98.78% (122) | 1.1 s |

Training times are single-threaded on the desktop used for this document. The runs stopped after 19–35 epochs (CNN) and 24–43 (fully connected), so a CNN run takes 1.7–3.2 minutes and a fully-connected one under a minute.

**What convolution buys.** With slightly fewer parameters, the CNN makes about half the mistakes on digits from writers it never saw: 60 against 122 for the two reference models. It also stands up to the published record: LeNet-5, the convolutional network MNIST was introduced with, scored 99.05% on this same test set [1].

**What it costs.** The arithmetic: about eight times as many multiply-adds per digit, and an epoch of training about five times longer. For a device reading one digit at a time that is still only milliseconds of work, 20 ms on a 160 MHz Cortex-M33 (see section 6), but it's the trade the CNN makes: computation for accuracy, with about the same number of weights. Its working buffers do need more RAM: about 36 KiB, against about 4.5 KiB (section 6).

**What each change bought.** An earlier version of this example scored 98.24% (CNN) and 97.26% (fully connected), from one run each. Most of the gap was in how it was measured and trained, not in either network's shape:

| Change | CNN, test accuracy | Fully connected |
|---|---|---|
| Earlier version: binarized pixels, random 80/10/10 split of all 70,000 digits, a digit correct only if its class scored at least 0.5 (one run each) | 98.24% | 97.26% |
| Grayscale pixels, MNIST's own test set, scored by most probable class (five runs) | 98.71–98.96% | 97.47–97.96% |
| + GELU on the convolutions, which had been linear (three runs) | 98.97–99.25% | — |
| + random shifts of up to 2 pixels (three runs) | 99.11–99.26% | 98.08–98.35% |
| + learning rate × 0.9 per epoch: this example's code (five runs each) | **99.38–99.44%** | **98.66–98.84%** |

Adam was also tried in place of plain SGD. With one digit per update it scored lower, with and without the shifts (98.75–99.17%, three runs each): its per-weight step sizes chase noise. Averaging 32 digits per update with `nn_set_batch_size()` fixes that, and it then matches SGD rather than beating it: 99.33–99.45%, median 99.40%, over five runs (learning rate 0.001, decaying by 0.9 per epoch). For the fully-connected network, Adam with 64 digits per update scored 98.60–98.81%, median 98.66%. Both networks stay on SGD here, which reaches the same accuracy without Adam's two extra floats per weight.

<p align="center">
  <img src="figures/training.svg" alt="Training and validation cross-entropy per epoch for one run of each network. CNN: validation error falls to its best, 0.023, at epoch 16, below training error for the first 12 epochs. Fully connected: validation error falls more slowly to its best, 0.043, at epoch 38, below training error for the first 26 epochs." width="900">
</p>
<p align="center"><sub><b>Figure 5.</b> Training curves for the reference run of each network. The dot marks the epoch whose model was saved (lowest validation error); training stopped five epochs later.</sub></p>

For the first 12 of the CNN's 21 epochs, and 26 of the fully-connected network's 43, validation error stays below training error, the reverse of the usual overfitting picture. Training digits are shifted at random and the CNN's dropout is active during training, so the training set is the harder of the two. Training error only falls below validation error once the learning rate has decayed, and not by much. Neither network memorizes its training digits the way the earlier, unshifted fully-connected network did.

<p align="center">
  <img src="figures/confusion.svg" alt="Confusion matrix of the reference CNN on 10,000 test digits; diagonal counts between 886 and 1,133; the largest off-diagonal counts are 5 read as 3 and 4 read as 9 (5 times each), then 9 read as 4, 7 read as 2, and 6 read as 1 and as 0 (4 each)." width="560">
</p>
<p align="center"><sub><b>Figure 6.</b> The reference CNN's test-set confusion matrix (9,940 of 10,000 correct, 99.40%). Diagonal: correct; red cells: mistakes, darker for more.</sub></p>

<p align="center">
  <img src="figures/mistakes.png" alt="Twenty-four misclassified test digits, each labeled with its true and predicted class; many are ambiguous or unusually written." width="760">
</p>
<p align="center"><sub><b>Figure 7.</b> The first 24 test digits the CNN gets wrong, labeled true → predicted. Many are hard for a person too.</sub></p>

The mistakes that remain are the familiar MNIST ones. 5s become 3s (5 times) and 4s become 9s (5), like the heavy, closed 4s in Figure 7, and 9s with an open loop become 4s (4). 7s become 2s (4), like the crossbarred one, and 6s become 0s where the loop is flattened (4) or 1s where it is barely there (4). Digit 6 has the lowest per-class accuracy (99.0%), then 4 (99.2%); 1 has the highest (99.8%), then 0 (99.7%).

<p align="center">
  <img src="figures/predict.svg" alt="predict.c's built-in 28 by 28 sample, a blocky 8, beside the CNN's softmax output: 0.99999 for 8, and under 0.00001 for every other digit." width="760">
</p>
<p align="center"><sub><b>Figure 8.</b> <code>predict</code> on its built-in sample: the input, and the CNN's probability for each digit.</sub></p>

## 6. Running on the device

`predict.c` is the shape of the application code: load a model, fill a 784-float input buffer with the 28 × 28 image (each pixel's gray level, 0 to 1, row by row), call `nn_predict()`, and take the most probable class. On the device the image comes from the touch panel or camera instead, scaled and centered the way MNIST digits are.

| Resource | CNN | Fully connected |
|---|---|---|
| **Flash**, int8, `export --inplace` | 101,680 bytes | 110,864 bytes |
| **RAM**, model loaded with `nn_load_model_inplace()`, on a Cortex-M33 | ~36 KiB | ~4.5 KiB |
| **Compute** per digit | ~880,000 multiply-adds (19.9 ms on a 160 MHz Cortex-M33) | ~109,000 multiply-adds (2.4 ms) |
| Accuracy cost of int8 (five runs each) | none: each run within 0.04 points (99.38–99.44% → 99.34–99.43%) | none: each run within 0.03 points (98.66–98.84% → 98.65–98.81%) |

To build the flash-resident int8 model:

```
../../quantize model_cnn.txt model_cnn_q.txt
../../export model_cnn_q.txt model_cnn.inplace --inplace
./test model_cnn.inplace
```

A model loaded with `nn_load_model_inplace()` keeps its weights in flash, and its activations in two buffers that every layer shares, each as wide as the widest layer it holds. Its 8-bit layers, which are all of them but pooling and dropout, add a byte for each input of the widest (for a convolution with padding, with its border of padding too, then one output pixel's receptive field, or on a CPU with Arm's DSP extension two, and both again at 16 bits) and four bytes for each neuron or output channel. Over two-thirds of the CNN's 36 KiB is the first convolution's 28 × 28 × 8 output; about half the fully-connected network's 4.5 KiB is its first layer's 784 inputs, at 8 bits and, on a CPU with the DSP extension, again at 16. Both were measured on an STM32U585, a Cortex-M33 at 160 MHz, with the int8 models' weights in flash: the CNN takes 19.9 ms per digit, and the fully-connected network 2.4 ms.

## 7. Limitations

- **MNIST is clean.** Its digits are size-normalized, centered and written on blank paper. Real input needs the same preprocessing — crop to the stroke, scale to 20 × 20 inside the 28 × 28 frame, center by mass — and a model meant for a particular pen, camera or form should be fine-tuned on samples from it.
- **Shifts only.** Training augments by position alone. Small rotations, scaling and stroke-width changes are the usual next steps, and most published MNIST results above 99.5% use them.
- **Five runs each.** Run to run, test accuracy moves by a tenth or two of a point for each network.
- **Digits only.** Letters, multi-digit strings and rejecting non-digits all need more classes, more data, or a detector in front.

## Appendix A. Build and run

```
cd examples/character_recognition
make
```

This downloads the original MNIST files (~11 MB, into `dataset/`; yann.lecun.com no longer serves them, so they come from Google's byte-identical CVDF mirror) and converts them to `train.csv`, `validation.csv` and `test.csv` with `prepare_data`.

| Command | What it does |
|---|---|
| `./train_cnn model_cnn.txt` | trains the CNN (resumes if the file exists) |
| `./train_fc model_fc.txt` | trains the fully-connected network; use a different model file than the CNN's |
| `./test model_cnn.txt` | scores either model on the train and test sets |
| `./predict model_cnn.txt` | runs either model on `predict.c`'s built-in sample |

The figures in this document are generated by `tools/docs/character_recognition.py`.

## Appendix B. Program output

Everything below comes from the two reference models.

Training log (`NN_SEED=2 ./train_cnn model_cnn.txt`):
```
Random seed: 2 (NN_SEED=2 repeats it)
Creating new model.
train error, validation error, learning rate
0.32295, 0.06006, 0.00500
0.09987, 0.03688, 0.00450
0.07375, 0.03042, 0.00405
0.06144, 0.03242, 0.00364
0.05354, 0.02855, 0.00328
0.04399, 0.02906, 0.00295
0.04377, 0.02852, 0.00266
0.03961, 0.02605, 0.00239
0.03379, 0.02497, 0.00215
0.03044, 0.02646, 0.00194
0.02807, 0.02486, 0.00174
0.02811, 0.02558, 0.00157
0.02582, 0.02760, 0.00141
0.02541, 0.02476, 0.00127
0.02364, 0.02527, 0.00114
0.02268, 0.02329, 0.00103
0.02132, 0.02494, 0.00093
0.02062, 0.02409, 0.00083
0.02069, 0.02567, 0.00075
0.02010, 0.02348, 0.00068
0.01892, 0.02633, 0.00061
No validation improvement for 5 epochs (best: 0.02329) -- stopping early.
Final (last epoch) train error: 0.018923, validation error: 0.026325
Best validation error (the model saved to disk): 0.023294
Training epochs: 21
```

`test model_cnn.txt`:
```
Train: 53856/54000 = 99.73%
Test : 9940/10000 = 99.40%
```

`predict model_cnn.txt` (per-class probability for the built-in sample):
```
0: 0.00000
1: 0.00000
2: 0.00000
3: 0.00000
4: 0.00000
5: 0.00000
6: 0.00000
7: 0.00000
8: 0.99999
9: 0.00000
```

Training log (`NN_SEED=5 ./train_fc model_fc.txt`):
```
Random seed: 5 (NN_SEED=5 repeats it)
Creating new model.
train error, validation error, learning rate
0.43789, 0.12352, 0.00500
0.18728, 0.10229, 0.00450
0.14214, 0.09452, 0.00405
0.12436, 0.08086, 0.00364
0.10732, 0.06714, 0.00328
0.09980, 0.06914, 0.00295
0.08991, 0.06604, 0.00266
0.08214, 0.06215, 0.00239
0.07956, 0.06408, 0.00215
0.07395, 0.05668, 0.00194
0.06945, 0.05448, 0.00174
0.06659, 0.05229, 0.00157
0.06220, 0.04991, 0.00141
0.05911, 0.05371, 0.00127
0.05875, 0.04958, 0.00114
0.05501, 0.04803, 0.00103
0.05280, 0.05180, 0.00093
0.05351, 0.04880, 0.00083
0.05174, 0.04739, 0.00075
0.05164, 0.04709, 0.00068
0.04940, 0.04706, 0.00061
0.04925, 0.04717, 0.00055
0.04736, 0.04684, 0.00049
0.04747, 0.04541, 0.00044
0.04571, 0.04531, 0.00040
0.04605, 0.04578, 0.00036
0.04555, 0.04630, 0.00032
0.04693, 0.04520, 0.00029
0.04370, 0.04586, 0.00026
0.04453, 0.04504, 0.00024
0.04505, 0.04520, 0.00021
0.04454, 0.04443, 0.00019
0.04188, 0.04514, 0.00017
0.04338, 0.04406, 0.00015
0.04387, 0.04343, 0.00014
0.04393, 0.04419, 0.00013
0.04282, 0.04404, 0.00011
0.04074, 0.04316, 0.00010
0.04159, 0.04367, 0.00009
0.04219, 0.04341, 0.00008
0.04322, 0.04357, 0.00007
0.04065, 0.04320, 0.00007
0.04113, 0.04327, 0.00006
No validation improvement for 5 epochs (best: 0.04316) -- stopping early.
Final (last epoch) train error: 0.041134, validation error: 0.043271
Best validation error (the model saved to disk): 0.043157
Training epochs: 43
```

`test model_fc.txt`:
```
Train: 53528/54000 = 99.13%
Test : 9878/10000 = 98.78%
```

## References

1. Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, 1998.
2. Y. LeCun, C. Cortes and C. J. C. Burges, "The MNIST database of handwritten digits."
3. Handwritten character recognition on an STM32H7 with this library, [video demonstration](https://www.youtube.com/watch?v=cqjwSkrGtww).
