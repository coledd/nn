<p align="center">
  <img src="figures/banner.svg" alt="Object Detection: finding and counting red cells, white cells and platelets in a microscope photo of a blood smear." width="100%">
</p>

> **Abstract.** A complete blood count is, at its core, counting: red cells, white cells and platelets in a known volume of blood. This example trains a 15,763-parameter fully convolutional network to find and count all three in a microscope photo of a stained blood smear, using the public BCCD dataset of 364 labeled photos. Instead of predicting boxes, the network outputs one coarse heatmap per class whose peaks mark cell centers, so detection needs no changes to the library. On BCCD's held-out test photos, averaged over five trained models, it finds every one of the 71 labeled white cells, reaches 77% F1 on red cells with a total count within 5% of the labeled one, and 72% F1 on platelets. Quantized to int8 it fits in 17 KB of flash and about 84 KiB of RAM. The dataset's labels miss many cells, which limits what any score against them can show; the numbers are reported as measured, with that limit quantified.

| | |
|---|---|
| **Task** | Object detection and counting: red blood cells, white blood cells and platelets in one photo |
| **Data** | BCCD (Blood Cell Count and Detection): 364 photos of stained smears with a labeled box around each cell; MIT license; downloaded by the Makefile |
| **Model** | Fully convolutional network, 64×48 RGB input → three 16×12 center heatmaps (1×1 convolution + sigmoid); 15,763 parameters |
| **Hardware** | Any microcontroller with ≥256 KiB of RAM and a camera on a microscope; 16,636 bytes of flash for the int8 model |
| **Result** | Test-set F1, mean of five models: white cells 97.3% (all 71 found), red cells 77.3%, platelets 72.3% |

## 1. The problem

Every other example in this series gives one answer per input: a digit, a gesture, cat or dog. This one says *what* is in the frame, *where*, and *how many* — which is what object detection means. A blood count is a counting problem, so it makes a natural first detector.

Think of a handheld blood analyzer, or a microscope camera clipped onto a phone, at a rural clinic or a field hospital. A complete blood count is, at its core, counting: how many red cells, white cells and platelets are in a known volume of blood. Doing it on the device means a result in seconds with no lab and no network connection, and a patient's blood photo that never leaves the device.

## 2. The device

<p align="center">
  <img src="figures/device.svg" alt="Cutaway of a handheld blood analyzer: a light source shines through a stained smear on a glass slide into an objective lens and camera; a controller board runs the detector and a screen shows the counts, 11 red cells, 1 white cell and 1 platelet. An inset shows cells with one detected center dot each." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> The application this example targets: a camera on a small transmitted-light microscope, and a controller that turns each frame into cell counts. The counts shown are <code>predict</code>'s for the test photo in figure 7. Schematic, not to scale.</sub></p>

The pieces map onto firmware the same way [`image_classification`](../image_classification/README.md)'s do:

1. **Preprocessing** (`image_prep.[ch]`): area-average the whole 640×480 camera frame down to 64×48 RGB and normalize each color channel to zero mean and unit variance. Unlike `image_classification`, there's no crop: a detector has to look at the whole frame. No heap and no file I/O, so this ships into firmware next to `nn.c`/`nn.h`.
2. **The detector** (`train.c`): the fully convolutional network of [section 4.2](#42-network), whose output is one 16×12 heatmap per class.
3. **Decoding** (`heatmap.[ch]`): turn the three heatmaps into a list of detections (class, position, score) by finding their peaks. This is the step between `nn_predict()` and "11 red cells, 1 white cell, 1 platelet", so it ships into firmware too.

`predict.c` illustrates that split: everything in it except decoding the image file is what firmware would do.

## 3. The data

BCCD [1] is 364 photos of stained blood smears, 640×480 pixels, with a Pascal VOC box around each labeled cell. `prepare_data.c` decodes the photos with [`stb_image.h`](https://github.com/nothings/stb) (vendored at the repository root and shared with `image_classification`), reads each photo's XML annotation, and keeps BCCD's published train/val/test split. The Makefile downloads a pinned commit of the dataset (~8 MB).

<p align="center">
  <img src="figures/cells.jpg" alt="A test photo with every labeled cell boxed: about fifteen red cells in blue, one large white cell in orange, and one small platelet in green; three crops beside it show a red cell about 89 pixels across, a white cell about 213, and a platelet about 43, all at the same scale. Several red cells at the right edge have no box." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> Test photo <code>BloodImage_00011</code> with its labeled boxes, and one cell of each class cropped at the same scale. Note the red cells at the right with no box: the labels are incomplete (see below). Photo from the BCCD dataset, MIT license.</sub></p>

| File | Source | Photos | RBC | WBC | Platelets |
|---|---|---|---|---|---|
| `train.csv` | `ImageSets/Main/train.txt`, ×32 augmented rows per photo | 205 | 2,381 | 214 | 209 |
| `validation.csv` + `validation_boxes.txt` | `ImageSets/Main/val.txt` | 87 | 967 | 87 | 83 |
| `test.csv` + `test_boxes.txt` | `ImageSets/Main/test.txt` | 72 | 805 | 71 | 69 |

A typical photo has a dozen red cells, almost always exactly one white cell, and zero to a few platelets. They're very different sizes: in the 640×480 photos a median white cell is ~190 pixels across, a red cell ~100, and a platelet ~40. The `*_boxes.txt` files carry each photo's labeled boxes in its original pixel coordinates; `test.c` scores detections against those boxes rather than against the heatmap targets.

**Augmentation.** 205 training photos is very little, so `train.csv` has 32 rows per photo. A blood smear has no "up", so the photo and its three mirror images (left-right, top-bottom, and both, which is a 180° rotation) are equally valid. Every row after those four is randomly mirrored, shifted by up to ±10% of the frame, and rescaled by up to ±10%. (A 90° rotation would be just as valid, but would turn the 4:3 frame into a 3:4 one.) Color jitter isn't needed: the per-channel normalization already removes a frame's overall color cast, which is most of what differs between slides and microscopes. The augmentation uses a fixed random seed, so rerunning `prepare_data` reproduces the same `train.csv`.

**The labels are incomplete.** Many BCCD photos have red cells with no box; a few have no red-cell boxes at all, and some white cells have no WBC box. A model that finds those cells gets marked down for it, which limits what any score against these labels can show. [Section 5](#5-results) quantifies how much.

## 4. Method

### 4.1 Detection as center heatmaps

Detectors like YOLO [2] and SSD [3] predict, for every grid cell, an "is there an object" score, four box coordinates, and a per-cell class softmax, trained with a different loss for each part and a mask so cells with no object don't train box coordinates. This library's `nn_train()` has one loss for the whole output layer: cross-entropy for a softmax output, MSE for anything else. So this example uses the simpler formulation small embedded detectors such as Edge Impulse's FOMO use: **predict object centers, not boxes**.

<p align="center">
  <img src="figures/heatmaps.png" alt="A test photo downsampled to the 64 by 48 network input, beside the network's three 16 by 12 output heatmaps: the red-cell heatmap has a bright blob over each red cell, the white-cell heatmap one blob at the center of the white cell, and the platelet heatmap one blob at the top left where the platelet is." width="900">
</p>
<p align="center"><sub><b>Figure 3.</b> What the network sees and what it outputs, for test photo <code>BloodImage_00007</code>: the 64×48 input and the three 16×12 heatmaps from the reference model of section 5 (darker is more confident). Each blob's peak is one detection.</sub></p>

- The network's output is one heatmap per class on a coarse 16×12 grid, each cell covering a 40×40-pixel patch of the original photo. A cell's value is the network's confidence that an object of that class is *centered* in it.
- The training target for each object is 1 at the cell containing its center, falling off as a Gaussian (σ = 0.7 cells) over the neighboring cells. Everywhere else it's 0. Every output has a target, so plain MSE trains it with no masking.
- At inference, `heatmap_decode()` reports every cell that's above a threshold and a local maximum among its 8 neighbors as one detection, positioned at the value-weighted center of that 3×3 neighborhood. The count for a class is the number of its detections.

**Why soft targets.** With a target of 1 at the center cell alone, a white cell is 1 positive cell out of 192 in its heatmap, and a photo has one white cell. The cheapest way to drive MSE down is then to predict ~0 everywhere — and on this data that's what training does: white-cell and platelet F1 stay at zero. Spreading each target over its neighbors gives every object several cells of positive signal, and stops penalizing a prediction that's one cell off as harshly as one that's nowhere near. `heatmap_decode()`'s local-maximum step turns each blob back into one detection.

The trade-off is that there are no boxes, just centers, and two objects of the same class whose centers fall in the same cell count as one. For blood cells neither matters much. A count doesn't need boxes, and at 16×12, 99.5% of the labeled objects in the validation and test sets are still counted separately.

**No library changes were needed.** The network's last layer is a `LAYER_TYPE_CNN` with a 1×1 kernel and a sigmoid, not a `LAYER_TYPE_OUTPUT`: `nn_train()` computes the loss on whatever the final layer is. A 1×1 convolution applies the same small classifier at every grid cell, and its CHW output is exactly the heatmap layout. A fully-connected output layer in its place would need 3.5 million weights to connect every feature to every output; the 1×1 convolution needs 99.

### 4.2 Network

<p align="center">
  <img src="figures/architecture.svg" alt="Fully convolutional heatmap network: a 64 by 48 by 3 input, a 5 by 5 stride-2 GELU convolution to 32 by 24 by 8, a 3 by 3 GELU convolution to 32 by 24 by 16, 2 by 2 max pooling to 16 by 12 by 16, two 3 by 3 GELU convolutions at 16 by 12 by 32, then a 1 by 1 convolution with sigmoid to three 16 by 12 heatmaps." width="900">
</p>
<p align="center"><sub><b>Figure 4.</b> The network in <code>train.c</code>, one box per layer; the shape under each box is its output.</sub></p>

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 64×48×3 | RGB, normalized per channel |
| 1 | CNN | 32×24×8 | 5×5 kernel, stride 2, GELU |
| 2 | CNN | 32×24×16 | 3×3 kernel, "same" padding, GELU |
| 3 | Pool | 16×12×16 | 2×2 max pool, stride 2 |
| 4 | CNN | 16×12×32 | 3×3 kernel, "same" padding, GELU |
| 5 | CNN | 16×12×32 | 3×3 kernel, "same" padding, GELU |
| 6 | CNN | 16×12×3 | 1×1 kernel, sigmoid (MSE loss): RBC, WBC, platelet heatmaps |

15,763 trainable parameters. Layers 4 and 5 run at the output grid's resolution with no pooling, so neighboring cells stay distinct, and they widen what each output cell sees to 27×27 input pixels (a white cell is ~20 across at this scale). The first layer's stride of 2 takes the frame straight from 64×48 to 32×24, so no full-resolution 64×48×8 feature map is ever held in RAM; a stride-1 convolution followed by pooling would need about two-thirds more activation memory (122 KiB, against this layout's 72 KiB) for the same accuracy.

### 4.3 Choosing the threshold

<p align="center">
  <img src="figures/threshold.svg" alt="Line chart of validation F1 against peak threshold from 0.1 to 0.9 for the three classes: white cells stay near 99 percent up to 0.6, red cells and platelets peak at 0.4, near 78 and 73 percent, and all three fall steeply above 0.7." width="760">
</p>
<p align="center"><sub><b>Figure 5.</b> Validation F1 per class as the peak threshold varies, from <code>test</code>'s sweep for the reference model. 0.4 (<code>HEATMAP_THRESHOLD</code> in <code>heatmap.h</code>) is near the peak for all three classes.</sub></p>

`test.c` first sweeps the peak threshold on `validation.csv`, then scores `test.csv` once at `HEATMAP_THRESHOLD`. The curves are flat between 0.3 and 0.5, so the exact choice matters little; above 0.7 every class loses recall fast.

## 5. Results

Scored on BCCD's 72-photo test split at the 0.4 threshold, averaged over five independently trained models, with seeds 1–5 (`NN_SEED`, see [`../README.md`](../README.md)); ranges in parentheses. Figures 3, 5 and 7 and appendix B use one *reference model*, the median of the five by red-cell and by platelet F1: seed 2. A detection is a hit if its center falls inside a labeled box of the same class (see `test.c`). "Count MAE" is the mean absolute difference, per photo, between the number of detections and the number of labeled objects.

<p align="center">
  <img src="figures/results.svg" alt="Grouped bars of test precision and recall per class, mean of five models: red cells 77 and 78 percent, white cells 95 and 100, platelets 73 and 72; ranges are widest for platelets, 69 to 76 percent precision and 67 to 75 percent recall." width="760">
</p>
<p align="center"><sub><b>Figure 6.</b> Test-set precision and recall per class, mean of five trained models; the ticks span the five models' range (white cells: identical for all five).</sub></p>

| Class | Precision | Recall | F1 | Count MAE per photo | Total count (labeled) |
|---|---|---|---|---|---|
| Red blood cells | 76.7% (75.0–79.2) | 78.1% (76.4–79.5) | **77.3%** (76.7–78.2) | 2.89 (of ~11 per photo) | 820 (805) |
| White blood cells | 94.7% (all five) | 100% (all five) | **97.3%** (all five) | 0.06 | 75 (71) |
| Platelets | 73.1% (69.0–75.8) | 71.6% (66.7–75.4) | **72.3%** (69.7–75.4) | 0.41 | 68 (69) |

What those numbers mean depends heavily on the labels, so class by class:

- **White cells: in fact every one found, with no false alarms.** All five models found every one of the 71 labeled white cells, and all five made the same 4 "false positive" detections. All 4 are real white cells the labels miss: in `BloodImage_00135` the white cell is boxed as a platelet, and in `00171`, `00178`, and `00327` it has no box at all. Against what is actually in the photos, every model found all 75 white cells and nothing else.
- **Red cells: close in total, ±3 per photo, partly because of the labels.** Over the whole test set every model's count is within 5% of the labels' (820 detected on average, 777–841, vs. 805 labeled), but a single photo's count is off by ~2.9 cells out of ~11. Part of that is the labels. Three test photos (`00249`, `00303`, `00327`) have no red-cell boxes at all, though each is full of red cells, so every detection in them (35, for the reference model) counts as a false positive. Leaving out just those three photos raises that model's red-cell precision from 75.9% to 79.2%. Other photos have scattered unlabeled cells too: four of the eleven red-cell detections in figure 7 are real cells with no box. The misses are the model's own: they concentrate in clumps of overlapping cells, which at 64×48 often merge into one blob with one peak.
- **Platelets: the hardest class, and the noisiest number.** A platelet is ~4 pixels across at the network's 64×48 input, and the models find only 72% of them on average. F1 also varies most between models (70–75%). With only 69 platelets in the test set, each one is worth 1.4 points of recall.

<p align="center">
  <img src="figures/detections.jpg" alt="Test photo BloodImage_00007 with its labeled boxes and the reference model's detections as dots: one white-cell detection at the center of the large white cell, one platelet at top left, and eleven red-cell detections, four of them on red cells at the right that have no labeled box." width="760">
</p>
<p align="center"><sub><b>Figure 7.</b> <code>predict</code> on test photo <code>BloodImage_00007</code>: boxes are the dataset's labels, dots are the reference model's detected centers. The four red-cell dots with no box around them, right of center, are real cells the labels miss. Photo from the BCCD dataset, MIT license.</sub></p>

## 6. Running on the device

| Resource | Cost |
|---|---|
| **Flash** | **16,636 bytes**, quantized to int8 and exported with `export --inplace`. Quantization cost little accuracy. Over the five models, int8 found the same white cells and moved red-cell F1 by at most 0.2 points; platelet F1 was unchanged for three of them and 0.5 and 1.5 points lower for the other two (one more platelet detected, one fewer found); the reference model's was unchanged at 72.5%. |
| **RAM** | About **84 KiB** on a Cortex-M33: a model loaded with `nn_load_model_inplace()` keeps its weights in flash, and its activations in two buffers that every layer shares, each as wide as the widest layer it holds. Plus the caller's 36 KiB input buffer. That fits a 256 KiB-RAM microcontroller. |
| **Compute** | About **4.0 million** multiply-adds per photo: 82 ms on an STM32U585, a Cortex-M33 at 160 MHz, with the int8 model's weights in flash (measured). |

To build the flash-resident int8 model:

```
../../quantize model.txt model_q.txt
../../export model_q.txt model.inplace --inplace
./test model.inplace
```

## 7. Limitations

- **Not a medical device.** A blood count used for diagnosis needs a known blood volume per frame, many frames per sample, calibration against a reference analyzer, and clinical validation. This example demonstrates the detection step only.
- **The labels limit the score.** As section 5 shows, a meaningful share of what counts as error here is the dataset's missing boxes. With 205 training photos and labels that miss cells, better labels — not a bigger network — are the obvious next step.
- **Clumps.** Overlapping red cells often merge into one blob at 64×48 and are counted once. A higher input resolution might separate more of them, at a proportional cost in RAM; that isn't measured here.
- **Centers, not boxes.** The detector reports where each cell is, not how big it is. Measurements that need cell size or shape (for example, the red-cell size distribution in a full blood count) need a different output.

## Appendix A. Build and run

```
cd examples/object_detection
make
```

The first `make` downloads the dataset and builds the CSVs.

| Command | What it does |
|---|---|
| `./train model.txt` | trains the detector; the reference model took 52 seconds for 20 epochs on one desktop CPU core, with the machine otherwise idle |
| `./test model.txt [threshold]` | sweeps the peak threshold on `validation.csv`, then scores `test.csv` at `HEATMAP_THRESHOLD` (0.4) or the given threshold |
| `./predict model.txt <photo> [threshold]` | prints each class's count, each detection, and the 16×12 grid of detected classes |

The figures in this document are generated by `tools/docs/object_detection.py`.

## Appendix B. Program output

Everything below comes from the reference model.

Training log (`NN_SEED=2 ./train model.txt`):

```
Random seed: 2 (NN_SEED=2 repeats it)
Creating new model.
train error, validation error, learning rate
5.98849, 5.09207, 0.00100
4.73486, 4.24320, 0.00100
4.30069, 4.01087, 0.00100
4.09618, 3.94016, 0.00100
3.97276, 3.84644, 0.00100
3.88717, 3.81330, 0.00100
3.81589, 3.78346, 0.00100
3.75103, 3.73891, 0.00100
3.69807, 3.67310, 0.00100
3.65554, 3.68947, 0.00100
3.61553, 3.64245, 0.00100
3.58292, 3.68608, 0.00100
3.54778, 3.65071, 0.00100
3.52074, 3.63615, 0.00100
3.49451, 3.61106, 0.00100
3.47065, 3.80769, 0.00100
3.44782, 3.64532, 0.00100
3.42439, 3.67163, 0.00100
3.40349, 3.62973, 0.00100
3.38409, 3.62672, 0.00100
No validation improvement for 5 epochs (best: 3.61106) -- stopping early.
Final (last epoch) train error: 3.384087, validation error: 3.626715
Best validation error (the model saved to disk): 3.611057
Training epochs: 20
```

`./test model.txt`:

```
Threshold sweep on validation.csv (87 photos), F1 per class:
threshold        RBC       WBC  platelet
0.1            73.9%     98.9%     67.0%
0.2            75.7%     99.4%     71.7%
0.3            77.0%     99.4%     72.3%
0.4            77.8%     99.4%     73.3%
0.5            77.0%     99.4%     73.1%
0.6            72.9%     98.9%     71.2%
0.7            64.5%     97.1%     70.9%
0.8            51.7%     82.7%     61.8%
0.9            28.7%     46.0%     36.5%

test.csv (72 photos, BCCD's published test split), threshold 0.40:
class      precision    recall        F1  count MAE count (vs. labeled)
RBC            75.9%     78.3%     77.1%       2.88      830 (805)
WBC            94.7%    100.0%     97.3%       0.06       75 (71)
platelet       72.5%     72.5%     72.5%       0.42       69 (69)
```

`./predict model.txt dataset/BCCD/JPEGImages/BloodImage_00007.jpg`, the photo shown in figure 7. The grid at the bottom is the network's 16×12 output grid, with the class detected in each cell (R, W, or P):

```
RBC: 11
WBC: 1
platelet: 1

RBC       at ( 571,   72)  score 0.75
RBC       at ( 424,  147)  score 0.44
RBC       at (  92,  173)  score 0.48
RBC       at ( 452,  221)  score 0.68
RBC       at ( 546,  231)  score 0.61
RBC       at (  71,  343)  score 0.89
RBC       at ( 222,  338)  score 0.79
RBC       at ( 415,  350)  score 0.54
RBC       at ( 545,  350)  score 0.87
RBC       at ( 133,  415)  score 0.48
RBC       at ( 577,  415)  score 0.78
WBC       at ( 313,  180)  score 0.75
platelet  at ( 224,   36)  score 0.63

. . . . . P . . . . . . . . . .
. . . . . . . . . . . . . . R .
. . . . . . . . . . . . . . . .
. . . . . . . . . . R . . . . .
. . R . . . . W . . . . . . . .
. . . . . . . . . . . R . R . .
. . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . .
. R . . . R . . . . R . . R . .
. . . . . . . . . . . . . . . .
. . . R . . . . . . . . . . R .
. . . . . . . . . . . . . . . .
```

## References

1. Shenggan, "[BCCD Dataset](https://github.com/Shenggan/BCCD_Dataset)": a small-scale dataset for blood cell detection, GitHub, MIT license.
2. J. Redmon, S. Divvala, R. Girshick and A. Farhadi, "You only look once: unified, real-time object detection," *IEEE Conference on Computer Vision and Pattern Recognition*, 2016.
3. W. Liu et al., "SSD: single shot multibox detector," *European Conference on Computer Vision*, 2016.
