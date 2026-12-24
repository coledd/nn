<p align="center">
  <img src="figures/banner.svg" alt="Image Classification: telling a cat from a dog in an ordinary photo, on the microcontroller in a camera-equipped pet door." width="100%">
</p>

> **Abstract.** A camera-equipped pet door has to decide, on the spot and on its own microcontroller, whether the animal in front of it is the cat it should let in or the dog it should keep out. This example trains a 98,466-parameter convolutional network for that decision on about 23,300 ordinary pet photos from two public datasets, Kaggle Cats and Dogs and Oxford-IIIT Pet. Each photo is cropped and area-averaged to 48×48 RGB pixels by the same preprocessing code that would run on the device. Over five training runs it classifies 90.3–91.5% of a balanced held-out test set correctly (median 91.0%; guessing scores 50%) and 89.7–90.3% of Oxford's dog-heavy test set (median 89.9%; always answering "dog" scores 67.8%). Quantized to int8 it occupies 100 KB of flash and needs 194 KiB of RAM, plus a 27 KiB input buffer; a quarter-size variant scores 88.4% in 26 KB and about 100 KiB. Roughly one photo in eleven is still misclassified; the numbers are reported as measured.

| | |
|---|---|
| **Task** | Binary image classification: cat or dog, one photo at a time |
| **Data** | Kaggle Cats and Dogs (25,000 photos) and Oxford-IIIT Pet (~7,400 photos of 37 breeds), downloaded by the Makefile |
| **Model** | 4-stage CNN (5×5 and 3×3 convolutions, GELU, max pooling) → global average pooling → softmax 2; 98,466 parameters |
| **Hardware** | Any microcontroller with ≥256 KiB of RAM and a camera; 100,484 bytes of flash for the int8 model |
| **Result** | Test accuracy, median of five runs: 91.0% on the balanced Kaggle test set (90.3–91.5%), 89.9% on the Oxford test set (89.7–90.3%) |

## 1. The problem

Think of a camera-equipped pet door that lets the cat through but stays locked for the dog, or a feeder that only opens for the cat. A camera at the door or bowl wakes when something approaches and has to decide on the spot, on the device itself, with no cloud round-trip between the animal arriving and the latch deciding — the same reason [`wake_word_detection`](../wake_word_detection/README.md) runs its listener on the device.

Like [`character_recognition`](../character_recognition/README.md), this example classifies one whole image at a time with stacked convolution and pooling layers. Unlike MNIST's centered digits on blank backgrounds, these are ordinary pet photos — on couches, lawns, and in people's arms — and the task is harder than it sounds.

## 2. The device

<p align="center">
  <img src="figures/device.svg" alt="Side view of a pet door: a camera and controller housing with a motion sensor sits above the flap and looks out at an approaching cat; a latch at the bottom of the flap opens for cats and stays locked for dogs. An inset shows a real 48 by 48 pixel network input of a tabby cat." width="900">
</p>
<p align="center"><sub><b>Figure 1.</b> The application this example targets. A motion trigger wakes the camera; the controller classifies the animal and drives the latch. Inset: the 48×48 input the network actually receives, from a held-out test photo. Schematic, not to scale.</sub></p>

The pieces map onto firmware the same way [`wake_word_detection`](../wake_word_detection/README.md)'s do:

1. **Region of interest.** Something has to say *where* in the frame the animal is. On a real device that's a motion detector's changed-pixel bounding box; a camera mounted right at a pet door sees the animal fill most of the frame anyway, so `predict.c` defaults to the whole frame when no box is given.
2. **Preprocessing** (`image_prep.[ch]`): crop a square around that region, area-average it down to 48×48 RGB, and normalize it to zero mean and unit variance. No heap and no file I/O, so this ships into firmware next to `nn.c`/`nn.h`; the firmware has to run exactly what built the training data. It is the image counterpart of `audio_features.[ch]`.
3. **The classifier** (`train.c`): the CNN of [section 4.2](#42-network), with a 2-way softmax output.

`predict.c` illustrates that split: everything in it except decoding the image file is what firmware would do, since a camera hands over raw pixels from its sensor driver.

## 3. The data

Two public datasets are used together: Microsoft's [Kaggle Cats and Dogs](https://www.microsoft.com/en-us/download/details.aspx?id=54765) set — 25,000 shelter photos from Petfinder.com, originally collected for the Asirra CAPTCHA [1]; CDLA-Permissive 2.0 — and the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) [2], ~7,400 photos of 37 breeds (CC BY-SA 4.0, with image copyright remaining with the original owners).

<p align="center">
  <img src="figures/photos.jpg" alt="Six cat and six dog photos from the held-out Kaggle test split, each shown above its 48 by 48 pixel network input: the animals stay recognizable, though fine fur texture and eye detail blur away." width="900">
</p>
<p align="center"><sub><b>Figure 2.</b> Held-out Kaggle test photos (center square shown) and the 48×48 inputs <code>image_prep</code> makes of them. Photos from Kaggle Cats and Dogs, CDLA-Permissive 2.0.</sub></p>

`prepare_data.c` decodes the images with [`stb_image.h`](https://github.com/nothings/stb) (vendored at the repository root and shared with [`object_detection`](../object_detection/README.md); public domain / MIT; v2.30, commit `2c980bb`) and writes these CSVs:

| File | Source | Cat images | Dog images |
|---|---|---|---|
| `train.csv` | Kaggle photos numbered 2–9 mod 10, plus Oxford `trainval.txt` minus every 10th image | 11,068 | 12,241 |
| `validation.csv` | Kaggle photos numbered 0 mod 10, plus every 10th Oxford `trainval.txt` image | 1,368 | 1,500 |
| `test.csv` | Kaggle photos numbered 1 mod 10 | 1,250 | 1,250 |
| `test_oxford.csv` | Oxford `test.txt` (the dataset's published test split) | 1,183 | 2,486 |
| `test_oxford_labels.txt` | one breed name per `test_oxford.csv` row, for `test.c`'s per-breed breakdown | | |

The Kaggle photos come numbered 0–12,499 per class with no meaningful order and no published split, so splitting by number is an arbitrary but fixed, reproducible split. About 230 of them are actually BMP, GIF, or PNG files under a `.jpg` name, which `stb_image` decodes fine. Three are skipped (two empty files and one Photoshop file).

The two test sets answer different questions:

- `test.csv` is balanced, so guessing scores **50%**. It measures how well the model handles more photos like most of what it trained on.
- `test_oxford.csv` has twice as many dogs as cats (25 dog breeds vs. 12 cat), so always answering "dog" scores **67.8%**. Its breed labels show *which* cats and dogs the model confuses.

**Region of interest in training.** For Oxford photos the crop is a bounding box derived from the dataset's per-pixel animal outline (its "trimap"); Kaggle photos have no such annotation, so they use the whole frame. A real motion detector's boxes will be sloppier, which is why training also uses randomly shifted and rescaled crops, not just exact boxes.

**Augmentation.** Only `train.csv` is augmented. Every image becomes at least two rows, the crop and its mirror image, and each class is brought to at least 20,000 rows; with the combined datasets nearly balanced, every image gets exactly those two rows. A class with fewer images would get extra randomly mirrored crops, shifted and rescaled by up to ±15% of the box size. The evaluation CSVs are not augmented. The augmentation uses a fixed random seed, so rerunning `prepare_data` reproduces the same `train.csv`. On top of these fixed rows, `train.c` mirrors and shifts every row afresh each time it uses it ([section 4.3](#43-training)).

## 4. Method

### 4.1 Preprocessing

`image_prep.[ch]` turns a camera frame and a region of interest into the network's input: a square crop around the region, area-averaged to 48×48 RGB, then normalized per image to zero mean and unit variance. Area averaging (rather than point sampling) keeps every source pixel's contribution, so the 48×48 image is a faithful thumbnail rather than an aliased one. The normalization removes overall brightness and contrast, which vary far more between cameras and lighting than between cats and dogs.

### 4.2 Network

<p align="center">
  <img src="figures/architecture.svg" alt="CNN architecture: a 48 by 48 by 3 input, four stages of convolution with GELU and 2 by 2 max pooling (to 24 by 24 by 16, 12 by 12 by 32, 6 by 6 by 64 and 3 by 3 by 128), global average pooling to 128 values, and a 2-way softmax output." width="900">
</p>
<p align="center"><sub><b>Figure 3.</b> The network in <code>train.c</code>. Each stage is a convolution with a GELU activation followed by 2×2 max pooling; the shape under each box is its output.</sub></p>

| Layer | Type | Output shape | Notes |
|---|---|---|---|
| 0 | Input | 48×48×3 | RGB, normalized per image |
| 1 | CNN | 48×48×16 | 5×5 kernel, 16 filters, "same" padding, GELU |
| 2 | Pool | 24×24×16 | 2×2 max pool, stride 2 |
| 3 | CNN | 24×24×32 | 3×3 kernel, 32 filters, "same" padding, GELU |
| 4 | Pool | 12×12×32 | 2×2 max pool, stride 2 |
| 5 | CNN | 12×12×64 | 3×3 kernel, 64 filters, "same" padding, GELU |
| 6 | Pool | 6×6×64 | 2×2 max pool, stride 2 |
| 7 | CNN | 6×6×128 | 3×3 kernel, 128 filters, "same" padding, GELU |
| 8 | Pool | 3×3×128 | 2×2 max pool, stride 2 |
| 9 | Pool | 1×1×128 | 3×3 average pool ("global average pooling"): one value per feature map |
| 10 | Output | 2 | Softmax (cross-entropy loss): cat, dog |

98,466 trainable parameters, all but 258 of them in the four convolutional layers. There's no fully-connected hidden layer: global average pooling [3] reduces each of the 128 final feature maps to its average, so the output layer sees "how strongly each learned feature shows up anywhere in the crop" rather than a 1,152-wide map of where it showed up. That keeps the parameter count low and makes the classifier largely indifferent to where in the crop the animal sits.

`BASE_CHANNELS` in `train.c` sets the first stage's filter count; each later stage doubles it. At 8 the network has 25,042 parameters and costs a quarter of the flash and a third of the compute ([section 6](#6-running-on-the-device)).

### 4.3 Training

`train.c` trains with Adam [4] on mini-batches of 32 rows, starting at a learning rate of 0.001. It halves the rate after every epoch in which validation error doesn't improve, and stops once it has halved it six times, keeping the model with the lowest validation error. Every time a training row is used, it is mirrored left-right with probability 1/2 and shifted by up to 4 pixels in each direction, so the network never sees exactly the same image twice.

Each of those choices was measured against the training this example used before: plain SGD, one row at a time, a fixed learning rate, and `prepare_data`'s fixed rows only. The table averages seeds 1–3 of each recipe (the second and third rows stopped after 5 epochs without improvement, rather than after six halvings):

| Recipe | Channels (stage 1) | Kaggle test | Oxford test |
|---|---|---|---|
| Plain SGD, fixed learning rate | 8 | 85.1% | 84.2% |
| + halving the learning rate on a plateau | 8 | 85.1% | 84.1% |
| + fresh random mirror and shift every epoch | 8 | 86.5% | 85.4% |
| + Adam, mini-batches of 32 | 8 | 88.9% | 86.6% |
| + twice the filters in every stage | 16 | **91.0%** | **89.9%** |

Halving the learning rate made no difference on its own; the later rows keep it, and weren't measured without it. The fresh augmentation matters because `train.csv`'s rows are fixed: with the old recipe, training error kept falling while validation error rose after epoch 18, a sign of memorizing those exact images. Over five seeds, the 8-channel recipe scores a median of 88.4% (87.3–90.0%) on the Kaggle test and 86.7% on Oxford.

## 5. Results

Five training runs, with seeds 1–5 (`NN_SEED`, see [`../README.md`](../README.md)), each scored on the same two test sets. Random initialization and shuffling make every run a little different:

| Seed | Epochs | Kaggle test | Kaggle cats | Kaggle dogs | Oxford test | Oxford cats | Oxford dogs |
|---|---|---|---|---|---|---|---|
| 1 | 18 | 91.48% | 90.0% | 93.0% | 89.83% | 82.9% | 93.1% |
| 2 | 15 | 90.68% | 89.5% | 91.8% | 89.72% | 84.7% | 92.1% |
| **3** | 21 | **90.96%** | 90.6% | 91.4% | **90.27%** | 84.3% | 93.1% |
| 4 | 17 | 90.28% | 89.4% | 91.2% | 89.94% | 85.1% | 92.2% |
| 5 | 16 | 91.24% | 89.9% | 92.6% | 89.86% | 84.5% | 92.4% |

That is **90.3–91.5%** (median 91.0%) on the balanced Kaggle test and **89.7–90.3%** (median 89.9%) on the Oxford test. The rest of this document uses one *reference model*, the median run on the Kaggle test: seed 3. [Appendix B](#appendix-b-program-output) has its full output.

### 5.1 Accuracy

<p align="center">
  <img src="figures/accuracy.svg" alt="Grouped bars for the two test sets. Kaggle: overall 91.0 percent, cats 90.6, dogs 91.4, against a 50 percent guessing baseline. Oxford: overall 90.3 percent, cats 84.3, dogs 93.1, against a 67.8 percent always-dog baseline." width="900">
</p>
<p align="center"><sub><b>Figure 4.</b> Accuracy of the reference model on the two held-out test sets, overall and per class. The tick on each overall bar spans the five-run range; dashed lines mark each test set's trivial baseline.</sub></p>

Roughly one photo in eleven is misclassified. On the balanced Kaggle test every run leans slightly toward "dog": averaged over the five runs it gets 89.9% of cats and 92.0% of dogs right, and the reference model 90.6% and 91.4%. On Oxford the lean is larger: averaged over the five runs it catches 84.3% of cats and 92.6% of dogs. Figure 5 shows which breeds account for most of it.

### 5.2 By breed

<p align="center">
  <img src="figures/breeds.svg" alt="Horizontal bars of per-breed accuracy on the Oxford test set: Sphynx 62 percent, Scottish Terrier 74, Bengal 74, Keeshond 82, Egyptian Mau 84; American Pit Bull Terrier 98, Leonberger 98, Beagle 99, English Setter 99." width="820">
</p>
<p align="center"><sub><b>Figure 5.</b> Per-breed accuracy on the Oxford test set, the five hardest and the four easiest breeds, from the reference model (about 100 test photos per breed).</sub></p>

The hardest breeds are the plausible ones, and four of them, Sphynx, Bengal, Scottish Terrier and Keeshond, are among the six hardest in every run:

- **Unusual-looking cats:** hairless Sphynx is the hardest by far (62%), then Bengal with its leopard-like spots (74%) and the slender Egyptian Mau (84.5%).
- **Small or fluffy dogs:** Scottish Terrier (74%) and the fox-faced, thick-coated Keeshond (82%).
- **Easiest:** large and short-coated dogs such as English Setter and Beagle (99%), Leonberger and American Pit Bull Terrier (98%).

## 6. Running on the device

| Resource | Cost |
|---|---|
| **Flash** | **100,484 bytes**, quantized to int8 and exported with `export --inplace`. Quantization costs at most a quarter of a point: over the five runs each int8 model is within 6 of 2,500 Kaggle photos and 7 of 3,669 Oxford photos of its float model, some up and some down. The reference model goes from 90.96% / 90.27% on the two test sets to 90.92% / 90.27%. |
| **RAM** | **194 KiB** of heap (198,788 bytes) and under 1 KiB of stack, measured on the STM32U585 and in QEMU, with the int8 model above in flash (the same on both; its outputs for four test photos matched the desktop's to within 1.3e-6). A model loaded with `nn_load_model_inplace()` keeps its weights in flash, and its activations in two buffers that every layer shares, each as wide as the widest layer it holds: 180 KiB of the 194 is those two, most of it the first convolution's 48×48×16 output. Plus the caller's 27 KiB input buffer: about 222 KiB in all, which fits a 256 KiB-RAM microcontroller with 34 KiB left for the rest of the firmware. With `BASE_CHANNELS` 8 it is about 100 KiB, measured on a Cortex-M33. |
| **Compute** | About **10.7 million** multiply-adds per image, 3.2× the 8-channel model's 3.4 million. **190 ms** per photo (30.4 million cycles) on an STM32U585, a Cortex-M33 at 160 MHz, with the int8 weights in flash, measured over four test photos; the 8-channel model takes 74 ms. |

To build the flash-resident int8 model:

```
../../quantize model.txt model_q.txt
../../export model_q.txt model.inplace --inplace
./test model.inplace
```

**Less memory, or more accuracy.** `BASE_CHANNELS` in `train.c` trades memory and compute for accuracy. At 8 the model takes 26,220 bytes of flash, about 100 KiB of RAM and 74 ms per photo, and scores a median of 88.4% / 86.7% on the two test sets (five runs). `IMG_SIZE` in `image_prep.h` (any multiple of 16) is the other lever; changing it means rerunning `make`, which rebuilds the CSVs, and training a fresh model.

**Mirror averaging.** Classifying each photo and its mirror image, and averaging the two outputs, raises the median of the five runs to 91.7% on the Kaggle test and 90.7% on Oxford, at twice the compute per photo. `test.c` and `predict.c` don't do this; it was measured with a separate program.

## 7. Limitations

- **Not a finished product.** Roughly one photo in eleven is misclassified, and on Oxford's breeds about one cat in six is called a dog (15–17% over the five runs). A pet door built on this would still lock a cat out regularly.
- **Box quality.** The Oxford training crops come from careful per-pixel outlines, and the Kaggle photos use the whole frame. A real motion detector's boxes will be somewhere in between, so measure with your own detector in the loop before trusting these numbers.
- **Decision threshold.** `test.c` and `predict.c` pick whichever class scores higher. A pet door that errs toward keeping the dog out could require a higher cat score before opening, trading missed cats for fewer false openings. That trade-off isn't measured here.
- **Two kinds of animal.** Anything else at the door — a fox, a neighbor's cat, a raccoon — is still forced into "cat" or "dog". A deployed door would need a third class, or at least a confidence threshold, for animals it shouldn't recognize.

## Appendix A. Build and run

```
cd examples/image_classification
make
```

The first `make` downloads both datasets and extracts them into `dataset/`: Kaggle Cats and Dogs (~790 MB zip from Microsoft's download center) and Oxford-IIIT Pet (~790 MB of images and ~19 MB of annotations from Oxford's own host, which can be slow — about half an hour at 250 KB/s). It then builds `prepare_data` and runs it to produce the CSVs (a couple of minutes; `train.csv` is ~2.4 GB at 48×48), and builds `train`/`test`/`predict`. `make clean` keeps the downloads; `make distclean` removes them too.

| Command | What it does |
|---|---|
| `./train model.txt` | trains the model: ~46,000 rows at 48×48, 15–21 epochs over the five runs; the reference model took 18 minutes for 21 epochs, single-threaded, on an otherwise idle 32-core desktop (with `BASE_CHANNELS` 8, under 10 minutes). Re-running resumes from an existing model file |
| `./test model.txt` | confusion matrices, per-class and overall accuracy on both held-out test sets, and accuracy per Oxford breed |
| `./predict model.txt <image> [x y w h]` | classifies one image (JPEG, PNG, BMP, or GIF); the optional box is the animal's region in pixel coordinates, otherwise the frame's center square is used |

`prepare_data.c`'s `OXFORD_TRAIN` setting controls whether Oxford's training images go into `train.csv`/`validation.csv` (the default) or only its test split is used. Oxford is downloaded either way, since `test_oxford.csv` needs it.

The figures in this document are generated by `tools/docs/image_classification.py`.

## Appendix B. Program output

Everything below comes from the reference model (seed 3).

Training log (`NN_SEED=3 ./train model.txt`):
```
Random seed: 3 (NN_SEED=3 repeats it)
Creating new model.
train error, validation error, learning rate
0.54512, 0.45521, 0.00100
0.38758, 0.34386, 0.00100
0.32503, 0.34536, 0.00100
0.27102, 0.27827, 0.00050
0.25043, 0.26418, 0.00050
0.23559, 0.24959, 0.00050
0.22412, 0.23750, 0.00050
0.21518, 0.24432, 0.00050
0.19034, 0.22699, 0.00025
0.18250, 0.22689, 0.00025
0.17676, 0.22541, 0.00025
0.17134, 0.21979, 0.00025
0.16601, 0.21801, 0.00025
0.16368, 0.21714, 0.00025
0.15820, 0.21963, 0.00025
0.14494, 0.21629, 0.00013
0.14120, 0.21293, 0.00013
0.13808, 0.21587, 0.00013
0.13224, 0.21402, 0.00006
0.12828, 0.21000, 0.00003
0.12592, 0.21329, 0.00003
Learning rate halved 6 times (best: 0.21000) -- stopping.
Final (last epoch) train error: 0.125916, validation error: 0.213286
Best validation error (the model saved to disk): 0.210005
Training epochs: 21
```

`test model.txt` (per-breed table abridged to the five worst and four best):
```
test.csv (held-out Kaggle Cats and Dogs photos):
          cat       dog
cat       1132      118         (1132/1250 = 90.6%)
dog       108       1142        (1142/1250 = 91.4%)
Overall accuracy: 2274/2500 = 90.96%

test_oxford.csv (Oxford-IIIT Pet test split):
          cat       dog
cat       997       186         (997/1183 = 84.3%)
dog       171       2315        (2315/2486 = 93.1%)
Overall accuracy: 3312/3669 = 90.27%

Accuracy by breed (worst first):
  Sphynx                       cat   62/100 =  62.0%
  scottish_terrier             dog   73/ 99 =  73.7%
  Bengal                       cat   74/100 =  74.0%
  keeshond                     dog   81/ 99 =  81.8%
  Egyptian_Mau                 cat   82/ 97 =  84.5%
  ...
  american_pit_bull_terrier    dog   98/100 =  98.0%
  leonberger                   dog   98/100 =  98.0%
  beagle                       dog   99/100 =  99.0%
  english_setter               dog   99/100 =  99.0%
```

`predict` on a cat and a dog from the Oxford test split, whole frame:
```
$ ./predict model.txt dataset/images/British_Shorthair_97.jpg
cat: 1.00000
dog: 0.00000
Prediction: cat
$ ./predict model.txt dataset/images/japanese_chin_40.jpg
cat: 0.00346
dog: 0.99654
Prediction: dog
```

## References

1. J. Elson, J. R. Douceur, J. Howell and J. Saul, "Asirra: a CAPTCHA that exploits interest-aligned manual image categorization," *ACM Conference on Computer and Communications Security*, 2007.
2. O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, "[Cats and dogs](https://www.robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/parkhi12a.pdf)," *IEEE Conference on Computer Vision and Pattern Recognition*, 2012.
3. M. Lin, Q. Chen and S. Yan, "Network in network," *International Conference on Learning Representations*, 2014.
4. D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization," *International Conference on Learning Representations*, 2015.
