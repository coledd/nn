# Example checks

`make check-examples` (in the repository root) retrains the examples' published seed runs from scratch, in parallel, and checks that each comes out byte for byte the same as the one the examples' READMEs describe. It's for changes that shouldn't alter any result, such as a speedup that does the same arithmetic in the same order: if every run comes out the same, none of the READMEs' figures need updating. It takes about 20 minutes, most of it image classification.

| Run | Command, in its example's directory | Needs |
|---|---|---|
| `anomaly_detection` | `NN_SEED=1 ./train`, then `NN_SEED=1 ./test` on the model (its output is checked too) | nothing |
| `battery_state_of_charge` | `NN_SEED=1 ./train data`, then `NN_SEED=1 ./test` on the model (its output is checked too) | the LG 18650HG2 dataset, linked as `data` |
| `character_recognition_cnn` | `NN_SEED=2 ./train_cnn` | `train.csv`, `validation.csv` (`prepare_data`) |
| `character_recognition_fc` | `NN_SEED=5 ./train_fc` | the same |
| `fall_detection` | `NN_SEED=2 ./train_rnn`, then `NN_SEED=2 ./test` on the model (its output is checked too) | nothing |
| `gesture_recognition` | `NN_SEED=1 ./train` | nothing |
| `heart_rhythm` | `NN_SEED=1 ./train dataset`, then `NN_SEED=1 ./test --adapt` on the model (its output is checked too) | the MIT-BIH Arrhythmia Database, in `dataset` (`make`) |
| `image_classification` | `NN_SEED=3 ./train`, then `./test` on the model (its output is checked too) | `train.csv`, `validation.csv`, `test.csv`, `test_oxford.csv`, `test_oxford_labels.txt` (`make`) |
| `object_detection` | `NN_SEED=2 ./train`, then `./test` on the model (its output is checked too) | `train.csv`, `validation.csv`, `test.csv`, `validation_boxes.txt`, `test_boxes.txt` (`make`) |
| `predictive_maintenance` | `NN_SEED=1 ./train` | nothing |
| `predictive_maintenance_present_only` | `NN_SEED=1 ./train --present-only` | nothing |
| `prosthetic_hand` | `NN_SEED=1 ./train`, then `./test` on the model (its output is checked too) | `features.csv` (`prepare_data`) |
| `wake_word_detection` | `NN_SEED=1 ./train_cnn`, then `./test` on the model (its output is checked too) | `train.csv`, `validation.csv`, `test.csv` (`prepare_data`) |

A run whose data hasn't been prepared is skipped, not failed; each example's README says how to prepare it. The models are written to a temporary directory, so the trainers never resume from a model file left by an earlier run.

On the i9-13900KS desktop the sums come from, the image classification run has sometimes come out different while every other run matched: in four full checks in a row, and once when run alone, though 15 other runs of it alone matched. Its output path, address randomization, the core it ran on, and the build were all ruled out, and the program reads no clock and starts no threads, so the cause is most likely the CPU itself (this model is known to become unstable under heat and voltage changes). If only image classification differs, run its command alone (from the table above) a couple of times and compare the model's sum before concluding that a change altered it.

The expected results are SHA-256 sums, in `expected.sha256`. They come from an x86-64 desktop with gcc and the examples' usual flags (`-Ofast -march=native -flto`). Floating-point results can differ in the last bit with another compiler or another CPU's vector instructions, and a difference that small grows over a training run, so on another machine a run can differ without anything being wrong. That's why this isn't part of `make test`.

After a change that is meant to alter results, retrain the examples, update their READMEs, then record the new results, or the check will report the change as a difference:

```
tools/check_examples/check.sh --update
```

This rewrites the sums of the runs that ran and keeps those of the runs that were skipped.
