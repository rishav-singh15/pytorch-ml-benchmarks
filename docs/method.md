# Method

How the numbers in this repository are produced, and what they can and cannot support.

## Data

All photos come from Food-101 (Bossard et al., 2014), which has 750 training and 250 test photos for each of 101 dishes. The three classes are pizza, steak and sushi.

| Split | Taken from | Photos | Used for |
|---|---|---:|---|
| `train` | official training split | 75 per class, 225 in total | labelled training |
| `val` | official training split | 50 per class, 150 in total | every choice: epoch, k, teacher, INT8 variant |
| `test` | official test split | 250 per class, 750 in total | one evaluation per finished run |
| `unlabelled` | official training split | 14,625 | SimCLR and distillation, labels never read |

The split is drawn by file name with seed 42, saved in `configs/splits.json`, and checked for overlaps every time it is loaded. Training seeds change. The split does not.

Four things follow from this setup:

- The 225 training photos are a new sample. Results are not directly comparable with the first version, which used a different 225 and only 75 test photos.
- Validation uses another 150 labels. "225 labels" describes what the models learn from, not everything that was annotated.
- The unlabelled pool is curated. It covers 20 dishes, the three target classes and 17 others drawn at random with the same seed, so assembling it took some knowledge of the task. Photos collected without that knowledge would probably help less.
- Food-101's training photos were not cleaned by its authors, so a few labels are wrong.

## Training

- **One loop.** Every trained model goes through `fit` in `src/foodbench/engine.py`. Settings live in `configs/`, one file per experiment.
- **Seeds.** 0, 1 and 2 for every trained model. Tables show the mean ± the sample standard deviation. GPU runs are seeded but not repeatable bit for bit.
- **Batches.** At most 32 photos. 225 photos are cut into eight batches of 28 or 29 instead of seven full ones and a remainder of a single photo, which would give BatchNorm statistics from one image.
- **Epoch choice.** The weights with the lowest validation loss are kept.
- **Normalization.** Models trained here use the ImageNet mean and standard deviation. Pretrained models use the values that came with their weights.
- **Augmentation.** Random crop, flip and color change, drawn separately for every image and applied to training photos only.
- **Bookkeeping.** Each result file stores the completed epochs and the optimizer steps. Mixed precision skips a step when its gradients overflow, and those are counted separately. The report leaves out runs whose numbers do not add up.

## Evaluation

Accuracy is correct predictions divided by all test photos. Macro F1 is the plain average of the three per-class F1 scores.

An accuracy measured on 750 photos has a 95% interval of up to ±3.6 points (the worst case, at 50% accuracy). The standard deviation over seeds is a different quantity: it shows how much training varies and says nothing about the choice of test photos. Gaps below 3.6 points are treated as ties, whatever the seeds say.

## Experiment details

**Learning curve.** For each seed, the subsets with 10, 25, 50 and 75 photos per class are nested, and each seed draws its own order. The spread therefore includes the luck of which photos were labelled. Epochs are stretched for the smaller subsets so that every point gets about the same number of optimizer steps. Validation stays at 150 photos, which flatters the left end of the curve.

**SimCLR.** Pretraining runs once, and only the supervised part uses three seeds. The reported spread leaves out the variation between pretraining runs.

**Frozen features.** For the comparison of DINOv3 and EfficientNet, each photo goes through each backbone once, with that backbone's own preprocessing and no augmentation. Nearest neighbors and the linear layer then see the same kind of input from both. `effnet_frozen` is a separate row, because its head was trained on augmented photos.

**Distillation.** The teacher is chosen by mean validation accuracy. All three students take the same number of optimizer steps. The one with unlabelled photos processes five times as many photos per step, so it gets equal updates but not equal compute.

**INT8.** The scales are calibrated on 100 training photos. If validation accuracy falls by more than two points, other variants are tried and compared on validation.

**Latency.** ONNX Runtime on one CPU thread, one photo at a time, 30 warm-up runs, then 300 timed runs. Colab does not always assign the same CPU, so the model name is stored with the result. Compare times within one table, not across machines.

## Limits

Three classes and one dataset are a small test bed. A ranking found here may not carry over to other classes, more classes or other kinds of images.
