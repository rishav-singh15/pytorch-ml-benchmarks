# What went wrong in the first version

The first version of this project trained four small networks from scratch on 225 food photos and measured 20% to 28% accuracy on three classes. A frozen, pretrained EfficientNet reached 91%. The README concluded that "the bottleneck was never architecture, it was data volume". The code gave no support for that sentence, because the four networks had never been trained.

## Symptoms

The saved log had three warning signs:

- **Speed.** "1000 epochs" took 19 seconds.
- **Accuracy below chance.** Guessing among three classes gives about 33%. The networks scored less.
- **A flat loss.** The training loss hovered between 1.1 and 1.3. A model that gives all three classes the same probability has a loss of ln 3, or 1.10.

## Causes

1. The training call sat inside `if epoch % 100 == 0`, or `% 10` for the ResNet. "1000 epochs" and "100 epochs" both ran ten.
2. Those ten epochs changed nothing. One cell created an optimizer, and a later cell created the model again, so every update went to a discarded copy. BatchNorm still adjusts its running statistics during training, so the test loss drifted and the log looked like a network that learns badly.
3. Accuracy was averaged over batches of 32, 32 and 11 photos. The reported 19.8% was 19 of 75 photos, the score of a model that always answers "steak".

The second cause leaves no error message, so notebook 05 checks it. It repeats the old ResNet run, once with the optimizer on a stale copy and once attached to the right model, and puts the test losses next to the saved log:

<!-- REPLAY:START -->
| Epoch counter | Saved log | Replay, optimizer on a stale copy | Replay, optimizer on this model |
| ---: | ---: | ---: | ---: |
| 0 | 1.123 | 1.121 | 1.006 |
| 10 | 1.130 | 1.126 | 0.954 |
| 20 | 1.153 | 1.153 | 0.937 |
| 30 | 1.197 | 1.196 | 1.290 |
| 40 | 1.246 | 1.239 | 2.855 |
| 50 | 1.281 | 1.288 | 1.328 |
| 60 | 1.310 | 1.307 | 1.133 |
| 70 | 1.331 | 1.325 | 1.133 |
| 80 | 1.346 | 1.333 | 1.509 |
| 90 | 1.369 | 1.356 | 2.776 |
<!-- REPLAY:END -->

Some smaller faults: a learning-rate scheduler that was never stepped, no ImageNet normalization for EfficientNet, BatchNorm statistics that kept moving in its "frozen" backbone, and no validation split.

## Fixes

Every model now goes through one training loop, `fit` in [`engine.py`](../src/foodbench/engine.py). It trains in every epoch, refuses an optimizer that does not hold the model's own parameters, counts its steps and stores the count with the result. The test split is read once, after validation has picked the epoch. The report rejects any run whose epochs or steps do not match its settings. All of this is covered by tests.

## Before and after

<!-- BEFORE_AFTER:START -->
| First version | Reported accuracy | Counted per image | Epochs claimed | Epochs run | Weights updated | Corrected run |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| Food0, no augmentation | 20.8% | 20/75 = 26.7% | 1,000 | 10 | no | 57.9% ± 2.1 |
| Food0, augmentation, Adam | 19.8% | 19/75 = 25.3% | 1,000 | 10 | no | 66.7% ± 1.1 |
| Food0, augmentation, AdamW | 28.1% | 27/75 = 36.0% | 1,000 | 10 | no | 66.7% ± 1.1 |
| Scratch ResNet | 25.0% | 24/75 = 32.0% | 100 | 10 | no | 71.7% ± 0.9 |
| EfficientNet-B0, frozen | 90.8% | 70/75 = 93.3% | 10 | 10 | yes | 95.7% ± 0.2 |
<!-- BEFORE_AFTER:END -->

"Counted per image" follows from the printed figures: for each of them, only one number of correct photos is possible. The corrected runs use other photos and a larger test set, so the two versions share architectures but not data.

## What this means for the old conclusion

The first version blamed the lack of data. Notebook 07 has now tested that by changing the number of labels. Going from 10 to 75 labels per class gives the ResNet 13.4 points, and pretraining on unlabelled photos adds another 16.7. So data does limit these networks. It was not the reason for scores of 20% to 28%: with 75 labels per class, corrected training reaches 58% to 72%.
