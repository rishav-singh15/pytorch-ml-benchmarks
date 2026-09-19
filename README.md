# PyTorch Learning Journey

This repository holds four notebooks written while working through a 25 hour "PyTorch in a day" style course on YouTube. Every line of code was typed and adapted by hand, not copy pasted. Beyond following the course, each notebook includes independent experiments, custom classes, debugging notes, and, in the final notebook, a full comparison of five different modeling approaches on a small custom image dataset.

The goal of this document is to explain what each notebook covers, what was changed or added compared to the reference material, what broke and why, and what the metrics actually showed.

## Contents

All notebooks live inside the `notebooks/` folder.

1. `notebooks/01_pytorch_fundamentals.ipynb`, tensors and a linear regression model built from scratch
2. `notebooks/02_pytorch_classification.ipynb`, binary and multiclass classification, four custom model classes
3. `notebooks/03_pytorch_computer_vision.ipynb`, FashionMNIST, linear models versus a convolutional model
4. `notebooks/04_pytorch_custom_datasets.ipynb`, a custom pizza, steak, sushi image dataset, five modeling approaches including a hand built ResNet and transfer learning

## Environment

Written and run in Google Colab. Notebook 4 uses CUDA when available and falls back to CPU. Notebooks 1 through 3 run comfortably on CPU. See `requirements.txt` for package versions.

## Notebook 1, Fundamentals (`notebooks/01_pytorch_fundamentals.ipynb`)

A synthetic dataset is generated from a known linear relationship, `y = 0.7x + 0.3`, split into train and test sets, and a plain `nn.Module` subclass called `Linear` is written to learn the weight and bias from scratch using manually created `nn.Parameter` tensors rather than `nn.Linear`.

What is here beyond the basic pattern:

* A first short training run of 10 epochs at a low learning rate to sanity check that the loop actually reduces loss before committing to a longer run.
* A full 1000 epoch run with explicit tracking of `epoch_count`, `train_loss_values`, and `test_loss_values`, plotted as a loss curve. This simple three list pattern is the seed of the more complete results dictionary used in later notebooks.
* A save and reload check: the model is saved with `state_dict()`, reloaded into a fresh instance, and predictions are compared element by element with `==` to confirm the reload is exact.

Metrics: training MAE loss fell from about 0.30 to 0.027 over 1000 epochs, test MAE loss fell from about 0.48 to 0.064. The learned weight and bias converged toward, but had not fully reached, the true values of 0.7 and 0.3, which is expected given the modest epoch count and learning rate.

## Notebook 2, Classification (`notebooks/02_pytorch_classification.ipynb`)

This notebook moves from a plain linear circles model, through a deeper but still linear model, to a version with ReLU activations, and finally to a multiclass model on a blob dataset. Four custom classes are defined: `Circlemodel`, `Circlemodel2`, `Circlemodel3`, and `Blobmodel`.

The interesting part of this notebook is not the final result, it is the diagnosis in the middle. The first training loop reported an accuracy of 40000 percent, an impossible number that flagged a bug in how the custom `accuracy_fn` was being fed predictions, combined with a loss stuck near `ln(2)`, which is the value a binary classifier converges to when it is guessing at chance level. The written markdown notes in the notebook capture this reasoning live: after noticing the model was stuck, the next cell explicitly states that more layers and hidden units were tried while linear activation was still in use, and that non-linearity would be introduced in the next attempt. That is the exact fix applied in `Circlemodel3`.

Two versions of a decision boundary plotting function were written by hand, one for the binary sigmoid case and one for the multiclass softmax and argmax case, including device handling so the function works whether the model lives on CPU or GPU.

Metrics summary:

| Model | Activation | Final train accuracy | Final test accuracy |
|---|---|---|---|
| Circlemodel | none, 2 linear layers | stuck at chance, metric bug present | 46.5 percent |
| Circlemodel2 | none, 3 linear layers | 51.0 percent | 46.0 percent |
| Circlemodel3 | ReLU between layers | 89.1 percent | 75.5 percent |
| Blobmodel | ReLU free but linearly separable blobs | 99.5 percent | 100 percent |

The lesson carried forward from this notebook is that depth without non-linearity does nothing useful, a linear stack of linear layers is still linear no matter how many layers are stacked.

## Notebook 3, Computer Vision (`notebooks/03_pytorch_computer_vision.ipynb`)

FashionMNIST is used to compare a plain linear classifier, a linear classifier with ReLU, and a small convolutional network, named `Fashion0`, `Fashion1`, and `Fashion2`.

`Fashion2` is written with two convolutional blocks, each containing two convolution and ReLU pairs before a max pool step, rather than the more minimal single convolution per block pattern often used at this stage. `nn.LazyLinear` is used in the classifier head so the flattened feature size does not need to be calculated by hand, which sidesteps a common source of shape mismatch errors.

Training and testing were also split into two standalone functions, `training()` and `testing()`, reused across all three models rather than writing one loop per model. This made the eventual model comparison in a pandas DataFrame straightforward.

A short side exploration into `nn.Conv3d` is also included, applying a 3D convolution to a synthetic five dimensional random tensor purely to see how output shapes behave in three dimensions. This is not part of the standard notebook flow and reflects curiosity about how the 2D pattern generalizes.

Metrics summary, including training time:

| Model | Test loss | Test accuracy | Training time on CPU |
|---|---|---|---|
| Fashion0, linear | 0.4647 | 83.76 percent | 29.6 seconds |
| Fashion1, ReLU | 0.6637 | 78.20 percent | 31.9 seconds |
| Fashion2, CNN | 0.3117 | 88.87 percent | 174.7 seconds |

One useful negative result: Fashion1 performed worse than the plain linear Fashion0, even though it added ReLU. The cause is that ReLU was also applied after the final output layer, which clips all negative logits to zero before they reach the loss function, destroying information that CrossEntropyLoss needs to compute a proper gradient. This is kept in the notebook as a documented mistake rather than removed, since it is a genuinely instructive failure mode.

## Notebook 4, Custom Datasets (`notebooks/04_pytorch_custom_datasets.ipynb`)

This notebook works with a small custom image dataset of pizza, steak, and sushi photos, and is the deepest experimentation of the four notebooks.

### The dataset constraint

`walk_through_dir` confirms the actual size of the dataset: 225 training images across three classes, 78 pizza, 75 steak, 72 sushi, and 75 test images, 25 pizza, 19 steak, 31 sushi. This is the direct explanation for the poor accuracy seen in the early experiments below. A model with millions of parameters trained on 225 images will memorize rather than generalize, regardless of architecture.

### Data augmentation

Two separate transform pipelines were built and run side by side so augmented and non-augmented training could be compared directly, rather than replacing one with the other:

* A plain pipeline, resize to 224 by 224 and convert to tensor.
* An augmented pipeline: resize, random horizontal flip at 50 percent probability, random rotation up to 15 degrees, random resized crop with a scale range of 0.8 to 1.0, and color jitter on brightness, contrast, and saturation, each at 0.2.

Two separate DataLoaders were created from these transforms so the same underlying images could be fed into training either raw or augmented.

### Five modeling approaches, in order tried

1. `Food0`, a custom three block convolutional network written from scratch. Each block runs convolution, batch normalization, ReLU, convolution, batch normalization, ReLU, then max pooling, with channel width doubling each block, 32 to 64 to 128. The classifier head uses `nn.LazyLinear(256)`, ReLU, dropout at 0.5, then a final linear layer. This includes batch normalization and dropout, both of which go beyond a minimal baseline CNN.
2. The same `Food0` architecture retrained using the augmented dataloader, to isolate the effect of augmentation alone.
3. The same `Food0` architecture again, this time trained with `AdamW` and weight decay instead of plain `Adam`, to isolate the effect of the optimizer and regularization.
4. `AdvancedFoodCNN`, a residual network built entirely by hand for this project. It includes a custom `ResBlock` class with a convolution, batch norm, ReLU, a second convolution, batch norm, and a skip connection that is projected through a 1 by 1 convolution whenever the number of channels or the stride changes. The full network uses a ResNet style stem, a 7 by 7 convolution with stride 2 followed by max pooling, then four residual stages that grow from 64 to 512 channels, an adaptive average pool, and a small dropout plus linear classifier head. Training also introduces a `ReduceLROnPlateau` learning rate scheduler.
5. Transfer learning using a pretrained EfficientNet B0. The convolutional backbone is frozen, `requires_grad` is set to `False` on all of its parameters, and only a new classifier head, dropout followed by a linear layer mapping to three classes, is trained.

### Metrics, full comparison

| Model | Approach | Test loss | Test accuracy | Epochs | Training time |
|---|---|---|---|---|---|
| Food0 | baseline, no augmentation, Adam | 1.172 | 20.83 percent | 1000 | 18.8 seconds |
| Food0 | with augmentation, Adam | 1.190 | 19.79 percent | 1000 | 26.6 seconds |
| Food0 | with augmentation, AdamW and weight decay | 1.134 | 28.13 percent | 1000 | 26.6 seconds |
| AdvancedFoodCNN | from scratch ResNet, AdamW, LR scheduler | 1.369 | 25.00 percent | 100 | 22.9 seconds |
| EfficientNet B0 | pretrained, frozen backbone, transfer learning | 0.493 | 90.81 percent | 10 | 25.9 seconds |

The clearest finding in the whole project sits in this table. Every architecture built from scratch, including a hand written ResNet with skip connections and batch normalization, plateaued between roughly 19 and 28 percent test accuracy on 225 training images. Ten epochs of transfer learning with a frozen, pretrained backbone reached 90.8 percent. The bottleneck was never architecture, it was data volume. This is a genuinely useful, well demonstrated conclusion rather than a course exercise repeated for its own sake, and it is the single most important result to carry forward into future work.

A `plot_loss_curves` function, plotting train and test loss beside train and test accuracy, was written once and reused after every one of the five experiments, along with a `pred_and_plot_image` function used at the end to run a user uploaded photo through all four trained models and compare their predictions side by side.

## Patterns that developed across the notebooks

* A consistent results tracking dictionary, `{"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}`, appears from notebook 3 onward and becomes the backbone of every later comparison and plot.
* Device agnostic code, choosing CUDA when available and falling back to CPU, is only introduced starting in notebook 4, once training times started to matter and GPU access became available in Colab.
* Two genuine bugs were left in place rather than cleaned up: the impossible 40000 percent accuracy figure in notebook 2, and the output layer ReLU in notebook 3's `Fashion1`. Both are kept because they are more informative as documented mistakes than as silently corrected code.

## What this project shows and where it could go next

Taken together, the four notebooks trace a fairly complete arc: tensors and a manual linear model, then the discovery that non-linearity is what actually makes a network more than a linear function no matter how deep it is, then a comparison of linear and convolutional approaches on a standard benchmark, and finally a small scale, real world style dataset where the limiting factor turned out to be data rather than model design.

A natural next step, and one worth being curious about, is testing whether the from scratch architectures, particularly the hand built ResNet, close the gap with EfficientNet once the dataset is meaningfully larger, either through more collected images or heavier augmentation such as mixup or cutmix, rather than the geometric and color augmentations used here. It would also be worth trying partial fine tuning of the EfficientNet backbone, unfreezing the last block or two rather than only the classifier head, to see how much further accuracy can be pushed once the frozen feature extractor stops being the bottleneck. Finally, since the ResNet block was built by hand, it could be reused as a component in future notebooks on larger datasets where its inductive bias may have room to actually pay off, rather than being starved by only 225 training images.
