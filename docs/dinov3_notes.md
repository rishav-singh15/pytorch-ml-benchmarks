# Notes on DINOv3

Siméoni et al., *DINOv3*, Meta AI, August 2025, [arXiv:2508.10104](https://arxiv.org/abs/2508.10104). Section and table numbers refer to version 1.

**The problem.** Training without labels should be able to keep growing, since unlabelled images are nearly unlimited. In practice, large models that trained for a long time improved in one respect and got worse in another. Accuracy on whole images kept rising. The features of single patches, which segmentation and depth estimation rely on, were at their best after about 200,000 iterations and then decayed (Section 4.1).

**The main idea.** Make both the data and the model much larger, and repair the patch features in a separate phase. The main model is a vision transformer with 6.7 billion parameters. Its data begins with about 17 billion Instagram images. Clustering selects a balanced 1.69 billion of them, similarity search adds images that resemble chosen datasets, and public collections such as ImageNet complete the mix (Section 3.1). The model learns from two signals: different crops of an image should lead to the same description, and hidden patches should be predictable from the visible ones.

**Gram anchoring.** Compare every patch of an image with every other patch, and the result is a table of similarities, the Gram matrix. In a healthy model, patches of the same object resemble each other and little else. Gram anchoring adds a loss that keeps this table close to the one from an earlier checkpoint, when patch features were still good. Only the similarities are held in place. The features themselves can keep changing. The authors switch it on after a million iterations and find that it even repairs patch features that had already decayed. In their ablation, segmentation on ADE20k rises from 50.3 to 55.7 mIoU while ImageNet accuracy stays at 88% (Figure 9b).

**The small models.** The smaller networks are students of the 7B model. The large model is frozen, several students learn from its outputs in parallel, and Gram anchoring is left out because they do not show the problem (Section 5.2). In the ConvNeXt versions, a convolutional network learns from a transformer. The Tiny version used here scores 0.7 points below the same architecture trained with ImageNet-22k labels on ImageNet at 256 pixels, and 17.9 mIoU above it on ADE20k (Section 7.2).

**What this repository tests.** Whether frozen features from the smallest ConvNeXt can separate three dishes with 225 labels, next to EfficientNet-B0 under the same recipe (notebook 08), and whether the model makes a good teacher for a small network (notebook 09).

**What it does not test.** The paper's largest gains are on dense tasks, and nothing here uses patch features. Gram anchoring was not part of the small models' training, so these experiments say nothing about it. They also do not show whether learning without labels beats learning with them, since the two backbones differ in size and in training data.

**Overlap with Food-101.** The authors evaluate on Food-101 themselves (Table 22). The datasets behind their similarity search are not named. For the predecessor DINOv2 they are, and the Food-101 training split is among them (Table 15 of [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)). Images close to the photos used here may well have been part of the pretraining.
