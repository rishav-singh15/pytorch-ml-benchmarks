# Food classification with 225 labels

[![CI](https://github.com/rishav-singh15/pytorch-ml-benchmarks/actions/workflows/ci.yml/badge.svg)](https://github.com/rishav-singh15/pytorch-ml-benchmarks/actions/workflows/ci.yml)

Pizza, steak or sushi, from 225 labelled photos: networks trained from scratch in PyTorch, self-supervised pretraining on unlabelled photos, pretrained backbones up to DINOv3, and a distilled INT8 student that runs on a CPU.

<!-- RESULTS:START -->
*Accuracy, speed and size of exported models: pending run.*

| Model | Test accuracy | Macro F1 | Parameters |
| :--- | ---: | ---: | ---: |
| **Trained from scratch** |  |  |  |
| Food0, no augmentation | pending run | pending run | pending run |
| Food0, augmentation | pending run | pending run | pending run |
| Scratch ResNet | pending run | pending run | pending run |
| **Scratch ResNet, pretrained on unlabelled photos** |  |  |  |
| SimCLR, frozen, linear head | pending run | pending run | pending run |
| SimCLR, fine-tuned | pending run | pending run | pending run |
| **Pretrained elsewhere, backbone frozen** |  |  |  |
| EfficientNet-B0, augmented photos | pending run | pending run | pending run |
| EfficientNet-B0 features, k-NN | pending run | pending run | pending run |
| EfficientNet-B0 features, linear head | pending run | pending run | pending run |
| DINOv3 features, k-NN | pending run | pending run | pending run |
| DINOv3 features, linear head | pending run | pending run | pending run |
| **Small student network** |  |  |  |
| Student, labels only | pending run | pending run | pending run |
| Student, distilled | pending run | pending run | pending run |
| Student, distilled, plus unlabelled photos | pending run | pending run | pending run |

Mean ± sample standard deviation over three seeds on 750 test photos. One accuracy on 750 photos has a 95% interval of up to ±3.6 points, so treat smaller gaps as ties. k-NN involves no randomness and runs once.

| Exported model | File size | CPU latency, median (p95) | Test accuracy |
| :--- | ---: | ---: | ---: |
| DINOv3 ConvNeXt-Tiny | pending run | pending run | pending run |
| EfficientNet-B0 | pending run | pending run | pending run |
| Scratch ResNet | pending run | pending run | pending run |
| Student, FP32 | pending run | pending run | pending run |
| Student, INT8 | pending run | pending run | pending run |
<!-- RESULTS:END -->

## Findings

<!-- To be written from the comparisons that notebook 10 prints. -->

1. pending run
2. pending run
3. pending run

**Demo:** pending. [demo/](demo/) has the Gradio app and the steps for Hugging Face Spaces.

## The question

Small models trained from scratch did badly on 225 labelled food photos. Was the cause the training code, the architecture, or the lack of data? And how much of a large model's accuracy fits into a tiny one?

- **[05 Corrected baselines](notebooks/05_corrected_baselines.ipynb).** A plain CNN (Food0) and a small ResNet from scratch, plus a frozen EfficientNet-B0. Trained properly this time, with three seeds each.
- **[06 Grad-CAM](notebooks/06_gradcam.ipynb).** Do the models look at the food? Heatmaps, plus two tests of whether the heatmaps can be trusted.
- **[07 SimCLR](notebooks/07_simclr.ipynb).** Pretraining on 14,625 unlabelled photos, then the same 225 labels. Also measures accuracy with 10, 25, 50 and 75 labels per class.
- **[08 DINOv3](notebooks/08_dinov3.ipynb).** Frozen features from a modern self-supervised backbone, next to EfficientNet under the same recipe. [Notes on the paper](docs/dinov3_notes.md).
- **[09 Distill, quantize, export](notebooks/09_distill_quantize_onnx.ipynb).** A student with 270,000 parameters learns from the best teacher, then goes to ONNX and INT8 and is timed on a CPU.
- **[10 Report](notebooks/10_report.ipynb).** Builds the tables and the figure on this page from `results/*.json`.

SimCLR, Grad-CAM, the distillation loss and the ResNet are implemented from scratch in PyTorch in [`src/foodbench`](src/foodbench). [docs/method.md](docs/method.md) describes the splits, seeds and statistics. The original course notebooks are in [notebooks/learning](notebooks/learning).

## How to run it

**Colab, free T4 GPU**

1. Put this folder into Google Drive as `MyDrive/pytorch-ml-benchmarks`.
2. Open notebook 05 and select a T4 GPU. Set `FAST_DEV_RUN = True` in the first cell to check the setup, then set it back to `False`.
3. Run 05 to 10 in order. The first full run downloads Food-101 (5 GB) and keeps a 1.2 GB cache in `MyDrive/foodbench-cache`. After a disconnect, run the notebook again and it continues.

**Local**

```bash
git clone https://github.com/rishav-singh15/pytorch-ml-benchmarks.git
cd pytorch-ml-benchmarks
pip install -e ".[dev]"
pytest        # CPU only, no downloads
```

## What went wrong in the first version

The first version of this repository reported 20% to 28% for the networks trained from scratch and blamed the lack of data. In fact those networks had never been trained. The training call ran in only ten epochs, not the reported 100 or 1,000, and the optimizers were attached to discarded copies of the models. The accuracy was also averaged incorrectly.

There is now a single training loop that counts its steps and refuses a mismatched optimizer, with tests for both. [docs/what_went_wrong.md](docs/what_went_wrong.md) has the evidence and a before/after table.

## Limitations

- Three classes and 750 test photos. Gaps under 3.6 points are ties.
- Validation uses another 150 labels, on top of the 225 for training.
- The unlabelled photos are curated: they come from 20 Food-101 dishes, including the three targets.
- SimCLR is pretrained only once, so its reported spread leaves out part of the variation.
- DINOv3 is much larger than EfficientNet-B0 and may have seen images similar to Food-101.
- Latency is measured on one CPU, and another one may rank the models differently.

## References

- DINOv3: Siméoni et al., 2025, [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)
- SimCLR: Chen et al., 2020, [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
- Grad-CAM: Selvaraju et al., 2017, [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- Sanity checks for saliency maps: Adebayo et al., 2018, [arXiv:1810.03292](https://arxiv.org/abs/1810.03292)
- Knowledge distillation: Hinton et al., 2015, [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- ResNet: He et al., 2015, [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- EfficientNet: Tan and Le, 2019, [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
- Food-101: Bossard et al., ECCV 2014, [doi:10.1007/978-3-319-10599-4_29](https://doi.org/10.1007/978-3-319-10599-4_29)

Notebooks 01 to 04 follow the course *Learn PyTorch for Deep Learning* by [Daniel Bourke](https://www.learnpytorch.io/). Built with DINOv3. The code is under the [MIT license](LICENSE); data, weights and course material keep [their own terms](THIRD_PARTY.md).
