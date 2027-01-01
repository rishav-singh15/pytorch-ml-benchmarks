# Third-party material

The MIT license in [LICENSE](LICENSE) covers the code of this repository. Everything below belongs to others and keeps its own terms. No dataset and no pretrained weights are stored here; the notebooks download them.

## Data

| What | Source | Terms |
|---|---|---|
| Food-101 | Bossard, Guillaumin and Van Gool, ETH Zurich, 2014. [Project page](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) | The photos come from Foodspotting and do not belong to ETH Zurich. Use beyond scientific fair use has to be agreed with the owners of the photos. |
| Pizza, steak, sushi subset (300 photos) | Course repository, see below. Used by `notebooks/learning/04` and by one check in notebook 05 | A selection from Food-101, so the same terms apply to the photos |
| FashionMNIST | Zalando Research. [Repository](https://github.com/zalandoresearch/fashion-mnist) | MIT |

Figures in `assets/` can contain a few Food-101 photos at reduced size, for illustration only.

## Pretrained weights

| Model | Source | Terms |
|---|---|---|
| EfficientNet-B0, ImageNet-1k | [torchvision](https://github.com/pytorch/vision), ported from `timm` | torchvision's code is BSD-3-Clause. Its authors point out that pretrained models can carry terms of their own from the training data. |
| DINOv3 ConvNeXt-Tiny (`convnext_tiny.dinov3_lvd1689m`) | Meta AI, through [`timm`](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m) | [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), Meta's own license |

**Built with DINOv3.** The license allows use, modification and redistribution. Anyone who passes on the model or a derivative work has to do so under the same license and include a copy of it. The student network in `demo/student.onnx` learned from DINOv3's predictions, so a copy of the license is in [demo/DINOV3_LICENSE.md](demo/DINOV3_LICENSE.md).

## Software

PyTorch and torchvision (BSD-3-Clause), `timm`, Kornia, ONNX and Streamlit (Apache-2.0), ONNX Runtime and ONNX Script (MIT). They are installed as dependencies and not copied into this repository.

## Course material

Notebooks 01 to 04 in `notebooks/learning/` come from working through *Zero to Mastery Learn PyTorch for Deep Learning* by Daniel Bourke ([learnpytorch.io](https://www.learnpytorch.io/), [repository](https://github.com/mrdbourke/pytorch-deep-learning)). They contain helper functions from the course and download its `helper_functions.py` when they run. The course material has this license:

> MIT License
>
> Copyright (c) 2021 Daniel Bourke
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
