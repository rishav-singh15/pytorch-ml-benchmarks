---
title: Pizza, Steak or Sushi
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
---

# Demo

A Gradio page around the exported student network. It shows the class probabilities and the time
spent in the network. It only knows pizza, steak and sushi, and has no way to say "none of these".

## Run it on your computer

Notebook 09 writes the model to `demo/student.onnx`. Then:

```bash
pip install -r demo/requirements.txt
python demo/app.py
```

## Put it on Hugging Face Spaces

1. Check the teacher that notebook 09 picked. If it is `dinov3_linear`, the student learned from
   DINOv3. Read the redistribution terms in the
   [DINOv3 license](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) before you
   publish its weights, and include a copy of that license if they apply.
2. On huggingface.co choose New > Space, pick the Gradio SDK and the free CPU hardware.
3. Upload four files from this folder to the top level of the Space: `app.py`,
   `requirements.txt`, `README.md` and `student.onnx`. The block at the top of this file is the
   Space's configuration.
4. Wait for the build to finish, try a photo, and put the link into the main README.

`*.onnx` is in `.gitignore`, so the weights do not end up in the GitHub repository by accident.
