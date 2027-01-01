# Demo

A Streamlit page around the exported student network. It shows the class probabilities and the time
spent in the network. It only knows pizza, steak and sushi, and has no way to say "none of these".

## Run it on your computer

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

`student.onnx` is the 0.33 MB INT8 model that notebook 09 writes.

## Put it online

On [Streamlit Community Cloud](https://share.streamlit.io) choose this repository, the branch `main`
and the main file `demo/app.py`. It installs `demo/requirements.txt`.

## License of the model

Built with DINOv3. The student learned from the predictions of a DINOv3 model, so a copy of the
DINOv3 license is included in [DINOV3_LICENSE.md](DINOV3_LICENSE.md).
