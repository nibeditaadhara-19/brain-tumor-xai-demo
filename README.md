# Brain tumor MRI classification — XAI demo

Research demo for the undergraduate thesis *Faithfulness and Localization of Explainable AI Methods for Brain Tumor MRI Classification* (Adhara Paul, Department of Software Engineering, Daffodil International University).

- **Models:** DenseNet121 (selected in the thesis by validation macro-F1; default) and ResNet50, both fine-tuned on the Figshare brain tumor dataset (Cheng, 2015), patient-level split.
- **Classes:** meningioma, glioma, pituitary. There is no "no tumor" class, so every input is assigned one of these three.
- **Explanations:** Grad-CAM (DenseNet121 `norm5`, ResNet50 `layer4`), Integrated Gradients (50 steps, black reference), Occlusion (16×16 patches, blurred fill), with the same settings as the thesis.
- **Weights:** not stored here; the app downloads `densenet121_best.pth` and `resnet50_best.pth` from the Hugging Face model repository named in `HF_MODEL_REPO` (see `streamlit_app.py`).

**Research demo only — not for clinical use.** Do not upload images that can identify a patient.

Run locally: put `densenet121_best.pth` and `resnet50_best.pth` next to `streamlit_app.py`, then `pip install -r requirements.txt` and `streamlit run streamlit_app.py`.

Data: Cheng, J. (2015). Brain tumor dataset. Figshare. https://doi.org/10.6084/m9.figshare.1512427 (CC BY 4.0).
