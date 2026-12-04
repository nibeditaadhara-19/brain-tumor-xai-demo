"""
Model and explanation methods for the brain tumor MRI demo (no user interface code here).

Models:  DenseNet121 (the model selected in the thesis by validation macro-F1) and ResNet50, both fine-tuned
         on the Figshare brain tumor dataset (patient-level split).
Methods: Grad-CAM, Integrated Gradients and Occlusion, with the same settings as the thesis
         "Faithfulness and Localization of Explainable AI Methods for Brain Tumor MRI Classification".
Not a medical device. Not for clinical use.
"""
import os

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Occlusion
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms
from torchvision.transforms.functional import gaussian_blur

def _usable_cpus():
    """CPUs this container may really use. Cloud hosts often report all host cores in os.cpu_count()
    while the container is limited to fewer; too many threads then slow PyTorch down."""
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            if path.endswith("cpu.max"):
                quota, period = open(path).read().split()[:2]
            else:
                quota = open(path).read().strip()
                period = open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read().strip()
            if quota not in ("max", "-1"):
                return max(1, int(-(-int(quota) // int(period))))   # ceil(quota / period)
        except Exception:
            pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 1)


N_THREADS = _usable_cpus()
torch.set_num_threads(N_THREADS)

# ---------------- settings: identical to the thesis notebook ----------------
CLASS_NAMES = ["meningioma", "glioma", "pituitary"]          # index = label_id - 1
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SIZE = 224
IG_STEPS = 50                      # Integrated Gradients steps used for the CNNs
IG_INTERNAL_BS = 2                 # images per forward/backward inside IG (memory only, same result)
OCC_WIN = OCC_STRIDE = 16          # 16 x 16 patches -> 14 x 14 grid
OCC_PER_EVAL = 4                   # occluded copies per forward pass (memory only, same result)
BLUR_K, BLUR_SIGMA = 51, 20.0      # blurred image = Occlusion fill (same blur as the thesis baseline)

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

BLACK = ((0.0 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)).view(1, 3, 1, 1).expand(1, 3, SIZE, SIZE).contiguous()
JET = matplotlib.colormaps["jet"]


def build_resnet50():
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(model.fc.in_features, len(CLASS_NAMES)))
    return model


def build_densenet121():
    model = models.densenet121(weights=None)
    model.classifier = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(model.classifier.in_features, len(CLASS_NAMES)))
    return model


# name -> (builder, Grad-CAM target layer, checkpoint file); same layers as the thesis notebook
ARCHS = {
    "DenseNet121": (build_densenet121, lambda m: m.features[-1], "densenet121_best.pth"),
    "ResNet50": (build_resnet50, lambda m: m.layer4[-1], "resnet50_best.pth"),
}


def load_model(checkpoint_path, arch="ResNet50"):
    model = ARCHS[arch][0]()
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:  # older checkpoints may need the full unpickler (only load files you trust)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


class Explainer:
    def __init__(self, model, arch="ResNet50"):
        self.model = model
        self.gradcam = GradCAM(model=model, target_layers=[ARCHS[arch][1](model)])
        self.ig = IntegratedGradients(model)
        self.occ = Occlusion(model)
        self.methods = {"Grad-CAM": self.gradcam_map,
                        "Integrated Gradients": self.ig_map,
                        "Occlusion": self.occlusion_map}

    @staticmethod
    def _unit(h):
        m = h.max()
        return h / m if m > 0 else h

    def predict(self, pil):
        """Returns (input tensor, class probabilities, predicted index, 224x224 gray image in 0..1)."""
        pil = pil.convert("L")
        x = preprocess(pil).unsqueeze(0)
        with torch.no_grad():
            probs = self.model(x).softmax(dim=1)[0].numpy()
        gray = np.asarray(pil.resize((SIZE, SIZE)), dtype=np.float32) / 255.0
        return x, probs, int(probs.argmax()), gray

    def gradcam_map(self, x, target):
        cam = self.gradcam(input_tensor=x, targets=[ClassifierOutputTarget(target)])[0]   # 224 x 224, 0..1
        return np.asarray(cam, dtype=np.float32)

    def ig_map(self, x, target):
        attr = self.ig.attribute(x, baselines=BLACK, target=target, n_steps=IG_STEPS,
                                 internal_batch_size=IG_INTERNAL_BS)
        return self._unit(attr[0].detach().sum(0).clamp(min=0)).numpy()

    def occlusion_map(self, x, target):
        blur = gaussian_blur(x, [BLUR_K, BLUR_K], [BLUR_SIGMA, BLUR_SIGMA])
        with torch.no_grad():
            attr = self.occ.attribute(x, sliding_window_shapes=(3, OCC_WIN, OCC_WIN),
                                      strides=(3, OCC_STRIDE, OCC_STRIDE), baselines=blur, target=target,
                                      perturbations_per_eval=OCC_PER_EVAL)
        g = attr[0].mean(0)[OCC_WIN // 2::OCC_STRIDE, OCC_WIN // 2::OCC_STRIDE].clamp(min=0)
        h = F.interpolate(g[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
        return self._unit(h.clamp(min=0)).numpy()


def overlay(gray, heat):
    """Gray MRI + jet heatmap. For display only, each map is scaled to its own 99th percentile (as in the thesis figures)."""
    vmax = max(float(np.percentile(heat, 99)), 1e-8)
    colored = JET(np.clip(heat / vmax, 0, 1))[..., :3]
    base = np.repeat(gray[..., None], 3, axis=2)
    out = 0.55 * base + 0.45 * colored
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
