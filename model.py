"""
CropGuard Model Architecture, Grad-CAM Explainability & Inference Engine
ConvNeXt-Tiny backbone with transfer learning and interpretability hooks.
"""

import time
import numpy as np
from PIL import Image
import matplotlib.cm as cm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.transforms.functional import to_pil_image

from disease_info import get_disease_info, estimate_severity


# -------------------------------------------------------------
# Transforms & Preprocessing
# -------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05)
        ], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return train_transform, eval_transform


inv_normalize = transforms.Normalize(
    mean=[-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
    std=[1.0 / s for s in IMAGENET_STD]
)


# -------------------------------------------------------------
# Model Architecture
# -------------------------------------------------------------
def build_convnext_model(num_classes: int = 22, pretrained: bool = True):
    """
    Constructs a ConvNeXt-Tiny model customized for crop disease classification.
    """
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)
    
    # Replace final linear classification layer in classifier[2]
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes)
    )
    return model


# -------------------------------------------------------------
# Grad-CAM Explainable AI Implementation
# -------------------------------------------------------------
class ConvNeXtGradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    hooked into ConvNeXt's final convolutional feature stage.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else model.features[-1][-1]
        
        self.activations = None
        self.gradients = None
        self.handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate_cam(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        Generate normalized Grad-CAM heatmap for a single image tensor (1, 3, 224, 224).
        """
        self.model.zero_grad()
        
        # Ensure gradient tracking
        input_tensor = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
            
        score = logits[0, class_idx]
        score.backward(retain_graph=True)
        
        # Global Average Pooling on gradients
        # activations shape: [1, C, H, W]
        gradients = self.gradients
        activations = self.activations
        
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Resize to 224x224
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        # Min-Max Normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam, logits.detach(), class_idx

    def overlay_heatmap(self, pil_image: Image.Image, cam: np.ndarray, alpha: float = 0.5, colormap_name: str = "jet"):
        """
        Alpha-blend the Grad-CAM heatmap over the original image.
        """
        pil_image = pil_image.resize((224, 224)).convert("RGB")
        img_np = np.array(pil_image, dtype=np.float32) / 255.0

        try:
            import matplotlib.pyplot as plt
            colormap = plt.get_cmap(colormap_name)
        except Exception:
            colormap = cm.viridis
        heatmap_colored = colormap(cam)[:, :, :3]  # drop alpha channel
        
        # Overlay: alpha * heatmap + (1 - alpha) * original
        overlay = (1.0 - alpha) * img_np + alpha * heatmap_colored
        overlay = np.clip(overlay, 0.0, 1.0)
        overlay_uint8 = (overlay * 255).astype(np.uint8)
        
        return Image.fromarray(overlay_uint8), Image.fromarray((heatmap_colored * 255).astype(np.uint8))

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()


# -------------------------------------------------------------
# End-to-End Prediction Pipeline
# -------------------------------------------------------------
def predict_image(
    model: nn.Module,
    pil_image: Image.Image,
    class_names: list,
    device: torch.device,
    grad_cam: ConvNeXtGradCAM = None,
    top_k: int = 5,
    overlay_alpha: float = 0.5
) -> dict:
    """
    Executes real-time inference, Grad-CAM extraction, severity estimation,
    and agronomic recommendation lookup.
    """
    start_time = time.time()
    _, eval_transform = get_transforms()
    
    # Preprocess image
    rgb_img = pil_image.convert("RGB")
    tensor_img = eval_transform(rgb_img).unsqueeze(0).to(device)
    
    # Inference with Grad-CAM
    if grad_cam is None:
        grad_cam = ConvNeXtGradCAM(model)
        
    cam_map, logits, pred_idx = grad_cam.generate_cam(tensor_img)
    probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    
    latency_ms = (time.time() - start_time) * 1000.0
    predicted_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    
    # Top-K predictions
    top_k_indices = np.argsort(probs)[::-1][:top_k]
    top_k_results = [
        {
            "rank": rank + 1,
            "class_name": class_names[idx],
            "probability": float(probs[idx]),
            "percentage": f"{probs[idx] * 100:.2f}%"
        }
        for rank, idx in enumerate(top_k_indices)
    ]
    
    # Grad-CAM overlays
    overlay_img, pure_heatmap = grad_cam.overlay_heatmap(
        rgb_img, cam_map, alpha=overlay_alpha
    )
    
    # Severity estimation
    # Calculate mask activation ratio (fraction of pixels > 0.4 activation) and mean activated intensity
    active_mask = (cam_map > 0.40)
    cam_mask_ratio = float(np.sum(active_mask) / cam_map.size)
    avg_intensity = float(np.mean(cam_map[active_mask])) if np.sum(active_mask) > 0 else float(np.mean(cam_map))
    
    severity_data = estimate_severity(predicted_class, cam_mask_ratio, avg_intensity)
    disease_info = get_disease_info(predicted_class)
    
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "confidence_pct": f"{confidence * 100:.2f}%",
        "crop": disease_info["crop"],
        "condition": disease_info["condition"],
        "pathogen_type": disease_info["type"],
        "pathogen": disease_info["pathogen"],
        "severity": severity_data,
        "disease_info": disease_info,
        "top_k": top_k_results,
        "cam_map": cam_map,
        "overlay_image": overlay_img,
        "pure_heatmap": pure_heatmap,
        "latency_ms": round(latency_ms, 1)
    }
