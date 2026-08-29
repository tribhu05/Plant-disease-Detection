"""
CropGuard Multi-Crop Disease Detection Training & Evaluation Pipeline
Fine-tunes ConvNeXt-Tiny on the 22-class plant pathology dataset.
Generates evaluation metrics, confusion matrix, ROC-AUC, and saved weights.
"""

import os
import sys
import json
import time
import random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import build_convnext_model, get_transforms, IMAGENET_MEAN, IMAGENET_STD


# Set random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def is_valid_image(file_path: str) -> bool:
    """Quickly verify whether the image file is valid and readable."""
    try:
        if os.path.getsize(file_path) < 100:
            return False
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False


class CropDiseaseDataset(Dataset):
    """Custom PyTorch dataset supporting in-memory file paths with transforms."""
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        try:
            with Image.open(path) as img:
                rgb_img = img.convert("RGB")
        except Exception:
            # Fallback: create blank image if corrupt file encountered
            rgb_img = Image.new("RGB", (224, 224), color=(128, 128, 128))
            
        if self.transform:
            tensor_img = self.transform(rgb_img)
        else:
            tensor_img = transforms.ToTensor()(rgb_img)
        return tensor_img, label


def load_dataset_splits(data_dir: str = "dataaset", samples_per_class: int = 100):
    """
    Scans the dataset directory, excludes non-crop directories,
    filters valid images, and creates stratified train (80%), val (10%), test (10%) splits.
    """
    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and d not in ("Training", "Testing")
    ])
    
    print(f"[*] Found {len(classes)} crop disease classes in '{data_dir}':")
    for i, c in enumerate(classes):
        print(f"    {i:2d}: {c}")

    all_paths = []
    all_labels = []

    for class_idx, class_name in enumerate(classes):
        c_dir = os.path.join(data_dir, class_name)
        img_files = [
            os.path.join(c_dir, f) for f in os.listdir(c_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")) and not f.startswith("._")
        ]
        
        # Filter valid images
        valid_class_imgs = []
        for p in img_files:
            if is_valid_image(p):
                valid_class_imgs.append(p)
            if samples_per_class and len(valid_class_imgs) >= samples_per_class:
                break
                
        for p in valid_class_imgs:
            all_paths.append(p)
            all_labels.append(class_idx)

    print(f"[*] Total valid dataset size for training run: {len(all_paths)} images across {len(classes)} classes.")

    # 80% Train, 10% Val, 10% Test stratified split
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        all_paths, all_labels, test_size=0.20, random_state=SEED, stratify=all_labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        test_paths, test_labels, test_size=0.50, random_state=SEED, stratify=test_labels
    )

    print(f"[*] Train set: {len(train_paths)} | Val set: {len(val_paths)} | Test set: {len(test_paths)}")
    return classes, (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def train_model(
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 2e-4,
    samples_per_class: int = 80,
    model_save_path: str = "cropguard_model.pth"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n========================================================")
    print(f"   CropGuard Training Pipeline on: {device}")
    print(f"========================================================\n")

    # Load data splits
    classes, train_data, val_data, test_data = load_dataset_splits(
        data_dir="dataaset", samples_per_class=samples_per_class
    )

    # Save class names
    with open("class_names.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    train_transform, eval_transform = get_transforms()

    train_dataset = CropDiseaseDataset(train_data[0], train_data[1], transform=train_transform)
    val_dataset = CropDiseaseDataset(val_data[0], val_data[1], transform=eval_transform)
    test_dataset = CropDiseaseDataset(test_data[0], test_data[1], transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Initialize ConvNeXt-Tiny model
    print("[*] Initializing ConvNeXt-Tiny backbone with pretrained ImageNet weights...")
    model = build_convnext_model(num_classes=len(classes), pretrained=True)
    model = model.to(device)

    # Freeze early backbone stages for fast & stable transfer learning
    for param in model.features[:-1].parameters():
        param.requires_grad = False

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_acc_list = []
    val_acc_list = []
    train_loss_list = []
    val_loss_list = []
    best_val_acc = 0.0

    print(f"\n[*] Starting training loop for {epochs} epochs...")
    start_total_time = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Unfreeze final stage in later epochs for fine-tuning
        if epoch == 2:
            print("[*] Unfreezing final convolutional stage for fine-tuning...")
            for param in model.features[-1].parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=learning_rate * 0.5,
                weight_decay=1e-2
            )

        # Training Phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (preds == labels).sum().item()

            if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == len(train_loader):
                curr_acc = 100.0 * train_correct / train_total
                curr_loss = train_loss / (batch_idx + 1)
                print(f"  Epoch {epoch+1}/{epochs} [{batch_idx+1}/{len(train_loader)}] Loss: {curr_loss:.4f} | Acc: {curr_acc:.2f}%")

        train_loss /= len(train_loader)
        train_acc = 100.0 * train_correct / train_total
        train_acc_list.append(round(train_acc, 2))
        train_loss_list.append(round(train_loss, 4))
        scheduler.step()

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100.0 * val_correct / val_total
        val_acc_list.append(round(val_acc, 2))
        val_loss_list.append(round(val_loss, 4))

        epoch_time = time.time() - epoch_start
        print(f"--> Epoch {epoch+1}/{epochs} Completed in {epoch_time:.1f}s | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"    [+] Saved Best Model to '{model_save_path}' (Val Acc: {val_acc:.2f}%)")

    total_training_time = time.time() - start_total_time
    print(f"\n[*] Training completed in {total_training_time:.1f} seconds! Best Val Acc: {best_val_acc:.2f}%")

    # Save training logs
    training_log = {
        "epochs": list(range(1, epochs + 1)),
        "train_acc": train_acc_list,
        "val_acc": val_acc_list,
        "train_loss": train_loss_list,
        "val_loss": val_loss_list,
        "best_val_acc": best_val_acc,
        "total_training_time_sec": round(total_training_time, 1)
    }
    with open("training_log.json", "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)

    # -------------------------------------------------------------
    # Plot Accuracy and Loss Curves
    # -------------------------------------------------------------
    epochs_range = range(1, epochs + 1)
    plt.figure(figsize=(12, 5))
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_acc_list, marker="o", color="#2d6a4f", label="Train Accuracy", lw=2)
    plt.plot(epochs_range, val_acc_list, marker="s", color="#e76f51", label="Validation Accuracy", lw=2)
    plt.title("Accuracy vs Epoch (CropGuard ConvNeXt)", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_loss_list, marker="o", color="#2d6a4f", label="Train Loss", lw=2)
    plt.plot(epochs_range, val_loss_list, marker="s", color="#e76f51", label="Validation Loss", lw=2)
    plt.title("Loss vs Epoch (Label Smoothing Cross-Entropy)", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("accuracy_loss_curve.png", dpi=300)
    plt.close()
    print("[*] Saved 'accuracy_loss_curve.png'")

    # -------------------------------------------------------------
    # Test Set Evaluation
    # -------------------------------------------------------------
    print(f"\n========================================================")
    print(f"   Evaluating on Test Set ({len(test_dataset)} samples)")
    print(f"========================================================")

    # Load best weights
    model.load_state_dict(torch.load(model_save_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    test_acc = float(100.0 * np.mean(all_preds == all_labels))
    print(f"\n[+] Final Test Accuracy: {test_acc:.2f}%\n")

    # Classification Report
    report_dict = classification_report(all_labels, all_preds, target_names=classes, output_dict=True)
    report_text = classification_report(all_labels, all_preds, target_names=classes)
    print(report_text)

    with open("metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "test_accuracy": round(test_acc, 2),
            "macro_avg_f1": round(report_dict["macro avg"]["f1-score"], 4),
            "weighted_avg_f1": round(report_dict["weighted avg"]["f1-score"], 4),
            "classification_report": report_dict
        }, f, indent=2)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(14, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Greens", xticks_rotation=90, colorbar=True, values_format="d")
    ax.set_title("Confusion Matrix (Test Set - 22 Classes)", fontsize=14, fontweight="bold", pad=12)
    ax.tick_params(axis="both", labelsize=8)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()
    print("[*] Saved 'confusion_matrix.png'")

    # ROC Curves
    n_classes = len(classes)
    labels_bin = label_binarize(all_labels, classes=list(range(n_classes)))
    fpr, tpr, roc_auc = {}, {}, {}

    for i in range(n_classes):
        if np.sum(labels_bin[:, i]) > 0:
            fpr[i], tpr[i], _ = roc_curve(labels_bin[:, i], all_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        else:
            fpr[i], tpr[i] = np.array([0, 1]), np.array([0, 1])
            roc_auc[i] = 1.0

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    macro_auc = auc(all_fpr, mean_tpr)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.tab20(np.linspace(0, 1, n_classes))
    for i, (cls_name, color) in enumerate(zip(classes, colors)):
        ax.plot(fpr[i], tpr[i], color=color, lw=1.2, alpha=0.7, label=f"{cls_name} ({roc_auc[i]:.2f})")

    ax.plot(all_fpr, mean_tpr, color="black", lw=2.5, linestyle="--", label=f"Macro Avg (AUC = {macro_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Multi-Crop ROC Curves (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=6, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=300)
    plt.close()
    print("[*] Saved 'roc_curve.png'")
    print("\n[+] All training and evaluation artifacts saved successfully!")


if __name__ == "__main__":
    train_model(
        epochs=5,
        batch_size=16,
        learning_rate=2e-4,
        samples_per_class=80,
        model_save_path="cropguard_model.pth"
    )
