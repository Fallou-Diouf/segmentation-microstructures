"""
Script d'évaluation quantitative et qualitative sur les 7 benchmarks NASA.

Ce module charge un modèle entraîné (Inception-V4 + U-Net++), réalise l'inférence
par tuiles glissantes (512x512 avec chevauchement) sur les images entières du dossier
de test, calcule l'IoU par classe ainsi que le mIoU, et sauvegarde les cartes d'erreur
visuelles (Blanc = Vrai Positif, Magenta = Faux Négatif, Cyan = Faux Positif).
"""

import argparse
import os
from typing import Dict, List, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import pretrained_microscopy_models as pmm


os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def get_device() -> torch.device:
    """Détecte et retourne le meilleur périphérique PyTorch disponible (MPS, CUDA ou CPU).

    Returns:
        torch.device: Périphérique cible pour l'inférence.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def get_sorted_files(base_dir: str, split: str) -> Tuple[List[str], List[str]]:
    """Récupère les chemins triés des images et de leurs masques d'annotation.

    Args:
        base_dir (str): Chemin racine du jeu de données (ex. 'data/superalloys/Super1').
        split (str): Nom du sous-ensemble de test ('test' ou 'different_test').

    Returns:
        Tuple[List[str], List[str]]: Listes triées (images, masques).
    """
    img_dir = os.path.join(base_dir, split)
    mask_dir = os.path.join(base_dir, f"{split}_annot")
    valid_exts = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

    imgs = sorted([
        os.path.join(img_dir, f)
        for f in os.listdir(img_dir)
        if f.lower().endswith(valid_exts) and not f.startswith(".")
    ])
    masks = sorted([
        os.path.join(mask_dir, f)
        for f in os.listdir(mask_dir)
        if f.lower().endswith(valid_exts) and not f.startswith(".")
    ])
    assert len(imgs) > 0, f"Aucune image trouvée dans {img_dir}"
    assert len(imgs) == len(masks), f"Nombre d'images/masques incohérent dans {img_dir}"
    return imgs, masks


def compute_iou_per_class(pred_bool: np.ndarray, true_bool: np.ndarray) -> List[float]:
    """Calcule l'Intersection over Union (IoU) pour chaque classe binaire.

    Args:
        pred_bool (np.ndarray): Masque booléen prédit de forme (H, W, C).
        true_bool (np.ndarray): Masque booléen vérité terrain de forme (H, W, C).

    Returns:
        List[float]: Scores IoU compris entre 0 et 1 pour chacune des C classes.
    """
    ious = []
    for c in range(true_bool.shape[-1]):
        p = pred_bool[:, :, c]
        t = true_bool[:, :, c]
        intersection = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        iou = float(intersection) / float(union) if union > 0 else 1.0
        ious.append(iou)
    return ious


def evaluate_model(
    checkpoint_path: str,
    dataset_path: str,
    split: str = "test",
    output_dir: str = "results/eval",
) -> pd.DataFrame:
    """Évalue un checkpoint entraîné sur toutes les images d'un jeu de test.

    Args:
        checkpoint_path (str): Chemin vers le fichier 'model_final_best.pth.tar'.
        dataset_path (str): Chemin vers le dossier du jeu de données.
        split (str, optional): Sous-dossier d'évaluation ('test' ou 'different_test').
        output_dir (str, optional): Dossier de sauvegarde des métriques CSV et figures.

    Returns:
        pd.DataFrame: Tableau récapitulatif des scores IoU par image et en moyenne.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = get_device()

    # 1. Chargement des métadonnées et reconstruction du modèle
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    architecture = state["architecture"]
    encoder = state["encoder"]
    class_values: Dict[str, List[int]] = state["class_values"]
    num_classes = len(class_values)
    class_names = list(class_values.keys())

    model = pmm.segmentation_training.create_segmentation_model(
        architecture=architecture,
        encoder=encoder,
        encoder_weights=None,
        classes=num_classes,
    )
    model.load_state_dict(pmm.util.remove_module_from_state_dict(state["state_dict"]))
    model.to(device)
    model.eval()

    preprocessing_fn = smp.encoders.get_preprocessing_fn(encoder, "imagenet")

    # 2. Inférence par patchs glissants sur les images entières
    imgs, masks = get_sorted_files(dataset_path, split)
    records = []

    for img_path, mask_path in zip(imgs, masks):
        img_name = os.path.basename(img_path)
        image_bgr = cv2.imread(img_path)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        truth_bgr = cv2.imread(mask_path, 1)

        # Masque vérité terrain (H, W, num_classes)
        truth_channels = [np.all(truth_bgr == v, axis=-1) for v in class_values.values()]
        if len(truth_channels) > 1:
            truth_channels[0] = ~np.any(truth_channels[1:], axis=0)
        truth_bool = np.stack(truth_channels, axis=-1)

        # Prédiction NASA par tuiles 512x512
        pred_fg = pmm.segmentation_training.segmentation_models_inference(
            io=image_rgb,
            model=model,
            preprocessing_fn=preprocessing_fn,
            device=device,
            batch_size=4,
            patch_size=512,
            num_classes=num_classes,
        )

        if num_classes > 1:
            pred_bg = ~np.any(pred_fg, axis=-1, keepdims=True)
            pred_bool = np.concatenate([pred_bg, pred_fg], axis=-1)
        else:
            pred_bool = pred_fg

        # Calcul des métriques
        ious = compute_iou_per_class(pred_bool, truth_bool)
        row = {"image": img_name, "mIoU": np.mean(ious)}
        for name, val in zip(class_names, ious):
            row[f"IoU_{name}"] = val
        records.append(row)

        # Carte d'erreur visuelle (Blanc = TP, Magenta = FN, Cyan = FP)
        target_indices = range(1, num_classes) if num_classes > 1 else [0]
        error_map = np.zeros_like(image_rgb)
        for idx in target_indices:
            t = truth_bool[:, :, idx]
            p = pred_bool[:, :, idx]
            error_map[t & p] = [255, 255, 255]
            error_map[t & ~p] = [255, 0, 255]
            error_map[~t & p] = [0, 255, 255]

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(image_rgb)
        axes[0].set_title(f"Image SEM : {img_name}")
        axes[1].imshow(error_map)
        axes[1].set_title(f"Prédiction (mIoU : {row['mIoU']*100:.1f}%)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"eval_{split}_{img_name}.png"), dpi=150)
        plt.close(fig)

    df = pd.DataFrame(records)
    mean_row = {"image": "MOYENNE"}
    for col in df.columns:
        if col != "image":
            mean_row[col] = df[col].mean()
    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)

    csv_path = os.path.join(output_dir, f"metrics_{split}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n=== Résultats sur {dataset_path}/{split} ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation d'un modèle sur le jeu de test.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Chemin vers model_final_best.pth.tar")
    parser.add_argument("--dataset", type=str, required=True, help="Ex: Super1..Super4, EBC1..EBC3")
    parser.add_argument("--split", type=str, default="auto", help="'test', 'different_test' ou 'auto'")

    args = parser.parse_args()
    base_dir = (
        os.path.join("data", "superalloys", args.dataset)
        if args.dataset.startswith("Super")
        else os.path.join("data", "ebc", args.dataset)
    )

    # Détection automatique du dossier de test (Super4 utilise seulement selon le papier 'different_test')
    if args.split == "auto":
        if args.dataset == "Super4" and os.path.exists(os.path.join(base_dir, "different_test")):
            split_to_use = "different_test"
        else:
            split_to_use = "test"
    else:
        split_to_use = args.split

    out_dir = os.path.join(os.path.dirname(args.checkpoint), f"eval_{split_to_use}")
    evaluate_model(
        checkpoint_path=args.checkpoint,
        dataset_path=base_dir,
        split=split_to_use,
        output_dir=out_dir,
    )