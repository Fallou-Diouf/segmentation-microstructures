"""
Script d'entraînement de modèles de segmentation de microstructures (Inception-V4 + U-Net++).

Ce module implémente le protocole d'entraînement en deux phases décrit dans
Stuckner et al. (NASA/TM-20210026119) :
1. Entraînement principal avec un taux d'apprentissage de 2e-4 et arrêt précoce (patience=30).
2. Affinage (fine-tuning) à partir du meilleur modèle avec un taux d'apprentissage de 1e-5.

Il supporte nativement l'accélération GPU Apple Silicon (MPS) ainsi que les jeux de données
Superalliages (multi-classe) et EBC (binaire).
"""

import argparse
import os
from typing import Dict, List, Optional, Tuple
import albumentations as albu
import segmentation_models_pytorch as smp
import torch
import pretrained_microscopy_models as pmm
import pandas as pd


# Activation du repli CPU automatique si une opération PyTorch n'est pas encore supportée sur MPS
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def get_device() -> str:
    """Détecte le meilleur accélérateur matériel disponible (MPS sur Mac Silicon, CUDA ou CPU).

    Returns:
        str: Nom du périphérique PyTorch ('mps', 'cuda' ou 'cpu').
    """
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_sorted_files(base_dir: str, split: str) -> Tuple[List[str], List[str]]:
    """Récupère les chemins triés des images et de leurs masques d'annotation associés.

    Args:
        base_dir (str): Chemin racine du jeu de données (ex. 'data/superalloys/Super1').
        split (str): Nom du sous-ensemble ('train', 'val' ou 'test').

    Returns:
        Tuple[List[str], List[str]]: Deux listes triées (chemins des images, chemins des masques).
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
    assert len(imgs) == len(masks), f"Nombre d'images et de masques incohérent dans {base_dir}/{split}"
    return imgs, masks


def get_training_augmentation(dataset_type: str, crop_size: int = 512) -> albu.Compose:
    """Construit le pipeline d'augmentation des données adapté au matériau étudié.

    Applique un recadrage aléatoire, des variations photométriques (luminosité, contraste,
    gamma) et des filtres de netteté/flou. Les transformations géométriques respectent
    la physique du matériau (isotrope pour Superalliages, orientation préservée pour EBC).

    Args:
        dataset_type (str): Type de matériau ('super' pour Superalliages, 'ebc' pour revêtements EBC).
        crop_size (int, optional): Taille des patchs carrés extraits en pixels. Par défaut à 512.

    Returns:
        albu.Compose: Pipeline de transformations Albumentations pour l'entraînement.
    """
    transforms = [
        albu.RandomCrop(height=crop_size, width=crop_size, always_apply=True),
        albu.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        albu.RandomGamma(gamma_limit=(80, 120), p=0.5),
        albu.OneOf(
            [
                albu.Blur(blur_limit=3, p=1.0),
                albu.Sharpen(alpha=(0.1, 0.3), lightness=(0.8, 1.2), p=1.0),
            ],
            p=0.3,
        ),
    ]

    if dataset_type == "super":
        transforms.extend([
            albu.HorizontalFlip(p=0.5),
            albu.VerticalFlip(p=0.5),
            albu.RandomRotate90(p=0.5),
        ])
    elif dataset_type == "ebc":
        # Conservation de l'orientation verticale des couches d'oxyde
        transforms.append(albu.HorizontalFlip(p=0.5))
    else:
        raise ValueError(f"Type de dataset inconnu : {dataset_type}. Utiliser 'super' ou 'ebc'.")

    return albu.Compose(transforms)


def get_validation_augmentation(crop_size: int = 512) -> albu.Compose:
    """Construit le pipeline déterministe de recadrage pour la validation.

    Args:
        crop_size (int, optional): Taille du recadrage central en pixels. Par défaut à 512.

    Returns:
        albu.Compose: Pipeline Albumentations appliquant un CenterCrop.
    """
    return albu.Compose([albu.CenterCrop(height=crop_size, width=crop_size, always_apply=True)])


def get_dataset_config(dataset_name: str) -> Tuple[str, str, Dict[str, List[int]]]:
    """Retourne le chemin, le type et l'encodage BGR des classes pour un benchmark NASA donné.

    Args:
        dataset_name (str): Nom du benchmark ('Super1'..'Super4' ou 'EBC1'..'EBC3').

    Returns:
        Tuple[str, str, Dict[str, List[int]]]:
            - dataset_path : chemin local vers le dossier du jeu de données.
            - dataset_type : 'super' ou 'ebc'.
            - class_values : dictionnaire {nom_classe: [B, G, R]}.
    """
    if dataset_name.startswith("Super"):
        path = os.path.join("data", "superalloys", dataset_name)
        classes = {
            "matrix": [0, 0, 0],       # Déduit automatiquement par complémentarité
            "secondary": [0, 0, 255],  # Précipités secondaires (Rouge BGR)
            "tertiary": [255, 0, 0],   # Précipités tertiaires (Bleu BGR)
        }
        return path, "super", classes

    if dataset_name.startswith("EBC"):
        path = os.path.join("data", "ebc", dataset_name)
        classes = {
            "oxide": [2, 2, 2],        # Couche d'oxyde (segmentation binaire, classes=1)
        }
        return path, "ebc", classes

    raise ValueError(f"Benchmark inconnu : {dataset_name}")


def train_pipeline(
    dataset_name: str = "Super1",
    encoder: str = "inceptionv4",
    architecture: str = "UnetPlusPlus",
    encoder_weights: Optional[str] = "micronet",
    batch_size: int = 4,
    patience: int = 30,
    max_epochs: Optional[int] = None,
) -> Dict:
    """Exécute l'entraînement complet en deux phases et sauvegarde les meilleurs poids.

    Args:
        dataset_name (str, optional): Nom du jeu de données ('Super1'..'Super4', 'EBC1'..'EBC3').
        encoder (str, optional): Architecture de l'encodeur. Par défaut à 'inceptionv4'.
        architecture (str, optional): Architecture du décodeur. Par défaut à 'UnetPlusPlus'.
        encoder_weights (Optional[str], optional): Poids initiaux ('micronet', 'image-micronet',
            'imagenet' ou None). Par défaut à 'micronet'.
        batch_size (int, optional): Taille des lots d'entraînement. Par défaut à 4.
        patience (int, optional): Nombre d'époques sans amélioration avant arrêt précoce.
        max_epochs (Optional[int], optional): Nombre maximal d'époques par phase (utile pour les tests).
            Si None, seul l'arrêt précoce (patience) contrôle la fin de l'entraînement.

    Returns:
        Dict: Dictionnaire d'état final contenant l'historique des pertes, des IoU et le meilleur score.
    """
    device = get_device()
    dataset_path, dataset_type, class_values = get_dataset_config(dataset_name)
    weights_label = encoder_weights if encoder_weights is not None else "scratch"
    save_dir = os.path.join("results", f"{dataset_name}_{architecture}_{encoder}_{weights_label}")

    print(f"============================================================")
    print(f"Expérience : {dataset_name} | {architecture} + {encoder} ({weights_label})")
    print(f"Accélérateur : {device} | Dossier de sortie : {save_dir}")
    print(f"============================================================")

    # 1. Préparation des données et du prétraitement (normalisation ImageNet)
    train_imgs, train_masks = get_sorted_files(dataset_path, "train")
    val_imgs, val_masks = get_sorted_files(dataset_path, "val")

    preprocessing_fn = smp.encoders.get_preprocessing_fn(encoder, "imagenet")
    preprocessing = pmm.segmentation_training.get_preprocessing(preprocessing_fn)

    train_dataset = pmm.io.Dataset(
        images=train_imgs,
        masks=train_masks,
        class_values=class_values,
        augmentation=get_training_augmentation(dataset_type),
        preprocessing=preprocessing,
    )
    val_dataset = pmm.io.Dataset(
        images=val_imgs,
        masks=val_masks,
        class_values=class_values,
        augmentation=get_validation_augmentation(),
        preprocessing=preprocessing,
    )

    # 2. Instanciation du modèle
    model = pmm.segmentation_training.create_segmentation_model(
        architecture=architecture,
        encoder=encoder,
        encoder_weights=encoder_weights,
        classes=len(class_values),
    )

    # 3. Phase 1 : Entraînement principal (lr = 2e-4)
    print("\n--- [Phase 1/2] Entraînement principal (lr = 2e-4) ---")
    pmm.segmentation_training.train_segmentation_model(
        model=model,
        architecture=architecture,
        encoder=encoder,
        train_dataset=train_dataset,
        validation_dataset=val_dataset,
        class_values=class_values,
        epochs=max_epochs,
        patience=patience,
        device=device,
        lr=2e-4,
        batch_size=min(batch_size, len(train_imgs)),
        val_batch_size=min(batch_size, len(val_imgs)),
        num_workers=0,
        save_folder=save_dir,
        save_name="model_phase1_best.pth.tar",
    )

    # 4. Phase 2 : Affinage / Fine-tuning (lr = 1e-5) depuis le meilleur modèle de la Phase 1
    print("\n--- [Phase 2/2] Affinage / Fine-tuning (lr = 1e-5) ---")
    best_phase1_path = os.path.join(save_dir, "model_phase1_best.pth.tar")
    final_state = pmm.segmentation_training.train_segmentation_model(
        model=best_phase1_path,
        architecture=architecture,
        encoder=encoder,
        train_dataset=train_dataset,
        validation_dataset=val_dataset,
        class_values=class_values,
        epochs=max_epochs,
        patience=patience,
        device=device,
        lr=1e-5,
        batch_size=min(batch_size, len(train_imgs)),
        val_batch_size=min(batch_size, len(val_imgs)),
        num_workers=0,
        save_folder=save_dir,
        save_name="model_final_best.pth.tar",
    )

    best_iou = max(final_state["valid_iou"])
    print(f"\nEntraînement terminé ! Meilleur IoU de validation : {best_iou:.4f}")
    # Sauvegarde des courbes d'apprentissage en CSV
    history_df = pd.DataFrame({
        "epoch": range(1, len(final_state["train_loss"]) + 1),
        "train_loss": final_state["train_loss"],
        "valid_loss": final_state["valid_loss"],
        "train_iou": final_state["train_iou"],
        "valid_iou": final_state["valid_iou"],
    })
    history_df.to_csv(os.path.join(save_dir, "training_history.csv"), index=False)

    return final_state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement Inception-V4 + U-Net++ sur benchmarks NASA.")
    parser.add_argument("--dataset", type=str, default="Super1", help="Ex: Super1, Super2, Super3, Super4, EBC1, EBC2, EBC3")
    parser.add_argument("--weights", type=str, default="micronet", help="Poids: 'micronet', 'image-micronet', 'imagenet', 'none'")
    parser.add_argument("--batch_size", type=int, default=4, help="Taille du batch (défaut: 4)")
    parser.add_argument("--patience", type=int, default=30, help="Patience pour l'early stopping (défaut: 30)")
    parser.add_argument("--epochs", type=int, default=None, help="Nombre max d'époques par phase (None = early stopping seul)")

    args = parser.parse_args()
    weights_arg = None if args.weights.lower() == "none" else args.weights

    train_pipeline(
        dataset_name=args.dataset,
        encoder="inceptionv4",
        architecture="UnetPlusPlus",
        encoder_weights=weights_arg,
        batch_size=args.batch_size,
        patience=args.patience,
        max_epochs=args.epochs,
    )