"""
Script de vérification du chargement des données et des masques de segmentation.

Ce module permet de valider que les paires (image SEM, masque d'annotation)
des jeux de données Superalliages (Super1-4) et Revêtements Barrières
Environnementales (EBC1-3) sont correctement lues, découpées et encodées
en masques binaires par classe avant l'entraînement.
"""

import os
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import albumentations as albu
import pretrained_microscopy_models as pmm


def get_sorted_files(base_dir: str, split: str = "train") -> Tuple[List[str], List[str]]:
    """Récupère les chemins triés des images et de leurs masques associés.

    Ignore les fichiers cachés du système (ex. '.DS_Store' sur macOS) et
    vérifie qu'il y a exactement autant d'images que de masques.

    Args:
        base_dir (str): Chemin racine du jeu de données (ex. 'data/superalloys/Super1').
        split (str, optional): Sous-ensemble à charger parmi 'train', 'val' ou 'test'.
            Par défaut à 'train'.

    Returns:
        Tuple[List[str], List[str]]: Un tuple contenant deux listes triées :
            - imgs : liste des chemins absolus ou relatifs vers les images SEM.
            - masks : liste des chemins correspondants vers les masques d'annotation.

    Raises:
        AssertionError: Si les dossiers sont vides ou si le nombre d'images
            diffère du nombre de masques.
    """
    img_dir = os.path.join(base_dir, split)
    mask_dir = os.path.join(base_dir, f"{split}_annot")
    valid_extensions = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

    # Filtrage des fichiers valides et tri alphabétique pour garantir l'alignement
    imgs = sorted([
        os.path.join(img_dir, f)
        for f in os.listdir(img_dir)
        if f.lower().endswith(valid_extensions) and not f.startswith(".")
    ])
    masks = sorted([
        os.path.join(mask_dir, f)
        for f in os.listdir(mask_dir)
        if f.lower().endswith(valid_extensions) and not f.startswith(".")
    ])

    assert len(imgs) > 0, f"Aucune image trouvée dans {img_dir}"
    assert len(imgs) == len(masks), (
        f"Déséquilibre entre images ({len(imgs)}) et masques ({len(masks)}) dans {base_dir}/{split}"
    )

    return imgs, masks


def check_dataset(
    name: str,
    path: str,
    class_values: Dict[str, List[int]],
    out_file: str,
    crop_size: int = 512,
) -> None:
    """Charge un échantillon du dataset, applique un recadrage et sauvegarde une figure de contrôle.

    Instancie la classe `Dataset` de la bibliothèque NASA, extrait la première paire
    (image, masque encodé en one-hot), affiche ses dimensions dans le terminal et
    génère une visualisation côte à côte des masques binaires par classe.

    Args:
        name (str): Nom affiché du jeu de données (ex. 'Super1' ou 'EBC1').
        path (str): Chemin vers le dossier du jeu de données.
        class_values (Dict[str, List[int]]): Dictionnaire associant chaque nom de classe
            à sa couleur BGR dans le masque d'annotation (ex. {'oxide': [2, 2, 2]}).
        out_file (str): Chemin du fichier image de sortie (ex. 'results/check_super1.png').
        crop_size (int, optional): Taille du recadrage carré en pixels. Par défaut à 512.

    Returns:
        None: La fonction sauvegarde directement la figure sur le disque.
    """
    # 1. Récupération des listes de fichiers alignées
    imgs, masks = get_sorted_files(path, split="train")

    # 2. Instanciation du Dataset NASA avec recadrage fixe en 512x512 pixels
    dataset = pmm.io.Dataset(
        images=imgs,
        masks=masks,
        class_values=class_values,
        augmentation=albu.Compose([albu.RandomCrop(crop_size, crop_size, always_apply=True)]),
    )

    # 3. Extraction du premier échantillon (image RGB et masque multi-canal)
    image, mask = dataset[0]
    pixels_per_class = mask.sum(axis=(0, 1))
    print(
        f"[{name}] Image shape: {image.shape} | "
        f"Mask shape: {mask.shape} | "
        f"Pixels par classe: {pixels_per_class}"
    )

    # 4. Création et sauvegarde de la figure de contrôle
    n_cols = 1 + len(class_values)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))

    axes[0].imshow(image)
    axes[0].set_title(f"{name} (Crop {crop_size}x{crop_size})")

    for i, cls_name in enumerate(class_values.keys()):
        axes[i + 1].imshow(mask[:, :, i], cmap="gray")
        axes[i + 1].set_title(f"Masque : {cls_name}")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    # Définition des classes selon le format BGR lu par OpenCV dans pmm.io.Dataset
    SUPER_CLASSES: Dict[str, List[int]] = {
        "matrix": [0, 0, 0],       # Fond calculé automatiquement (~secondary & ~tertiary)
        "secondary": [0, 0, 255],  # Précipités secondaires (Rouge pur en BGR)
        "tertiary": [255, 0, 0],   # Précipités tertiaires (Bleu pur en BGR)
    }

    EBC_CLASSES: Dict[str, List[int]] = {
        "oxide": [2, 2, 2],        # Couche d'oxyde thermiquement formée (classe binaire cible)
    }

    # Exécution des vérifications sur les deux matériaux
    check_dataset("Super1", "data/superalloys/Super1", SUPER_CLASSES, "results/check_super1.png")
    check_dataset("EBC1", "data/ebc/EBC1", EBC_CLASSES, "results/check_ebc1.png")
    print("Vérification terminée avec succès. Images sauvegardées dans results/.")