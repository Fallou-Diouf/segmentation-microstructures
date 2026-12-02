# Microstructure Segmentation With Deep Learning Encoders Pre-Trained on a Large Microscopy Dataset

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Université Paris Cité](https://img.shields.io/badge/Universit%C3%A9%20Paris%20Cit%C3%A9-M2%20VMI-8A1538)](https://u-paris.fr/)
[![Reference Paper](https://img.shields.io/badge/NASA%20TM-20210026119-0B3D91)](https://ntrs.nasa.gov/citations/20210026119)

> **Reproduction fidèle, audit expérimental et extension comparative du protocole NASA Glenn Research Center** (*Stuckner et al., 2022*) pour la segmentation sémantique de microstructures métallurgiques en régimes *Full*, *Few-Shot*, *One-Shot* et *Out-of-Distribution*.

---

## Contexte Scientifique & Objectifs du Projet

Dans la chaîne **Processing–Structure–Property (PSP)** en science des matériaux, la quantification morphologique des microstructures repose sur une segmentation sémantique précise. Or, l'annotation pixel par pixel de micrographies électroniques (SEM) est coûteuse et le *Transfer Learning* classique depuis **ImageNet** atteint rapidement ses limites : ses couches profondes encodent des objets naturels inadaptés aux phases cristallines (précipités, joints de grains, couches d'oxyde).

Ce dépôt s'inscrit dans le cadre d'un projet de recherche de **Master 2 Vision & Machine Intelligente (Université Paris Cité)** visant deux objectifs majeurs :

1. **Reproduire et auditer l'approche supervisée *in-domain* de la NASA (`MicroNet`) :**
   * Évaluer le transfert d'encodeurs pré-entraînés sur **110 861 micrographies** réparties en 54 classes (*Stuckner et al., 2022*).
   * Implémenter une architecture modulaire combinant l'encodeur multi-échelle **`Inception-V4`** (poids `MicroNet`) et le décodeur à connexions denses imbriquées **`U-Net++`**.
2. **Établir un protocole de comparaison rigoureux avec l'apprentissage auto-supervisé (`MatSSL`) :**
   * Confronter sur les **mêmes splits stricts** deux paradigmes fondamentaux de pré-entraînement en imagerie scientifique :
     * **Volet 1 (Ce dépôt) :** Pré-entraînement **supervisé** sur domaine spécialisé (`MicroNet`).
     * **Volet 2 (Étude comparative en binôme) :** Pré-entraînement **auto-supervisé** sans étiquettes (`MatSSL`).
   * Analyser la robustesse face à la rareté des annotations (*Few-Shot* / *One-Shot*) et au changement de domaine entre microscopes (*Out-of-Distribution*).

---

##  Architecture & Choix Méthodologiques

### 1. Pipeline de Segmentation (`Inception-V4` + `U-Net++`)
* **Encodeur (`Inception-V4`) :** Exploite des convolutions parallèles multi-échelles ($1\times 1$, $3\times 3$, $5\times 5$) particulièrement adaptées à la coexistence de gros précipités secondaires et de fins précipités tertiaires, tout en affichant l'une des meilleures stabilités *few-shot* dans l'étude originale.
* **Décodeur (`U-Net++`) :** Réduit l'écart sémantique entre l'encodeur et le décodeur grâce aux *skip connections* imbriquées, préservant les frontières fines entre phases voisines.

### 2. Protocole d'Entraînement Fidèle au Papier NASA (`src/train.py`)
* **Augmentations respectueuses de la physique du matériau (`512 × 512` crops) :**
  * *Photométrie (commune) :* Variations aléatoires de contraste, luminosité, gamma, flou et netteté (*Sharpen*) simulant les écarts de réglage SEM.
  * *Géométrie différenciée :*
    * **Superalliages base Nickel (isotropes) :** retournements horizontaux/verticaux et rotations de $90^\circ$.
    * **Revêtements EBC (stratifiés) :** retournement **horizontal uniquement** (`HorizontalFlip`) afin de préserver l'orientation physique de l'empilement substrat / couche d'oxyde.
* **Fonction de perte hybride :** $0.7 \times \text{Balanced Cross-Entropy} + 0.3 \times \text{Dice Loss}$ pour stabiliser les gradients tout en optimisant le recouvrement des structures minoritaires (précipités tertiaires, fine couche d'oxyde).
* **Optimisation Adam en 2 phases (*Early Stopping*, `patience = 30`) :**
  * **Phase 1 (`lr = 2e-4`) :** Adaptation rapide du décodeur `U-Net++` (initialisé aléatoirement) aux représentations `MicroNet`.
  * **Phase 2 (`lr = 1e-5`) :** Rechargement du meilleur checkpoint de Phase 1 et affinage doux des frontières sans dégrader les filtres pré-entraînés.

---

## Benchmarks & Audit Critique des Données

Les modèles sont évalués sur **7 benchmarks expérimentaux** couvrant deux matériaux industriels :

| Benchmark | Matériau | Classes cibles | Train | Val | Test | Régime évalué |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`Super-1`** | Superalliage Ni (SEM) | 3 (Matrice, Sec., Tert.) | 10 | 4 | 4 | Dataset complet |
| **`Super-2`** | Superalliage Ni (SEM) | 3 (Matrice, Sec., Tert.) | 4 | 4 | 4 | *Few-shot learning* |
| **`Super-3`** | Superalliage Ni (SEM) | 3 (Matrice, Sec., Tert.) | 1 | 4 | 4 | *One-shot learning* |
| **`Super-4`** | Superalliage Ni (SEM) | 3 (Matrice, Sec., Tert.) | 4 | 4 | 5* | *Out-of-distribution* (`different_test`) |
| **`EBC-1`** | Revêtement SiC/SiC | 1 (Couche d'oxyde) | 18 | 3 | 3 | Dataset complet |
| **`EBC-2`** | Revêtement SiC/SiC | 1 (Couche d'oxyde) | 4 | 3 | 3 | *Few-shot learning* |
| **`EBC-3`** | Revêtement SiC/SiC | 1 (Couche d'oxyde) | 1 | 3 | 3 | *One-shot learning* |

### Audit d'Intégrité des Données (`src/check_data.py` & `src/evaluate.py`)
Lors de l'inspection systématique des archives publiées par la NASA, trois points critiques ont été identifiés et corrigés dans ce pipeline :
1. **Encodage BGR des masques :** Vérification explicite des valeurs RGB/BGR des annotations (`[0, 0, 255]` et `[255, 0, 0]` pour les précipités secondaires et tertiaires sur `Super` ; indice `[2, 2, 2]` pour la couche d'oxyde sur `EBC`).
2. **Routage strict du dossier `different_test` :** L'archive officielle contient des copies du dossier `different_test` au sein de `Super2` et `Super3`. Notre script `evaluate.py` restreint explicitement l'évaluation `different_test` au seul benchmark **`Super-4`**, garantissant l'évaluation de `Super-2` et `Super-3` sur le jeu `test` standard du Tableau 1.
3. **Alignement du split `EBC-3` :** Reconstitution stricte du protocole *1-shot* (1 image d'entraînement, 3 de validation, 3 de test) conformément au Tableau 1 de l'article.

---

## Structure du Dépôt

```text
projet-segmentation-microstructures/
├── data/
│   ├── superalloys/               # Benchmarks Super1, Super2, Super3, Super4
│   └── ebc/                       # Benchmarks EBC1, EBC2, EBC3
├── src/
│   ├── check_data.py              # Audit des splits, encodages BGR et visualisation des masques
│   ├── train.py                   # Pipeline modulaire d'entraînement en 2 phases (MPS / CUDA / CPU)
│   └── evaluate.py                # Inférence par tuiles glissantes (512x512), IoU par classe et cartes TP/FN/FP
├── results/                       # Checkpoints (.pth.tar), historiques CSV et cartes d'erreur
├── requirements.txt               # Dépendances Python
└── README.md
```

---

## Installation & Utilisation

### 1. Configuration de l'environnement
Le code supporte nativement l'accélération GPU sur **Apple Silicon (`MPS`)**, **NVIDIA (`CUDA`)** et **CPU**.

```bash
git clone https://github.com/Fallou-Diouf/segmentation-microstructures.git
cd segmentation-microstructures

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Audit visuel des données
Vérifie l'intégrité des paires `(image, masque)` et génère des planches de contrôle dans `results/` :
```bash
python src/check_data.py
```

### 3. Entraînement (`src/train.py`)
Lance l'entraînement complet en 2 phases avec arrêt précoce (`patience = 30`) :

```bash
# Entraînement avec pré-entraînement MicroNet (NASA)
python src/train.py --dataset Super1 --weights micronet

# Baselines comparatives (ImageNet ou initialisation aléatoire)
python src/train.py --dataset Super1 --weights imagenet
python src/train.py --dataset Super1 --weights none
```
*Option `--epochs N` disponible pour exécuter un test d'intégration rapide.*

### 4. Évaluation sur images entières (`src/evaluate.py`)
Réalise l'inférence par fenêtres glissantes (`512 × 512` avec chevauchement) sans redimensionnement destructif, exporte les métriques détaillées (`metrics_*.csv`) et génère les cartes d'erreur colorimétriques (**Blanc** = TP, **Noir** = TN, **Magenta** = FN, **Cyan** = FP) :

```bash
python src/evaluate.py \
  --checkpoint results/Super1_UnetPlusPlus_inceptionv4_micronet/model_final_best.pth.tar \
  --dataset Super1
```

---

## État d'Avancement & Résultats Expérimentaux

### 1. Validation de bout en bout (*Smoke Test* — 2 époques/phase)
Un premier passage complet sur les **7 benchmarks alignés** a permis de valider l'ensemble de la chaîne logicielle sur GPU Apple Silicon (`MPS`) avant le lancement des entraînements longs à convergence :

| Benchmark | Régime | mIoU (4 époques) | IoU Matrice | IoU Secondaire | IoU Tertiaire / Oxyde | Statut |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Super-1`** | Full (10 img) | **0.598** | 0.736 | 0.318 | **0.739** | Pipeline validé |
| **`Super-2`** | Few-shot (4 img) | 0.159 | 0.478 | 0.000 | 0.000 | Split `test` aligné |
| **`Super-3`** | One-shot (1 img) | 0.160 | 0.478 | 0.002 | 0.000 | Split `test` aligné |
| **`Super-4`** | OOD (4 train / 5* test) | 0.166 | 0.493 | 0.003 | 0.001 | `different_test` validé |
| **`EBC-1`** | Full (18 img) | 0.012 | — | — | 0.012 | Pipeline validé |
| **`EBC-2`** | Few-shot (4 img) | 0.002 | — | — | 0.002 | Pipeline validé |
| **`EBC-3`** | One-shot (1 img) | 0.004 | — | — | 0.004 | Split 1/3/3 aligné |

> **Analyse :** Sur `Super-1`, l'encodeur `Inception-V4` pré-entraîné sur `MicroNet` permet d'atteindre **0.598 de mIoU** (et **0.739** sur les fins précipités tertiaires) en seulement 12 mises à jour de gradient, alors que le décodeur `U-Net++` part d'une initialisation aléatoire.

### 2. Campagne Expérimentale Complète (`patience = 30`) & Benchmark `MatSSL` *(En cours)*

| Benchmark | `Scratch` (mIoU) | `ImageNet` (mIoU) | `MicroNet` (mIoU — *Ce dépôt*) | `MatSSL` (mIoU — *Auto-supervisé*) | Cible NASA (`MicroNet` top) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Super-1`** | *En cours* | *En cours* | *En cours* | *En cours* | 96.4 % |
| **`Super-2`** | *En cours* | *En cours* | *En cours* | *En cours* | 94.2 % |
| **`Super-3`** | *En cours* | *En cours* | *En cours* | *En cours* | 93.0 % |
| **`Super-4`** | *En cours* | *En cours* | *En cours* | *En cours* | 78.5 % |
| **`EBC-1`** | *En cours* | *En cours* | *En cours* | *En cours* | 97.6 % |
| **`EBC-2`** | *En cours* | *En cours* | *En cours* | *En cours* | 93.3 % |
| **`EBC-3`** | *En cours* | *En cours* | *En cours* | *En cours* | 65.9 % |

---

## Références

* **Article de référence :** Stuckner, J., Harder, B., & Smith, T. M. (2022). *Microstructure Segmentation With Deep Learning Encoders Pre-Trained on a Large Microscopy Dataset*. NASA Technical Memorandum `NASA/TM-20210026119` (et *npj Computational Materials*, 8, 200).
* **Décodeur :** Zhou, Z., Siddiquee, M. M. R., Tajbakhsh, N., & Liang, J. (2019). *UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation*. IEEE Transactions on Medical Imaging.
* **Encodeur :** Szegedy, C., Ioffe, S., Vanhoucke, V., & Alemi, A. (2017). *Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning*. AAAI.

---

## Auteur & Encadrement Académique

### Étudiant
* **Fallou Diouf** — Master 2 *Vision & Machine Intelligente (VMI)*, **Université Paris Cité**

### Équipe d'encadrement — Laboratoire LIPADE (URP 2517), Équipe SIP (*Systèmes Intelligents de Perception*)
* **Ayoub Karine** ([ayoub.karine@u-paris.fr](mailto:ayoub.karine@u-paris.fr)) — Maître de conférences (*Associate Professor*), IUT de Paris – Rives de Seine (Département Informatique)
* **Camille Kurtz** ([camille.kurtz@u-paris.fr](mailto:camille.kurtz@u-paris.fr)) — Professeur des universités, UFR de Mathématiques et Informatique, Université Paris Cité
* **Laurent Wendling** ([laurent.wendling@u-paris.fr](mailto:laurent.wendling@u-paris.fr)) — Professeur des universités, Université Paris Cité
