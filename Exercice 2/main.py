
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Chargement de l'image
dossier = Path(__file__).resolve().parent
chemin = dossier / "astronaute.jpg.jpeg"

if not chemin.exists():
    chemin = dossier / "astronaute.jpg"

img = cv2.imread(str(chemin))

if img is None:
    raise ValueError("Image introuvable")

# 2. Conversion de BGR vers RGB
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 3. Conversion en niveaux de gris (8 bits)
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 4. Conversion en image binaire (1 bit)
seuil = 128

_, binaire = cv2.threshold(
    gris, seuil, 255, cv2.THRESH_BINARY
)

# 5. Séparation des trois canaux RGB
R, G, B = cv2.split(rgb)

# 6. Création de la grille de 1 ligne et 6 colonnes
fig, axes = plt.subplots(1, 6, figsize=(18, 5))

# Image originale
axes[0].imshow(rgb)
axes[0].set_title("Couleur : 3 x 8 bits")

# Image en niveaux de gris
axes[1].imshow(gris, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Gris : 8 bits")

# Image binaire
axes[2].imshow(binaire, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Binaire : 1 bit")

# Canal rouge
axes[3].imshow(R, cmap="Reds_r", vmin=0, vmax=255)
axes[3].set_title("Canal R")

# Canal vert
axes[4].imshow(G, cmap="Greens_r", vmin=0, vmax=255)
axes[4].set_title("Canal G")

# Canal bleu
axes[5].imshow(B, cmap="Blues_r", vmin=0, vmax=255)
axes[5].set_title("Canal B")

# Masquer les axes
for ax in axes:
    ax.axis("off")

# Titre général
fig.suptitle("Les différents types d'images", fontsize=18)

plt.tight_layout()

# 7. Enregistrement automatique des résultats
plt.savefig(
    dossier / "resultats.png",
    dpi=300,
    bbox_inches="tight"
)

print("Les résultats ont été enregistrés dans resultats.png")

# 8. Affichage des six images
plt.show()
