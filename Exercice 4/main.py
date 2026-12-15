
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Chargement de l'image en niveaux de gris
dossier = Path(__file__).resolve().parent
img = cv2.imread(
    str(dossier / "Cameraman.jpg"),
    cv2.IMREAD_GRAYSCALE
)

if img is None:
    raise ValueError("Image introuvable")

# Conversion en float pour effectuer les calculs
I = img.astype(np.float32)

# 2. Image originale bien contrastée
originale = img.copy()

# 3. Image sombre
sombre = np.clip(I * 0.35, 0, 255).astype(np.uint8)

# 4. Image claire
claire = np.clip(I * 0.4 + 150, 0, 255).astype(np.uint8)

# 5. Image à faible contraste
faible = np.clip(I * 0.25 + 96, 0, 255).astype(np.uint8)

# 6. Regroupement des images
images = [originale, sombre, claire, faible]

titres = [
    "Bien contrastée",
    "Sombre",
    "Claire",
    "Faible contraste"
]

couleurs = ["#34343F", "#555555", "#DDB35E", "#559E98"]

# 7. Création de la grille de 2 lignes et 4 colonnes
fig, axes = plt.subplots(2, 4, figsize=(15, 8))

for i in range(4):

    # Première ligne : affichage des images
    axes[0, i].imshow(
        images[i],
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0, i].set_title(titres[i])
    axes[0, i].axis("off")

    # Deuxième ligne : calcul des histogrammes
    hist = cv2.calcHist(
        [images[i]], [0], None, [256], [0, 256]
    )

    # Affichage des histogrammes
    axes[1, i].fill_between(
        np.arange(256),
        hist.ravel(),
        color=couleurs[i]
    )

    axes[1, i].set_xlim(0, 255)
    axes[1, i].set_xticks([0, 128, 255])
    axes[1, i].set_xlabel("Niveaux de gris")
    axes[1, i].set_ylabel("Nombre de pixels")

# 8. Mise en page
fig.suptitle("Influence du contraste sur l'image",
             fontsize=18)

plt.tight_layout()

# 9. Enregistrement des résultats
plt.savefig(
    dossier / "resultats.png",
    dpi=300,
    bbox_inches="tight"
)

print("Les résultats ont été enregistrés.")

# 10. Affichage
plt.show()
