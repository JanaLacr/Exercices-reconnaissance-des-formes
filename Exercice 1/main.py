
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Chargement de l'image en niveaux de gris
img = cv2.imread("Cameraman.jpg", cv2.IMREAD_GRAYSCALE)

if img is None:
    raise ValueError("Image introuvable")

# Affichage de l'image originale
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Image originale")
plt.axis("off")
plt.show()

# 2. Définition des résolutions et niveaux de gris
tailles = [512, 128, 32, 16]
niveaux = [256, 16, 4, 2]

# Création de la grille de 2 lignes et 4 colonnes
fig, axes = plt.subplots(2, 4, figsize=(15, 8))

# 3. Échantillonnage
for i, taille in enumerate(tailles):

    # Réduction de la résolution
    petite = cv2.resize(
        img, (taille, taille),
        interpolation=cv2.INTER_NEAREST
    )

    # Agrandissement pour faciliter la comparaison
    grande = cv2.resize(
        petite, (512, 512),
        interpolation=cv2.INTER_NEAREST
    )

    axes[0, i].imshow(grande, cmap="gray", vmin=0, vmax=255)
    axes[0, i].set_title(f"{taille} x {taille} pixels")
    axes[0, i].axis("off")

# 4. Quantification
for i, n in enumerate(niveaux):

    # Réduction du nombre de niveaux de gris
    quantifiee = np.round(img / 255 * (n - 1))
    quantifiee = quantifiee * 255 / (n - 1)
    quantifiee = quantifiee.astype(np.uint8)

    # Calcul du nombre de bits
    bits = int(np.log2(n))

    axes[1, i].imshow(quantifiee, cmap="gray", vmin=0, vmax=255)
    axes[1, i].set_title(f"{n} niveaux ({bits} bits)")
    axes[1, i].axis("off")

# 5. Mise en page des résultats
fig.suptitle("Échantillonnage et quantification", fontsize=18)

plt.tight_layout()

# 6. Enregistrement des résultats
plt.savefig("resultats.png", dpi=300, bbox_inches="tight")

print("Les résultats ont été enregistrés dans resultats.png")

# 7. Affichage des résultats
plt.show()

# 8. Interprétation des résultats
#
# Lorsque le nombre de pixels diminue, l'image devient
# de plus en plus pixelisée et perd ses détails.
#
# Lorsque le nombre de niveaux de gris diminue, l'image
# perd ses nuances de gris, mais conserve sa résolution
# spatiale.
#
# L'échantillonnage modifie la résolution spatiale,
# tandis que la quantification modifie la résolution
# radiométrique de l'image.
