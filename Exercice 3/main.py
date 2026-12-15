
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

# Récupération des dimensions de l'image
hauteur, largeur = rgb.shape[:2]

# 3. Création du canal alpha
alpha = np.linspace(0, 255, largeur, dtype=np.uint8)
alpha = np.tile(alpha, (hauteur, 1))

# 4. Création de l'image RGBA
R, G, B = cv2.split(rgb)
rgba = cv2.merge((R, G, B, alpha))

# 5. Création d'un fond vert
fond = np.zeros_like(rgb)
fond[:, :] = [100, 180, 130]

# 6. Composition de l'image sur le fond vert
alpha_normalise = alpha.astype(float) / 255
alpha_normalise = alpha_normalise[:, :, np.newaxis]

composition = (
    rgb * alpha_normalise
    + fond * (1 - alpha_normalise)
)

composition = composition.astype(np.uint8)

# 7. Affichage des deux résultats
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Image composée sur fond vert
axes[0].imshow(composition)
axes[0].set_title("Image RGBA composée sur fond vert")
axes[0].axis("off")

# Canal alpha en niveaux de gris
axes[1].imshow(alpha, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Alpha : 0 = transparent, 255 = opaque")
axes[1].axis("off")

fig.suptitle("Le canal alpha (RGBA)", fontsize=18)

plt.tight_layout()

# 8. Enregistrement de l'image RGBA avec transparence
bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
cv2.imwrite(str(dossier / "astronaute_rgba.png"), bgra)

# Enregistrement des résultats
plt.savefig(dossier / "resultats.png",
            dpi=300, bbox_inches="tight")

print("Les résultats ont été enregistrés.")

# 9. Affichage
plt.show()
