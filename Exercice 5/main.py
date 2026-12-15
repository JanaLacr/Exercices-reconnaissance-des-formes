import cv2
import numpy as np
import matplotlib.pyplot as plt

# Charger l'image en niveaux de gris
img = cv2.imread("Cameraman.jpg", cv2.IMREAD_GRAYSCALE)

# Vérifier que l'image a été chargée
if img is None:
    raise FileNotFoundError("Image introuvable")

# Redimensionner l'image originale en 512 x 512
img = cv2.resize(img, (512, 512))

h, w = img.shape

# 1. Translation de 80 pixels à droite
# et de 40 pixels vers le bas
M_translation = np.float32([
    [1, 0, 80],
    [0, 1, 40]
])

translation = cv2.warpAffine(
    img, M_translation, (w, h)
)

# 2. Rotation de 30 degrés autour du centre
centre = (w / 2, h / 2)

M_rotation = cv2.getRotationMatrix2D(
    centre, 30, 1
)

rotation = cv2.warpAffine(
    img, M_rotation, (w, h)
)

# 3. Réduction à 128 x 128 pixels
reduction = cv2.resize(
    img, (128, 128),
    interpolation=cv2.INTER_AREA
)

# Affichage des quatre images
images = [img, translation, rotation, reduction]

titres = [
    "Originale 512x512",
    "Translation (80, 40)",
    "Rotation 30°",
    "Réduite 128x128"
]

plt.figure(figsize=(16, 5))

for i in range(4):
    plt.subplot(1, 4, i + 1)
    plt.imshow(images[i], cmap="gray", vmin=0, vmax=255)
    plt.title(titres[i])
    plt.axis("off")

plt.tight_layout()
plt.show()