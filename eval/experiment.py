import csv
import numpy as np
from PIL import Image
from metrics import psnr, ssim

images = ["test", "city", "animal", "person", "object"]
strengths = [0.1, 0.3, 0.5, 0.7]

with open("eval/results.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Image", "Attack", "Strength", "PSNR", "SSIM"])

    for name in images:

        original = Image.open("data/" + name + ".png").convert("RGB")
        original = np.array(original.resize((256, 256)))

        for strength in strengths:

            attacked = Image.open("data/" + name + "_attack_" + str(strength) + ".png")
            attacked = np.array(attacked.convert("RGB"))

            p = psnr(original, attacked)
            s = ssim(original, attacked)

            writer.writerow([name, "Diffusion", strength, p, s])

            print(name, strength, p, s)