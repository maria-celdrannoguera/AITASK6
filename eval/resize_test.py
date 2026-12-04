import csv
import numpy as np
from PIL import Image
from metrics import psnr, ssim

images = ["test", "city", "animal", "person", "object"]

with open("eval/resize_results.csv", "w", newline="") as file:

    writer = csv.writer(file)
    writer.writerow(["Image", "PSNR", "SSIM"])

    for name in images:

        original = Image.open("data/" + name + ".png").convert("RGB")
        original = original.resize((256, 256))

        resized = original.resize((512, 512))
        resized = resized.resize((256, 256))

        p = psnr(np.array(original), np.array(resized))
        s = ssim(np.array(original), np.array(resized))

        writer.writerow([name, p, s])

        print(name, p, s)