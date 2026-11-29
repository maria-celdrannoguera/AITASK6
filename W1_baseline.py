
import cv2
import numpy as np
from imwatermark import WatermarkEncoder, WatermarkDecoder

np.random.seed(123) 

def insert(image, message):
    encoder = WatermarkEncoder()
    encoder.set_watermark('bits', message)
    return encoder.encode(image, 'dwtDctSvd')

def extract(image):
    decoder = WatermarkDecoder('bits', 32)
    return decoder.decode(image, 'dwtDctSvd')

def ber(original_message, new_message):
    errores = np.sum(np.array(original_message) != np.array(new_message))
    return errores / len(original_message)


def attack_jpeg(image, quality):
    _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)

def attack_noise(image, sigma):
    noise = np.random.normal(0, sigma, image.shape)
    result= image.astype(np.float32) + noise
    return np.clip(result, 0, 255).astype(np.uint8)


image = cv2.imread('foto.jpg')
image = cv2.resize(image, (256, 256))
message = list(np.random.randint(0, 2, 32))


marked_img = insert(image, message)
psnr = cv2.PSNR(image, marked_img)
print(f"PSNR: {psnr:.2f} dB")
print(f"Without attack -> BER = {ber(message, extract(marked_img)):.3f}")

for calidad in [90, 70, 50, 30]:
    atacada = attack_jpeg(marked_img, calidad)
    print(f"JPEG quality {calidad} -> BER = {ber(message, extract(atacada)):.3f}")

for sigma in [2, 5, 10, 20]:
    atacada = attack_noise(marked_img, sigma)
    print(f"Sigma noise {sigma} -> BER = {ber(message, extract(atacada)):.3f}")
