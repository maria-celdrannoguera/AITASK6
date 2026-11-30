''''
Baseline script for 32-bit digital image watermarking using the DWT-DCT-SVD method.

What this script does:
- Loads an input image ('foto.jpg') and resizes it to 256x256 pixels.
- Generates a reproducible 32-bit binary watermark message using a fixed random seed.
- Embeds the 32-bit watermark into the image and extracts it back to verify baseline behavior.
- Evaluates visual imperceptibility using Peak Signal-to-Noise Ratio (PSNR in dB).
- Evaluates robustness using Bit Error Rate (BER) under no attack, JPEG compression
  (quality levels 90, 70, 50, 30), and additive Gaussian noise (sigma 2, 5, 10, 20).

Requirements:
- Python 3.x with opencv-python (cv2), numpy, and invisible-watermark (imwatermark) installed.
- A readable input image named 'foto.jpg' located in the working directory.

How to run:
1. Place 'foto.jpg' in the same folder as this script.
2. Run from the terminal: python W1_baseline.py
'''

import cv2
import numpy as np
from imwatermark import WatermarkEncoder, WatermarkDecoder
import os
import sys


np.random.seed(123) 

image_path = sys.argv[1] if len(sys.argv) > 1 else 'input/foto.jpg'
image_name = os.path.basename(image_path)

OUTPUT_DIR = 'watermarked'
os.makedirs(OUTPUT_DIR, exist_ok=True)



def insert(image, message):
    '''
    Function to embed a binary watermark message into an image
    '''
    encoder = WatermarkEncoder() # Create a WatermarkEncoder instance
    encoder.set_watermark('bits', message) # Configure the encoder to embed a bit sequence
    return encoder.encode(image, 'dwtDctSvd') # Embed the watermark using the DWT-DCT-SVD algorithm and return the image

def extract(image):
    '''
    Function to extract a watermark message from an image
    '''
    decoder = WatermarkDecoder('bits', 32) # Create a decoder expecting a 32-bit binary message
    return decoder.decode(image, 'dwtDctSvd') # Decode and return the extracted bits using DWT-DCT-SVD

def ber(original_message, new_message):
    '''
    Function to compute Bit Error Rate (BER) between two bit sequences
    '''
    errores = np.sum(np.array(original_message) != np.array(new_message)) # Count bit positions that differ between original and extracted messages
    return errores / len(original_message) # Divide error count by total bit length to get BER in [0.0, 1.0]


def attack_jpeg(image, quality):
    '''
    Function that simulates JPEG lossy compression at a given quality level
    '''
    _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality]) # Encode image to JPEG in memory with specified quality (0-100)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR) # Decode the JPEG byte buffer back into a BGR color image array

def attack_noise(image, sigma):
    '''
    Function that adds zero-mean Gaussian noise with standard deviation sigma
    '''
    noise = np.random.normal(0, sigma, image.shape) # Generate Gaussian noise samples matching the image dimensions
    result= image.astype(np.float32) + noise # Cast image to float32 to prevent overflow/underflow and add noise
    return np.clip(result, 0, 255).astype(np.uint8) # Clamp pixel values to [0, 255] and convert back to 8-bit unsigned integers


image = cv2.imread(image_path) # Load the input image
if image is None:
    sys.exit(f"Could not read the image: {image_path}")
image = cv2.resize(image, (256, 256))  #Resize the loaded image to a standard 256x256 resolution

message = list(np.random.randint(0, 2, 32)) # Generate a random 32-bit watermark payload
marked_img = insert(image, message) # Embed the 32-bit watermark into the resized image

out_path = os.path.join(OUTPUT_DIR, os.path.splitext(image_name)[0] + '_watermarked.png')
cv2.imwrite(out_path, marked_img)


psnr = cv2.PSNR(image, marked_img) # Compute Peak Signal-to-Noise Ratio (PSNR) between original and watermarked images
print(f"PSNR: {psnr:.2f} dB")
print(f"Without attack -> BER = {ber(message, extract(marked_img)):.3f}")

for calidad in [90, 70, 50, 30]: # Iterate over four JPEG compression quality levels from mild (90) to strong (30)
    atacada = attack_jpeg(marked_img, calidad) # Apply JPEG compression attack to the watermarked image
    print(f"JPEG quality {calidad} -> BER = {ber(message, extract(atacada)):.3f}")

for sigma in [2, 5, 10, 20]: # Iterate over four Gaussian noise standard deviations (sigma)
    atacada = attack_noise(marked_img, sigma) # Apply additive Gaussian noise attack to the watermarked image
    print(f"Sigma noise {sigma} -> BER = {ber(message, extract(atacada)):.3f}")
    