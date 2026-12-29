"""Week 2: DWT-DCT-SVD baseline on Jose's test split with classical attacks.

Each image gets one 32-bit message embedded; then every attack is applied and
we measure BER (watermark robustness), PSNR and SSIM (image quality).

Usage: python scripts/run_week2.py

Writes two files in results/legacy/:
    metrics_week2.csv          one row per image and attack (common team schema:
                               image_id, model, attack_type, attack_param, psnr, ssim, ber)
    results_week2_summary.csv  mean and standard deviation of BER and PSNR per attack
"""

import csv
import sys
from io import BytesIO
from pathlib import Path
import pandas as pd
import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.baselines import N_BITS, ber, extract, insert

DATA_ROOT = ROOT / "data" / "coco_subset" # ruta de la carpeta de las fotos
OUTPUT_DIR = ROOT / "results" / "legacy"    # carpeta donde se guardan los CSV
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL = "dwtDctSvd" #identificador del modelo para columna model
N_IMAGES = 50    # images from the test split
IMAGE_SIZE = (256, 256) #tamaño al que se redimensiona cada imagen

# lista de los 15 ataques: (label, attack, parameters) 
ATTACKS = [
    ("jpeg_q90", "jpeg", {"quality": 90}),
    ("jpeg_q50", "jpeg", {"quality": 50}),
    ("jpeg_q30", "jpeg", {"quality": 30}),
    ("noise_s5", "noise", {"kind": "gaussian", "sigma": 5.0}),
    ("noise_s10", "noise", {"kind": "gaussian", "sigma": 10.0}),
    ("noise_s20", "noise", {"kind": "gaussian", "sigma": 20.0}),
    ("crop_keep90", "crop", {"keep_ratio": 0.9}),
    ("crop_keep70", "crop", {"keep_ratio": 0.7}),
    ("crop_keep50", "crop", {"keep_ratio": 0.5}),
    ("scale_075", "scale", {"factor": 0.75}),
    ("scale_050", "scale", {"factor": 0.5}),
    ("scale_025", "scale", {"factor": 0.25}),
    ("blur_s1", "filter", {"kind": "gaussian", "sigma": 1.0, "kernel_size": 5}),
    ("median_5", "filter", {"kind": "median", "kernel_size": 5}),
    ("sharpen", "filter", {"kind": "sharpen", "sigma": 1.0, "strength": 0.6}),
]

# las columnas del CSV detallado
CSV_HEADER = ["image_id", "model", "attack_type", "attack_param", "psnr", "ssim", "ber"]



def load_test_images(n_images):
    """First n images of Jose's test split, as 256x256 BGR arrays."""
    # Lee test.txt entero y lo divide en una lista de líneas, que son las rutas relativas de las imágenes
    lines = (DATA_ROOT / "splits" / "test.txt").read_text().splitlines()
    for line in [l for l in lines if l][:n_images]:
        # [l for l in lines if l] descarta líneas vacías (una cadena vacía es falsa)
        # [:n_images] se queda con las primeras 50.
        
        # Lee la imagen como array BGR uint8. Por defecto OpenCV aplica la rotación EXIF, y str() hace falta porque imread no acepta objetos Path en todas las versiones
        image = cv2.imread(str(DATA_ROOT / line))
        
        # Devuelve una pareja (id, imagen). .stem es el nombre de archivo sin carpeta ni extensión. La imagen se reduce a 256×256 con INTER_AREA, que es buena para reducir
        yield Path(line).stem, cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)



def attack(image, name, params, seed):
    """Apply one attack (jpeg, noise, crop, scale or filter) to a BGR image."""
    height, width = image.shape[:2]
    rng = np.random.default_rng(seed)  # semilla para que el ataque sea reproducible

    if name == "jpeg":
        # Comprime a JPEG en memoria, sin archivo en disco
        # Un ataque JPEG consiste en comprimir la imagen a JPEG y volver a abrirla. Al 
        # comprimir, JPEG tira información (más cuanto menor es la calidad), y eso daña la 
        # marca de agua. La imagen que sale ya no es igual a la que entró.
        
        # Lo hacemos en dos pasos: imencode(comprimir) e imdecode(descomprimir)
        
        # 1. imencode recibe tres cosas:
        # ".jpg": el formato al que comprimir.
        # image: la imagen (array de NumPy).
        # Una lista de parámetros.

        # Devuelve un indicador de éxito (ok, que no se usa) y los bytes comprimidos como un array de NumPy. Es lo que habría dentro de un archivo .jpg, pero vive en la memoria, sin escribir nada en disco.
        ok, buffer = cv2.imencode(
            ".jpg", image,
            [cv2.IMWRITE_JPEG_QUALITY, params["quality"],
             cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
        )
        # Parámetro:
        # - IMWRITE_JPEG_QUALITY-> valor: 90, 50 o 30	-> es la calidad de compresión (menos calidad=mas perdida)
        # - IMWRITE_JPEG_SAMPLING_FACTOR: .._444 -> submuestreo de color 4:4:4
        
        # Toma esos bytes comprimidos y los descomprime a una imagen normal (array BGR de 0 a 255). IMREAD_COLOR significa "dame una imagen de 3 canales en color".
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if name == "noise":
        # Genera ruido gaussiano de media 0 y desviación sigma, con la misma forma que la imagen, y lo suma.
        noisy = image + rng.normal(0.0, params["sigma"], image.shape).astype(np.float32) # suma, píxel a píxel, cada número aleatorio al valor original del píxel
        return np.clip(noisy, 0, 255).astype(np.uint8) # Limita los valores a [0, 255] y vuelve a enteros de 8 bits

    if name == "crop":
        # simula que alguien recorta un trozo de la foto y lo vuelve a estirar hasta el tamaño original
        
        # keep_ratio es la fracción que se mantiene (0.9, 0.7 o 0.5). Con la imagen de 256×256:
        crop_h = round(height * params["keep_ratio"])
        crop_w = round(width * params["keep_ratio"])

        # Estas dos líneas eligen al azar dónde se coloca el recorte dentro de la imagen. Dan la posición de su esquina superior izquierda:        
        # - top: en qué fila empieza el recorte (distancia desde el borde de arriba).
        # - left: en qué columna empieza el recorte (distancia desde el borde izquierdo).
        
        # rng.integers(a, b) --> Devuelve un entero al azar entre a y b - 1.
        top = rng.integers(0, height - crop_h + 1)
        left = rng.integers(0, width - crop_w + 1)
        crop = image[top:top + crop_h, left:left + crop_w]
        
        return cv2.resize(crop, (width, height), interpolation=cv2.INTER_CUBIC)
        # -> crop: la imagen que se quiere redimensionar (el trozo cortado).
        # -> (width, height): el tamaño de destino, o sea el ancho y el alto de la imagen original.
        # -> interpolation=cv2.INTER_CUBIC: el método para calcular los píxeles nuevos. usamos cubic porque ajusta una curva con 16 ecinos, pero tambien tenemos nearest y linear (4 vecinos media ponderada)
        
    if name == "scale":
        # simula que alguien reduce la imagen y luego la vuelve a agrandar (por ejemplo, la sube a una web que la comprime y la descarga)
        factor = params["factor"]
        size = (round(width * factor), round(height * factor)) # Calcula el nuevo (ancho, alto).
        
        # Se redimensiona la imagen a size y el resultado se guarda en small ("pequeña")
        # La parte INTER_AREA if factor < 1 else INTER_CUBIC es un condicional en una línea: elige el método según el caso.
        # - Si factor < 1 (se reduce): usa INTER_AREA, que promedia las zonas de píxeles que se juntan. Es el método recomendado para reducir porque evita defectos (aliasing).
        # Si no (se amplía): usa INTER_CUBIC, mejor para agrandar.
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
        
        # volvemos al tamaño original. Agranda small de vuelta a 256x256 con interpolacion cubica
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


    # cubrimos los tres filtros
    kind = params["kind"] #leemos del diccionario de parámetros que filtro toca
    if kind == "gaussian":
        k = params["kernel_size"] # k es el tamaño de la ventada
        return cv2.GaussianBlur(image, (k, k), params["sigma"])
    
    if kind == "median":
        return cv2.medianBlur(image, params["kernel_size"])
    
    # solo queda el afilado= sharpen
    blurred = cv2.GaussianBlur(image, (0, 0), params["sigma"])
    return cv2.addWeighted(image, 1 + params["strength"], blurred, -params["strength"], 0)


def param_text(params):
    """Readable parameters, e.g. 
    param_text({"kind": "gaussian", "sigma": 5.0})   -> "kind=gaussian;sigma=5.0"
    param_text({"quality": 90})                      -> "quality=90"
    
    --> 'kind=gaussian;sigma=5.0'
    """
    return ";".join(f"{key}={value}" for key, value in params.items())


def run():
    rows = [] # aqui se acumulan las filas del CSV
    # load_test_images va dando pares (id,imagen) y enumerate añade el contador index. Cada vuelta del bucle es una imágen
    for index, (image_id, original) in enumerate(load_test_images(N_IMAGES)):
        message = np.random.default_rng(index).integers(0, 2, N_BITS) # Crea el mensaje secreto: 32 números que son 0 o 1 (integers(0, 2, 32), el 2 se excluye). La semilla es index, así cada imagen tiene un mensaje distinto pero siempre el mismo al repetir la ejecución.

        marked = insert(original, message) # Incrusta ese mensaje en la imagen. marked es la imagen con marca de agua, todavía sin atacar.

        # Lista de tuplas (tipo, parámetros, imagen). La primera es el caso sin ataque: sirve de referencia para saber cuánto BER hay aunque nadie toque la imagen.
        variants = [("none", "none", marked)]
        variants += [(t, param_text(p), attack(marked, t, p, 1000 + index)) for _, t, p in ATTACKS]
        # Añade los 15 ataques. Para cada entrada de ATTACKS (_ = etiqueta ignorada, t = tipo, p = parámetros) crea una tupla 
        # con el tipo, los parámetros en texto y la imagen ya atacada. Al final variants tiene 16 elementos.

        
        # Recorre las 16 variantes y por cada una añade una fila con 7 valores, en el orden de CSV_HEADER:
        for attack_type, attack_param, image in variants:
            rows.append([
                image_id, MODEL, attack_type, attack_param,
                peak_signal_noise_ratio(original, image, data_range=255),
                structural_similarity(original, image, channel_axis=2, data_range=255),
                ber(message, extract(image)),
            ])
        print(f"Processed {index + 1}/{N_IMAGES} images")

    # Convierte la lista de filas en una tabla de pandas con los nombres de columna
    df = pd.DataFrame(rows, columns=CSV_HEADER)
    
    # round con un diccionario redondea cada columna a sus decimales (psnr 4, ssim 6, ber 4). to_csv lo guarda; index=False evita que pandas añada una columna extra con 0, 1, 2...
    df.round({"psnr": 4, "ssim": 6, "ber": 4}).to_csv(OUTPUT_DIR / "metrics_week2.csv", index=False)

    
    # resumen por ataque. 
    summary = (
        df.groupby(["attack_type", "attack_param"], sort=False) # Agrupa las 800 filas en 16 grupos (uno por ataque, 50 filas cada uno). sort=False conserva el orden original en vez de ordenar alfabéticamente
        .agg(images=("ber", "size"), ber_mean=("ber", "mean"), ber_std=("ber", "std"), # Para cada grupo calcula varias cosas
             psnr_mean=("psnr", "mean"), psnr_std=("psnr", "std"))
        .round(4)
        .reset_index()
    )
    summary.to_csv(OUTPUT_DIR / "results_week2_summary.csv", index=False)


if __name__ == "__main__":
    run()
