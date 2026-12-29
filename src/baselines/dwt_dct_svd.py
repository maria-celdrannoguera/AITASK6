"""DWT-DCT-SVD watermark baseline with a fixed 32-bit payload.

Wraps invisible-watermark so the whole team can reuse it. All functions are
stateless, so they can be called repeatedly on the same image, e.g. to embed
N sequential watermarks:

    image = ...                                   # BGR uint8, shape (H, W, 3)
    for n in range(N):
        message = random_bits(N_BITS)              # 32 bits
        image = insert(image, message)             # embed one more watermark
        recovered = extract(image)                # read the last one back
        error = ber(message, recovered)

Convention: images are BGR uint8 arrays (OpenCV order, values 0-255), which is
the format required by invisible-watermark.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np
from imwatermark import WatermarkDecoder, WatermarkEncoder
from numpy.typing import NDArray

N_BITS = 32           # fixed length: every message is exactly 32 bits
METHOD = "dwtDctSvd"   # watermarking method used by the encoder/decoder


# anotaciones de tipo para documentar qué espera cada función
Image = NDArray[np.uint8]                          # array NumPy uint8 de forma (alto, ancho, 3) en orden BGR (0..255)
Bits = Union[Sequence[int], NDArray[np.integer]]   # secuencia o array de enteros (32 valores 0 o 1)


def _check_bits(bits: Bits) -> list[int]:
    """Convert to a plain list of ints and validate length and values."""
    values = [int(bit) for bit in bits] # Convierte cada elemento a int en una lista normal
    if len(values) != N_BITS: # Comprueba que tenga exactamente 32 elementos
        raise ValueError(f"message must have exactly {N_BITS} bits, got {len(values)}")
    if any(value not in (0, 1) for value in values): # Comprueba que cada valor sea 0 o 1
        raise ValueError("message bits must be 0 or 1")
    return values


def insert(image_bgr: Image, message: Bits) -> Image:
    """Embed a 32-bit message into a BGR uint8 image; returns the watermarked image."""
    encoder = WatermarkEncoder()
    encoder.set_watermark("bits", _check_bits(message))
    return encoder.encode(image_bgr, METHOD)


def extract(image_bgr: Image) -> NDArray[np.uint8]:
    """Extract the 32-bit message from a BGR uint8 image; returns an array of 0/1."""
    decoder = WatermarkDecoder("bits", N_BITS)
    return np.asarray(decoder.decode(image_bgr, METHOD), dtype=np.uint8)


def ber(original: Bits, recovered: Bits) -> float:
    """Bit error rate between two 32-bit messages: fraction of differing bits in [0, 1]."""
    a = np.asarray(_check_bits(original))
    b = np.asarray(_check_bits(recovered))
    return float(np.mean(a != b))
