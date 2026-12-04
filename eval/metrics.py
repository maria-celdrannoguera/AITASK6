from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


def ber(original, recovered):

    errors = 0

    for i in range(len(original)):
        if original[i] != recovered[i]:
            errors += 1

    return errors / len(original)


def psnr(original, modified):

    return peak_signal_noise_ratio(
        original, modified, data_range=255
    )


def ssim(original, modified):

    return structural_similarity(
        original, modified,
        channel_axis=2, data_range=255
    )