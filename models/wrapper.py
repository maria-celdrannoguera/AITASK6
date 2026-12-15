import os
import numpy as np
from PIL import Image
import torch

from .hidden_net import HiDDeNWatermarker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")


class NeuralWatermarker:
    def __init__(self, checkpoint_path=None, device=None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = HiDDeNWatermarker(message_length=32, hidden_channels=64).to(self.device)

        if checkpoint_path is None:
            for candidate in [
                "hidden_sequential_v3.pth",
                "hidden_robust_v2.pth",
                "hidden_clean_v1.pth",
            ]:
                full_path = os.path.join(CHECKPOINT_DIR, candidate)
                if os.path.exists(full_path):
                    checkpoint_path = full_path
                    break

        if checkpoint_path and os.path.exists(checkpoint_path):
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.eval()

    def _to_tensor(self, image):
        if isinstance(image, Image.Image):
            arr = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(self.device), "pil"

        if isinstance(image, np.ndarray):
            arr = image.astype(np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(self.device), "numpy"

        if isinstance(image, torch.Tensor):
            single = image.dim() == 3
            tensor = image.unsqueeze(0) if single else image
            return tensor.to(self.device), ("tensor_single" if single else "tensor_batch")

        raise TypeError(f"Image format not supported: {type(image)}")

    def _from_tensor(self, tensor, fmt):
        if fmt == "tensor_batch":
            return tensor
        if fmt == "tensor_single":
            return tensor.squeeze(0)

        arr = (tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy() * 255.0)
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        if fmt == "numpy":
            return arr
        return Image.fromarray(arr)

    @torch.no_grad()
    def encode(self, image, message):
        img_t, fmt = self._to_tensor(image)
        if not isinstance(message, torch.Tensor):
            msg_t = torch.tensor(message, dtype=torch.float32, device=self.device)
        else:
            msg_t = message.float().to(self.device)

        if msg_t.dim() == 1:
            msg_t = msg_t.unsqueeze(0)

        out_t = self.model.encode(img_t, msg_t)
        return self._from_tensor(out_t, fmt)

    @torch.no_grad()
    def decode(self, image):
        img_t, fmt = self._to_tensor(image)
        bits_t = self.model.decode(img_t)
        if fmt == "tensor_batch":
            return bits_t
        return bits_t.squeeze(0).detach().cpu().numpy().astype(int)
