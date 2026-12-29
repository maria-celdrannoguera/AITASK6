import os
import numpy as np
from PIL import Image
import torch

from .hidden_net import HiDDeNWatermarker
from .sequential_net import KeyedWatermarkerNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")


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


class KeyedWatermarker:
    """Wrapper for the keyed sequential model (slots/keys 0, 1, 2).

    API:
        wm.encode(img, msg, key=0) -> watermarked image
        wm.decode(img, key=0)      -> 32 bits (numpy int array / tensor)

    Sequential use: encode(img, msg1, key=0) then encode(result, msg2, key=1);
    decode(result2, key=0) recovers msg1.
    """

    def __init__(self, checkpoint_path=None, device=None, image_size=(256, 256)):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.image_size = tuple(image_size)
        self.model = KeyedWatermarkerNet(
            message_length=32, num_keys=3, amplitude=0.10
        ).to(self.device)

        if checkpoint_path is None:
            candidate = os.path.join(CHECKPOINT_DIR, "keyed_sequential_v1.pth")
            if os.path.exists(candidate):
                checkpoint_path = candidate

        if checkpoint_path and os.path.exists(checkpoint_path):
            state = torch.load(checkpoint_path, map_location=self.device)
            if isinstance(state, dict) and "model_state" in state:
                state = state["model_state"]
            self.model.load_state_dict(state, strict=False)

        self.model.eval()

    def _to_tensor(self, image):
        if isinstance(image, Image.Image):
            pil = image.convert("RGB")
            if pil.size != self.image_size:
                pil = pil.resize(self.image_size)
            arr = np.array(pil, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(self.device), "pil"

        if isinstance(image, np.ndarray):
            arr = image.astype(np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
            if arr.shape[0] != self.image_size[1] or arr.shape[1] != self.image_size[0]:
                import cv2
                arr = cv2.resize(arr, self.image_size, interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0)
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
        arr = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy() * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        if fmt == "numpy":
            return arr
        return Image.fromarray(arr)

    def _msg_tensor(self, message):
        if isinstance(message, torch.Tensor):
            msg_t = message.float().to(self.device)
        else:
            msg_t = torch.tensor(message, dtype=torch.float32, device=self.device)
        if msg_t.dim() == 1:
            msg_t = msg_t.unsqueeze(0)
        return msg_t

    @torch.no_grad()
    def encode(self, image, message, key=0):
        img_t, fmt = self._to_tensor(image)
        msg_t = self._msg_tensor(message)
        out_t = self.model.encode(img_t, msg_t, key=key)
        return self._from_tensor(out_t, fmt)

    @torch.no_grad()
    def decode_logits(self, image, key=0):
        img_t, fmt = self._to_tensor(image)
        logits = self.model.decode_logits(img_t, key=key)
        if fmt == "tensor_batch":
            return logits
        return logits.squeeze(0).detach().cpu().numpy()

    @torch.no_grad()
    def decode(self, image, key=0):
        img_t, fmt = self._to_tensor(image)
        bits_t = self.model.decode(img_t, key=key)
        if fmt == "tensor_batch":
            return bits_t
        return bits_t.squeeze(0).detach().cpu().numpy().astype(int)
