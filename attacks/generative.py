import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

# Load model
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

pipe.enable_model_cpu_offload()

images = ["test", "city", "animal", "person", "object"]
strengths = [0.1, 0.3, 0.5, 0.7]

for name in images:

    image = Image.open("data/" + name + ".png").convert("RGB")
    image = image.resize((256, 256))

    for strength in strengths:

        result = pipe(
            prompt="",
            image=image.resize((512, 512)),
            strength=strength,
            guidance_scale=1.0,
            num_inference_steps=50,
            generator=torch.Generator("cuda").manual_seed(42)
        ).images[0]

        result = result.resize((256, 256))

        result.save("data/" + name + "_attack_" + str(strength) + ".png")

        print(name, "Attack completed:", strength)