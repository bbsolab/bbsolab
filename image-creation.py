
from diffusers import StableDiffusionPipeline
import torch

# 1. Define model ID and target device (CUDA for Nvidia GPU, otherwise "cpu")

model_id = "runwayml/stable-diffusion-v1-5"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading model onto {device}...")

# 2. Load the pre-trained text-to-image pipeline
# torch_dtype=torch.float16 reduces memory usage on compatible GPUs

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)
pipe = pipe.to(device)

# 3. Define your prompt

prompt = "A cinematic shot of a futuristic neon city in the rain, cyberpunk style, highly detailed"
print("Generating image...")

# 4. Execute pipeline to create the image

output = pipe(prompt=prompt)
image = output.images[0]

# 5. Save image to disk

image.save("cyberpunk_city.png")
print("Image saved successfully as 'cyberpunk_city.png'!")