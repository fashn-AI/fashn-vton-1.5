from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse
from fashn_vton import TryOnPipeline
from PIL import Image
import io
import os

app = FastAPI()

# Initialize pipeline once at startup
pipeline = TryOnPipeline(weights_dir=os.getenv("WEIGHTS_DIR", "./weights"))

@app.post("/inference")
async def inference(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
    category: str = Form("tops"),
    garment_photo_type: str = Form("model"),
    num_samples: int = Form(1),
    num_timesteps: int = Form(30),
    guidance_scale: float = Form(7.5),
    seed: int = Form(42),
    segmentation_free: bool = Form(True),
):
    person = Image.open(io.BytesIO(await person_image.read())).convert("RGB")
    garment = Image.open(io.BytesIO(await garment_image.read())).convert("RGB")
    result = pipeline(
        person_image=person,
        garment_image=garment,
        category=category,
        garment_photo_type=garment_photo_type,
        num_samples=num_samples,
        num_timesteps=num_timesteps,
        guidance_scale=guidance_scale,
        seed=seed,
        segmentation_free=segmentation_free,
    )
    # Return the first image as PNG
    img_bytes = io.BytesIO()
    result.images[0].save(img_bytes, format="PNG")
    img_bytes.seek(0)
    return StreamingResponse(img_bytes, media_type="image/png")

@app.get("/healthz")
def healthz():
    return JSONResponse({"status": "ok"})
