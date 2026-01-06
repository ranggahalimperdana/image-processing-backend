from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import cv2
import numpy as np
import io

# ===== import processing modules =====
from processing.adjustments import brightness_contrast
from processing.histogram import histogram_gray
from processing.threshold import threshold_binary
from processing.grayscale import to_grayscale

from processing.edge.sobel import sobel
from processing.edge.roberts import roberts
from processing.edge.prewitt import prewitt
from processing.edge.laplace import laplace
from processing.edge.frei_chen import frei_chen

# ===== FastAPI init =====
app = FastAPI(title="PCD UAS Backend")

# ===== CORS (penting untuk Vercel frontend) =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # nanti bisa kamu batasi
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== HEALTH CHECK =====
@app.get("/")
def root():
    return {"status": "backend alive"}

# =================================================
# GRAYSCALE
# =================================================
@app.post("/grayscale")
async def grayscale_api(image: UploadFile = File(...)):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    gray = to_grayscale(img)

    _, buffer = cv2.imencode(".png", gray)
    return StreamingResponse(
        io.BytesIO(buffer.tobytes()),
        media_type="image/png"
    )

# =================================================
# BRIGHTNESS & CONTRAST
# =================================================
@app.post("/adjust")
async def adjust_api(
    image: UploadFile = File(...),
    brightness: int = Form(0),
    contrast: int = Form(0)
):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    result = brightness_contrast(img, brightness, contrast)

    _, buffer = cv2.imencode(".png", result)
    return StreamingResponse(
        io.BytesIO(buffer.tobytes()),
        media_type="image/png"
    )

# =================================================
# HISTOGRAM (DATA ONLY)
# =================================================
@app.post("/histogram")
async def histogram_api(image: UploadFile = File(...)):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    hist = histogram_gray(img)
    return {"histogram": hist}

# =================================================
# THRESHOLD
# =================================================
@app.post("/threshold")
async def threshold_api(
    image: UploadFile = File(...),
    value: int = Form(...)
):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_COLOR
    )

    binary = threshold_binary(img, value)

    _, buffer = cv2.imencode(".png", binary)
    return StreamingResponse(
        io.BytesIO(buffer.tobytes()),
        media_type="image/png"
    )

# =================================================
# EDGE DETECTION
# =================================================

@app.post("/edge/sobel")
async def sobel_api(image: UploadFile = File(...)):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    result = sobel(img)

    _, buffer = cv2.imencode(".png", result)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/png")


@app.post("/edge/roberts")
async def roberts_api(image: UploadFile = File(...)):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    result = roberts(img)

    _, buffer = cv2.imencode(".png", result)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/png")


@app.post("/edge/prewitt")
async def prewitt_api(image: UploadFile = File(...)):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    result = prewitt(img)

    _, buffer = cv2.imencode(".png", result)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/png")


@app.post("/edge/laplace")
async def laplace_api(image: UploadFile = File(...)):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    result = laplace(img)

    _, buffer = cv2.imencode(".png", result)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/png")


@app.post("/edge/frei-chen")
async def frei_chen_api(image: UploadFile = File(...)):
    img = cv2.imdecode(
        np.frombuffer(await image.read(), np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    result = frei_chen(img)

    _, buffer = cv2.imencode(".png", result)
    return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type="image/png")
