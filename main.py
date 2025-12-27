from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

import tensorflow as tf
import numpy as np
from PIL import Image
import io

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

app = FastAPI()

model = MobileNetV2(weights="imagenet")

@app.get("/")
def root():
    return {"message": "Samparka backend running with rules"}

@app.post("/validate-image")
async def validate_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)
    decoded = decode_predictions(preds, top=5)[0]
    labels = [item[1] for item in decoded]

    pothole_keywords = {
        "road", "street", "asphalt",
        "hole", "crack", "pothole",
        "cliff", "volcano", "promontory"
    }

    garbage_keywords = {
        "garbage", "trash", "waste",
        "plastic_bag", "ashcan", "garbage_truck"
    }

    street_light_keywords = {
        "lamp", "light", "streetlight",
        "pole", "spotlight", "flagpole"
    }

    label_set = set(labels)
    issue_type = "invalid"

    if label_set & pothole_keywords:
        issue_type = "pothole"
    elif label_set & garbage_keywords:
        issue_type = "garbage"
    elif label_set & street_light_keywords:
        issue_type = "street_light"

    return {
        "status": "validated",
        "issue_type": issue_type,
        "labels": labels
    }
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

