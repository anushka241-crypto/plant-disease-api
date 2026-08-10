from fastapi import FastAPI, File, UploadFile
from PIL import Image
import tensorflow as tf
import numpy as np
import json
import io

app = FastAPI(title="Plant Disease Detective API")

# Load trained model
model = tf.keras.models.load_model("plant_disease_model.keras")

# Load disease names
with open("class_names.json", "r") as f:
    class_names = json.load(f)


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "Plant Disease Detective API is running 🌱"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_data = await file.read()

    image = Image.open(
        io.BytesIO(image_data)
    ).convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(image)
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = int(np.argmax(prediction[0]))
    confidence = float(prediction[0][predicted_index])

    return {
        "disease": class_names[predicted_index],
        "confidence": round(confidence * 100, 2)
    }
