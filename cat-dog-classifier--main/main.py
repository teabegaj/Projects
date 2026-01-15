from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI()

# Load the trained model
model = tf.keras.models.load_model("animal_classifier.h5")

def process_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    

    img = img.convert("RGB") 
    
    img = img.resize((32, 32)) 
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    processed_img = process_image(contents)

    
    prediction = model.predict(processed_img)[0][0]
    label = "dog" if prediction > 0.5 else "cat"
    confidence = float(prediction if label == "dog" else 1 - prediction)
    
    return {
        "prediction": label,
        "confidence": round(confidence, 4)
    }

@app.get("/metrics")
async def get_metrics():
    
    return {"accuracy": 0.82, "status": "active"}