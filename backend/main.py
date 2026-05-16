from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import base64

# Initialize FastAPI app
app = FastAPI(
    title="MNIST Digit Recognition API",
    description="API for predicting handwritten digits using a pre-trained Keras model.",
    version="1.0.0"
)

# Configure CORS to allow requests from the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this to specific origins in a production environment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the Keras model
model = None
try:
    model = tf.keras.models.load_model("model.keras")
    print("Model 'model.keras' loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    # Exit or raise an exception if the model cannot be loaded, as the app is useless without it
    raise RuntimeError("Failed to load model. Ensure 'model.keras' is in the root directory.")

@app.get("/")
async def root():
    return {"message": "Welcome to the MNIST Digit Recognition API. Use the /predict endpoint."}

@app.post("/predict")
async def predict_digit(file: UploadFile = File(...)):
    """
    Predicts the digit in an uploaded image.

    - **file**: An image file (PNG or JPEG) to predict.
    - Returns the predicted digit, prediction probabilities, and optionally the preprocessed image.
    """
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded. Server internal error.")

    # 1. Verify file type
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400, detail="Invalid file type. Only JPG and PNG images are supported."
        )

    # 2. Limit max file size (e.g., 5 MB)
    MAX_FILE_SIZE_MB = 5
    MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
    file_content = await file.read()
    if len(file_content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400, detail=f"File size exceeds {MAX_FILE_SIZE_MB}MB limit."
        )

    try:
        # Open the image using Pillow
        image = Image.open(io.BytesIO(file_content))

        # 3. Preprocessing steps (explained in detail below)
        # Convert to grayscale
        image = image.convert("L")

        # Resize to 28x28
        image = image.resize((28, 28), Image.Resampling.LANCZOS)

        # Convert to numpy array
        image_array = np.array(image)

        # Reshape for the model: (height, width) -> (1, height, width, 1)
        # Add batch dimension and channel dimension
        # MNIST images are 28x28 with 1 channel (grayscale)
        image_array = image_array.reshape(1, 28, 28, 1)

        # Normalize 0-1
        # Pixel values range from 0 to 255. Normalize to 0-1 range for the model.
        image_array = image_array / 255.0

        # Optional: Get preprocessed image as base64 for frontend display
        preprocessed_image_pil = Image.fromarray((image_array[0, :, :, 0] * 255).astype(np.uint8))
        buffered = io.BytesIO()
        preprocessed_image_pil.save(buffered, format="PNG")
        preprocessed_image_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # 4. Predict the digit
        predictions = model.predict(image_array)
        predicted_class = np.argmax(predictions[0])
        probabilities = predictions[0].tolist() # Convert numpy array to list for JSON response

        return JSONResponse(
            status_code=200,
            content={
                "predicted_class": int(predicted_class),
                "probabilities": probabilities,
                "preprocessed_image": f"data:image/png;base64,{preprocessed_image_base64}"
            },
        )

    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {e}")

# Preprocessing Explanation (for documentation/comments)
"""
Detailed Preprocessing Steps:

1.  **Convert to Grayscale**: The MNIST model expects single-channel (grayscale) images.
    -   `image.convert("L")`: Converts the image to 8-bit pixels, black and white (grayscale).

2.  **Resize to 28x28**: MNIST images are 28x28 pixels.
    -   `image.resize((28, 28), Image.Resampling.LANCZOS)`: Resizes the image to the target dimensions. `LANCZOS` is a high-quality downsampling filter.

3.  **Convert to NumPy Array**: Keras models expect input in NumPy array format.
    -   `np.array(image)`: Converts the PIL Image object into a NumPy array. At this point, it's a `(28, 28)` array.

4.  **Reshape for the Model**: Keras models often expect input in the format `(batch_size, height, width, channels)`.
    -   `image_array.reshape(1, 28, 28, 1)`:
        -   `1`: Represents a single image in the batch.
        -   `28, 28`: Height and width of the image.
        -   `1`: Represents the single color channel (grayscale).

5.  **Normalize Pixel Values (0-1)**: Neural networks perform better when input features are scaled. MNIST pixel values range from 0 to 255.
    -   `image_array / 255.0`: Divides every pixel value by 255.0, scaling them to the range [0.0, 1.0].
"""
