# MNIST Digit Recognizer Web Application
Charbel ADJOU-MOUMOUNI
This project provides a full-stack web application to recognize handwritten digits (0-9) using a pre-trained Keras model. The backend is built with FastAPI, and the frontend uses plain HTML, CSS, and JavaScript.

## Table of Contents

1.  [Project Structure](#project-structure)
2.  [Requirements](#requirements)
3.  [Installation](#installation)
4.  [Running the Application](#running-the-application)
    *   [Backend](#backend)
    *   [Frontend](#frontend)
5.  [API Endpoints](#api-endpoints)
    *   [Test with cURL](#test-with-curl)
6.  [Image Preprocessing Explained](#image-preprocessing-explained)
7.  [Extra Details Implemented](#extra-details-implemented)

---

## 1. Project Structure

The project is organized into `backend` and `frontend` directories, along with a `model.keras` file.

```
gemini_mnist/
├── backend/
│   └── main.py              # FastAPI application for model inference
├── frontend/
│   ├── index.html           # Main HTML page for the user interface
│   ├── style.css            # CSS for styling the frontend
│   └── script.js            # JavaScript for frontend logic and API interaction
├── model.keras              # Your pre-trained Keras model (replace with your own)
├── create_model.py          # Script to generate a dummy model.keras (for initial setup)
└── requirements.txt         # Python dependencies for the backend
```

---

## 2. Requirements

*   Python 3.9+
*   `pip` (Python package installer)
*   A web browser

---

## 3. Installation

### 3.1. Clone the repository (if applicable)

If you received this project as a ZIP file, extract it. Otherwise, clone the repository:

```bash
git clone <repository-url>
cd gemini_mnist
```

### 3.2. Install Backend Dependencies

Navigate to the project's root directory and install the Python packages:

```bash
py -m pip install -r requirements.txt
```

### 3.3. Provide Your Keras Model

The project expects a Keras model saved as `model.keras` in the root directory (`gemini_mnist/model.keras`).

*   **If you have your own `model.keras`:**
    *   Place it in the root directory of this project, replacing the dummy one if it exists.
*   **If you need to generate a dummy `model.keras` (for testing purposes):**
    *   A `create_model.py` script is provided. You can run it once:
        ```bash
py create_model.py
```
    *   This script will download the MNIST dataset, train a simple CNN for one epoch, and save it as `model.keras`.

---

## 4. Running the Application

### 4.1. Backend

Open your terminal, navigate to the `gemini_mnist` root directory, and start the FastAPI server using Uvicorn:

```bash
uvicorn backend.main:app --reload
```

*   `backend.main:app`: Points to the `app` object in `main.py` inside the `backend` folder.
*   `--reload`: Enables auto-reloading of the server when code changes are detected (useful for development).

You should see output indicating that the server is running, typically at `http://127.0.0.1:8000`.

### 4.2. Frontend

The frontend is a static HTML page. Once the backend server is running:

1.  Open your web browser.
2.  Navigate to the `frontend/index.html` file in your project directory (e.g., by dragging the file into your browser or opening it via `File -> Open File`).

The web application should now be accessible in your browser.

---

## 5. API Endpoints

The backend exposes the following endpoints:

*   `GET /`: Basic welcome message.
*   `POST /predict`: Accepts an image file and returns digit prediction.

### Test with cURL

You can test the `/predict` endpoint using `curl`. First, make sure you have an image file (e.g., `digit.png`) to upload. You can draw one, or find an example online.

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@digit.png;type=image/png"
```

Replace `digit.png` with the path to your image file. For JPEG images, change `type=image/png` to `type=image/jpeg`.

**Example Successful Response:**

```json
{
  "predicted_class": 7,
  "probabilities": [0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.998, 0.0008, 0.0009],
  "preprocessed_image": "data:image/png;base64,iVBORw0KGgoAAAANSUh..."
}
```

---

## 6. Image Preprocessing Explained

The Keras model expects input images to be in a specific format. The `backend/main.py` performs the following crucial preprocessing steps on the uploaded image:

1.  **Convert to Grayscale**:
    *   **Why**: Most MNIST models are trained on single-channel (grayscale) images. Color information is irrelevant and can even confuse the model.
    *   **How**: `PIL.Image.Image.convert("L")` converts the image to 8-bit pixels, black and white.

2.  **Resize to 28x28 Pixels**:
    *   **Why**: The MNIST dataset, and consequently the trained model, uses images of `28x28` pixels. Inputting images of different dimensions would lead to incorrect predictions or errors.
    *   **How**: `PIL.Image.Image.resize((28, 28), Image.Resampling.LANCZOS)` resamples the image to the target `28x28` size. `LANCZOS` is a high-quality filter suitable for downscaling.

3.  **Convert to NumPy Array**:
    *   **Why**: Keras models expect their input data as NumPy arrays.
    *   **How**: `numpy.array(image_object)` converts the PIL `Image` object into a `(28, 28)` NumPy array.

4.  **Reshape for the Model**:
    *   **Why**: Neural networks in Keras often expect a specific input shape, typically `(batch_size, height, width, channels)`. For a single grayscale image, this means `(1, 28, 28, 1)`.
    *   **How**: `image_array.reshape(1, 28, 28, 1)` adds a batch dimension (1 for a single image) and a channel dimension (1 for grayscale).

5.  **Normalize Pixel Values (0-1)**:
    *   **Why**: Pixel values in images range from 0 to 255. Neural networks generally perform better and converge faster when input features are normalized to a smaller, consistent range (like 0 to 1). This prevents larger input values from dominating the learning process.
    *   **How**: `image_array / 255.0` divides every pixel value by 255.0, scaling them to the range `[0.0, 1.0]`.

---

## 7. Extra Details Implemented

*   **Verify Uploaded File Type**: The backend validates if the uploaded file is either `image/jpeg` or `image/png`.
*   **Limit Max File Size**: The backend limits uploaded image files to a maximum of 5MB.
*   **Return Clear Error Messages**: Both the backend and frontend provide descriptive error messages for invalid inputs or processing failures.
*   **Example cURL Requests**: Provided in section 5 for easy API testing.
*   **Return Preprocessed Image**: The backend returns the preprocessed (28x28 grayscale, normalized) image as a base64 encoded PNG. The frontend displays this, allowing users to visualize exactly what the model is inferring from. This is crucial for debugging and understanding model behavior.
*   **Production-Ready & Well-Commented**: The code includes comments explaining key logic, and the structure aims for clarity and maintainability. In a true production environment, `allow_origins=["*"]` in CORS should be narrowed to specific frontend domains, and more robust logging/monitoring would be added.

```

## 8. Deployment

*   **Try deployment using 
	
- Vercel/Netlify : Frontend
- Render/Railway : Backend
