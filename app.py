from flask import Flask, render_template, request
from keras.models import load_model
from PIL import Image
import numpy as np
import io

app = Flask(__name__)

# CIFAR-10 class names
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Load the trained model once when the app starts
model = load_model("best_efficientnetb0.keras")


def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")

        if not uploaded_file or uploaded_file.filename == "":
            error = "Please select an image."
        else:
            try:
                image_bytes = uploaded_file.read()
                processed_image = preprocess_image(image_bytes)

                probabilities = model.predict(
                    processed_image,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(probabilities))

                prediction = CLASS_NAMES[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100

            except Exception:
                error = "Could not process this image. Please try another one."

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)