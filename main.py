from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# -----------------------------
# BASIC FLASK APP SETUP
# -----------------------------
app = Flask(__name__, template_folder='templates')

# -----------------------------
# LOAD THE TRAINED MODEL
# -----------------------------
# CHANGE THIS PATH IF YOUR MODEL IS INSIDE A FOLDER
MODEL_PATH = 'models/model.h5'
model = load_model(MODEL_PATH)

# CLASS LABELS (ORDER MATTERS)
class_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']

# -----------------------------
# UPLOADS FOLDER
# -----------------------------
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_tumor(image_path):
    IMAGE_SIZE = 224   # MATCHES YOUR MODEL

    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # shape: (1,224,224,3)

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions)

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor Detected", confidence_score

    return f"Tumor: {class_labels[predicted_class_index]}", confidence_score



# -----------------------------
# MAIN ROUTE (UPLOAD + RESULT)
# -----------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)

            result, confidence = predict_tumor(file_path)

            return render_template(
                'index.html',
                result=result,
                confidence=f"{confidence*100:.2f}%",
                file_path='/uploads/' + file.filename
            )

    return render_template('index.html', result=None)


# -----------------------------
# SERVE UPLOADED IMAGES
# -----------------------------
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# -----------------------------
# RUN THE APP
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True)