import os
import pickle
import joblib
import numpy as np
import pandas as pd
import requests
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from flask_cors import CORS
from dotenv import load_dotenv

# -------------------- Load environment --------------------
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("❌ Missing API key! Add OPENROUTER_API_KEY in .env")

# -------------------- Flask App --------------------
app = Flask(__name__)
CORS(app)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# -------------------- Plant Disease Model --------------------
MODEL_PATH = "model/plant_disease_model.h5"
LABELS_PATH = "model/labels.pkl"
model = tf.keras.models.load_model(MODEL_PATH)

with open(LABELS_PATH, "rb") as f:
    label_dict = pickle.load(f)
    labels = {v: k for k, v in label_dict.items()}  # reverse mapping

# -------------------- Disease Info Dictionary --------------------
disease_info = {
    "Pepper__bell___Bacterial_spot": {
        "description": "Bacterial spot affects leaves, stems, and fruits of pepper plants, causing dark lesions.",
        "treatment": "Remove infected leaves and spray copper-based bactericides."
    },
    "Pepper__bell___healthy": {
        "description": "Plant is healthy",
        "treatment": "No treatment required."
    },
    "Potato___Early_blight": {
        "description": "Early blight causes dark brown spots with concentric rings on potato leaves.",
        "treatment": "Use fungicides and practice crop rotation."
    },
    "Potato___healthy": {
        "description": "Plant is healthy",
        "treatment": "No treatment required."
    },
    "Potato___Late_blight": {
        "description": "Late blight results in dark lesions on leaves and tubers, rapidly spreading under wet conditions.",
        "treatment": "Use resistant varieties and fungicides."
    },
    "Tomato_Bacterial_spot": {
        "description": "Bacterial spot causes small, dark, water-soaked spots on leaves and fruit.",
        "treatment": "Remove infected leaves and spray copper-based bactericides."
    },
    "Tomato_Early_blight": {
        "description": "Early blight causes concentric brown spots on tomato leaves.",
        "treatment": "Use fungicides and practice crop rotation."
    },
    "Tomato_healthy": {
        "description": "Plant is healthy",
        "treatment": "No treatment required."
    },
    "Tomato_Late_blight": {
        "description": "Late blight causes brown lesions on leaves and fruits, favored by cool wet weather.",
        "treatment": "Use fungicides and resistant varieties."
    },
    "Tomato_Leaf_Mold": {
        "description": "Leaf mold produces yellow spots on leaves and grayish mold underneath.",
        "treatment": "Improve ventilation and apply fungicides."
    },
    "Tomato_Septoria_leaf_spot": {
        "description": "Septoria leaf spot shows small circular spots with dark borders on leaves.",
        "treatment": "Remove infected leaves and apply fungicides."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "description": "Spider mites cause yellow speckles on leaves and webbing on plants.",
        "treatment": "Spray insecticidal soap or neem oil."
    },
    "Tomato__Target_Spot": {
        "description": "Target spot causes dark circular lesions on leaves and fruits.",
        "treatment": "Remove infected leaves and apply fungicides."
    },
    "Tomato__Tomato_mosaic_virus": {
        "description": "Tomato mosaic virus causes mottled leaves and stunted growth.",
        "treatment": "Remove infected plants and control insect vectors."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": "TYLCV causes yellowing and curling of leaves, reducing yield.",
        "treatment": "Use resistant varieties and control whitefly vectors."
    }
}

def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array)
    idx = np.argmax(preds)
    return labels[idx], np.max(preds)

# -------------------- Crop Recommendation Model --------------------
crop_model = joblib.load("model/crop_model_temp_hum_scenario.pkl")
crop_encoder = joblib.load("model/crop_label_encoder.pkl")
scenario_encoder = joblib.load("model/scenario_encoder.pkl")

# -------------------- Rule-Based Chatbot --------------------
RULES = {
    "yellow leaves": "🟡 Yellow leaves often mean nitrogen deficiency. Add compost or a nitrogen-rich fertilizer.",
    "brown spots": "🍂 Brown spots usually indicate fungal infection. Remove affected leaves and spray neem oil.",
    "pests": "🐛 For pest control, use neem oil spray weekly or introduce ladybugs as natural predators.",
    "fertilizer": "🌱 Use a balanced NPK fertilizer depending on crop stage.",
    "watering": "💧 Water early morning or late evening. Avoid overwatering to prevent root rot.",
    "powdery mildew": "⚪ White powder on leaves = Powdery Mildew. Use baking soda spray or neem oil.",
    "soil health": "🌍 Improve soil health with crop rotation, compost, and organic matter.",
    "irrigation": "🚰 Use drip irrigation for water efficiency, especially in dry areas.",
    "climate change": "🌦️ Climate change affects crop yield. Choose climate-resilient varieties and adjust sowing times.",
    "seed treatment": "🌾 Treat seeds with bio-fertilizers or fungicides before sowing to protect against diseases.",
}

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HEADERS = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}

# -------------------- Routes --------------------

# Login page
@app.route('/')
def login():
    return render_template("login.html")

@app.route('/agro_ui', methods=['GET', 'POST'])
def agro_ui():
    if request.method == 'POST':
        # Here you can process login info (email/password) if you want
        # For now, just redirect/render the page
        return render_template("agro_ui.html")
    return render_template("agro_ui.html")


# Plant disease detection
@app.route('/detect', methods=["GET", "POST"])
def detector():
    if request.method == "POST":
        if "file" not in request.files:
            return "No file uploaded", 400
        file = request.files["file"]
        if file.filename == "":
            return "No file selected", 400

        filename = secure_filename(file.filename)
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(path)

        disease, confidence = predict_disease(path)
        info = disease_info.get(disease, {"description":"N/A","treatment":"N/A"})

        # Relative path for template (relative to 'static/')
        relative_path = f"uploads/{filename}"

        return render_template(
            "detector.html",
            prediction=f"{disease} ({confidence*100:.2f}%)",
            description=info["description"],
            treatment=info["treatment"],
            image_path=relative_path  # pass relative path
        )

    return render_template("detector.html")

# Crop recommendation
@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    if request.method == 'POST':
        features = request.json.get('features', {})
        try:
            features['scenario'] = scenario_encoder.transform([features['scenario']])[0]
        except ValueError:
            return jsonify({'error':'Invalid scenario'}), 400

        df = pd.DataFrame([features])
        try:
            probs = crop_model.predict_proba(df)[0]
        except AttributeError:
            return jsonify({'error':'Model does not support probability prediction'}), 500

        top_idx = np.argsort(probs)[-3:][::-1]
        top_crops = crop_encoder.inverse_transform(top_idx)
        top_probs = probs[top_idx]

        recommendations = [{"crop": c, "probability": float(p)} for c, p in zip(top_crops, top_probs)]
        return jsonify({'recommended_crops': recommendations})

    return render_template('recommend.html')

# Chatbot page
@app.route("/bot")
def bot():
    welcome_message = "🌿 Hi! I’m your Plant Doctor. Ask me about crop care, diseases, or best practices 🌱"
    return render_template("bot.html", welcome_message=welcome_message)

# Chatbot API
@app.route('/chat', methods=["POST"])
def chat():
    user_msg = request.json.get("message", "").lower().strip()

    # Rule-based responses first
    for keyword, answer in RULES.items():
        if keyword in user_msg:
            return jsonify({"reply": answer})

    # Fallback AI response
    payload = {
        "model": "mistralai/mistral-7b-instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful farm assistant."},
            {"role": "user", "content": user_msg}
        ]
    }

    try:
        r = requests.post(OPENROUTER_URL, headers=HEADERS, json=payload, timeout=10)
        r.raise_for_status()
        data = r.json()
        reply = data["choices"][0]["message"]["content"]
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"reply": f"⚠️ AI Chatbot error: {str(e)}"}), 500

# -------------------- Run Flask --------------------
if __name__ == "__main__":
    app.run(debug=True)
