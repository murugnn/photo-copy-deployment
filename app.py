import os
import cv2
import face_recognition
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session, url_for
from groq import Groq
from werkzeug.utils import secure_filename
load_dotenv()
app = Flask(__name__)
app.secret_key = "super_secret_key_123"

UPLOAD_FOLDER = 'uploads'
DB_FOLDER = os.path.join('static', 'generic_face_database')
DB_STATIC_PATH = 'generic_face_database'
ENCODINGS_FILE = "face_encodings.npy"

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

GENDER_MODEL_PATH = os.path.join('models', 'gender_deploy.prototxt')
GENDER_WEIGHTS_PATH = os.path.join('models', 'gender_net.caffemodel')
GENDER_LIST = ['Male', 'Female']

gender_net = None
try:
    gender_net = cv2.dnn.readNet(GENDER_WEIGHTS_PATH, GENDER_MODEL_PATH)
    print("Gender detection Caffe model loaded successfully.")
except Exception as e:
    print(f" WARNING: Could not load Caffe model. Gender detection will be disabled. Error: {e}")

groq_client = None
try:
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    if os.environ.get("GROQ_API_KEY"):
        print("Groq AI client loaded successfully.")
    else:
        print(" WARNING: Groq API key not found in .env file. AI features will be disabled.")
except Exception as e:
    print(f"WARNING: Could not initialize Groq client. AI features disabled. Error: {e}")



def get_ai_analysis(user_gender):
    """Generates a fun, AI-powered message using the Groq API."""
    if not groq_client:
        return "Your secret twin unlocked a new timeline!"
    if user_gender == "Unknown":
        user_gender = "user"

    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": f"You are a playful, upbeat AI face analyst. A {user_gender} just found their doppelgänger—give a fun, positive, 1-sentence reaction with less than 12 words and no numbers."
                },
                {"role": "user", "content": "I found my match! React."}
            ],
            model="llama-3.1-8b-instant",
            temperature=0.7,
            max_tokens=100
        )
        return chat_completion.choices[0].message.content.strip()
    except Exception:
        return "Even the AI is shocked by how good this match is!"

def get_gender(image_data_rgb, face_location):
    """
    Detects the gender from a face in an image.
    Accepts image data (as RGB) instead of a path to fix EXIF bug.
    """
    global gender_net
    if not gender_net:
        return "Unknown"
        
    try:
        image_bgr = cv2.cvtColor(image_data_rgb, cv2.COLOR_RGB2BGR)
        
        (top, right, bottom, left) = face_location
        face = image_bgr[top:bottom, left:right]

        if face.shape[0] == 0 or face.shape[1] == 0:
            print(" ERROR INSIDE get_gender: Invalid face crop (0 size)")
            return "Unknown"
            
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), 
                                     (78.4263377603, 87.7689143744, 114.895847746), 
                                     swapRB=False)
        gender_net.setInput(blob)
        preds = gender_net.forward()
        return GENDER_LIST[preds[0].argmax()]
            
    except Exception as e:
        print(f"ERROR inside get_gender (Caffe): {e}")
        return "Unknown"

def normal_match(distances, known_filenames):
    """Finds the best match (closest distance). No gender cache."""
    candidate_scores = []
    for i, dist in enumerate(distances):
        candidate_scores.append((dist, known_filenames[i]))

    return min(candidate_scores, key=lambda x: x[0])

def cross_gender_match(user_gender, distances, known_filenames):
    """
    Finds the best cross-gender match by sorting ALL candidates by
    distance first, then LIVE-detecting the gender of each one
    until an opposite match is found.
    """
    if user_gender == "Unknown":
        return None

    print("LOGIC: Starting slow cross-gender match (no cache)...")
    want_gender = "Female" if user_gender == "Male" else "Male"

    all_candidates = []
    for i, dist in enumerate(distances):
        all_candidates.append((dist, known_filenames[i]))
    
    all_candidates.sort(key=lambda x: x[0]) 

    for dist, filename in all_candidates:
        try:
            db_image_path = os.path.join(DB_FOLDER, filename)
            
            image_rgb = face_recognition.load_image_file(db_image_path)

            faces = face_recognition.face_locations(image_rgb)
            if not faces:
                continue 

            db_face_location = faces[0]
            
            db_gender = get_gender(image_rgb, db_face_location)

            if db_gender == want_gender:
                print(f"LOGIC: Found match: {filename} (Gender: {db_gender})")
                return (dist, filename)
        
        except Exception as e:
            print(f"Error checking gender for {filename}: {e}")
            continue 

    print("LOGIC: No opposite gender matches found after checking.")
    return None

def find_best_match(user_image_path):
    """
    Main orchestrator to load data and find the best doppelgänger.
    """
    
    print("\n--- NEW MATCH REQUEST ---")
    print(f"Checking session flag. 'secret_mode' is: {session.get('secret_mode')}")

    if not os.path.exists(ENCODINGS_FILE):
        return None, None, None, "Database files are missing. Please run the encoding script."

    encodings_data = np.load(ENCODINGS_FILE, allow_pickle=True).item()
    known_filenames = list(encodings_data.keys())
    known_encodings = list(encodings_data.values())

    try:
        image_rgb = face_recognition.load_image_file(user_image_path)
    except Exception as e:
        print(f"Failed to load user image: {e}")
        return None, None, None, "Could not read the uploaded image."
   

    faces = face_recognition.face_locations(image_rgb)
    if not faces:
        return None, None, None, "No face was detected in the uploaded image."

    user_face_location = faces[0]
    user_encoding = face_recognition.face_encodings(image_rgb, [user_face_location])[0]
    
    user_gender = get_gender(image_rgb, user_face_location) 
 
    
    print(f"DEBUG: Detected user gender as: {user_gender}")
    
    distances = face_recognition.face_distance(known_encodings, user_encoding)

    if session.get("secret_mode", False):
        print("LOGIC: 'secret_mode' is TRUE. Attempting cross-gender match.")
        if user_gender == "Unknown":
            print("LOGIC: User gender is 'Unknown'. Cannot perform cross-match.")
            return None, None, None, "Could not determine your gender to find an opposite match."
        
        result = cross_gender_match(user_gender, distances, known_filenames) 
        
        if result:
            print("LOGIC: Cross-gender match found.")
            dist, filename = result
            return filename, user_gender, dist, None
        else:
            print("LOGIC: Cross-gender match FAILED. No matches found.")
            return None, None, None, "No cross-gender matches were found in the database."

    else:
        print("LOGIC: 'secret_mode' is FALSE or None. Running normal match.")
        dist, filename = normal_match(distances, known_filenames)
        return filename, user_gender, dist, None



@app.route('/')
def home():
    """Renders the main homepage and clears any previous session modes."""
    session.pop("secret_mode", None) 
    return render_template("index.html")

@app.route('/find-match', methods=['POST'])
def find_match_endpoint():
    """Handles the file upload and returns the match result as JSON."""
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400

    file = request.files['file']
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    is_secret = request.form.get('secret_mode') == 'true'

    if is_secret:
        session["secret_mode"] = True
        print(" SERVER: Secret mode TRUE. Session flag set.")
    else:
        session.pop("secret_mode", None)
        print(" SERVER: Secret mode FALSE. Session flag cleared.")

    matched_filename, gender, distance, error = find_best_match(path)

    os.remove(path) 

    if error:
        return jsonify({"success": False, "error": error}), 200

    img_url = url_for('static', filename=f"{DB_STATIC_PATH}/{matched_filename}", _external=True)
    roast = get_ai_analysis(gender)

    return jsonify({
        "success": True,
        "matched_image_url": img_url,
        "match_score": distance,
        "roast_message": roast
    })


if __name__ == "__main__":
    app.run(debug=True)