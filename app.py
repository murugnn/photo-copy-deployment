import os
import numpy as np
import face_recognition
import cv2  # Import OpenCV
from flask import Flask, request, jsonify, url_for, render_template
from werkzeug.utils import secure_filename
from groq import Groq
from dotenv import load_dotenv

load_dotenv() 

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
ENCODINGS_FILE = "face_encodings.npy"
DB_FULL_PATH = os.path.join('static', 'generic_face_database') 
DB_STATIC_PATH = 'generic_face_database' 

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

GENDER_MODEL_PATH = os.path.join('models', 'gender_deploy.prototxt')
GENDER_WEIGHTS_PATH = os.path.join('models', 'gender_net.caffemodel')

try:
    gender_net = cv2.dnn.readNet(GENDER_WEIGHTS_PATH, GENDER_MODEL_PATH)
    print("Lightweight OpenCV gender detector loaded successfully.")
    GENDER_LIST = ['Male', 'Female']
except Exception as e:
    print(f"Warning: Could not load OpenCV gender model. Gender check will be skipped. Error: {e}")
    gender_net = None

try:
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY environment variable not found. AI feature will be disabled.")
        groq_client = None
    else:
        print("Groq client initialized successfully.")
except Exception as e:
    groq_client = None
    print(f"Could not initialize Groq client: {e}. AI feature will be disabled.")


def get_ai_analysis(user_gender):
    """
    Generates a fun, positive analysis of the match.
    """
    if not groq_client:
        return "Your match is so good, it broke our AI analyst! (But seriously, the AI is on a coffee break)."

    if user_gender == "Unknown":
        user_gender = "user" 

    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": f"You are a playful, upbeat AI face analyst. A {user_gender} just found their doppelgänger—give a fun, positive 2–3 sentence reaction without using numbers or scores."

                },
                {
                    "role": "user",
                    "content": "I found my match! What do you think?"
                }
            ],
            model="llama-3.1-8b-instant",
            temperature=0.7,
            max_tokens=150,
        )
        analysis = chat_completion.choices[0].message.content
        return analysis.strip()
    except Exception as e:
        print(f"Error calling Groq API: {e}")
        return "Our AI analyst is speechless... that's a great match!"


def get_gender(image_path, face_location):
    if not gender_net:
        return "Unknown"
    try:
        image = cv2.imread(image_path)
        (top, right, bottom, left) = face_location
        face = image[top:bottom, left:right]
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746), swapRB=False)
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()
        gender = GENDER_LIST[gender_preds[0].argmax()]
        return gender
    except Exception as e:
        print(f"Error during gender detection: {e}")
        return "Unknown"

def find_best_match(user_image_path):
    if not os.path.exists(ENCODINGS_FILE):
        return None, None, None, "Face encodings file not found."

    # ------- Load database encodings -------
    try:
        known_map = np.load(ENCODINGS_FILE, allow_pickle=True).item()
    except Exception as e:
        return None, None, None, f"Error loading encoding file: {e}"

    if not known_map:
        return None, None, None, "Database is empty."

    known_filenames = list(known_map.keys())
    known_encodings = list(known_map.values())

    # ------- Load user image -------
    image = face_recognition.load_image_file(user_image_path)
    face_locations = face_recognition.face_locations(image)
    if not face_locations:
        return None, None, None, "Could not detect a face in your photo."

    user_encoding = face_recognition.face_encodings(image, face_locations)[0]

    # Correct gender function
    user_gender = get_gender(user_image_path, face_locations[0])

    # ------- Compute distances -------
    distances = face_recognition.face_distance(known_encodings, user_encoding)

    # ------- Take Top-N close matches -------
    N = 5
    sorted_indices = np.argsort(distances)[:N]

    candidate_scores = []

    for idx in sorted_indices:
        filename = known_filenames[idx]
        dist = float(distances[idx])

        # Gender from filename (optional)
        lower = filename.lower()
        db_gender = "Unknown"
        if "male" in lower:
            db_gender = "Male"
        elif "female" in lower:
            db_gender = "Female"

        # Gender mismatch penalty
        penalty = 0.0
        if user_gender != "Unknown" and db_gender != "Unknown" and user_gender != db_gender:
            penalty = 0.15

        score = dist + penalty
        candidate_scores.append((score, dist, filename, db_gender))

    # ------- Choose best candidate -------
    best_score, best_distance, best_file, best_gender = min(candidate_scores, key=lambda x: x[0])

    # Hard acceptance threshold
    HARD_THRESHOLD = 0.60
    if best_distance > HARD_THRESHOLD:
        return None, None, None, "No strong match found."

    # Prefer db gender if available
    final_gender = user_gender
    if best_gender != "Unknown":
        final_gender = best_gender

    return best_file, final_gender, best_distance, None


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/find-match', methods=['POST'])
def find_match_endpoint():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400

    if file:
        filename = secure_filename(file.filename)
        user_image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(user_image_path)

        matched_filename, user_gender, match_distance, error = find_best_match(user_image_path)
        
        os.remove(user_image_path) 

        if error:
            return jsonify({
                'success': False, 
                'error': error,
                'roast_message': error
            }), 200 
            
        url_path = os.path.join(DB_STATIC_PATH, matched_filename)
        url_path = url_path.replace(os.sep, '/') 
        matched_image_url = url_for('static', filename=url_path, _external=True)
        
        actor_name = f"Doppelgänger #{matched_filename.split('.')[0].split('_')[-1]}"
        
        ai_message = get_ai_analysis(user_gender)

        return jsonify({
            'success': True,
            'matched_image_url': matched_image_url,
            'roast_message': ai_message,
            'actor_name': actor_name,
            'match_score': match_distance 
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=3000)