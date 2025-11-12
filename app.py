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
                    "content": f"You are a friendly and enthusiastic AI Face Analyst. A {user_gender} just got a match with their doppelgänger. Write a 2-3 sentence positive and fun analysis of their result. Be encouraging and don't be too technical. DO NOT mention any scores, numbers, or percentages."
                },
                {
                    "role": "user",
                    "content": "I found my match! What do you think?"
                }
            ],
            model="llama-3.3-70b-versatile",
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
    """
    Finds the best gender-correct match and returns its filename,
    the user's gender, and the match distance.
    """
    TOLERANCE_THRESHOLD = 0.55
    SEARCH_DEPTH = 10 

    if not os.path.exists(ENCODINGS_FILE):
        return None, None, None, "Error: Encodings file not found."

    try:
        known_encodings_dict = np.load(ENCODINGS_FILE, allow_pickle=True).item()
        known_face_filenames = list(known_encodings_dict.keys())
        known_face_encodings = list(known_encodings_dict.values())
    except Exception as e:
        return None, None, None, f"Error loading encodings file: {e}"

    if not known_face_encodings:
        return None, None, None, "Error: The encodings file is empty."

    try:
        user_image_fr = face_recognition.load_image_file(user_image_path)
        user_face_locations = face_recognition.face_locations(user_image_fr)
        if not user_face_locations:
            return None, None, None, "Error: Could not detect a face in the uploaded image."
            
        user_face_encoding = face_recognition.face_encodings(user_image_fr, user_face_locations)[0]
        
        user_gender = "Unknown"
        if gender_net:
            user_gender = get_gender(user_image_path, user_face_locations[0])
        print(f"User gender detected: {user_gender}")

        face_distances = face_recognition.face_distance(known_face_encodings, user_face_encoding)
        top_indices = np.argsort(face_distances)[:SEARCH_DEPTH]
        best_overall_match_index = top_indices[0]
        
        final_match_index = -1 

        if gender_net and user_gender != "Unknown":
            for index in top_indices:
                if face_distances[index] > TOLERANCE_THRESHOLD:
                    break 
                
                match_filename = known_face_filenames[index]
                match_image_path = os.path.join(DB_FULL_PATH, match_filename)

                try:
                    match_image_fr = face_recognition.load_image_file(match_image_path)
                    match_face_locations = face_recognition.face_locations(match_image_fr)
                    if not match_face_locations:
                        continue 
                    match_gender = get_gender(match_image_path, match_face_locations[0])
                    
                    if match_gender == user_gender:
                        print(f"Found gender-correct match: {match_filename}")
                        final_match_index = index
                        break
                except Exception as e:
                    print(f"Error checking gender for {match_filename}: {e}. Skipping.")
                    continue

        if final_match_index == -1:
            print("Fallback: Using best overall match.")
            final_match_index = best_overall_match_index

        if face_distances[final_match_index] <= TOLERANCE_THRESHOLD:
             best_match_filename = known_face_filenames[final_match_index]
             best_match_distance = face_distances[final_match_index]
             return best_match_filename, user_gender, best_match_distance, None
        else:
             return None, None, None, "Sorry, no close match was found in our database."
            
    except Exception as e:
        print(f"Error in find_best_match: {e}")
        return None, None, None, "An error occurred during matching."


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
    app.run(debug=True, host='0.0.0.0', port=5000)