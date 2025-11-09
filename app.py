import os
import numpy as np
import face_recognition
from flask import Flask, request, jsonify, url_for, render_template
from werkzeug.utils import secure_filename
from groq import Groq
from dotenv import load_dotenv

load_dotenv() 

app = Flask(__name__)

# --- CONFIGURATION ---
UPLOAD_FOLDER = 'uploads'
ENCODINGS_FILE = "face_encodings.npy"
# --- 1. ADD THIS LINE ---
# This is the path *relative to the 'static' folder*
DB_STATIC_PATH = 'generic_face_database' 
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- GROQ AI CLIENT INITIALIZATION ---
try:
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY environment variable not found. Roasting feature will be disabled.")
        groq_client = None
    else:
        print("Groq client initialized successfully.")
except Exception as e:
    groq_client = None
    print(f"Could not initialize Groq client: {e}. Roasting feature will be disabled.")


# CHANGE THIS:
# def get_ai_roast(actor_info):
# TO THIS:
def get_ai_roast():
    """
    Generates a witty, generic roast using the Groq API and Llama3.
    """
    if not groq_client:
        return "The AI is on a coffee break. But let's be real, it probably thinks your face broke its algorithm."

    try:
        # --- REPLACE THE 'messages' LIST WITH THIS ---
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a witty, sarcastic AI assistant named PhotoCOPY. Your job is to generate a short, funny, one or two-sentence roast for a user who just used your app to find their anonymous celebrity lookalike. The roast must be generic, light-hearted, and in a clever 'Kerala style' (like a backhanded compliment from a relative). Do not mention any specific names or numbers."
                },
                {
                    "role": "user",
                    "content": "I just found my match. Now roast me."
                }
            ],
            model="llama-3.1-8b-instant",
            temperature=0.8,
            max_tokens=100,
        )
        roast = chat_completion.choices[0].message.content
        return roast.strip()
    except Exception as e:
        print(f"Error calling Groq API: {e}")
        return "The AI tried to think of a roast, but seeing your face caused a short circuit. Congrats?"

def find_best_match(user_image_path):
    """
    Finds the best matching face from the known encodings.
    """
    if not os.path.exists(ENCODINGS_FILE):
        return None, "Error: Encodings file not found. Please run create_db.py."

    try:
        known_encodings_dict = np.load(ENCODINGS_FILE, allow_pickle=True).item()
        # --- 2. RENAME VARIABLE for clarity (was known_face_paths) ---
        known_face_filenames = list(known_encodings_dict.keys())
        known_face_encodings = list(known_encodings_dict.values())
    except Exception as e:
        return None, f"Error loading encodings file: {e}"

    if not known_face_encodings:
        return None, "Error: The encodings file is empty."

    user_image = face_recognition.load_image_file(user_image_path)
    user_face_locations = face_recognition.face_locations(user_image)
    if not user_face_locations:
        return None, "Error: Could not detect a face in the uploaded image."
        
    user_face_encoding = face_recognition.face_encodings(user_image, user_face_locations)[0]
    
    face_distances = face_recognition.face_distance(known_face_encodings, user_face_encoding)
    best_match_index = np.argmin(face_distances)
    # Get the filename (e.g., 'face_1.jpg')
    best_match_filename = known_face_filenames[best_match_index]
    
    return best_match_filename, None # Return the filename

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

        # --- 3. THIS SECTION IS NOW FIXED ---
        # The function now returns just the filename (e.g., 'face_1.jpg')
        matched_filename, error = find_best_match(user_image_path)
        
        os.remove(user_image_path)

        if error:
            return jsonify({'success': False, 'error': error}), 500

        # We build the URL path from the DB subfolder and the filename
        # This becomes 'generic_face_database/face_1.jpg'
        url_path = os.path.join(DB_STATIC_PATH, matched_filename)
        
        # Ensure it uses forward slashes for the URL (important for Windows)
        url_path = url_path.replace(os.sep, '/') 

        matched_image_url = url_for('static', filename=url_path, _external=True)
        
        # This part now works perfectly
        actor_name = f"Doppelgänger #{matched_filename.split('.')[0].split('_')[-1]}"

        roast_message = get_ai_roast()

        return jsonify({
            'success': True,
            'matched_image_url': matched_image_url,
            'roast_message': roast_message,
            'actor_name': actor_name
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)