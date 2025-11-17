import os
import numpy as np
import face_recognition
import time
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm

DB_FOLDER_PATH = os.path.join('static', 'generic_face_database')
ENCODINGS_FILE = "face_encodings.npy"
def process_image(filename, db_folder_path):
    """
    This is the core function. It finds a face and encodes it.
    It returns a tuple: (filename, encoding).
    """
    try:
        full_path = os.path.join(db_folder_path, filename)
        image = face_recognition.load_image_file(full_path)
        locations = face_recognition.face_locations(image)
        
        if not locations:
            return None 

        first_face_location = locations[0]
        encoding = face_recognition.face_encodings(image, [first_face_location])[0]
        
        return (filename, encoding)

    except Exception as e:
        print(f"\nError processing {filename}: {e}")
        return None

def precompute_encodings():
    """Main function to manage the encoding process."""
    if not os.path.exists(DB_FOLDER_PATH):
        print(f"Error: Database folder '{DB_FOLDER_PATH}' not found.")
        return

    start_time = time.time()
    
    all_image_files = set(f for f in os.listdir(DB_FOLDER_PATH) if f.endswith(('.jpg', '.png', '.jpeg')))
    print(f"Found {len(all_image_files)} images on disk.")
    
    known_encodings_map = {}
    if os.path.exists(ENCODINGS_FILE):
        known_encodings_map = np.load(ENCODINGS_FILE, allow_pickle=True).item()
        
    print(f"Loaded {len(known_encodings_map)} existing encodings.")

    known_files_set = set(known_encodings_map.keys())
    
    files_to_process = list(all_image_files - known_files_set)
    stale_files = known_files_set - all_image_files
    
    if stale_files:
        print(f"Removing {len(stale_files)} stale entries (ghost files)...")
        for f in stale_files:
            known_encodings_map.pop(f, None) 

    if not files_to_process and not stale_files:
        print("Database is already up-to-date.")
        return
        
    if files_to_process:
        print(f"Processing {len(files_to_process)} new images...")
        num_workers = cpu_count()
        print(f"Using {num_workers} worker processes...")
        
        worker_func = partial(process_image, db_folder_path=DB_FOLDER_PATH)

        with Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap_unordered(worker_func, files_to_process), 
                total=len(files_to_process),
                desc="Encoding Faces"
            ))

        for result in results:
            if result:
                filename, encoding = result
                known_encodings_map[filename] = encoding
        
    print(f"Saving {len(known_encodings_map)} total encodings to '{ENCODINGS_FILE}'...")
    np.save(ENCODINGS_FILE, known_encodings_map)
    
    end_time = time.time()
    print(f"Done. Total time: {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support() 
    
    precompute_encodings()