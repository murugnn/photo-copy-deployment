import face_recognition
import os
import numpy as np
import time
import json
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from functools import partial

DB_FOLDER_PATH = os.path.join('static', 'generic_face_database')
ENCODINGS_FILE = "face_encodings.npy"

def process_image(filename, db_folder_path):
    try:
        full_path = os.path.join(db_folder_path, filename)
        image = face_recognition.load_image_file(full_path)
        encodings = face_recognition.face_encodings(image)
        
        if encodings:
            return (filename, encodings[0])
    except Exception as e:
        print(f"\nError processing {filename}: {e}")
        return None
    return None

def precompute_encodings():
    if not os.path.exists(DB_FOLDER_PATH):
        print(f"Error: Database folder '{DB_FOLDER_PATH}' not found.")
        return

    start_time = time.time()
    
    print("Scanning for all images in database...")
    try:
        all_image_files = set(
            f for f in os.listdir(DB_FOLDER_PATH) 
            if f.endswith(('.jpg', '.png', '.jpeg'))
        )
    except Exception as e:
        print(f"Error scanning database folder: {e}")
        return
        
    total_disk_images = len(all_image_files)
    if total_disk_images == 0:
        print("Database folder is empty.")
        return
    print(f"Found {total_disk_images} images on disk.")

    known_encodings_map = {}
    if os.path.exists(ENCODINGS_FILE):
        print("Loading existing encodings to check for updates...")
        try:
            known_encodings_map = np.load(ENCODINGS_FILE, allow_pickle=True).item()
            print(f"Loaded {len(known_encodings_map)} existing encodings.")
        except Exception as e:
            print(f"Error loading {ENCODINGS_FILE}, will rebuild all: {e}")
            known_encodings_map = {}

    known_files_set = set(known_encodings_map.keys())
    
    files_to_process = list(all_image_files - known_files_set)
    stale_files = known_files_set - all_image_files
    
    if stale_files:
        print(f"Removing {len(stale_files)} stale entries...")
        for f in stale_files:
            known_encodings_map.pop(f)
            
    if not files_to_process and not stale_files:
        print("Database is already up-to-date. Nothing to do.")
        print(f"Total encodings: {len(known_encodings_map)}")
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
                desc="Encoding faces"
            ))

        new_encodings_count = 0
        for result in results:
            if result:
                filename, encoding = result
                known_encodings_map[filename] = encoding
                new_encodings_count += 1
        
        print(f"Successfully processed {new_encodings_count} new faces.")

    if not known_encodings_map:
        print("No faces found in the database. Nothing to save.")
        return

    print(f"Saving {len(known_encodings_map)} total encodings to '{ENCODINGS_FILE}'...")
    
    try:
        np.save(ENCODINGS_FILE, known_encodings_map)
    except Exception as e:
        print(f"Error saving encoding file: {e}")
        return

    end_time = time.time()
    print(f"Done. Total time: {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support() 
    
    precompute_encodings()