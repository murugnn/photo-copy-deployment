#!/bin/bash

# --- Configuration ---
# Set this to your main folder
MAIN_DIR="generic_face_database"
# Set the base name for your new files
NEW_BASENAME="file"
# ---------------------

COUNTER=1

echo "Starting file organization..."

# Safety check
if [ ! -d "$MAIN_DIR" ]; then
    echo "Error: Directory '$MAIN_DIR' does not exist."
    exit 1
fi

# --- Part 1: Find, Rename, and Move Files ---
echo "Finding and moving files..."

# -mindepth 2: Finds files inside subfolders, but not in the main folder.
# -type f: Finds only files.
# | sort: Processes files in a predictable order.
find "$MAIN_DIR" -mindepth 2 -type f | sort | while IFS= read -r filepath; do
    
    # Get the file extension (e.g., "jpg", "png")
    extension="${filepath##*.}"
    
    # Set the new name (e.g., "generic_movie_database/file_1.jpg")
    new_filename="${MAIN_DIR}/${NEW_BASENAME}_${COUNTER}.${extension}"
    
    # --- Conflict Check ---
    # If a file with this name already exists, find the next available number.
    while [ -f "$new_filename" ]; do
        ((COUNTER++))
        new_filename="${MAIN_DIR}/${NEW_BASENAME}_${COUNTER}.${extension}"
    done
    
    # Move and rename the file
    echo "Moving: $filepath  ->  $new_filename"
    mv "$filepath" "$new_filename"
    
    # Increment counter for the next file
    ((COUNTER++))
    
done

echo "File moving complete."

# --- Part 2: Delete All Empty Subfolders ---
echo "Cleaning up empty directories..."

# -mindepth 1: Prevents trying to delete the MAIN_DIR itself.
# -depth: Processes from the deepest folder up (crucial).
# -type d: Finds only directories.
# -empty: Finds only empty directories.
# -delete: Deletes what it finds.
find "$MAIN_DIR" -mindepth 1 -depth -type d -empty -delete

echo "Cleanup complete."
echo "All done."