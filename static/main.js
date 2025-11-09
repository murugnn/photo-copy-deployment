class MovieSelfieMatcher {
    constructor() {
        this.initializeElements();
        this.bindEvents();
        this.setupDragAndDrop();

        this.MAX_IMAGE_WIDTH = 800; // Resize to 800px wide
        this.IMAGE_QUALITY = 0.9;   // 90% JPEG quality
        
        this.stream = null; // To store the webcam stream
    }

    initializeElements() {
        // --- Input Elements ---
        this.uploadArea = document.getElementById('uploadArea');
        this.uploadPlaceholder = document.getElementById('uploadPlaceholder');
        this.fileInput = document.getElementById('fileInput');
        this.previewImage = document.getElementById('previewImage');
        this.uploadBtn = document.getElementById('uploadBtn');
        this.clearBtn = document.getElementById('clearBtn');

        // --- NEW Camera Elements ---
        this.cameraBtn = document.getElementById('cameraBtn');
        this.cameraModal = document.getElementById('cameraModal');
        this.webcamVideo = document.getElementById('webcamVideo');
        this.snapshotCanvas = document.getElementById('snapshotCanvas');
        this.snapBtn = document.getElementById('snapBtn');
        this.cancelCameraBtn = document.getElementById('cancelCameraBtn');

        // --- Results Elements ---
        this.resultsContent = document.getElementById('resultsContent');
        this.resultsPlaceholder = document.getElementById('resultsPlaceholder');
        this.resultsDisplay = document.getElementById('resultsDisplay');
        this.loadingState = document.getElementById('loadingState');
        this.resultsActions = document.getElementById('resultsActions');
        
        // --- Match Data Elements ---
        this.matchedImage = document.getElementById('matchedImage');
        this.matchedName = document.getElementById('matchedName');
        this.matchedMovie = document.getElementById('matchedMovie');
        
        // --- AI Roast Elements ---
        this.roastContainer = document.getElementById('roastContainer');
        this.roastMessage = document.getElementById('roastMessage');

        // --- Action Buttons ---
        this.shareBtn = document.getElementById('shareBtn');
        this.retryBtn = document.getElementById('retryBtn');
    }

    bindEvents() {
        // Original events
        this.uploadBtn.addEventListener('click', () => this.fileInput.click());
        this.clearBtn.addEventListener('click', () => this.clearImage());
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        this.uploadArea.addEventListener('click', () => this.fileInput.click());
        this.shareBtn.addEventListener('click', () => this.shareResult());
        this.retryBtn.addEventListener('click', () => this.resetApplication());

        // --- NEW Camera Events ---
        this.cameraBtn.addEventListener('click', () => this.startCamera());
        this.cancelCameraBtn.addEventListener('click', () => this.stopCamera());
        this.snapBtn.addEventListener('click', () => this.snapPhoto());
    }

    setupDragAndDrop() {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            this.uploadArea.addEventListener(eventName, this.preventDefaults, false);
            document.body.addEventListener(eventName, this.preventDefaults, false);
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            this.uploadArea.addEventListener(eventName, () => this.uploadArea.classList.add('drag-over'), false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            this.uploadArea.addEventListener(eventName, () => this.uploadArea.classList.remove('drag-over'), false);
        });

        this.uploadArea.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files && files.length > 0) {
                this.handleFile(files[0]);
            }
        }, false);
    }

    preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    handleFileSelect(e) {
        const files = e.target.files;
        if (files && files.length > 0) {
            this.handleFile(files[0]);
        }
    }

    handleFile(file) {
        if (!file || !file.type.startsWith('image/')) {
            this.showError('Please select a valid image file.');
            return;
        }
        if (file.size > 20 * 1024 * 1024) { 
            this.showError('File size is too large (max 20MB).');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            this.displayPreview(e.target.result);
            this.resizeAndProcessImage(file); 
        };
        reader.readAsDataURL(file);
    }
    
    displayPreview(imageSrc) {
        this.previewImage.src = imageSrc;
        this.previewImage.style.display = 'block';
        this.uploadPlaceholder.style.display = 'none';
        this.clearBtn.style.display = 'inline-flex';
    }

    clearImage() {
        this.previewImage.style.display = 'none';
        this.uploadPlaceholder.style.display = 'flex';
        this.clearBtn.style.display = 'none';
        this.fileInput.value = '';
        this.resetResults();
    }

    resetResults() {
        this.resultsPlaceholder.style.display = 'flex';
        this.resultsDisplay.style.display = 'none';
        this.loadingState.style.display = 'none';
        this.resultsActions.style.display = 'none';
        this.roastContainer.style.display = 'none';
        this.roastMessage.textContent = '';
    }
    
    async resizeAndProcessImage(file) {
        this.showLoading(); 

        try {
            const resizedBlob = await this.resizeImage(
                file, 
                this.MAX_IMAGE_WIDTH, 
                this.IMAGE_QUALITY
            );
            
            this.processImage(resizedBlob, file.name);

        } catch (error) {
            console.error('Image resize error:', error);
            this.showError('Could not resize the image. Please try a smaller file.');
            this.resetResults();
        }
    }

    /**
     * MODIFIED to accept a File OR Blob by using URL.createObjectURL
     * instead of FileReader.
     */
    resizeImage(fileOrBlob, maxWidth, quality) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => {
                const canvas = document.createElement('canvas');
                let { width, height } = img;

                // Calculate new dimensions to maintain aspect ratio
                if (width > maxWidth) {
                    height = (maxWidth / width) * height;
                    width = maxWidth;
                }

                canvas.width = width;
                canvas.height = height;
                
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, width, height);
                
                // Get the resized image as a Blob
                canvas.toBlob((blob) => {
                    URL.revokeObjectURL(img.src); // Clean up the object URL
                    if (blob) {
                        resolve(blob);
                    } else {
                        reject(new Error('Canvas to Blob conversion failed.'));
                    }
                }, 'image/jpeg', quality); // Convert to JPEG with a specific quality
            };
            img.onerror = (err) => {
                URL.revokeObjectURL(img.src); // Clean up on error
                reject(err);
            };
            // This works for both File and Blob objects
            img.src = URL.createObjectURL(fileOrBlob);
        });
    }

    async processImage(imageBlob, originalFilename) {
        if (!imageBlob) {
            this.showError("Something went wrong. No file to process.");
            this.resetResults(); // Reset results as we moved showLoading
            return;
        }
        
        const formData = new FormData();
        formData.append('file', imageBlob, originalFilename);

        try {
            const response = await fetch('/find-match', { method: 'POST', body: formData });
            
            if (!response.ok) {
                const errorData = await response.json().catch(() => ({ error: 'An unknown server error occurred.' }));
                this.showError(errorData.error);
                this.resetResults();
                return;
            }

            const data = await response.json();

            if (data.success) {
                this.displayResults(data);
            } else {
                this.showError(data.error || 'The server reported an issue.');
                this.resetResults();
            }
        } catch (error) {
            console.error("Fetch Error:", error);
            this.showError('Cannot connect to the AI server. Please make sure it is running and try again.');
            this.resetResults();
        }
    }

    showLoading() {
        this.resultsPlaceholder.style.display = 'none';
        this.resultsDisplay.style.display = 'none';
        this.loadingState.style.display = 'flex';
        this.resultsActions.style.display = 'none';
        this.roastContainer.style.display = 'none';
    }

    displayResults(data) {
        this.loadingState.style.display = 'none';
        
        this.matchedImage.src = data.matched_image_url;
        
        // This line was updated in your code to use actor_name
        this.matchedName.textContent = data.actor_name || "Doppelgänger";
        this.matchedMovie.textContent = 'From the Movie Database -- custom made';
        
        // Display the roast message from the server
        if (data.roast_message) {
            this.roastMessage.textContent = data.roast_message;
            this.roastContainer.style.display = 'block';
        } else {
            this.roastContainer.style.display = 'none';
        }
        
        this.resultsDisplay.style.display = 'block';
        this.resultsActions.style.display = 'flex';
    }
    
    shareResult() {
        alert("Sharing feature coming soon!");
    }

    resetApplication() {
        this.clearImage();
    }

    showError(message) {
        alert(`Oops! Something went wrong:\n\n${message}`);
    }

    // --- NEW CAMERA METHODS ---

    async startCamera() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({ video: true });
            this.webcamVideo.srcObject = this.stream;
            this.cameraModal.style.display = 'flex';
        } catch (err) {
            console.error("Error accessing camera:", err);
            this.showError("Could not access camera. Please check your browser permissions.");
        }
    }

    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
        }
        this.stream = null;
        this.cameraModal.style.display = 'none';
    }

    snapPhoto() {
        const context = this.snapshotCanvas.getContext('2d');
        this.snapshotCanvas.width = this.webcamVideo.videoWidth;
        this.snapshotCanvas.height = this.webcamVideo.videoHeight;
        
        // Flip context to un-mirror the CSS-mirrored video
        context.translate(this.snapshotCanvas.width, 0);
        context.scale(-1, 1);
        // Draw the video frame onto the canvas
        context.drawImage(this.webcamVideo, 0, 0, this.snapshotCanvas.width, this.snapshotCanvas.height);
        
        // Stop the camera
        this.stopCamera();
        
        // Convert the canvas to a blob
        this.snapshotCanvas.toBlob((blob) => {
            // Convert Blob to a File object so it can be processed
            // by the exact same pipeline as a user upload.
            const snapshotFile = new File([blob], 'webcam_snapshot.jpg', {
                type: 'image/jpeg',
                lastModified: Date.now()
            });
            
            // Now, just call handleFile like you would a normal upload
            this.handleFile(snapshotFile);

        }, 'image/jpeg', this.IMAGE_QUALITY);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    new MovieSelfieMatcher();
});