class MovieSelfieMatcher {
    constructor() {
        this.initializeElements();
        this.bindEvents();
        this.setupDragAndDrop();

        this.MAX_IMAGE_WIDTH = 800;
        this.IMAGE_QUALITY = 0.9;
        
        this.stream = null;
        this.userImageSrc = null; // To store the user's image for the collage
        this.shareableBlob = null; // To store the final collage file
    }

    initializeElements() {
        // --- Input Elements ---
        this.uploadArea = document.getElementById('uploadArea');
        this.uploadPlaceholder = document.getElementById('uploadPlaceholder');
        this.fileInput = document.getElementById('fileInput');
        this.previewImage = document.getElementById('previewImage');
        this.uploadBtn = document.getElementById('uploadBtn');
        this.clearBtn = document.getElementById('clearBtn');

        // --- Camera Elements ---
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

        // --- Share Modal Elements ---
        this.shareModal = document.getElementById('shareModal');
        this.sharePreviewLoader = document.getElementById('sharePreviewLoader');
        this.sharePreviewContent = document.getElementById('sharePreviewContent');
        this.collageCanvas = document.getElementById('collageCanvas');
        this.shareNowBtn = document.getElementById('shareNowBtn');
        this.downloadBtn = document.getElementById('downloadBtn');
        this.cancelShareBtn = document.getElementById('cancelShareBtn');
    }

    bindEvents() {
        // Original events
        this.uploadBtn.addEventListener('click', () => this.fileInput.click());
        this.clearBtn.addEventListener('click', () => this.clearImage());
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        this.uploadArea.addEventListener('click', () => this.fileInput.click());
        this.retryBtn.addEventListener('click', () => this.resetApplication());
        
        // Share button
        this.shareBtn.addEventListener('click', () => this.showSharePreview());

        // Share Modal Events
        this.shareNowBtn.addEventListener('click', () => this.shareNow());
        this.downloadBtn.addEventListener('click', () => this.downloadImage());
        this.cancelShareBtn.addEventListener('click', () => this.cancelShare());

        // Camera Events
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

    preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }

    handleFileSelect(e) {
        const files = e.target.files;
        if (files && files.length > 0) { this.handleFile(files[0]); }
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
        
        // --- THIS IS THE CORRECT LINE ---
        this.previewImage.style.border = '2px dashed var(--primary-color)';
        
        this.uploadPlaceholder.style.display = 'none';
        this.clearBtn.style.display = 'inline-flex';
        this.userImageSrc = imageSrc;
    }

    clearImage() {
        this.previewImage.style.display = 'none';

        // --- THIS HIDES THE BORDER ON CLEAR ---
        this.previewImage.style.border = 'none';

        this.uploadPlaceholder.style.display = 'flex';
        this.clearBtn.style.display = 'none';
        this.fileInput.value = '';
        this.resetResults();
        this.userImageSrc = null; 
        this.shareableBlob = null;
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
            const resizedBlob = await this.resizeImage( file, this.MAX_IMAGE_WIDTH, this.IMAGE_QUALITY);
            this.processImage(resizedBlob, file.name);
        } catch (error) {
            console.error('Image resize error:', error);
            this.showError('Could not resize the image. Please try a smaller file.');
            this.resetResults();
        }
    }

    resizeImage(fileOrBlob, maxWidth, quality) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => {
                const canvas = document.createElement('canvas');
                let { width, height } = img;
                if (width > maxWidth) {
                    height = (maxWidth / width) * height;
                    width = maxWidth;
                }
                canvas.width = width;
                canvas.height = height;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, width, height);
                canvas.toBlob((blob) => {
                    URL.revokeObjectURL(img.src); 
                    if (blob) { resolve(blob); } 
                    else { reject(new Error('Canvas to Blob conversion failed.')); }
                }, 'image/jpeg', quality);
            };
            img.onerror = (err) => { URL.revokeObjectURL(img.src); reject(err); };
            img.src = URL.createObjectURL(fileOrBlob);
        });
    }

    async processImage(imageBlob, originalFilename) {
        if (!imageBlob) {
            this.showError("Something went wrong. No file to process.");
            this.resetResults();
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
            if (data.success) { this.displayResults(data); } 
            else { this.showError(data.error || 'The server reported an issue.'); this.resetResults(); }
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
        this.matchedName.textContent = data.actor_name || "Doppelgänger";
        this.matchedMovie.textContent = 'From the Movie Database -- custom made';
        
        if (data.roast_message) {
            this.roastMessage.textContent = data.roast_message;
            this.roastContainer.style.display = 'block';
        } else {
            this.roastContainer.style.display = 'none';
        }
        
        this.resultsDisplay.style.display = 'block';
        this.resultsActions.style.display = 'flex';
        this.userImageSrc = this.previewImage.src;
    }

    // --- Share-Related Functions ---

    async showSharePreview() {
        if (!this.userImageSrc || !this.matchedImage.src) {
            this.showError("Missing images for collage.");
            return;
        }

        this.shareModal.style.display = 'flex';
        this.sharePreviewContent.style.display = 'none';
        this.sharePreviewLoader.style.display = 'flex';
        
        try {
            await this.createCollageCanvas();
            this.shareableBlob = await new Promise(resolve => {
                this.collageCanvas.toBlob(resolve, 'image/jpeg', 0.9);
            });
            this.sharePreviewLoader.style.display = 'none';
            this.sharePreviewContent.style.display = 'block';
        } catch (error) {
            console.error("Error creating collage:", error);
            this.showError("Failed to create share preview.");
            this.cancelShare();
        }
    }

    loadImage(src) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.crossOrigin = "anonymous";
            img.onload = () => resolve(img);
            img.onerror = (err) => reject(err);
            img.src = src;
        });
    }

    wrapText(context, text, x, y, maxWidth, lineHeight) {
        const words = text.split(' ');
        let line = '';
        for(let n = 0; n < words.length; n++) {
            let testLine = line + words[n] + ' ';
            let metrics = context.measureText(testLine);
            let testWidth = metrics.width;
            if (testWidth > maxWidth && n > 0) {
                context.fillText(line, x, y);
                line = words[n] + ' ';
                y += lineHeight;
            } else {
                line = testLine;
            }
        }
        context.fillText(line, x, y);
    }
    
    async createCollageCanvas() {
        const canvas = this.collageCanvas;
        const ctx = canvas.getContext('2d');
        
        const C_WIDTH = 600;
        const C_HEIGHT = 800;
        canvas.width = C_WIDTH;
        canvas.height = C_HEIGHT;

        const [userImg, matchedImg] = await Promise.all([
            this.loadImage(this.userImageSrc),
            this.loadImage(this.matchedImage.src)
        ]);

        // 1. Fill background with the site's gradient
        const grad = ctx.createLinearGradient(0, 0, C_WIDTH, C_HEIGHT);
        grad.addColorStop(0, '#0a0a0a');
        grad.addColorStop(0.25, '#1a0a1a');
        grad.addColorStop(0.5, '#0a1a1a');
        grad.addColorStop(0.75, '#1a1a0a');
        grad.addColorStop(1, '#0a0a0a');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, C_WIDTH, C_HEIGHT);
        
        // 2. BRANDING
        ctx.textAlign = "center";
        
        // Title
        ctx.font = "bold 48px 'Noto Sans Malayalam', sans-serif";
        const titleMetrics = ctx.measureText("PhotoCOPY");
        const titleGradient = ctx.createLinearGradient(
            (C_WIDTH / 2) - (titleMetrics.width / 2), 0,
            (C_WIDTH / 2) + (titleMetrics.width / 2), 0
        );
        titleGradient.addColorStop(0, '#ff6b6b');
        titleGradient.addColorStop(1, '#4ecdc4');
        ctx.fillStyle = titleGradient;
        ctx.fillText("PhotoCOPY", C_WIDTH / 2, 70);

        // Subtitle
        ctx.font = "18px 'Noto Sans Malayalam', sans-serif";
        ctx.fillStyle = "#a0aec0";
        ctx.fillText("Unlock your useless twin—because why not?", C_WIDTH / 2, 105);

        // 3. Draw images
        const imgSize = 220;
        const imgY = 150;
        const padding = (C_WIDTH - (imgSize * 2)) / 3;
        
        // --- ADD BORDERS TO IMAGES ON CANVAS ---
        ctx.strokeStyle = '#ff6b6b'; // var(--primary-color)
        ctx.lineWidth = 4;
        
        ctx.drawImage(userImg, padding, imgY, imgSize, imgSize);
        ctx.strokeRect(padding, imgY, imgSize, imgSize); // Draw border for user image
        
        ctx.drawImage(matchedImg, padding * 2 + imgSize, imgY, imgSize, imgSize);
        ctx.strokeRect(padding * 2 + imgSize, imgY, imgSize, imgSize); // Draw border for matched image

        
        // 4. Add text labels
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "bold 20px 'Segoe UI', Tahoma, sans-serif";
        ctx.fillText("ME", padding + (imgSize / 2), imgY + imgSize + 30);
        ctx.fillText(this.matchedName.textContent, (padding * 2) + imgSize + (imgSize / 2), imgY + imgSize + 30);
        
        // 5. Add the roast
        ctx.fillStyle = "#ff6b6b"; 
        ctx.font = "italic 22px 'Noto Sans Malayalam', sans-serif";
        
        const roastY = 460;
        const roastBoxPadding = 40;
        this.wrapText(ctx, `"${this.roastMessage.textContent}"`, C_WIDTH / 2, roastY, C_WIDTH - (roastBoxPadding * 2), 30);

        // 6. Add watermark/footer
        ctx.fillStyle = "#a0aec0";
        ctx.font = "16px 'Noto Sans Malayalam', sans-serif";
        ctx.fillText("Powered by Team WithoutCHAYA", C_WIDTH / 2, C_HEIGHT - 30);
    }
    
    async shareNow() {
        if (!this.shareableBlob) {
            this.showError("No collage to share.");
            return;
        }

        const file = new File([this.shareableBlob], 'photocopy_match.jpg', { type: 'image/jpeg' });
        const shareData = {
            title: 'I found my PhotoCOPY!',
            text: `I got ${this.matchedName.textContent}! My roast: "${this.roastMessage.textContent}"\n\nFind your twin at:`,
            url: window.location.href
        };
        const shareDataWithFile = { ...shareData, files: [file] };

        if (navigator.share) {
            if (navigator.canShare && navigator.canShare({ files: [file] })) {
                try {
                    await navigator.share(shareDataWithFile);
                } catch (err) { console.log('Share canceled'); }
            } else {
                try {
                    await navigator.share(shareData);
                } catch (err) { console.log('Share canceled'); }
            }
        } else {
            alert("Sharing isn't supported on this browser. Use the Download button instead!");
        }
    }
    
    downloadImage() {
        if (!this.shareableBlob) {
            this.showError("No collage to download.");
            return;
        }
        
        const url = URL.createObjectURL(this.shareableBlob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'my_photocopy_match.jpg';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    cancelShare() {
        this.shareModal.style.display = 'none';
        this.shareableBlob = null;
        
        const ctx = this.collageCanvas.getContext('2d');
        ctx.clearRect(0, 0, this.collageCanvas.width, this.collageCanvas.height);
    }

    resetApplication() {
        this.clearImage();
    }

    showError(message) {
        alert(`Oops! Something went wrong:\n\n${message}`);
    }

    // --- CAMERA METHODS ---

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
        
        context.translate(this.snapshotCanvas.width, 0);
        context.scale(-1, 1);
        context.drawImage(this.webcamVideo, 0, 0, this.snapshotCanvas.width, this.snapshotCanvas.height);
        
        this.stopCamera();
        
        this.snapshotCanvas.toBlob((blob) => {
            const snapshotFile = new File([blob], 'webcam_snapshot.jpg', {
                type: 'image/jpeg',
                lastModified: Date.now()
            });
            this.handleFile(snapshotFile);
        }, 'image/jpeg', this.IMAGE_QUALITY);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    new MovieSelfieMatcher();
});