class MovieSelfieMatcher {
    constructor() {
        this.initializeElements();
        this.bindEvents();
        
        // --- PARTICLE ANIMATION STATE ---
        // We are merging the particle logic into this class
        this.particleState = {
          particles: [],
          textImageData: null,
          mousePosition: { x: 0, y: 0 },
          isTouching: false,
          isMobile: false,
          animationFrameId: null,
        };
        // Bind the animate function to the class context
        this.animate = this.animate.bind(this);
        // --- END PARTICLE STATE ---
        
        this.setupDragAndDrop();
        this.initParticleHeader(); // Start the header animation

        this.MAX_IMAGE_WIDTH = 800;
        this.IMAGE_QUALITY = 0.9;
        this.stream = null;
        this.userImageSrc = null; 
        this.shareableBlob = null; 
        
        this.sampleImages = [
            'face_1.jpg', 'face_10.jpg', 'face_100.jpg', 'face_200.jpg', 
            'face_300.jpg', 'face_400.jpg', 'face_500.jpg', 'face_600.jpg', 
            'face_700.jpg', 'face_800.jpg', 'face_900.jpg', 'face_1000.jpg',
            'face_1001.jpg', 'face_1002.jpg', 'face_1003.jpg', 'face_1004.jpg',
            'face_1005.jpg', 'face_1006.jpg', 'face_1007.jpg', 'face_1008.jpg'
        ];
        this.imageCycleInterval = null;
    }

    initializeElements() {
        // --- NEW: Header Canvas ---
        this.headerCanvas = document.getElementById('header-canvas');
        if (this.headerCanvas) {
            this.headerCtx = this.headerCanvas.getContext('2d');
        }

        // --- Input Elements ---
        this.uploadArea = document.getElementById('uploadArea');
        this.uploadPlaceholder = document.getElementById('uploadPlaceholder');
        this.fileInput = document.getElementById('fileInput');
        this.previewImage = document.getElementById('previewImage');
        this.uploadBtn = document.getElementById('uploadBtn');
        this.clearBtn = document.getElementById('clearBtn');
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
        this.matchInfo = document.getElementById('matchInfo'); 
        this.matchedImage = document.getElementById('matchedImage');
        this.matchDetails = document.getElementById('matchDetails'); 
        this.verifiedBadge = document.getElementById('verifiedBadge');
        this.verifiedPercent = document.getElementById('verifiedPercent');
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
        
        // --- LOADING CYCLER ---
        this.loadingImageCycler = document.getElementById('loadingImageCycler');
    }

    bindEvents() {
        // --- Core App Events ---
        this.uploadBtn.addEventListener('click', () => this.fileInput.click());
        this.retryBtn.addEventListener('click', () => this.fileInput.click());
        this.clearBtn.addEventListener('click', () => this.clearImage());
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
        this.uploadArea.addEventListener('click', () => this.fileInput.click());
        this.shareBtn.addEventListener('click', () => this.showSharePreview());
        this.shareNowBtn.addEventListener('click', () => this.shareNow());
        this.downloadBtn.addEventListener('click', () => this.downloadImage());
        this.cancelShareBtn.addEventListener('click', () => this.cancelShare());
        this.cameraBtn.addEventListener('click', () => this.startCamera());
        this.cancelCameraBtn.addEventListener('click', () => this.stopCamera());
        this.snapBtn.addEventListener('click', () => this.snapPhoto());
    
        // --- Particle Animation Events ---
        window.addEventListener("resize", () => this.handleResize());
        window.addEventListener("mousemove", (e) => this.handleMouseMove(e));
        window.addEventListener("touchmove", (e) => this.handleTouchMove(e), { passive: false });
        window.addEventListener("touchstart", () => this.handleTouchStart());
        window.addEventListener("touchend", () => this.handleTouchEnd());
        window.addEventListener("mouseleave", () => this.handleMouseLeave());
    }


    // --- All other functions (setupDragAndDrop, handleFile, displayPreview, etc.) ---
    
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
            this.showSystemError('Please select a valid image file.');
            return;
        }
        if (file.size > 20 * 1024 * 1024) { 
            this.showSystemError('File size is too large (max 20MB).');
            return;
        }
        const reader = new FileReader();
        reader.onload = (e) => {
            this.displayPreview(e.target.result);
            this.resizeAndProcessImage(file);
             this.scrollToResults();
        };
        reader.readAsDataURL(file);
    }
    
    displayPreview(imageSrc) {
        this.previewImage.src = imageSrc;
        this.previewImage.style.display = 'block';
        this.previewImage.style.border = '2px dashed var(--primary-color)';
        this.uploadPlaceholder.style.display = 'none';
        this.clearBtn.style.display = 'inline-flex';
        this.userImageSrc = imageSrc;
    }

    clearImage() {
        console.log("🔄 Resetting PhotoCOPY to initial state...");
    
        // --- Stop any running animations or loaders ---
        this.stopImageCycler();
    
        // --- Hide preview image and reset upload area ---
        this.previewImage.src = "";
        this.previewImage.style.display = "none";
        this.previewImage.style.border = "none";
    
        // --- Reset placeholder and clear button ---
        this.uploadPlaceholder.style.display = "flex";
        this.clearBtn.style.display = "none";
        this.fileInput.value = "";
    
        // --- Reset camera stream if active ---
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
    
        // --- Hide results and loading sections ---
        if (this.resultsPlaceholder) this.resultsPlaceholder.style.display = "flex";
        if (this.resultsDisplay) this.resultsDisplay.style.display = "none";
        if (this.loadingState) this.loadingState.style.display = "none";
        if (this.resultsActions) this.resultsActions.style.display = "none";
        if (this.roastContainer) this.roastContainer.style.display = "none";
        if (this.matchInfo) this.matchInfo.style.display = "none";
        if (this.verifiedBadge) this.verifiedBadge.style.display = "none";
    
        // --- Reset state variables ---
        this.userImageSrc = null;
        this.shareableBlob = null;
    
        // --- Clear collage preview if open ---
        if (this.shareModal) this.shareModal.style.display = "none";
        if (this.collageCanvas) {
            const ctx = this.collageCanvas.getContext("2d");
            ctx.clearRect(0, 0, this.collageCanvas.width, this.collageCanvas.height);
        }
    
        // --- Reset roast message text ---
        if (this.roastMessage) this.roastMessage.textContent = "";
    
        // --- Scroll back to the top (upload section) ---
        const uploadArea = document.getElementById("uploadArea");
        if (uploadArea) {
            uploadArea.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    
        // --- Optional: reinitialize particle header (optional aesthetic reset) ---
        if (this.headerCanvas && this.headerCtx) {
            this.particleState.particles = [];
            this.createTextImage();
            this.createInitialParticles();
        }
    }


    // ✅ --- MODIFIED: Handles delay and orchestrates processing ---
    async resizeAndProcessImage(file) {
        this.showLoading();
        
        // Create the two promises
        const delayPromise = new Promise(resolve => setTimeout(resolve, 3000)); // 3-second minimum delay
        
        const processingPromise = (async () => {
            try {
                const resizedBlob = await this.resizeImage(file, this.MAX_IMAGE_WIDTH, this.IMAGE_QUALITY);
                return await this.processImage(resizedBlob, file.name); // Returns data or error object
            } catch (error) {
                console.error('Image resize error:', error);
                return { error: 'Could not resize the image. Please try a smaller file.', isSystemError: true };
            }
        })();

        // Wait for both the delay AND the processing to finish
        const [, processResult] = await Promise.all([delayPromise, processingPromise]);

        // Now, handle the result *after* the delay
        if (processResult.isSystemError) {
            this.showSystemError(processResult.error);
        } else if (processResult.success) {
            this.displayResults(processResult);
        } else {
            this.displayAppError(processResult.error || 'An unknown server error occurred.');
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

    // ✅ --- MODIFIED: Now returns data/error instead of calling UI functions ---
    async processImage(imageBlob, originalFilename) {
        if (!imageBlob) {
            return { error: "Something went wrong. No file to process.", isSystemError: true };
        }

        const formData = new FormData();
        formData.append('file', imageBlob, originalFilename);

        try {
            const response = await fetch('/find-match', { method: 'POST', body: formData });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({ error: 'An unknown server error occurred.' }));
                return { success: false, error: errorData.error }; // App error
            }
            
            const data = await response.json();
            return data; // This will have { success: true, ... } or { success: false, error: ... }

        } catch (error) {
            console.error("Fetch Error:", error);
            return { error: 'Cannot connect to the AI server. Please try again.', isSystemError: true };
        }
    }

    showLoading() {
        this.resultsPlaceholder.style.display = 'none';
        this.resultsDisplay.style.display = 'none';
        this.loadingState.style.display = 'flex'; 
        this.resultsActions.style.display = 'none';
        this.roastContainer.style.display = 'none';
        this.startImageCycler(); 
    }

    scrollToResults() {
        const target = document.getElementById('resultsContent');
        if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    }

    displayResults(data) {
        this.stopImageCycler(); 
        this.loadingState.style.display = 'none';
        
        this.matchDetails.style.display = 'none';
        this.matchInfo.style.display = 'flex'; 
        
        this.matchedImage.src = data.matched_image_url;
        
        if (data.roast_message) {
            this.roastMessage.textContent = data.roast_message;
            this.roastContainer.style.display = 'block';
        }
        
        if (data.match_score) {
            const score = data.match_score;
            const in_min = 0.55; const in_max = 0.40;
            const out_min = 50; const out_max = 100;
            const rawPercent = (score - in_min) * (out_max - out_min) / (in_max - in_min) + out_min;
            const percent = Math.max(out_min, Math.min(out_max, rawPercent));
            this.verifiedPercent.textContent = `${percent.toFixed(0)}%`;
            this.verifiedBadge.style.display = 'flex'; 
        }
        this.resultsDisplay.style.display = 'block';
        this.resultsActions.style.display = 'flex';
        this.userImageSrc = this.previewImage.src;
    }
    
    startImageCycler() {
        this.stopImageCycler(); 
        if (!this.loadingImageCycler) return;
        const setRandomImage = () => {
            const randomImage = this.sampleImages[Math.floor(Math.random() * this.sampleImages.length)];
            this.loadingImageCycler.src = '/static/generic_face_database/' + randomImage;
        };
        setRandomImage(); 
        this.imageCycleInterval = setInterval(setRandomImage, 60); 
    }
    
    stopImageCycler() {
        if (this.imageCycleInterval) {
            clearInterval(this.imageCycleInterval);
            this.imageCycleInterval = null;
        }
    }
    
    async showSharePreview() {
        if (!this.userImageSrc || !this.matchedImage.src) {
            this.showSystemError("Missing images for collage.");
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
            this.showSystemError("Failed to create share preview.");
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
        const words = text.split(' '); let line = '';
        for(let n = 0; n < words.length; n++) {
            let testLine = line + words[n] + ' ';
            let metrics = context.measureText(testLine);
            let testWidth = metrics.width;
            if (testWidth > maxWidth && n > 0) {
                context.fillText(line, x, y);
                line = words[n] + ' '; y += lineHeight;
            } else { line = testLine; }
        }
        context.fillText(line, x, y);
    }
    
    async createCollageCanvas() {
        const canvas = this.collageCanvas;
        const ctx = canvas.getContext('2d');
    
        const C_WIDTH = 750;
        const C_HEIGHT = 520;
        canvas.width = C_WIDTH;
        canvas.height = C_HEIGHT;
    
        // Load both images
        const [userImg, matchedImg] = await Promise.all([
            this.loadImage(this.userImageSrc),
            this.loadImage(this.matchedImage.src)
        ]);
    
        // --- Step 1: Background - scribbled ruled paper ---
        ctx.fillStyle = "#fdfaf4"; // warm paper tone
        ctx.fillRect(0, 0, C_WIDTH, C_HEIGHT);
    
        // Ruled lines
        ctx.strokeStyle = "rgba(0, 0, 0, 0.05)";
        ctx.lineWidth = 1;
        const lineSpacing = 24;
        for (let y = 0; y < C_HEIGHT; y += lineSpacing) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(C_WIDTH, y);
            ctx.stroke();
        }
    
        // Red margin line
        ctx.strokeStyle = "rgba(255, 0, 0, 0.15)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(70, 0);
        ctx.lineTo(70, C_HEIGHT);
        ctx.stroke();
    
        // Doodles / scribbles
        ctx.strokeStyle = "rgba(0, 0, 0, 0.07)";
        for (let i = 0; i < 30; i++) {
            const x = Math.random() * C_WIDTH;
            const y = Math.random() * C_HEIGHT;
            ctx.beginPath();
            ctx.moveTo(x, y);
            for (let j = 0; j < 4; j++) {
                ctx.lineTo(x + Math.random() * 25 - 12, y + Math.random() * 25 - 12);
            }
            ctx.stroke();
        }
    
        // --- Step 2: Polaroid-style frames ---
        function drawPolaroid(image, x, y, w, h, rotationDeg = 0) {
            const rads = rotationDeg * Math.PI / 180;
            const framePad = 10;
            const bottomPad = 35;
            const totalW = w + framePad * 2;
            const totalH = h + framePad + bottomPad;
    
            ctx.save();
            ctx.translate(x + totalW / 2, y + totalH / 2);
            ctx.rotate(rads);
    
            // Draw shadow
            ctx.shadowColor = "rgba(0, 0, 0, 0.15)";
            ctx.shadowBlur = 10;
            ctx.shadowOffsetY = 4;
    
            // White polaroid frame
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(-totalW / 2, -totalH / 2, totalW, totalH);
    
            // Reset shadow for photo content
            ctx.shadowColor = "transparent";
    
            // Draw image inside frame
            ctx.drawImage(image, -w / 2, -h / 2 - (bottomPad / 4), w, h);
    
            ctx.restore();
        }
    
        const photoW = 260;
        const photoH = 220;
    
        drawPolaroid(userImg, 150, 120, photoW, photoH, -5);  // left photo tilted left
        drawPolaroid(matchedImg, 420, 120, photoW, photoH, 5); // right photo tilted right
    
        // --- Step 3: Branding ---
        ctx.textAlign = "center";
        ctx.fillStyle = "#000000";
        ctx.font = "bold 42px 'Consolas', monospace";
        ctx.fillText("PhotoCOPY", C_WIDTH / 2, C_HEIGHT - 45);
    
        ctx.font = "16px 'Consolas', monospace";
        ctx.fillText("https://photocopy-ln31.onrender.com", C_WIDTH / 2, C_HEIGHT - 20);
    }

    async shareNow() {
        if (!this.shareableBlob) { this.showSystemError("No collage to share."); return; }
        const file = new File([this.shareableBlob], 'photocopy_match.jpg', { type: 'image/jpeg' });
        const shareData = {
            title: 'I found my PhotoCOPY!',
            text: `I found my celebrity twin! My AI analysis: "${this.roastMessage.textContent}"\n\nFind your twin at:`,
            url: window.location.href
        };
        const shareDataWithFile = { ...shareData, files: [file] };
        if (navigator.share) {
            if (navigator.canShare && navigator.canShare({ files: [file] })) {
                try { await navigator.share(shareDataWithFile); } catch (err) { console.log('Share canceled'); }
            } else {
                try { await navigator.share(shareData); } catch (err) { console.log('Share canceled'); }
            }
        } else {
            alert("Sharing isn't supported on this browser. Use the Download button instead!");
        }
    }
    
    downloadImage() {   
        if (!this.shareableBlob) { this.showSystemError("No collage to download."); return; }
        const url = URL.createObjectURL(this.shareableBlob);
        const a = document.createElement('a'); a.href = url;
        a.download = 'my_photocopy_match.jpg'; document.body.appendChild(a);
        a.click(); document.body.removeChild(a); URL.revokeObjectURL(url);
    }
    
    cancelShare() {
        this.shareModal.style.display = 'none'; this.shareableBlob = null;
        const ctx = this.collageCanvas.getContext('2d');
        ctx.clearRect(0, 0, this.collageCanvas.width, this.collageCanvas.height);
    }
    
    resetApplication() {
        this.clearImage();
    }
    
    displayAppError(message) {
        this.stopImageCycler();
        this.loadingState.style.display = 'none';
        this.roastMessage.textContent = message;
        this.roastContainer.style.display = 'block';
        this.matchInfo.style.display = 'none';
        this.resultsDisplay.style.display = 'block';
        this.resultsActions.style.display = 'flex';
    }
    
    showSystemError(message) {
        this.stopImageCycler();
        this.resetResults();
        alert(`Oops! Something went wrong:\n\n${message}`);
    }

    // ✅ --- ADDED: resetResults helper function ---
    resetResults() {
        this.loadingState.style.display = 'none';
        this.resultsDisplay.style.display = 'none';
        this.resultsPlaceholder.style.display = 'flex';
        this.resultsActions.style.display = 'none';
        this.roastContainer.style.display = 'none';
    }

    async startCamera() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({ video: true });
            this.webcamVideo.srcObject = this.stream;
            this.cameraModal.style.display = 'flex';
        } catch (err) {
            console.error("Error accessing camera:", err);
            this.showSystemError("Could not access camera. Please check your browser permissions.");
        }
    }
    
    stopCamera() {
        if (this.stream) { this.stream.getTracks().forEach(track => track.stop()); }
        this.stream = null; this.cameraModal.style.display = 'none';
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
                type: 'image/jpeg', lastModified: Date.now()
            });
            this.handleFile(snapshotFile);
            this.scrollToResults(); // ✅ auto-scroll for camera captures too

        }, 'image/jpeg', this.IMAGE_QUALITY);
    }
    // --- END OF YOUR APP LOGIC ---


    // --- ALL NEW PARTICLE ANIMATION FUNCTIONS ---
    // These are now part of the MovieSelfieMatcher class
    
    initParticleHeader() {
        if (!this.headerCanvas) return; // Don't run if canvas isn't there
        this.updateCanvasSize();
        this.createTextImage();
        this.createInitialParticles();
        this.animate();
    }

    updateCanvasSize() {
        // Set canvas to its styled size
        const rect = this.headerCanvas.getBoundingClientRect();
        this.headerCanvas.width = rect.width;
        this.headerCanvas.height = rect.height;
        this.particleState.isMobile = window.innerWidth < 768;
    }

    createTextImage() {
        const ctx = this.headerCtx;
        const canvas = this.headerCanvas;
        ctx.save();

        const fontSize = this.particleState.isMobile ? 50 : 70; // Smaller font for header
        ctx.font = `bold ${fontSize}px 'Noto Sans Malayalam', sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";

        const text = "PhotoCOPY";
        const textMetrics = ctx.measureText(text);
        const textWidth = textMetrics.width;

        const photoText = "Photo";
        const photoMetrics = ctx.measureText(photoText);
        const photoWidth = photoMetrics.width;

        const copyText = "COPY";
        const copyMetrics = ctx.measureText(copyText);
        const copyWidth = copyMetrics.width;
        
        const startX = (canvas.width / 2) - (textWidth / 2);

        // 1. Draw "Photo" in White
        ctx.fillStyle = "white";
        ctx.fillText(photoText, startX + (photoWidth / 2), canvas.height / 2);

        // 2. Draw "COPY" in Teal
        ctx.fillStyle = "#00E6AE"; 
        ctx.fillText(copyText, startX + photoWidth + (copyWidth / 2), canvas.height / 2);

        ctx.restore();

        this.particleState.textImageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    createParticle() {
        if (!this.particleState.textImageData) return null;
        const data = this.particleState.textImageData.data;
        const canvas = this.headerCanvas;

        for (let attempt = 0; attempt < 100; attempt++) {
            const x = Math.floor(Math.random() * canvas.width);
            const y = Math.floor(Math.random() * canvas.height);
            const index = (y * canvas.width + x) * 4;

            if (data[index + 3] > 128) {
                const isTeal = data[index] < 50 && data[index + 1] > 200 && data[index + 2] > 150;
                return {
                    x: x, y: y, baseX: x, baseY: y,
                    size: Math.random() * 1 + 0.5,
                    color: isTeal ? "#00E6AE" : "white",
                    scatteredColor: isTeal ? "#00E6AE" : "#FFFFFF",
                    life: Math.random() * 100 + 50,
                };
            }
        }
        return null;
    }

    createInitialParticles() {
        const canvas = this.headerCanvas;
        const baseParticleCount = 3500; // Reduced count for smaller header
        const particleCount = Math.floor(baseParticleCount * Math.sqrt((canvas.width * canvas.height) / (600 * 120)));

        for (let i = 0; i < particleCount; i++) {
            const particle = this.createParticle();
            if (particle) this.particleState.particles.push(particle);
        }
    }

    animate() {
        const ctx = this.headerCtx;
        const canvas = this.headerCanvas;
        const state = this.particleState;

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        // We make the background transparent so it sits on the card
        // ctx.fillStyle = "black"; 
        // ctx.fillRect(0, 0, canvas.width, canvas.height);

        const { x: mouseX, y: mouseY } = state.mousePosition;
        const maxDistance = 120; // Smaller interaction radius

        for (let i = 0; i < state.particles.length; i++) {
            const p = state.particles[i];
            const dx = mouseX - (p.x + canvas.getBoundingClientRect().left); // Adjust for canvas position
            const dy = mouseY - (p.y + canvas.getBoundingClientRect().top);
            const distance = Math.sqrt(dx * dx + dy * dy);

            if (distance < maxDistance && (state.isTouching || !("ontouchstart" in window))) {
                const force = (maxDistance - distance) / maxDistance;
                const angle = Math.atan2(dy, dx);
                const moveX = Math.cos(angle) * force * 30; // Less aggressive force
                const moveY = Math.sin(angle) * force * 30;
                p.x = p.baseX - moveX;
                p.y = p.baseY - moveY;
                ctx.fillStyle = p.scatteredColor;
            } else {
                p.x += (p.baseX - p.x) * 0.1;
                p.y += (p.baseY - p.y) * 0.1;
                ctx.fillStyle = p.color;
            }

            ctx.fillRect(p.x, p.y, p.size, p.size);

            p.life--;
            if (p.life <= 0) {
                const newParticle = this.createParticle();
                if (newParticle) {
                    state.particles[i] = newParticle;
                } else {
                    state.particles.splice(i, 1);
                    i--;
                }
            }
        }

        const baseParticleCount = 3500;
        const targetParticleCount = Math.floor(baseParticleCount * Math.sqrt((canvas.width * canvas.height) / (600 * 120)));
        while (state.particles.length < targetParticleCount) {
            const newParticle = this.createParticle();
            if (newParticle) state.particles.push(newParticle);
        }

        state.animationFrameId = requestAnimationFrame(this.animate);
    }

    handleMouseMove(e) {
        this.particleState.mousePosition = { x: e.clientX, y: e.clientY };
    }
    handleTouchMove(e) {
        if (e.touches.length > 0) {
            e.preventDefault();
            this.particleState.mousePosition = {
                x: e.touches[0].clientX,
                y: e.touches[0].clientY,
            };
        }
    }
    handleTouchStart() { this.particleState.isTouching = true; }
    handleTouchEnd() {
        this.particleState.isTouching = false;
        this.particleState.mousePosition = { x: 0, y: 0 };
    }
    handleMouseLeave() {
        if (!("ontouchstart" in window)) {
            this.particleState.mousePosition = { x: 0, y: 0 };
        }
    }
    handleResize() {
        this.updateCanvasSize();
        this.createTextImage();
        this.particleState.particles = [];
        this.createInitialParticles();
    }
    // --- END OF NEW PARTICLE FUNCTIONS ---
}

// This line is the same. It starts the whole app.
document.addEventListener('DOMContentLoaded', () => {
    new MovieSelfieMatcher();
});