class MovieSelfieMatcher {
    constructor() {
        this.initializeElements();
        this.bindEvents();
        this.particleState = {
            particles: [],
            textImageData: null,
            mousePosition: { x: 0, y: 0 },
            isTouching: false,
            isMobile: false,
            animationFrameId: null
        };
        this.animate = this.animate.bind(this);
        this.setupDragAndDrop();
        this.initParticleHeader();
        this.MAX_IMAGE_WIDTH = 800;
        this.IMAGE_QUALITY = 0.9;
        this.stream = null;
        this.userImageSrc = null;
        this.shareableBlob = null;
        this.secretDragStart = null;
        this.secretModeUnlocked = false;
    }
    initializeElements() {
        this.headerCanvas = document.getElementById('header-canvas');
        if (this.headerCanvas) this.headerCtx = this.headerCanvas.getContext('2d');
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
        this.shareBtn = document.getElementById('shareBtn');
        this.retryBtn = document.getElementById('retryBtn');
        this.shareModal = document.getElementById('shareModal');
        this.sharePreviewLoader = document.getElementById('sharePreviewLoader');
        this.sharePreviewContent = document.getElementById('sharePreviewContent');
        this.collageCanvas = document.getElementById('collageCanvas');
        this.shareNowBtn = document.getElementById('shareNowBtn');
        this.downloadBtn = document.getElementById('downloadBtn');
        this.cancelShareBtn = document.getElementById('cancelShareBtn');
    }
    bindEvents() {
    if (this.uploadBtn) this.uploadBtn.addEventListener('click', () => this.fileInput.click());
    if (this.retryBtn) this.retryBtn.addEventListener('click', () => this.fileInput.click());
    if (this.clearBtn) this.clearBtn.addEventListener('click', () => this.clearImage());
    if (this.fileInput) this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));
    if (this.uploadArea) this.uploadArea.addEventListener('click', () => this.fileInput.click());
    if (this.shareBtn) this.shareBtn.addEventListener('click', () => this.showSharePreview());
    if (this.shareNowBtn) this.shareNowBtn.addEventListener('click', () => this.shareNow());
    if (this.downloadBtn) this.downloadBtn.addEventListener('click', () => this.downloadImage());
    if (this.cancelShareBtn) this.cancelShareBtn.addEventListener('click', () => this.cancelShare());
    if (this.cameraBtn) this.cameraBtn.addEventListener('click', () => this.startCamera());
    if (this.cancelCameraBtn) this.cancelCameraBtn.addEventListener('click', () => this.stopCamera());
    if (this.snapBtn) this.snapBtn.addEventListener('click', () => this.snapPhoto());
    window.addEventListener("resize", () => this.handleResize());
    window.addEventListener("mousemove", (e) => this.handleMouseMove(e));
    window.addEventListener("touchmove", (e) => this.handleTouchMove(e), { passive: false });
    window.addEventListener("touchstart", () => this.handleTouchStart());
    window.addEventListener("touchend", () => this.handleTouchEnd());
    window.addEventListener("mouseleave", () => this.handleMouseLeave());
    if (this.headerCanvas) {
        this.headerCanvas.addEventListener("mousedown", () => this.startSecretDrag());
this.headerCanvas.addEventListener("mouseup", () => this.stopSecretDrag());
this.headerCanvas.addEventListener("mouseleave", () => this.stopSecretDrag());

this.headerCanvas.addEventListener("touchstart", () => this.startSecretDrag());
this.headerCanvas.addEventListener("touchend", () => this.stopSecretDrag());
this.headerCanvas.addEventListener("touchcancel", () => this.stopSecretDrag());

    }
}

startSecretDrag() {
    this.secretActive = true;
    this.secretDragStart = Date.now();

    clearInterval(this.secretChecker);
    this.secretChecker = setInterval(() => {
        if (!this.secretActive) return;

        const diff = Date.now() - this.secretDragStart;

        if (diff >= 5000) {
            if (!this.secretModeUnlocked) {
                this.unlockSecretMode();  // turn ON
            } else {
                this.exitSecretMode();    // turn OFF
            }
            this.stopSecretDrag();
        }
    }, 200);
}

stopSecretDrag() {
    this.secretActive = false;
    clearInterval(this.secretChecker);
}




    computeMatchPercent(match_score) {
        if (match_score === 0) return 100;
        const minScore = 0.35;
        const maxScore = 0.55;
        let normalized = (maxScore - match_score) / (maxScore - minScore);
        normalized = Math.min(1, Math.max(0, normalized));
        const boosted = Math.pow(normalized, 0.55);
        return Math.round(70 + boosted * 29);
    }
    setupDragAndDrop() {
        const names = ['dragenter', 'dragover', 'dragleave', 'drop'];
        names.forEach(eventName => {
            if (this.uploadArea) this.uploadArea.addEventListener(eventName, this.preventDefaults, false);
            document.body.addEventListener(eventName, this.preventDefaults, false);
        });
        ['dragenter', 'dragover'].forEach(eventName => {
            if (this.uploadArea) this.uploadArea.addEventListener(eventName, () => this.uploadArea.classList.add('drag-over'), false);
        });
        ['dragleave', 'drop'].forEach(eventName => {
            if (this.uploadArea) this.uploadArea.addEventListener(eventName, () => this.uploadArea.classList.remove('drag-over'), false);
        });
        if (this.uploadArea) this.uploadArea.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files && files.length > 0) this.handleFile(files[0]);
        }, false);
    }
    preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }
    handleFileSelect(e) {
        const files = e.target.files;
        if (files && files.length > 0) this.handleFile(files[0]);
    }
    handleFile(file) {
        if (!file || !file.type.startsWith('image/')) {
            this.showSystemError('Please select a valid image file.');
            return;
        }
        if (file.size > 20000000) {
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
        if (!this.previewImage) return;
        this.previewImage.src = imageSrc;
        this.previewImage.style.display = 'block';
        this.previewImage.style.border = '2px dashed var(--primary-color)';
        if (this.uploadPlaceholder) this.uploadPlaceholder.style.display = 'none';
        if (this.clearBtn) this.clearBtn.style.display = 'inline-flex';
        this.userImageSrc = imageSrc;
    }
    clearImage() {
        if (this.previewImage) {
            this.previewImage.src = "";
            this.previewImage.style.display = "none";
            this.previewImage.style.border = "none";
        }
        if (this.uploadPlaceholder) this.uploadPlaceholder.style.display = "flex";
        if (this.clearBtn) this.clearBtn.style.display = "none";
        if (this.fileInput) this.fileInput.value = "";
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
        if (this.resultsPlaceholder) this.resultsPlaceholder.style.display = "flex";
        if (this.resultsDisplay) this.resultsDisplay.style.display = "none";
        if (this.loadingState) this.loadingState.style.display = "none";
        if (this.resultsActions) this.resultsActions.style.display = "none";
        if (this.roastContainer) this.roastContainer.style.display = "none";
        if (this.matchInfo) this.matchInfo.style.display = "none";
        if (this.verifiedBadge) this.verifiedBadge.style.display = "none";
        if (this.matchedImage) this.matchedImage.classList.remove('reveal');
        this.userImageSrc = null;
        this.shareableBlob = null;
        if (this.shareModal) this.shareModal.style.display = "none";
        if (this.collageCanvas) {
            const ctx = this.collageCanvas.getContext("2d");
            ctx.clearRect(0, 0, this.collageCanvas.width, this.collageCanvas.height);
        }
        if (this.roastMessage) this.roastMessage.textContent = "";
        const uploadArea = document.getElementById("uploadArea");
        if (uploadArea) uploadArea.scrollIntoView({ behavior: "smooth", block: "start" });
        if (this.headerCanvas && this.headerCtx) {
            this.particleState.particles = [];
            this.createTextImage();
            this.createInitialParticles();
        }
    }
    async resizeAndProcessImage(file) {
        this.showLoading();
        const delayPromise = new Promise(resolve => setTimeout(resolve, 3000));
        const processingPromise = (async () => {
            try {
                const resizedBlob = await this.resizeImage(file, this.MAX_IMAGE_WIDTH, this.IMAGE_QUALITY);
                return await this.processImage(resizedBlob, file.name);
            } catch (error) {
                return { error: 'Could not resize the image. Please try a smaller file.', isSystemError: true };
            }
        })();
        const [, processResult] = await Promise.all([delayPromise, processingPromise]);
        if (processResult.isSystemError) this.showSystemError(processResult.error);
        else if (processResult.success) this.displayResults(processResult);
        else this.displayAppError(processResult.error || 'An unknown server error occurred.');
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
                    if (blob) resolve(blob);
                    else reject(new Error('Canvas to Blob conversion failed.'));
                }, 'image/jpeg', quality);
            };
            img.onerror = () => {
                URL.revokeObjectURL(img.src);
                reject();
            };
            img.src = URL.createObjectURL(fileOrBlob);
        });
    }
    async processImage(imageBlob, originalFilename) {
        if (!imageBlob) return { error: "Something went wrong. No file to process.", isSystemError: true };
        const formData = new FormData();
        formData.append('file', imageBlob, originalFilename);

        formData.append('secret_mode', this.secretModeUnlocked);
        try {
            const response = await fetch('/find-match', { method: 'POST', body: formData });
            if (!response.ok) {
                const errorData = await response.json().catch(() => ({ error: 'An unknown server error occurred.' }));
                return { success: false, error: errorData.error };
            }
            const data = await response.json();
            return data;
        } catch (error) {
            return { error: 'Cannot connect to the AI server. Please try again.', isSystemError: true };
        }
    }
    showLoading() {
        if (this.resultsPlaceholder) this.resultsPlaceholder.style.display = 'none';
        if (this.resultsDisplay) this.resultsDisplay.style.display = 'none';
        if (this.loadingState) this.loadingState.style.display = 'flex';
        if (this.resultsActions) this.resultsActions.style.display = 'none';
        if (this.roastContainer) this.roastContainer.style.display = 'none';
    }
    scrollToResults() {
        const target = document.getElementById('resultsContent');
        if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    displayResults(data) {
        if (this.loadingState) this.loadingState.style.display = 'none';
        if (this.matchDetails) this.matchDetails.style.display = 'none';
        if (this.matchInfo) this.matchInfo.style.display = 'flex';
        if (this.matchedImage) this.matchedImage.src = data.matched_image_url;
        if (this.matchedImage) this.matchedImage.classList.remove('reveal');
        setTimeout(() => {
            if (this.matchedImage) this.matchedImage.classList.add('reveal');
        }, 50);
        if (data.roast_message) {
            if (this.roastMessage) this.roastMessage.textContent = data.roast_message;
            if (this.roastContainer) this.roastContainer.style.display = 'block';
        }
        if (data.match_score) {
            const percent = this.computeMatchPercent(data.match_score);
            if (this.verifiedPercent) this.verifiedPercent.textContent = `${percent}%`;
            if (this.verifiedBadge) this.verifiedBadge.style.display = 'flex';
        }
        if (this.resultsDisplay) this.resultsDisplay.style.display = 'block';
        if (this.resultsActions) this.resultsActions.style.display = 'flex';
        this.userImageSrc = this.previewImage ? this.previewImage.src : null;
    }
    
    async showSharePreview() {
        if (!this.userImageSrc || !this.matchedImage || !this.matchedImage.src) {
            this.showSystemError("Missing images for collage.");
            return;
        }
        if (this.shareModal) this.shareModal.style.display = 'flex';
        if (this.sharePreviewContent) this.sharePreviewContent.style.display = 'none';
        if (this.sharePreviewLoader) this.sharePreviewLoader.style.display = 'flex';
        try {
            await this.createCollageCanvas();
            this.shareableBlob = await new Promise(resolve => {
                this.collageCanvas.toBlob(resolve, 'image/jpeg', 0.9);
            });
            if (this.sharePreviewLoader) this.sharePreviewLoader.style.display = 'none';
            if (this.sharePreviewContent) this.sharePreviewContent.style.display = 'block';
        } catch (error) {
            this.showSystemError("Failed to create share preview.");
        }
    }
    loadImage(src) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.crossOrigin = "anonymous";
            img.onload = () => resolve(img);
            img.onerror = reject;
            img.src = src;
        });
    }
    unlockSecretMode() {
    if (this.secretModeUnlocked) return;
    this.secretModeUnlocked = true;

    const bgVideo = document.getElementById("bgVideo");
    const bgSource = document.getElementById("bgSource");
    const overlay = document.getElementById("secretOverlay");

    // 1. Show overlay + shine
    overlay.classList.add("active", "shine");

    // 2. Fade out old video
    bgVideo.classList.add("video-fade-out");

    // 3. Swap to secret video after fade
    setTimeout(() => {
        bgSource.src = "/static/video.mp4";  // secret video
        bgVideo.load();
        bgVideo.play();

        bgVideo.classList.remove("video-fade-out");
        bgVideo.classList.add("video-fade-in");
    }, 600);

    // 4. Remove overlay after shine sweep
    setTimeout(() => {
        overlay.classList.remove("active", "shine");
    }, 1500);

    // 5. Fade subtitle after video transition begins
    setTimeout(() => {
       this.toggleSecretSubtitle(true);
    }, 700);
}


    exitSecretMode() {
    const bgVideo = document.getElementById("bgVideo");
    const bgSource = document.getElementById("bgSource");
    const overlay = document.getElementById("secretOverlay");

    overlay.classList.add("active", "shine");

    bgVideo.classList.add("video-fade-out");

    setTimeout(() => {
        bgSource.src = "/static/background.mp4";  // normal mode video
        bgVideo.load();
        bgVideo.play();

        bgVideo.classList.remove("video-fade-out");
        bgVideo.classList.add("video-fade-in");
    }, 600);

    setTimeout(() => {
        overlay.classList.remove("active", "shine");
    }, 1500);

    this.toggleSecretSubtitle(false);

    this.secretModeUnlocked = false;
}



    showSecretPopup(message) {
    const div = document.createElement("div");
    div.className = "secret-popup";
    div.innerText = message;
    document.body.appendChild(div);

    requestAnimationFrame(() => {
        div.classList.add("show");
    });

    setTimeout(() => {
        div.classList.remove("show");
    }, 2600);

    setTimeout(() => {
        div.remove();
    }, 3100);
}



    wrapText(context, text, x, y, maxWidth, lineHeight) {
        const words = text.split(' ');
        let line = '';
        for (let n = 0; n < words.length; n++) {
            let testLine = line + words[n] + ' ';
            let metrics = context.measureText(testLine);
            if (metrics.width > maxWidth && n > 0) {
                context.fillText(line, x, y);
                line = words[n] + ' ';
                y += lineHeight;
            } else {
                line = testLine;
            }
        }
        context.fillText(line, x, y);
    }
    cropToSquare(img, size = 400) {
        const canvas = document.createElement("canvas");
        const ctx = canvas.getContext("2d");
        canvas.width = size;
        canvas.height = size;
        const minSide = Math.min(img.width, img.height);
        const sx = (img.width - minSide) / 2;
        const sy = (img.height - minSide) / 2;
        ctx.drawImage(img, sx, sy, minSide, minSide, 0, 0, size, size);
        return canvas;
    }
    async createCollageCanvas() {
        const canvas = this.collageCanvas;
        const ctx = canvas.getContext('2d');
        const W = 600;
        const H = 470;
        canvas.width = W;
        canvas.height = H;
        const [userImg, matchedImg] = await Promise.all([
            this.loadImage(this.userImageSrc),
            this.loadImage(this.matchedImage.src)
        ]);
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, W, H);
        function autoScale(img, maxW, maxH) {
            const ratio = Math.min(maxW / img.width, maxH / img.height);
            return { w: img.width * ratio, h: img.height * ratio };
        }
        function drawPolaroid(image, cx, cy, maxW, maxH, rotation) {
            const scaled = autoScale(image, maxW, maxH);
            const pad = 12;
            const bottomPad = 30;
            const PW = scaled.w + pad * 2;
            const PH = scaled.h + pad + bottomPad;
            ctx.save();
            ctx.translate(cx, cy);
            ctx.rotate(rotation * Math.PI / 180);
            ctx.shadowColor = "rgba(0,0,0,0.20)";
            ctx.shadowBlur = 18;
            ctx.shadowOffsetY = 8;
            ctx.fillStyle = "#fff";
            ctx.fillRect(-PW/2, -PH/2, PW, PH);
            ctx.shadowColor = "transparent";
            ctx.strokeStyle = "rgba(0,0,0,0.06)";
            ctx.strokeRect(-PW/2, -PH/2, PW, PH);
            ctx.drawImage(image, -scaled.w/2, -scaled.h/2 - bottomPad/3, scaled.w, scaled.h);
            ctx.restore();
        }
        const centerY = 210;
        const userSquare = this.cropToSquare(userImg, 350);
        const matchSquare = this.cropToSquare(matchedImg, 350);
        drawPolaroid(userSquare, W * 0.30, centerY, 230, 200, -5);
        drawPolaroid(matchSquare, W * 0.70, centerY, 230, 200, 5);
        ctx.fillStyle = "#000";
        ctx.textAlign = "center";
        ctx.font = "bold 36px 'Consolas', monospace";
        ctx.fillText("PhotoCOPY", W / 2, H - 40);
        let imgData = ctx.getImageData(0, 0, W, H);
        let d = imgData.data;
        for (let i = 0; i < d.length; i += 4) {
            const g = (Math.random() - 0.5) * 5;
            d[i] += g;
            d[i+1] += g;
            d[i+2] += g;
        }
        ctx.putImageData(imgData, 0, 0);
        const vignette = ctx.createRadialGradient(W/2, H/2, W*0.2, W/2, H/2, W*0.9);
        vignette.addColorStop(0, "rgba(255,255,255,0)");
        vignette.addColorStop(1, "rgba(0,0,0,0.08)");
        ctx.fillStyle = vignette;
        ctx.fillRect(0, 0, W, H);
        const leak = ctx.createLinearGradient(0, 0, W * 0.7, H);
        leak.addColorStop(0, "rgba(255,120,80,0.14)");
        leak.addColorStop(1, "rgba(255,120,80,0)");
        ctx.fillStyle = leak;
        ctx.fillRect(0, 0, W, H);
        imgData = ctx.getImageData(0, 0, W, H);
        d = imgData.data;
        for (let i = 0; i < d.length; i += 100) {
            const t = (Math.random() - 0.5) * 12;
            d[i] += t * 0.15;
            d[i+1] += t * 0.15;
            d[i+2] += t * 0.15;
        }
        ctx.putImageData(imgData, 0, 0);
    }
    async shareNow() {
        if (!this.shareableBlob) {
            this.showSystemError("No collage to share.");
            return;
        }
        const file = new File([this.shareableBlob], 'photocopy_match.jpg', { type: 'image/jpeg' });
        const shareData = {
            title: 'I found my PhotoCOPY!',
            text: `I found my celebrity twin! My AI analysis: "${this.roastMessage ? this.roastMessage.textContent : ''}"\n\nFind your twin at:`,
            url: window.location.href
        };
        const shareDataWithFile = { ...shareData, files: [file] };
        if (navigator.share) {
            if (navigator.canShare && navigator.canShare({ files: [file] })) {
                try { await navigator.share(shareDataWithFile); } catch {}
            } else {
                try { await navigator.share(shareData); } catch {}
            }
        } else {
            alert("Sharing isn't supported on this browser. Use the Download button instead!");
        }
    }
    downloadImage() {
        if (!this.shareableBlob) {
            this.showSystemError("No collage to download.");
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
        if (this.shareModal) this.shareModal.style.display = 'none';
        this.shareableBlob = null;
        if (this.collageCanvas) {
            const ctx = this.collageCanvas.getContext('2d');
            ctx.clearRect(0, 0, this.collageCanvas.width, this.collageCanvas.height);
        }
    }
    resetApplication() {
        this.clearImage();
    }
    displayAppError(message) {
        if (this.loadingState) this.loadingState.style.display = 'none';
        if (this.roastMessage) this.roastMessage.textContent = message;
        if (this.roastContainer) this.roastContainer.style.display = 'block';
        if (this.matchInfo) this.matchInfo.style.display = 'none';
        if (this.resultsDisplay) this.resultsDisplay.style.display = 'block';
        if (this.resultsActions) this.resultsActions.style.display = 'flex';
    }
    showSystemError(message) {
        this.resetResults();
        alert(`Oops! Something went wrong:\n\n${message}`);
    }
    resetResults() {
        if (this.loadingState) this.loadingState.style.display = 'none';
        if (this.resultsDisplay) this.resultsDisplay.style.display = 'none';
        if (this.resultsPlaceholder) this.resultsPlaceholder.style.display = 'flex';
        if (this.resultsActions) this.resultsActions.style.display = 'none';
        if (this.roastContainer) this.roastContainer.style.display = 'none';
    }
    async startCamera() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({ video: true });
            if (this.webcamVideo) this.webcamVideo.srcObject = this.stream;
            if (this.cameraModal) this.cameraModal.style.display = 'flex';
        } catch {
            this.showSystemError("Could not access camera. Please check your browser permissions.");
        }
    }
    stopCamera() {
        if (this.stream) this.stream.getTracks().forEach(track => track.stop());
        this.stream = null;
        if (this.cameraModal) this.cameraModal.style.display = 'none';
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
            const snapshotFile = new File([blob], 'webcam_snapshot.jpg', { type: 'image/jpeg', lastModified: Date.now() });
            this.handleFile(snapshotFile);
            this.scrollToResults();
        }, 'image/jpeg', this.IMAGE_QUALITY);
    }
    initParticleHeader() {
        if (!this.headerCanvas) return;
        this.updateCanvasSize();
        this.createTextImage();
        this.createInitialParticles();
        this.animate();
    }
    updateCanvasSize() {
        const rect = this.headerCanvas.getBoundingClientRect();
        this.headerCanvas.width = rect.width;
        this.headerCanvas.height = rect.height;
        this.particleState.isMobile = window.innerWidth < 768;
    }
    createTextImage() {
        const ctx = this.headerCtx;
        const canvas = this.headerCanvas;
        ctx.save();
        const fontSize = this.particleState.isMobile ? 50 : 70;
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
        ctx.fillStyle = "white";
        ctx.fillText(photoText, startX + (photoWidth / 2), canvas.height / 2);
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
                const isTael = data[index] < 50 && data[index + 1] > 200 && data[index + 2] > 150;
                return {
                    x: x, y: y, baseX: x, baseY: y,
                    size: Math.random() * 1 + 0.5,
                    color: isTael ? "#00E6AE" : "white",
                    scatteredColor: isTael ? "#00E6AE" : "#FFFFFF",
                    life: Math.random() * 100 + 50
                };
            }
        }
        return null;
    }

    changeSubtitleForSecretMode() {
    const subtitle = document.getElementById("subtitle");
    if (!subtitle) return;

    subtitle.classList.remove("fade-in");
    subtitle.classList.add("fade-out");

    setTimeout(() => {
        subtitle.innerText = "Unlock the Other Version of You.";
        subtitle.classList.remove("fade-out");
        subtitle.classList.add("fade-in");
    }, 300);
}

    createInitialParticles() {
        const canvas = this.headerCanvas;
        const baseParticleCount = 3500;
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
        const { x: mouseX, y: mouseY } = state.mousePosition;
        const maxDistance = 120;
        for (let i = 0; i < state.particles.length; i++) {
            const p = state.particles[i];
            const dx = mouseX - (p.x + canvas.getBoundingClientRect().left);
            const dy = mouseY - (p.y + canvas.getBoundingClientRect().top);
            const distance = Math.sqrt(dx * dx + dy * dy);
            if (distance < maxDistance && (state.isTouching || !("ontouchstart" in window))) {
                const force = (maxDistance - distance) / maxDistance;
                const angle = Math.atan2(dy, dx);
                const moveX = Math.cos(angle) * force * 30;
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
                if (newParticle) state.particles[i] = newParticle;
                else { state.particles.splice(i, 1); i--; }
            }
        }
        const baseParticleCount = 3500;
        const targetParticleCount = Math.floor(baseParticleCount * Math.sqrt((canvas.width * canvas.height) / (600 * 120)));
        while (state.particles.length < targetParticleCount) {
            const newParticle = this.createParticle();
            if (newParticle) state.particles.push(newParticle);
            else break;
        }
        state.animationFrameId = requestAnimationFrame(this.animate);
    }
    handleMouseMove(e) {
        this.particleState.mousePosition = { x: e.clientX, y: e.clientY };
    }
    handleTouchMove(e) {
        if (e.touches.length > 0) this.particleState.mousePosition = { x: e.touches[0].clientX, y: e.touches[0].clientY };
    }
    handleTouchStart() { this.particleState.isTouching = true; }
    handleTouchEnd() { this.particleState.isTouching = false; this.particleState.mousePosition = { x: 0, y: 0 }; }
    handleMouseLeave() { if (!("ontouchstart" in window)) this.particleState.mousePosition = { x: 0, y: 0 }; }
    handleResize() {
        this.updateCanvasSize();
        this.createTextImage();
        this.particleState.particles = [];
        this.createInitialParticles();
    }
    toggleSecretSubtitle(isSecret) {
    const subtitle = document.getElementById("subtitle");
    if (!subtitle) return;

    subtitle.classList.remove("fade-in", "fade-out");

    // Fade out old subtitle
    subtitle.classList.add("fade-out");

    setTimeout(() => {
        subtitle.innerText = isSecret
            ? "Unlock the Other Version of You."
            : "Unlock your useless twin—because why not?";

        subtitle.classList.remove("fade-out");
        subtitle.classList.add("fade-in");
    }, 300);
}

}
document.addEventListener('DOMContentLoaded', () => {
    new MovieSelfieMatcher();
    const tag = document.getElementById("coffeeTag");
    const img = document.getElementById("coffeeImg");
    const url = "https://buymeacoffee.com/murugnn9d";
    if (!tag || !img) return;
    let dragging = false;
    let isAnimating = false;
    let startX = 0, startY = 0;
    let offsetX = 0, offsetY = 0;
    let moved = false;
    function vibrate() {
        if (navigator.vibrate) navigator.vibrate([40,30,40]);
    }
    function startAction() {
        if (isAnimating) return;
        isAnimating = true;
        tag.style.transition = "transform 0.15s ease";
        tag.style.transform = "translateY(-50%) scale(1.06)";
        img.classList.add("vibrospin");
        if (/Mobi|Android/i.test(navigator.userAgent)) vibrate();
        setTimeout(() => {
            window.location.href = url;
        }, 900);
    }
    function snapToSide() {
        const r = tag.getBoundingClientRect();
        const mid = window.innerWidth / 2;
        tag.style.transition = "left 0.25s ease, right 0.25s ease, top 0.25s ease, transform 0.25s ease";
        tag.style.transform = "translateY(-50%) scale(1)";
        if (r.left + r.width / 2 < mid) {
            tag.style.left = "10px";
            tag.style.right = "auto";
        } else {
            tag.style.right = "10px";
            tag.style.left = "auto";
        }
        setTimeout(() => { isAnimating = false; img.classList.remove("vibrospin"); }, 400);
    }
    tag.addEventListener("mousedown", (e) => {
        dragging = true;
        moved = false;
        isAnimating = false;
        tag.style.transition = "none";
        const r = tag.getBoundingClientRect();
        offsetX = e.clientX - r.left;
        offsetY = e.clientY - r.top;
        startX = e.clientX;
        startY = e.clientY;
    });
    document.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - startX;
        const dy = e.clientY - startY;
        if (Math.hypot(dx, dy) > 6) moved = true;
        tag.style.left = (e.clientX - offsetX) + "px";
        tag.style.top = (e.clientY - offsetY) + "px";
        tag.style.right = "auto";
    });
    document.addEventListener("mouseup", (e) => {
        if (!dragging) return;
        dragging = false;
        if (moved) snapToSide();
    });
    tag.addEventListener("touchstart", (e) => {
        dragging = true;
        moved = false;
        isAnimating = false;
        tag.style.transition = "none";
        const t = e.touches[0];
        const r = tag.getBoundingClientRect();
        offsetX = t.clientX - r.left;
        offsetY = t.clientY - r.top;
        startX = t.clientX;
        startY = t.clientY;
    }, { passive: true });
    tag.addEventListener("touchmove", (e) => {
        if (!dragging) return;
        const t = e.touches[0];
        const dx = t.clientX - startX;
        const dy = t.clientY - startY;
        if (Math.hypot(dx, dy) > 6) moved = true;
        tag.style.left = (t.clientX - offsetX) + "px";
        tag.style.top = (t.clientY - offsetY) + "px";
        tag.style.right = "auto";
        e.preventDefault();
    }, { passive: false });
    tag.addEventListener("touchend", (e) => {
        if (!dragging) return;
        dragging = false;
        if (moved) snapToSide();
    });
    tag.addEventListener("click", (e) => {
        if (moved) return;
        startAction();
    });
});
