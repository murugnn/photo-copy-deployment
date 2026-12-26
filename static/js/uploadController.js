import { APP_CONFIG } from './config.js';
import { canvasToJpegBlob, loadImageElement } from './api.js';

function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '';
    if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export class UploadController {
    constructor({ onSubmitPhoto, onBackToGallery }) {
        this.overlay = document.getElementById('uploadOverlay');
        this.dropZone = document.getElementById('uploadDropZone');
        this.fileInput = document.getElementById('fileInput');
        this.errorBanner = document.getElementById('errorBanner');
        this.errorText = document.getElementById('errorBannerText');
        this.previewImg = document.getElementById('uploadPreviewImg');
        this.dropFrame = document.getElementById('dropFrame');
        this.dropIdle = document.getElementById('dropIdleState');
        this.fileMeta = document.getElementById('uploadFileMeta');
        this.idleActions = document.getElementById('uploadIdleActions');
        this.selectedActions = document.getElementById('uploadSelectedActions');
        this.editActions = document.getElementById('uploadEditActions');

        this.standardBtn = document.getElementById('modeStandardBtn');
        this.crossBtn = document.getElementById('modeCrossBtn');
        this.modeHint = document.getElementById('modeHint');

        this.cameraModal = document.getElementById('cameraModal');
        this.video = document.getElementById('webcamVideo');
        this.cameraStatus = document.getElementById('cameraStatus');
        this.snapBtn = document.getElementById('snapBtn');
        this.snapshotCanvas = document.getElementById('snapshotCanvas');

        this.onSubmitPhoto = onSubmitPhoto;
        this.onBackToGallery = onBackToGallery;

        this.crossGender = false;
        this.photo = null;
        this.previewUrl = null;
        this.sampleName = null;
        this.selectionSeq = 0;
        this.cameraReq = 0;
        this.dragDepth = 0;

        this.bindEvents();
    }

    bindEvents() {
        document.getElementById('chooseFileBtn')?.addEventListener('click', () => this.fileInput.click());
        document.getElementById('heroChooseCtaBtn')?.addEventListener('click', () => this.fileInput.click());
        document.getElementById('replacePhotoBtn')?.addEventListener('click', () => this.fileInput.click());
        document.getElementById('uploadSampleBtn')?.addEventListener('click', () => this.loadSample());
        document.getElementById('navSampleBtn')?.addEventListener('click', () => this.loadSample());
        document.getElementById('navCameraBtn')?.addEventListener('click', () => this.openCamera());
        document.getElementById('removePhotoBtn')?.addEventListener('click', () => this.clearPhoto());
        document.getElementById('submitMatchBtn')?.addEventListener('click', () => this.triggerSubmit());
        document.getElementById('errorBannerClose')?.addEventListener('click', () => this.clearError());

        this.fileInput.addEventListener('change', () => {
            const file = this.fileInput.files?.[0];
            this.fileInput.value = '';
            if (file) this.handleFile(file);
        });

        this.standardBtn.addEventListener('click', () => this.setCrossGender(false));
        this.crossBtn.addEventListener('click', () => this.setCrossGender(true));
        document.getElementById('modeBar').addEventListener('keydown', (e) => {
            if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) return;
            e.preventDefault();
            const next = e.key === 'End' || (e.key !== 'Home' && !this.crossGender);
            this.setCrossGender(next);
            (next ? this.crossBtn : this.standardBtn).focus();
        });

        for (const id of ['openCameraBtn', 'replaceCameraBtn']) {
            document.getElementById(id).addEventListener('click', () => this.openCamera());
        }
        document.getElementById('closeCameraX').addEventListener('click', () => this.cameraModal.close());
        document.getElementById('cancelCameraBtn').addEventListener('click', () => this.cameraModal.close());
        this.snapBtn.addEventListener('click', () => this.captureFrame());
        this.cameraModal.addEventListener('close', () => this.stopCamera());
        this.cameraModal.addEventListener('click', (e) => {
            if (e.target === this.cameraModal) this.cameraModal.close();
        });
        window.addEventListener('pagehide', () => {
            this.stopCamera();
            if (this.cameraModal.open) this.cameraModal.close();
        });

        // Drag and drop on overlay
        this.overlay.addEventListener('dragenter', (e) => {
            if (!e.dataTransfer?.types.includes('Files')) return;
            e.preventDefault();
            this.dragDepth += 1;
            this.dropZone.classList.add('drag-over');
        });
        this.overlay.addEventListener('dragover', (e) => {
            if (!e.dataTransfer?.types.includes('Files')) return;
            e.preventDefault();
            e.dataTransfer.dropEffect = 'copy';
        });
        this.overlay.addEventListener('dragleave', () => {
            this.dragDepth = Math.max(0, this.dragDepth - 1);
            if (!this.dragDepth) this.dropZone.classList.remove('drag-over');
        });
        this.overlay.addEventListener('drop', (e) => {
            e.preventDefault();
            this.dragDepth = 0;
            this.dropZone.classList.remove('drag-over');
            const [file] = e.dataTransfer?.files || [];
            if (file) this.handleFile(file);
        });
    }

    setCrossGender(enabled) {
        this.crossGender = Boolean(enabled);
        this.standardBtn.setAttribute('aria-checked', String(!this.crossGender));
        this.crossBtn.setAttribute('aria-checked', String(this.crossGender));
        this.standardBtn.tabIndex = this.crossGender ? -1 : 0;
        this.crossBtn.tabIndex = this.crossGender ? 0 : -1;
        this.modeHint.textContent = this.crossGender
            ? 'Search a different appearance group for structural lookalikes.'
            : 'Search the full gallery for your closest lookalikes.';
    }

    showError(message) {
        this.errorText.textContent = message;
        this.errorBanner.hidden = false;
    }

    clearError() {
        this.errorBanner.hidden = true;
        this.errorText.textContent = '';
    }

    handleFile(file) {
        const looksSupported = APP_CONFIG.acceptedMimeTypes.has(file.type)
            || (file.type === '' && /\.(?:jpe?g|png|webp)$/i.test(file.name));
        if (!looksSupported) {
            this.showError('Choose a JPG, PNG, or WebP photograph.');
            return;
        }
        const limit = Number(this.fileInput.dataset.maxBytes || 16777216);
        if (file.size > limit) {
            this.showError(`Choose a photograph under ${Math.floor(limit / 1048576)} MB.`);
            return;
        }
        this.selectBlob(file, file.name, null);
    }

    async loadSample() {
        const sampleBtn = document.getElementById('uploadSampleBtn');
        const url = sampleBtn?.dataset.sample || '/static/studio/sample-mae-jemison.jpg';
        const name = sampleBtn?.dataset.sampleName || 'Mae Jemison';
        this.clearError();
        try {
            const resp = await fetch(url, { signal: AbortSignal.timeout(12000) });
            if (!resp.ok) throw new Error('Sample unavailable');
            const blob = await resp.blob();
            await this.selectBlob(blob, `${name}.jpg`, name);
        } catch {
            this.showError('Sample portrait could not load. Please select your own photograph.');
        }
    }

    async selectBlob(blob, labelName, sampleName = null) {
        const seq = ++this.selectionSeq;
        const url = URL.createObjectURL(blob);
        let decoded;
        try {
            decoded = await loadImageElement(url);
        } catch {
            URL.revokeObjectURL(url);
            if (seq === this.selectionSeq) {
                this.showError('Could not read that photograph. Try another JPG, PNG, or WebP file.');
            }
            return;
        }
        if (seq !== this.selectionSeq) {
            URL.revokeObjectURL(url);
            return;
        }
        if (this.previewUrl) URL.revokeObjectURL(this.previewUrl);
        this.previewUrl = url;
        this.photo = blob;
        this.sampleName = sampleName;

        this.previewImg.src = url;
        if (typeof this.previewImg.decode === 'function') {
            await this.previewImg.decode().catch(() => {});
        }
        if (seq !== this.selectionSeq) return;

        this.previewImg.hidden = false;
        if (this.dropFrame) this.dropFrame.hidden = false;
        this.dropIdle.hidden = true;
        this.dropZone.classList.add('has-preview');
        document.getElementById('chooseFileBtn')?.setAttribute('aria-label', 'Click or drop to replace selected portrait');
        this.idleActions.hidden = true;
        this.selectedActions.hidden = false;
        this.editActions.hidden = false;

        const parts = [
            labelName || 'Selected portrait',
            decoded?.naturalWidth ? `${decoded.naturalWidth}×${decoded.naturalHeight}` : '',
            formatBytes(blob.size),
        ].filter(Boolean);
        this.fileMeta.textContent = parts.join(' · ');
        this.fileMeta.hidden = false;
        this.clearError();
        document.getElementById('submitMatchBtn')?.focus();
    }

    clearPhoto() {
        this.selectionSeq += 1;
        if (this.previewUrl) URL.revokeObjectURL(this.previewUrl);
        this.previewUrl = null;
        this.photo = null;
        this.sampleName = null;
        this.previewImg.removeAttribute('src');
        this.previewImg.hidden = true;
        if (this.dropFrame) this.dropFrame.hidden = true;
        this.dropIdle.hidden = false;
        this.dropZone.classList.remove('has-preview');
        document.getElementById('chooseFileBtn')?.setAttribute('aria-label', 'Drop portrait photo here or click to choose');
        this.fileMeta.hidden = true;
        this.fileMeta.textContent = '';
        this.idleActions.hidden = false;
        this.selectedActions.hidden = true;
        this.editActions.hidden = true;
        this.clearError();
    }

    triggerSubmit() {
        if (!this.photo || !this.previewUrl) {
            this.showError('Choose a clear photograph first.');
            return;
        }
        this.onSubmitPhoto?.({
            photo: this.photo,
            previewUrl: this.previewUrl,
            sampleName: this.sampleName,
            crossGender: this.crossGender,
        });
    }

    async openCamera() {
        if (!navigator.mediaDevices?.getUserMedia) {
            this.showError('Camera capture requires HTTPS or localhost. Choose a photograph instead.');
            return;
        }
        const req = ++this.cameraReq;
        this.snapBtn.disabled = true;
        this.cameraStatus.hidden = false;
        this.cameraStatus.textContent = 'Waiting for camera permission…';
        this.cameraModal.showModal();
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user', width: { ideal: 960 } },
                audio: false,
            });
            if (!this.cameraModal.open || req !== this.cameraReq) {
                stream.getTracks().forEach((t) => t.stop());
                return;
            }
            this.video.srcObject = stream;
            await this.video.play();
            if (req === this.cameraReq) {
                const ready = Boolean(this.video.videoWidth);
                this.snapBtn.disabled = !ready;
                this.cameraStatus.hidden = ready;
                if (!ready) this.cameraStatus.textContent = 'No camera stream detected.';
            }
        } catch {
            if (req === this.cameraReq && this.cameraModal.open) {
                this.cameraModal.close();
                this.showError('Camera access was blocked or unavailable. Choose a photo file instead.');
            }
        }
    }

    stopCamera() {
        this.cameraReq += 1;
        this.video.srcObject?.getTracks().forEach((t) => t.stop());
        this.video.srcObject = null;
        this.snapBtn.disabled = true;
    }

    async captureFrame() {
        if (!this.video.videoWidth || !this.video.videoHeight) return;
        const scale = Math.min(1, APP_CONFIG.imageMaxDimension / Math.max(this.video.videoWidth, this.video.videoHeight));
        this.snapshotCanvas.width = Math.round(this.video.videoWidth * scale);
        this.snapshotCanvas.height = Math.round(this.video.videoHeight * scale);
        const ctx = this.snapshotCanvas.getContext('2d');
        ctx.translate(this.snapshotCanvas.width, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(this.video, 0, 0, this.snapshotCanvas.width, this.snapshotCanvas.height);
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        this.cameraModal.close();
        try {
            const blob = await canvasToJpegBlob(this.snapshotCanvas);
            this.snapshotCanvas.width = 0;
            await this.selectBlob(blob, 'Camera portrait.jpg', null);
        } catch {
            this.snapshotCanvas.width = 0;
            this.showError('Could not capture portrait. Try uploading a photo.');
        }
    }
}
