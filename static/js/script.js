(() => {
  const bodyData = document.body ? document.body.dataset : {};
  const cfg = window.GLOBALFLAG_CONFIG || {
    maxUploadBytes: Number(bodyData.maxUploadBytes) || 8 * 1024 * 1024,
    allowedExtensions: bodyData.allowedExtensions
      ? bodyData.allowedExtensions.split(",").filter(Boolean)
      : ["png", "jpg", "jpeg", "webp", "bmp"],
    flagBaseUrl: bodyData.flagBaseUrl || "/static/flags/",
    initialDeviceToken: bodyData.deviceToken || "",
  };

  // Device-Specific History Scope (signed token persisted locally on device)
  const DEVICE_TOKEN_KEY = "globalflag_device_token";
  const PREDICT_TIMEOUT_MS = 45000;
  const deviceFresh = bodyData.deviceFresh === "1";

  let activeDeviceToken = (() => {
    try {
      const stored = localStorage.getItem(DEVICE_TOKEN_KEY);
      if (stored && stored.includes(".")) {
        return stored;
      }
      if (cfg.initialDeviceToken) {
        localStorage.setItem(DEVICE_TOKEN_KEY, cfg.initialDeviceToken);
        return cfg.initialDeviceToken;
      }
    } catch (_e) {
      // Ignore storage restrictions; HttpOnly cookie remains active
    }
    return cfg.initialDeviceToken || "";
  })();

  function setStoredDeviceToken(token) {
    if (!token || typeof token !== "string") return;
    activeDeviceToken = token.trim();
    try {
      localStorage.setItem(DEVICE_TOKEN_KEY, activeDeviceToken);
    } catch (_e) {
      // Ignore storage restrictions
    }
  }

  function deviceHeaders(extra = {}) {
    return activeDeviceToken
      ? { ...extra, "X-Device-Token": activeDeviceToken }
      : { ...extra };
  }

  async function syncDeviceSession({ forceRefresh = false } = {}) {
    try {
      const resp = await fetch("/device/session", {
        method: "GET",
        credentials: "same-origin",
        headers: forceRefresh ? {} : deviceHeaders(),
      });
      if (resp.status === 403 && !forceRefresh) {
        console.warn("[GlobalFlag] Device token rejected (403); refreshing session.");
        return syncDeviceSession({ forceRefresh: true });
      }
      if (!resp.ok) {
        console.warn("[GlobalFlag] /device/session returned", resp.status);
        return activeDeviceToken;
      }
      const data = await resp.json().catch(() => null);
      if (data && data.device_token) {
        setStoredDeviceToken(data.device_token);
      }
    } catch (err) {
      console.warn("[GlobalFlag] /device/session sync failed:", err);
    }
    return activeDeviceToken;
  }

  // Only call /device/session when browser lacked a valid cookie or local token
  if (!activeDeviceToken || deviceFresh) {
    syncDeviceSession();
  }

  // Theme & Mercury Toggle
  const rootEl = document.documentElement;
  const themeToggle = document.getElementById("theme-toggle");

  function applyTheme(theme) {
    const isDark = theme !== "light";
    rootEl.setAttribute("data-theme", isDark ? "dark" : "light");
    if (themeToggle) {
      themeToggle.setAttribute("aria-checked", isDark ? "true" : "false");
      themeToggle.setAttribute(
        "aria-label",
        isDark ? "Switch to light theme" : "Switch to dark theme"
      );
    }
    try {
      localStorage.setItem("globalflag_theme", isDark ? "dark" : "light");
    } catch (_e) {
      // Ignore storage failures
    }
  }

  const savedTheme = (() => {
    try {
      return localStorage.getItem("globalflag_theme");
    } catch (_e) {
      return null;
    }
  })();
  applyTheme(savedTheme || "dark");

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const current = rootEl.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  // Liquid Tabs Navigation
  const tabButtons = Array.from(document.querySelectorAll(".liquid-tab"));
  const tabPanels = {
    home: document.getElementById("panel-home"),
    history: document.getElementById("panel-history"),
    about: document.getElementById("panel-about"),
  };
  const liquidIndicator = document.getElementById("liquid-indicator");
  const brandHomeLink = document.getElementById("brand-home-link");
  const panelsViewport = document.getElementById("panels-viewport");

  function updateLiquidIndicator(activeBtn) {
    if (!activeBtn || !liquidIndicator) return;
    const offsetLeft = activeBtn.offsetLeft - 4;
    liquidIndicator.style.width = `${activeBtn.offsetWidth}px`;
    liquidIndicator.style.transform = `translateX(${Math.max(0, offsetLeft)}px)`;
  }

  function switchTab(tabName) {
    const activeBtn = tabButtons.find((b) => b.dataset.tab === tabName);
    if (!activeBtn) return;

    tabButtons.forEach((btn) => {
      const selected = btn === activeBtn;
      btn.classList.toggle("is-active", selected);
      btn.setAttribute("aria-selected", selected ? "true" : "false");
    });

    Object.entries(tabPanels).forEach(([key, panel]) => {
      const isTarget = key === tabName;
      panel.classList.toggle("hidden", !isTarget);
      panel.classList.toggle("is-active", isTarget);
    });

    if (panelsViewport) {
      panelsViewport.scrollTop = 0;
    }

    updateLiquidIndicator(activeBtn);

    if (tabName === "history") {
      fetchHistory();
    }
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        const next = tabButtons[(idx + 1) % tabButtons.length];
        next.focus();
        switchTab(next.dataset.tab);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const prev = tabButtons[(idx - 1 + tabButtons.length) % tabButtons.length];
        prev.focus();
        switchTab(prev.dataset.tab);
      }
    });
  });

  if (brandHomeLink) {
    brandHomeLink.addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("home");
    });
  }

  window.addEventListener("resize", () => {
    const activeBtn = tabButtons.find((b) => b.classList.contains("is-active"));
    updateLiquidIndicator(activeBtn);
    if (typeof isCropModalOpen === "function" && isCropModalOpen()) {
      layoutCropStage();
      renderCropSelection();
    }
  });

  // Toast Notifications
  const toastContainer = document.getElementById("toast-container");
  function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type === "error" ? "toast-error" : ""}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 3600);
  }

  // Stage & Composer Elements
  const stageIdle = document.getElementById("stage-idle");
  const stageScanning = document.getElementById("stage-scanning");
  const stageResult = document.getElementById("stage-result");
  const scanPreviewImg = document.getElementById("scan-preview-img");

  const resultIdentified = document.getElementById("result-identified");
  const resultUnidentifiable = document.getElementById("result-unidentifiable");
  const resultCountryName = document.getElementById("result-country-name");
  const resultFlagStatus = document.getElementById("result-flag-status");
  const copyCountryBtn = document.getElementById("copy-country-btn");
  const copyCountryFeedback = document.getElementById("copy-country-feedback");
  const resultFlagImg = document.getElementById("result-flag-img");
  const resultFlagFallback = document.getElementById("result-flag-fallback");
  const unidentifiableMessage = document.getElementById("unidentifiable-message");
  const unidentifiableReason = document.getElementById("unidentifiable-reason");
  const diagnosticDims = document.getElementById("diagnostic-dims");
  const unidentifiableDims = document.getElementById("unidentifiable-dims");
  const resultConfidencePct = document.getElementById("result-confidence-pct");
  const resultConfidenceBar = document.getElementById("result-confidence-bar");
  const confidenceRingCircle = document.getElementById("confidence-ring-circle");
  const scanAnotherBtn = document.getElementById("scan-another-btn");
  const retryAnotherBtn = document.getElementById("retry-another-btn");

  const composerBox = document.getElementById("composer-box");
  const fileInput = document.getElementById("file-input");
  const attachBtn = document.getElementById("attach-btn");
  const composerDropPrompt = document.getElementById("composer-drop-prompt");
  const composerPromptText = document.getElementById("composer-prompt-text");
  const composerPreviewRow = document.getElementById("composer-preview-row");
  const composerThumbImg = document.getElementById("composer-thumb-img");
  const composerFileName = document.getElementById("composer-file-name");
  const composerFileSize = document.getElementById("composer-file-size");
  const composerCroppedBadge = document.getElementById("composer-cropped-badge");
  const cropFlagBtn = document.getElementById("crop-flag-btn");
  const restoreOriginalBtn = document.getElementById("restore-original-btn");
  const removeImageBtn = document.getElementById("remove-image-btn");
  const clearComposerBtn = document.getElementById("clear-composer-btn");
  const sendBtn = document.getElementById("send-btn");

  const cropModal = document.getElementById("crop-modal");
  const cropViewport = document.getElementById("crop-viewport");
  const cropImageWrap = document.getElementById("crop-image-wrap");
  const cropSourceImg = document.getElementById("crop-source-img");
  const cropSelection = document.getElementById("crop-selection");
  const cropLiveCanvas = document.getElementById("crop-live-canvas");
  const cropDimsLabel = document.getElementById("crop-dims-label");
  const cropCloseBtn = document.getElementById("crop-close-btn");
  const cropResetBtn = document.getElementById("crop-reset-btn");
  const cropCancelBtn = document.getElementById("crop-cancel-btn");
  const cropApplyBtn = document.getElementById("crop-apply-btn");

  // 3D Disclaimer Modal (Strictly per page load / refresh; never persisted across reloads)
  const disclaimerModal = document.getElementById("disclaimer-modal");
  const disclaimerAgreeBtn = document.getElementById("disclaimer-agree-btn");
  const disclaimerCloseBtn = document.getElementById("disclaimer-close-btn");
  const openDisclaimerFromAboutBtn = document.getElementById("open-disclaimer-from-about-btn");
  let disclaimerDismissedInPage = false;

  function isDisclaimerOpen() {
    return Boolean(disclaimerModal && !disclaimerModal.classList.contains("hidden"));
  }

  function showDisclaimerModal() {
    if (!disclaimerModal) return;
    disclaimerModal.classList.remove("hidden");
    if (disclaimerAgreeBtn) {
      requestAnimationFrame(() => disclaimerAgreeBtn.focus());
    }
  }

  function closeDisclaimerModal() {
    if (!disclaimerModal) return;
    disclaimerDismissedInPage = true;
    disclaimerModal.classList.add("hidden");
  }

  if (disclaimerAgreeBtn) {
    disclaimerAgreeBtn.addEventListener("click", closeDisclaimerModal);
  }
  if (disclaimerCloseBtn) {
    disclaimerCloseBtn.addEventListener("click", closeDisclaimerModal);
  }
  if (openDisclaimerFromAboutBtn) {
    openDisclaimerFromAboutBtn.addEventListener("click", showDisclaimerModal);
  }

  if (!disclaimerDismissedInPage) {
    showDisclaimerModal();
  }

  let originalFile = null;
  let originalObjectUrl = null;
  let croppedFile = null;
  let croppedObjectUrl = null;
  let selectedFile = null;
  let appliedCropNorm = null;
  let draftCropNorm = { x: 0.125, y: 0.125, w: 0.75, h: 0.75 };
  let cropStageDims = { width: 0, height: 0 };
  let activeCropDrag = null;
  let isScanning = false;
  let activeController = null;
  let copyFeedbackTimer = null;

  function activePreviewUrl() {
    return croppedFile && croppedObjectUrl ? croppedObjectUrl : originalObjectUrl;
  }

  function isCropModalOpen() {
    return Boolean(cropModal && !cropModal.classList.contains("hidden"));
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  const MIME_TO_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/bmp": "bmp",
  };

  function validateFileClient(file) {
    if (!file) return "Please select an image file.";
    const parts = (file.name || "").split(".");
    let ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
    if (!ext && file.type) {
      ext = MIME_TO_EXT[file.type.toLowerCase()] || "";
    }
    if (!cfg.allowedExtensions.includes(ext)) {
      return `Unsupported format '.${ext || "unknown"}'. Allowed: ${cfg.allowedExtensions.join(", ").toUpperCase()}.`;
    }
    if (file.size === 0) {
      return "The selected file is empty.";
    }
    if (file.size > cfg.maxUploadBytes) {
      return `Image exceeds the ${(cfg.maxUploadBytes / (1024 * 1024)).toFixed(0)} MB limit.`;
    }
    return null;
  }

  function showStage(mode) {
    stageIdle.classList.toggle("hidden", mode !== "idle");
    stageScanning.classList.toggle("hidden", mode !== "scanning");
    stageScanning.classList.toggle("is-scanning", mode === "scanning");
    stageResult.classList.toggle("hidden", mode !== "result");
  }

  function stopScanningAnimation() {
    stageScanning.classList.remove("is-scanning");
  }

  function setControlsLocked(locked) {
    if (attachBtn) attachBtn.disabled = locked;
    if (cropFlagBtn) cropFlagBtn.disabled = locked || !originalFile;
    if (restoreOriginalBtn) restoreOriginalBtn.disabled = locked || !croppedFile;
    if (sendBtn) sendBtn.disabled = locked || !selectedFile;
  }

  function updateComposerPreview(file, url, isCroppedState) {
    composerFileName.textContent = file.name;
    composerFileSize.textContent = formatBytes(file.size);
    composerThumbImg.onload = () => {
      if (selectedFile === file && composerThumbImg.naturalWidth && composerThumbImg.naturalHeight) {
        const suffix = isCroppedState ? " (cropped)" : "";
        composerFileSize.textContent = `${formatBytes(file.size)} • ${composerThumbImg.naturalWidth}×${composerThumbImg.naturalHeight}${suffix}`;
      }
    };
    composerThumbImg.src = url;
    if (composerCroppedBadge) {
      composerCroppedBadge.classList.toggle("hidden", !isCroppedState);
    }
    if (restoreOriginalBtn) {
      restoreOriginalBtn.classList.toggle("hidden", !isCroppedState);
      restoreOriginalBtn.disabled = isScanning || !isCroppedState;
    }
    if (cropFlagBtn) {
      cropFlagBtn.disabled = isScanning || !originalFile;
    }
    composerPreviewRow.classList.remove("hidden");
    clearComposerBtn.classList.remove("hidden");
    composerPromptText.textContent = isCroppedState
      ? "Cropped flag ready — press Enter or Send to identify country."
      : "Ready to scan — press Enter or Send to identify country.";
    sendBtn.disabled = isScanning || !selectedFile;
  }

  function closeCropModal() {
    if (!cropModal) return;
    activeCropDrag = null;
    cropModal.classList.add("hidden");
  }

  function clearSelectedImage({ resetStage = true } = {}) {
    if (isScanning && activeController) {
      activeController.abort();
    }
    closeCropModal();
    originalFile = null;
    croppedFile = null;
    selectedFile = null;
    appliedCropNorm = null;
    fileInput.value = "";
    if (originalObjectUrl) {
      URL.revokeObjectURL(originalObjectUrl);
      originalObjectUrl = null;
    }
    if (croppedObjectUrl) {
      URL.revokeObjectURL(croppedObjectUrl);
      croppedObjectUrl = null;
    }
    composerThumbImg.removeAttribute("src");
    scanPreviewImg.removeAttribute("src");
    if (cropSourceImg) cropSourceImg.removeAttribute("src");
    composerFileName.textContent = "";
    composerFileSize.textContent = "";
    if (composerCroppedBadge) composerCroppedBadge.classList.add("hidden");
    if (restoreOriginalBtn) restoreOriginalBtn.classList.add("hidden");
    composerPreviewRow.classList.add("hidden");
    clearComposerBtn.classList.add("hidden");
    composerPromptText.textContent = "Drop, paste (Ctrl+V), or click to attach a flag image...";
    sendBtn.disabled = true;

    if (resetStage) {
      stopScanningAnimation();
      resultIdentified.classList.add("hidden");
      resultUnidentifiable.classList.add("hidden");
      if (copyCountryFeedback) copyCountryFeedback.classList.add("hidden");
      showStage("idle");
    }
  }

  function handleFileSelection(file) {
    if (isScanning) return;
    const err = validateFileClient(file);
    if (err) {
      showToast(err, "error");
      return;
    }

    closeCropModal();
    if (originalObjectUrl) URL.revokeObjectURL(originalObjectUrl);
    if (croppedObjectUrl) URL.revokeObjectURL(croppedObjectUrl);

    const mimeExt = MIME_TO_EXT[(file.type || "").toLowerCase()];
    const hasExt = (file.name || "").includes(".");
    const normalizedFile =
      !hasExt && mimeExt
        ? new File([file], `${file.name || "flag_upload"}.${mimeExt}`, {
            type: file.type,
          })
        : file;

    originalFile = normalizedFile;
    originalObjectUrl = URL.createObjectURL(normalizedFile);
    croppedFile = null;
    croppedObjectUrl = null;
    selectedFile = originalFile;
    appliedCropNorm = null;

    console.info("[GlobalFlag] Selected image:", normalizedFile.name, normalizedFile.size, "bytes");
    updateComposerPreview(originalFile, originalObjectUrl, false);

    // Return to Home tab & idle stage if user picks a new image from any view
    if (tabPanels.home && !tabPanels.home.classList.contains("is-active")) {
      switchTab("home");
    }
    resultIdentified.classList.add("hidden");
    resultUnidentifiable.classList.add("hidden");
    showStage("idle");
  }

  function restoreOriginalImage({ silent = false } = {}) {
    if (!originalFile || isScanning) return;
    if (croppedObjectUrl) {
      URL.revokeObjectURL(croppedObjectUrl);
      croppedObjectUrl = null;
    }
    croppedFile = null;
    selectedFile = originalFile;
    appliedCropNorm = null;
    updateComposerPreview(originalFile, originalObjectUrl, false);

    resultIdentified.classList.add("hidden");
    resultUnidentifiable.classList.add("hidden");
    showStage("idle");
    if (!silent) {
      showToast("Original uploaded image restored.");
    }
  }

  function clampCropNorm(rect) {
    const natW = cropSourceImg.naturalWidth || 224;
    const natH = cropSourceImg.naturalHeight || 224;
    const minNat = 32;
    const minW = Math.min(1, Math.max(natW > minNat ? minNat / natW : 1, 18 / Math.max(1, cropStageDims.width)));
    const minH = Math.min(1, Math.max(natH > minNat ? minNat / natH : 1, 18 / Math.max(1, cropStageDims.height)));

    let w = Math.max(minW, Math.min(1, rect.w));
    let h = Math.max(minH, Math.min(1, rect.h));
    let x = Math.max(0, Math.min(1 - w, rect.x));
    let y = Math.max(0, Math.min(1 - h, rect.y));
    return { x, y, w, h };
  }

  function layoutCropStage() {
    if (!cropViewport || !cropImageWrap || !cropSourceImg) return;
    const natW = cropSourceImg.naturalWidth;
    const natH = cropSourceImg.naturalHeight;
    if (!natW || !natH) return;

    const availW = Math.max(120, cropViewport.clientWidth - 20);
    const availH = Math.max(120, cropViewport.clientHeight - 20);
    const scale = Math.min(availW / natW, availH / natH);
    const dispW = Math.max(48, Math.round(natW * scale));
    const dispH = Math.max(48, Math.round(natH * scale));

    cropStageDims = { width: dispW, height: dispH };
    cropImageWrap.style.width = `${dispW}px`;
    cropImageWrap.style.height = `${dispH}px`;
  }

  function getNaturalCropRect(normRect) {
    const natW = cropSourceImg.naturalWidth || 0;
    const natH = cropSourceImg.naturalHeight || 0;
    if (!natW || !natH) return { sx: 0, sy: 0, sw: 0, sh: 0 };
    const sx = Math.max(0, Math.min(natW - 1, Math.round(normRect.x * natW)));
    const sy = Math.max(0, Math.min(natH - 1, Math.round(normRect.y * natH)));
    const sw = Math.max(1, Math.min(natW - sx, Math.round(normRect.w * natW)));
    const sh = Math.max(1, Math.min(natH - sy, Math.round(normRect.h * natH)));
    return { sx, sy, sw, sh };
  }

  function renderLiveCropPreview() {
    if (!cropLiveCanvas || !cropSourceImg || !cropSourceImg.naturalWidth) return;
    const ctx = cropLiveCanvas.getContext("2d");
    if (!ctx) return;

    const { sx, sy, sw, sh } = getNaturalCropRect(draftCropNorm);
    const cw = cropLiveCanvas.width;
    const ch = cropLiveCanvas.height;
    ctx.fillStyle = "#07090d";
    ctx.fillRect(0, 0, cw, ch);

    if (sw > 0 && sh > 0) {
      const s = Math.min(cw / sw, ch / sh);
      const dw = Math.max(1, Math.round(sw * s));
      const dh = Math.max(1, Math.round(sh * s));
      const dx = Math.floor((cw - dw) / 2);
      const dy = Math.floor((ch - dh) / 2);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(cropSourceImg, sx, sy, sw, sh, dx, dy, dw, dh);
    }

    if (cropDimsLabel) {
      const isFull =
        draftCropNorm.x <= 0.005 &&
        draftCropNorm.y <= 0.005 &&
        draftCropNorm.w >= 0.99 &&
        draftCropNorm.h >= 0.99;
      cropDimsLabel.textContent = isFull
        ? `${sw} × ${sh} px (Full image)`
        : `${sw} × ${sh} px (Selected flag)`;
    }
  }

  function renderCropSelection() {
    if (!cropSelection || !cropStageDims.width || !cropStageDims.height) return;
    draftCropNorm = clampCropNorm(draftCropNorm);
    cropSelection.style.left = `${(draftCropNorm.x * cropStageDims.width).toFixed(1)}px`;
    cropSelection.style.top = `${(draftCropNorm.y * cropStageDims.height).toFixed(1)}px`;
    cropSelection.style.width = `${(draftCropNorm.w * cropStageDims.width).toFixed(1)}px`;
    cropSelection.style.height = `${(draftCropNorm.h * cropStageDims.height).toFixed(1)}px`;
    renderLiveCropPreview();
  }

  function openCropModal() {
    if (!originalFile || !originalObjectUrl || isScanning || !cropModal) return;
    draftCropNorm = appliedCropNorm
      ? { ...appliedCropNorm }
      : { x: 0.125, y: 0.125, w: 0.75, h: 0.75 };

    cropModal.classList.remove("hidden");
    const syncLayout = () => {
      layoutCropStage();
      renderCropSelection();
    };
    if (cropSourceImg.src === originalObjectUrl && cropSourceImg.naturalWidth > 0) {
      requestAnimationFrame(syncLayout);
    } else {
      cropSourceImg.onload = () => requestAnimationFrame(syncLayout);
      cropSourceImg.src = originalObjectUrl;
    }
  }

  function resetDraftCrop() {
    draftCropNorm = { x: 0, y: 0, w: 1, h: 1 };
    renderCropSelection();
  }

  function applyFlagCrop() {
    if (!originalFile || !cropSourceImg.naturalWidth || !cropSourceImg.naturalHeight) {
      closeCropModal();
      return;
    }

    const isFullFrame =
      draftCropNorm.x <= 0.005 &&
      draftCropNorm.y <= 0.005 &&
      draftCropNorm.w >= 0.99 &&
      draftCropNorm.h >= 0.99;

    if (isFullFrame) {
      closeCropModal();
      if (croppedFile) {
        restoreOriginalImage({ silent: false });
      }
      return;
    }

    const natW = cropSourceImg.naturalWidth;
    const natH = cropSourceImg.naturalHeight;
    const { sx, sy, sw, sh } = getNaturalCropRect(draftCropNorm);

    if (sw < Math.min(natW, 32) || sh < Math.min(natH, 32)) {
      showToast("Selected region is too small (minimum 32×32 px).", "error");
      return;
    }

    const offscreen = document.createElement("canvas");
    offscreen.width = sw;
    offscreen.height = sh;
    const ctx = offscreen.getContext("2d");
    if (!ctx) {
      showToast("Browser canvas unavailable for cropping.", "error");
      return;
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(cropSourceImg, sx, sy, sw, sh, 0, 0, sw, sh);

    const origType = (originalFile.type || "").toLowerCase();
    let outMime = "image/png";
    let outExt = "png";
    let quality = 0.95;
    if (origType === "image/jpeg" || origType === "image/jpg") {
      outMime = "image/jpeg";
      outExt = "jpg";
    } else if (origType === "image/webp") {
      outMime = "image/webp";
      outExt = "webp";
    }

    const baseName = (originalFile.name || "flag").replace(/\.[^.]+$/, "");
    const outName = `${baseName}_cropped.${outExt}`;

    offscreen.toBlob(
      (blob) => {
        if (!blob) {
          showToast("Unable to export cropped image.", "error");
          return;
        }
        if (blob.size > cfg.maxUploadBytes) {
          showToast(
            `Cropped image exceeds the ${(cfg.maxUploadBytes / (1024 * 1024)).toFixed(0)} MB limit.`,
            "error"
          );
          return;
        }

        const newFile = new File([blob], outName, { type: outMime });
        if (croppedObjectUrl) {
          URL.revokeObjectURL(croppedObjectUrl);
        }
        croppedFile = newFile;
        croppedObjectUrl = URL.createObjectURL(newFile);
        selectedFile = croppedFile;
        appliedCropNorm = { ...draftCropNorm };

        updateComposerPreview(croppedFile, croppedObjectUrl, true);
        closeCropModal();

        resultIdentified.classList.add("hidden");
        resultUnidentifiable.classList.add("hidden");
        showStage("idle");
        showToast("Flag crop applied. Ready to scan.");
      },
      outMime,
      quality
    );
  }

  if (resultFlagImg) {
    resultFlagImg.addEventListener("error", () => {
      resultFlagImg.classList.add("hidden");
      if (resultFlagFallback) resultFlagFallback.classList.remove("hidden");
    });
    resultFlagImg.addEventListener("load", () => {
      resultFlagImg.classList.remove("hidden");
      if (resultFlagFallback) resultFlagFallback.classList.add("hidden");
    });
  }

  function formatDiagnosticsText(data) {
    const diag = data && data.diagnostics;
    if (!diag || !Array.isArray(diag.original_dimensions) || !Array.isArray(diag.processed_dimensions)) {
      return "";
    }
    const [ow, oh] = diag.original_dimensions;
    const [pw, ph] = diag.processed_dimensions;
    return `Original: ${ow}×${oh} → Model input: ${pw}×${ph}`;
  }

  function renderResult(data) {
    stopScanningAnimation();
    showStage("result");

    const dimText = formatDiagnosticsText(data);
    const isReliable = Boolean(
      data &&
        (data.success === true || data.identified === true) &&
        data.status === "confident" &&
        data.predicted_country
    );

    if (!isReliable) {
      resultIdentified.classList.add("hidden");
      resultUnidentifiable.classList.remove("hidden");
      if (unidentifiableMessage) {
        unidentifiableMessage.textContent =
          (data && (data.user_message || data.message)) ||
          "The flag was detected, but the country could not be identified reliably.";
      }
      if (unidentifiableReason) {
        const reason = data && data.technical_reason;
        if (reason) {
          unidentifiableReason.textContent = reason;
          unidentifiableReason.classList.remove("hidden");
        } else {
          unidentifiableReason.textContent = "";
          unidentifiableReason.classList.add("hidden");
        }
      }
      if (unidentifiableDims) {
        if (dimText) {
          unidentifiableDims.textContent = dimText;
          unidentifiableDims.classList.remove("hidden");
        } else {
          unidentifiableDims.classList.add("hidden");
        }
      }
      return;
    }

    resultUnidentifiable.classList.add("hidden");
    resultIdentified.classList.remove("hidden");
    if (copyCountryFeedback) copyCountryFeedback.classList.add("hidden");
    if (diagnosticDims) {
      if (dimText) {
        diagnosticDims.textContent = dimText;
        diagnosticDims.classList.remove("hidden");
      } else {
        diagnosticDims.classList.add("hidden");
      }
    }

    resultCountryName.textContent = data.predicted_country;
    if (resultFlagStatus) {
      const notes = [];
      if (data.flag_status && data.flag_status !== "Official National Flag") {
        notes.push(`${data.region_status ? data.region_status + " — " : ""}${data.flag_status}`);
      }
      if (Array.isArray(data.territories_sharing_flag) && data.territories_sharing_flag.length > 0) {
        const names = data.territories_sharing_flag.map((t) => t.name).join(", ");
        notes.push(`Also used as the official flag by: ${names}`);
      }
      if (notes.length > 0) {
        resultFlagStatus.textContent = notes.join(" • ");
        resultFlagStatus.classList.remove("hidden");
      } else {
        resultFlagStatus.textContent = "";
        resultFlagStatus.classList.add("hidden");
      }
    }

    const code = (data.country_code || "").toLowerCase();
    if (code) {
      if (resultFlagFallback) resultFlagFallback.classList.add("hidden");
      resultFlagImg.src = `${cfg.flagBaseUrl}${encodeURIComponent(code)}.png`;
      resultFlagImg.alt = `National flag of ${data.predicted_country}`;
      resultFlagImg.classList.remove("hidden");
    } else {
      resultFlagImg.removeAttribute("src");
      resultFlagImg.classList.add("hidden");
      if (resultFlagFallback) resultFlagFallback.classList.remove("hidden");
    }

    const pct = Math.max(0, Math.min(100, Number(data.confidence_percent || 0)));
    resultConfidencePct.textContent = `${pct.toFixed(1)}%`;
    resultConfidenceBar.style.width = `${pct}%`;

    const circumference = 2 * Math.PI * 18;
    const offset = circumference * (1 - pct / 100);
    confidenceRingCircle.style.strokeDasharray = `${circumference.toFixed(2)}`;
    confidenceRingCircle.style.strokeDashoffset = `${offset.toFixed(2)}`;
  }

  async function submitFlagForPrediction() {
    if (!selectedFile) {
      showToast("Please select a flag image first.", "error");
      return;
    }
    if (isScanning) {
      console.warn("[GlobalFlag] Ignored duplicate submit while prediction is in progress.");
      return;
    }

    isScanning = true;
    if (tabPanels.home && !tabPanels.home.classList.contains("is-active")) {
      switchTab("home");
    }
    closeCropModal();
    setControlsLocked(true);
    scanPreviewImg.src = activePreviewUrl() || "";
    showStage("scanning");

    const controller = new AbortController();
    activeController = controller;
    let didTimeout = false;
    const timeoutId = setTimeout(() => {
      didTimeout = true;
      console.error("[GlobalFlag] POST /predict timed out after", PREDICT_TIMEOUT_MS, "ms");
      controller.abort();
    }, PREDICT_TIMEOUT_MS);

    const tStart = performance.now();
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const urlDebug = new URLSearchParams(window.location.search).get("debug") === "1";
      const predictUrl = urlDebug ? "/predict?debug=1" : "/predict";
      console.info("[GlobalFlag] Sending POST", predictUrl, "for", selectedFile.name, selectedFile.size, "bytes");

      let resp = await fetch(predictUrl, {
        method: "POST",
        credentials: "same-origin",
        headers: deviceHeaders(),
        body: formData,
        signal: controller.signal,
      });
      if (resp.status === 403) {
        console.warn("[GlobalFlag] POST /predict returned 403; syncing device session and retrying.");
        await syncDeviceSession({ forceRefresh: true });
        resp = await fetch(predictUrl, {
          method: "POST",
          credentials: "same-origin",
          headers: deviceHeaders(),
          body: formData,
          signal: controller.signal,
        });
      }

      const payload = await resp.json().catch(() => null);
      console.info(
        "[GlobalFlag] POST /predict response:",
        resp.status,
        `${Math.round(performance.now() - tStart)}ms`,
        payload ? payload.status : "(non-JSON)"
      );
      if (urlDebug && payload && payload.diagnostics) {
        console.debug("[GlobalFlag Debug]", payload.diagnostics);
      }
      if (!resp.ok) {
        const msg =
          (payload && (payload.error || payload.user_message)) ||
          `Server returned ${resp.status} while identifying the flag. Please try again.`;
        console.error("[GlobalFlag] Prediction HTTP error:", resp.status, msg);
        stopScanningAnimation();
        showStage("idle");
        showToast(msg, "error");
        return;
      }

      if (!payload || typeof payload !== "object") {
        console.error("[GlobalFlag] Unexpected empty/non-JSON /predict response.");
        stopScanningAnimation();
        showStage("idle");
        showToast("Unexpected response from GlobalFlag AI server.", "error");
        return;
      }

      renderResult(payload);
    } catch (err) {
      stopScanningAnimation();
      showStage("idle");
      if (didTimeout) {
        showToast("Prediction timed out. Please try again or crop closer to the flag.", "error");
      } else if (err && err.name === "AbortError") {
        console.info("[GlobalFlag] Prediction request canceled.");
      } else {
        console.error("[GlobalFlag] Network/fetch error during /predict:", err);
        showToast("Network error while contacting GlobalFlag AI.", "error");
      }
    } finally {
      clearTimeout(timeoutId);
      stopScanningAnimation();
      isScanning = false;
      activeController = null;
      setControlsLocked(false);
    }
  }

  // Composer Events
  function openFilePicker() {
    if (!isScanning && fileInput) fileInput.click();
  }

  if (attachBtn) attachBtn.addEventListener("click", openFilePicker);
  if (composerDropPrompt) {
    composerDropPrompt.addEventListener("click", openFilePicker);
    composerDropPrompt.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && selectedFile && !isScanning) {
        e.preventDefault();
        e.stopPropagation();
        submitFlagForPrediction();
        return;
      }
      if ((e.key === "Enter" || e.key === " ") && !selectedFile) {
        e.preventDefault();
        openFilePicker();
      }
    });
  }

  // Copy predicted country name
  async function copyPredictedCountry() {
    const text = (resultCountryName.textContent || "").trim();
    if (!text || text === "—") return;
    let copied = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        copied = true;
      }
    } catch (_err) {
      copied = false;
    }
    if (!copied) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        copied = document.execCommand("copy");
      } catch (_err) {
        copied = false;
      }
      ta.remove();
    }
    if (copied && copyCountryFeedback) {
      copyCountryFeedback.classList.remove("hidden");
      clearTimeout(copyFeedbackTimer);
      copyFeedbackTimer = setTimeout(() => {
        copyCountryFeedback.classList.add("hidden");
      }, 1800);
    } else if (!copied) {
      showToast("Unable to copy to clipboard.", "error");
    }
  }

  if (copyCountryBtn) {
    copyCountryBtn.addEventListener("click", copyPredictedCountry);
  }

  // ChatGPT-style Clipboard Image Paste (Ctrl+V)

  function extractPastedImageFile(clipboardData) {
    if (!clipboardData) return null;
    if (clipboardData.items) {
      for (const item of Array.from(clipboardData.items)) {
        if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            const ext = MIME_TO_EXT[item.type.toLowerCase()] || item.type.split("/")[1] || "png";
            const name = blob.name && blob.name.includes(".") ? blob.name : `pasted_flag.${ext}`;
            return new File([blob], name, { type: blob.type || item.type });
          }
        }
      }
    }
    if (clipboardData.files && clipboardData.files.length > 0) {
      const f = clipboardData.files[0];
      if (f && f.type && f.type.startsWith("image/")) {
        return f;
      }
    }
    return null;
  }

  document.addEventListener("paste", (e) => {
    if (isScanning || isCropModalOpen() || isDisclaimerOpen()) return;
    const pastedFile = extractPastedImageFile(e.clipboardData);
    if (!pastedFile) return;
    e.preventDefault();
    handleFileSelection(pastedFile);
  });

  // Keyboard shortcuts: Enter submits selected image, Escape closes overlays/clears selection
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (isDisclaimerOpen()) {
        closeDisclaimerModal();
        return;
      }
      if (isCropModalOpen()) {
        closeCropModal();
        return;
      }
      if (clearConfirmBar && !clearConfirmBar.classList.contains("hidden")) {
        clearConfirmBar.classList.add("hidden");
        return;
      }
      if (
        tabPanels.home &&
        tabPanels.home.classList.contains("is-active") &&
        !isScanning &&
        selectedFile &&
        stageResult.classList.contains("hidden")
      ) {
        clearSelectedImage({ resetStage: true });
      }
      return;
    }

    if (isDisclaimerOpen()) return;

    if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (!tabPanels.home || !tabPanels.home.classList.contains("is-active")) return;
      if (isCropModalOpen()) return;
      if (!selectedFile || isScanning) return;
      const active = document.activeElement;
      if (active) {
        const tag = active.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        if (
          active === attachBtn ||
          active === removeImageBtn ||
          active === clearComposerBtn ||
          active === cropFlagBtn ||
          active === restoreOriginalBtn ||
          active === scanAnotherBtn ||
          active === retryAnotherBtn ||
          active === copyCountryBtn ||
          active === themeToggle ||
          active.classList.contains("liquid-tab")
        ) {
          return;
        }
      }
      e.preventDefault();
      submitFlagForPrediction();
    }
  });

  // Pointer & keyboard crop selection interactions (desktop mouse + mobile touch)
  if (cropSelection && cropImageWrap) {
    cropSelection.addEventListener("pointerdown", (e) => {
      if (!isCropModalOpen() || !cropStageDims.width || !cropStageDims.height) return;
      const handleEl = e.target.closest(".crop-handle");
      const mode = handleEl ? handleEl.dataset.handle : "move";
      activeCropDrag = {
        mode,
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        startRect: { ...draftCropNorm },
      };
      cropSelection.setPointerCapture(e.pointerId);
      e.preventDefault();
    });

    cropSelection.addEventListener("pointermove", (e) => {
      if (!activeCropDrag || e.pointerId !== activeCropDrag.pointerId) return;
      const dx = (e.clientX - activeCropDrag.startX) / Math.max(1, cropStageDims.width);
      const dy = (e.clientY - activeCropDrag.startY) / Math.max(1, cropStageDims.height);
      const s = activeCropDrag.startRect;
      const mode = activeCropDrag.mode;

      const natW = cropSourceImg.naturalWidth || 224;
      const natH = cropSourceImg.naturalHeight || 224;
      const minW = Math.min(1, Math.max(natW > 32 ? 32 / natW : 1, 18 / Math.max(1, cropStageDims.width)));
      const minH = Math.min(1, Math.max(natH > 32 ? 32 / natH : 1, 18 / Math.max(1, cropStageDims.height)));

      if (mode === "move") {
        draftCropNorm = {
          x: Math.max(0, Math.min(1 - s.w, s.x + dx)),
          y: Math.max(0, Math.min(1 - s.h, s.y + dy)),
          w: s.w,
          h: s.h,
        };
      } else {
        let left = s.x;
        let top = s.y;
        let right = s.x + s.w;
        let bottom = s.y + s.h;

        if (mode.includes("w")) {
          left = Math.max(0, Math.min(right - minW, s.x + dx));
        }
        if (mode.includes("e")) {
          right = Math.min(1, Math.max(left + minW, s.x + s.w + dx));
        }
        if (mode.includes("n")) {
          top = Math.max(0, Math.min(bottom - minH, s.y + dy));
        }
        if (mode.includes("s")) {
          bottom = Math.min(1, Math.max(top + minH, s.y + s.h + dy));
        }
        draftCropNorm = { x: left, y: top, w: right - left, h: bottom - top };
      }

      renderCropSelection();
      e.preventDefault();
    });

    const endDrag = (e) => {
      if (!activeCropDrag || e.pointerId !== activeCropDrag.pointerId) return;
      if (cropSelection.hasPointerCapture(e.pointerId)) {
        cropSelection.releasePointerCapture(e.pointerId);
      }
      activeCropDrag = null;
    };
    cropSelection.addEventListener("pointerup", endDrag);
    cropSelection.addEventListener("pointercancel", endDrag);

    cropSelection.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 0.05 : 0.015;
      let moved = true;
      if (e.key === "ArrowLeft") draftCropNorm.x = Math.max(0, draftCropNorm.x - step);
      else if (e.key === "ArrowRight") draftCropNorm.x = Math.min(1 - draftCropNorm.w, draftCropNorm.x + step);
      else if (e.key === "ArrowUp") draftCropNorm.y = Math.max(0, draftCropNorm.y - step);
      else if (e.key === "ArrowDown") draftCropNorm.y = Math.min(1 - draftCropNorm.h, draftCropNorm.y + step);
      else moved = false;
      if (moved) {
        e.preventDefault();
        renderCropSelection();
      }
    });
  }

  if (cropFlagBtn) cropFlagBtn.addEventListener("click", openCropModal);
  if (restoreOriginalBtn) restoreOriginalBtn.addEventListener("click", () => restoreOriginalImage());
  if (cropCloseBtn) cropCloseBtn.addEventListener("click", closeCropModal);
  if (cropCancelBtn) cropCancelBtn.addEventListener("click", closeCropModal);
  if (cropResetBtn) cropResetBtn.addEventListener("click", resetDraftCrop);
  if (cropApplyBtn) cropApplyBtn.addEventListener("click", applyFlagCrop);
  if (cropModal) {
    cropModal.addEventListener("click", (e) => {
      if (e.target === cropModal) closeCropModal();
    });
  }

  if (fileInput) {
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleFileSelection(file);
    });
  }

  if (removeImageBtn) {
    removeImageBtn.addEventListener("click", () => clearSelectedImage({ resetStage: true }));
  }
  if (clearComposerBtn) {
    clearComposerBtn.addEventListener("click", () => clearSelectedImage({ resetStage: true }));
  }
  if (scanAnotherBtn) {
    scanAnotherBtn.addEventListener("click", () => clearSelectedImage({ resetStage: true }));
  }
  if (retryAnotherBtn) {
    retryAnotherBtn.addEventListener("click", () => clearSelectedImage({ resetStage: true }));
  }
  if (sendBtn) {
    sendBtn.addEventListener("click", () => {
      console.debug("[GlobalFlag] Green Send button clicked.");
      submitFlagForPrediction();
    });
  }

  // Drag-and-drop across composer and stage area
  [composerBox, stageIdle].filter(Boolean).forEach((zone) => {
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!isScanning) composerBox.classList.add("is-drag-over");
    });
    zone.addEventListener("dragleave", () => {
      composerBox.classList.remove("is-drag-over");
    });
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      composerBox.classList.remove("is-drag-over");
      if (isScanning) return;
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleFileSelection(file);
    });
  });

  // Prediction History Management (SQLite-backed)
  const totalPredictionsCount = document.getElementById("total-predictions-count");
  const clearHistoryBtn = document.getElementById("clear-history-btn");
  const clearConfirmBar = document.getElementById("clear-confirm-bar");
  const confirmClearBtn = document.getElementById("confirm-clear-btn");
  const cancelClearBtn = document.getElementById("cancel-clear-btn");
  const topCountriesList = document.getElementById("top-countries-list");
  const historySearch = document.getElementById("history-search");
  const historyConfidenceFilter = document.getElementById("history-confidence-filter");
  const historyDateFilter = document.getElementById("history-date-filter");
  const resetFiltersBtn = document.getElementById("reset-filters-btn");
  const historyLoading = document.getElementById("history-loading");
  const historyEmpty = document.getElementById("history-empty");
  const historyTableWrap = document.getElementById("history-table-wrap");
  const historyTbody = document.getElementById("history-tbody");

  let selectedCountryFilter = "";
  let searchDebounce = null;

  function formatLocalTimestamp(isoString) {
    if (!isoString) return "—";
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) return isoString;
    return new Intl.DateTimeFormat(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    }).format(parsed);
  }

  function renderTopCountries(topCountries) {
    topCountriesList.innerHTML = "";
    if (!Array.isArray(topCountries) || topCountries.length === 0) {
      const span = document.createElement("span");
      span.className = "muted-text";
      span.textContent = "No predictions recorded yet.";
      topCountriesList.appendChild(span);
      return;
    }

    topCountries.forEach((item) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "country-chip";
      if (
        selectedCountryFilter &&
        selectedCountryFilter.toLowerCase() === item.country_name.toLowerCase()
      ) {
        chip.classList.add("is-active");
      }
      chip.textContent = `${item.country_name} (${item.count})`;
      chip.addEventListener("click", () => {
        selectedCountryFilter =
          selectedCountryFilter.toLowerCase() === item.country_name.toLowerCase()
            ? ""
            : item.country_name;
        fetchHistory();
      });
      topCountriesList.appendChild(chip);
    });
  }

  function renderHistoryTable(records) {
    historyTbody.innerHTML = "";
    if (!Array.isArray(records) || records.length === 0) {
      historyTableWrap.classList.add("hidden");
      historyEmpty.classList.remove("hidden");
      return;
    }

    historyEmpty.classList.add("hidden");
    historyTableWrap.classList.remove("hidden");

    records.forEach((rec) => {
      const tr = document.createElement("tr");

      const tdCountry = document.createElement("td");
      const strong = document.createElement("strong");
      strong.textContent = rec.country_name;
      tdCountry.appendChild(strong);

      const tdConf = document.createElement("td");
      tdConf.textContent = `${Number(rec.confidence).toFixed(1)}%`;

      const tdFile = document.createElement("td");
      tdFile.textContent = rec.image_filename || "—";

      const tdTime = document.createElement("td");
      tdTime.textContent = formatLocalTimestamp(rec.searched_at);
      tdTime.title = rec.searched_at;

      const tdAction = document.createElement("td");
      tdAction.className = "col-action";
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-row-delete";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", () => deleteHistoryRecord(rec.id));
      tdAction.appendChild(delBtn);

      tr.appendChild(tdCountry);
      tr.appendChild(tdConf);
      tr.appendChild(tdFile);
      tr.appendChild(tdTime);
      tr.appendChild(tdAction);
      historyTbody.appendChild(tr);
    });
  }

  async function fetchHistory() {
    const params = new URLSearchParams();
    const q = historySearch.value.trim();
    if (q) params.set("q", q);
    if (selectedCountryFilter) params.set("country", selectedCountryFilter);

    const confMode = historyConfidenceFilter.value;
    if (confMode === "high") params.set("min_confidence", "80");
    else if (confMode === "confident") params.set("min_confidence", "60");
    else if (confMode === "uncertain") params.set("max_confidence", "59.99");

    const dateVal = historyDateFilter.value;
    if (dateVal) {
      params.set("date_from", dateVal);
      params.set("date_to", dateVal);
    }

    historyLoading.classList.remove("hidden");
    try {
      let resp = await fetch(`/history?${params.toString()}`, {
        credentials: "same-origin",
        headers: deviceHeaders(),
      });
      if (resp.status === 403) {
        await syncDeviceSession({ forceRefresh: true });
        resp = await fetch(`/history?${params.toString()}`, {
          credentials: "same-origin",
          headers: deviceHeaders(),
        });
      }
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.error || "Unable to load prediction history.", "error");
        return;
      }

      const summary = data.summary || { total_predictions: 0, top_countries: [] };
      const total = Number(summary.total_predictions || 0);
      totalPredictionsCount.textContent = String(total);
      clearHistoryBtn.disabled = total === 0;
      if (total === 0) {
        clearConfirmBar.classList.add("hidden");
      }

      renderTopCountries(summary.top_countries || []);
      renderHistoryTable(data.records || []);
    } catch (_err) {
      showToast("Network error while loading history.", "error");
    } finally {
      historyLoading.classList.add("hidden");
    }
  }

  async function deleteHistoryRecord(recordId) {
    try {
      const resp = await fetch(`/history/${encodeURIComponent(recordId)}`, {
        method: "DELETE",
        credentials: "same-origin",
        headers: deviceHeaders(),
      });
      if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        showToast(data.error || "Failed to delete record.", "error");
        return;
      }
      showToast("Record deleted.");
      await fetchHistory();
    } catch (_err) {
      showToast("Network error while deleting record.", "error");
    }
  }

  async function confirmClearHistory() {
    try {
      const resp = await fetch("/history", {
        method: "DELETE",
        credentials: "same-origin",
        headers: deviceHeaders(),
      });
      if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        showToast(data.error || "Failed to clear history.", "error");
        return;
      }
      clearConfirmBar.classList.add("hidden");
      selectedCountryFilter = "";
      showToast("Prediction history cleared.");
      await fetchHistory();
    } catch (_err) {
      showToast("Network error while clearing history.", "error");
    }
  }

  historySearch.addEventListener("input", () => {
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(fetchHistory, 220);
  });
  historyConfidenceFilter.addEventListener("change", fetchHistory);
  historyDateFilter.addEventListener("change", fetchHistory);
  resetFiltersBtn.addEventListener("click", () => {
    historySearch.value = "";
    historyConfidenceFilter.value = "";
    historyDateFilter.value = "";
    selectedCountryFilter = "";
    fetchHistory();
  });

  clearHistoryBtn.addEventListener("click", () => {
    clearConfirmBar.classList.remove("hidden");
  });
  cancelClearBtn.addEventListener("click", () => {
    clearConfirmBar.classList.add("hidden");
  });
  confirmClearBtn.addEventListener("click", confirmClearHistory);

  // Initialize indicator & pre-warm history summary
  requestAnimationFrame(() => {
    const activeBtn = tabButtons.find((b) => b.classList.contains("is-active"));
    updateLiquidIndicator(activeBtn);
  });
})();
