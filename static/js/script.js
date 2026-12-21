/**
 * Coral Reef Classification Dashboard - Client Script
 * Connects UI to existing Flask backend (POST /predict)
 */

document.addEventListener('DOMContentLoaded', () => {
  // Elements
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const browseBtn = document.getElementById('browse-btn');
  const previewContainer = document.getElementById('preview-container');
  const previewImg = document.getElementById('preview-img');
  const previewFilename = document.getElementById('preview-filename');
  const removeBtn = document.getElementById('remove-btn');
  const analyzeBtn = document.getElementById('analyze-btn');
  const loadingIndicator = document.getElementById('loading-indicator');
  const errorAlert = document.getElementById('error-alert');
  const errorMessage = document.getElementById('error-message');
  
  // Results Elements
  const resultsContainer = document.getElementById('results-container');
  const healthStatusBox = document.getElementById('health-status-box');
  const healthStatusText = document.getElementById('health-status-text');
  const healthConfidenceText = document.getElementById('health-confidence-text');
  const probHealthyBar = document.getElementById('prob-healthy-bar');
  const probHealthyVal = document.getElementById('prob-healthy-val');
  const probBleachedBar = document.getElementById('prob-bleached-bar');
  const probBleachedVal = document.getElementById('prob-bleached-val');
  
  // Species Elements
  const speciesCommonName = document.getElementById('species-common-name');
  const speciesRawClass = document.getElementById('species-raw-class');
  const speciesConfidenceVal = document.getElementById('species-confidence-val');
  const speciesConservationTag = document.getElementById('species-conservation-tag');
  const speciesRiskTag = document.getElementById('species-risk-tag');
  const speciesDescription = document.getElementById('species-description');
  const topSpeciesList = document.getElementById('top-species-list');
  const compositionChips = document.getElementById('composition-chips');
  
  // Grad-CAM Elements
  const originalCompareImg = document.getElementById('original-compare-img');
  const gradcamHeatmapImg = document.getElementById('gradcam-heatmap-img');
  const gradcamEmptyNotice = document.getElementById('gradcam-empty-notice');

  // YOLO Elements
  const yoloDetectedCountBadge = document.getElementById('yolo-detected-count-badge');
  const yoloOverallStatusPill = document.getElementById('yolo-overall-status-pill');
  const yoloDominantConditionText = document.getElementById('yolo-dominant-condition-text');
  const yoloTotalCount = document.getElementById('yolo-total-count');
  const yoloHealthyCount = document.getElementById('yolo-healthy-count');
  const yoloBleachedCount = document.getElementById('yolo-bleached-count');
  const yoloBleachRatio = document.getElementById('yolo-bleach-ratio');
  const yoloAnnotatedImg = document.getElementById('yolo-annotated-img');
  const yoloNoDetections = document.getElementById('yolo-no-detections');
  const yoloBadgeSummary = document.getElementById('yolo-badge-summary');
  const yoloDetectionsList = document.getElementById('yolo-detections-list');

  // Sample Chips
  const sampleChips = document.querySelectorAll('.sample-chip');

  let currentFile = null;

  // -------------------------------------------------------------
  // Drag & Drop Handling
  // -------------------------------------------------------------
  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add('dragover');
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove('dragover');
    }, false);
  });

  dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files && files.length > 0) {
      handleFileSelected(files[0]);
    }
  });

  browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropzone.addEventListener('click', () => {
    fileInput.click();
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files.length > 0) {
      handleFileSelected(fileInput.files[0]);
    }
  });

  removeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    resetUploadState();
  });

  // -------------------------------------------------------------
  // Preset Sample Images Selector
  // -------------------------------------------------------------
  sampleChips.forEach(chip => {
    chip.addEventListener('click', async () => {
      const filename = chip.getAttribute('data-filename');
      try {
        hideError();
        // Fetch sample file from Testing Images
        const response = await fetch(`/sample-image/${filename}`);
        if (!response.ok) {
          throw new Error(`Failed to load sample image "${filename}"`);
        }
        const blob = await response.blob();
        const file = new File([blob], filename, { type: blob.type || 'image/jpeg' });
        handleFileSelected(file);
      } catch (err) {
        showError(`Could not load sample image: ${err.message}`);
      }
    });
  });

  // -------------------------------------------------------------
  // File Validation & Preview
  // -------------------------------------------------------------
  function handleFileSelected(file) {
    hideError();
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    const validExtensions = /\.(jpe?g|png)$/i;

    if (!validTypes.includes(file.type) && !validExtensions.test(file.name)) {
      showError('Unsupported file type. Please upload a JPG or PNG image.');
      return;
    }

    if (file.size > 16 * 1024 * 1024) {
      showError('File exceeds maximum upload size (16MB).');
      return;
    }

    currentFile = file;
    previewFilename.textContent = file.name;

    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewContainer.style.display = 'block';
      dropzone.style.display = 'none';
      analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  function resetUploadState() {
    currentFile = null;
    fileInput.value = '';
    previewImg.src = '';
    previewContainer.style.display = 'none';
    dropzone.style.display = 'block';
    analyzeBtn.disabled = true;
    hideError();
  }

  // -------------------------------------------------------------
  // Prediction Request & UI Update
  // -------------------------------------------------------------
  analyzeBtn.addEventListener('click', async () => {
    if (!currentFile) {
      showError('Please select or drop an underwater reef image first.');
      return;
    }

    // Set Loading state
    hideError();
    resultsContainer.style.display = 'none';
    loadingIndicator.style.display = 'block';
    analyzeBtn.disabled = true;
    analyzeBtn.scrollIntoView({ behavior: 'smooth', block: 'center' });

    const formData = new FormData();
    formData.append('image', currentFile);

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || `Server responded with status ${response.status}`);
      }

      // Render actual backend response
      renderResults(data);
    } catch (err) {
      console.error('Inference error:', err);
      showError(`Analysis failed: ${err.message}. Please check server logs.`);
    } finally {
      loadingIndicator.style.display = 'none';
      analyzeBtn.disabled = false;
    }
  });

  function renderResults(data) {
    // 1. Health Status Card
    const health = data.health || {};
    const isHealthy = (health.label || '').toLowerCase() === 'healthy';
    
    healthStatusBox.className = `health-status-box ${isHealthy ? 'healthy' : 'bleached'}`;
    healthStatusText.textContent = isHealthy ? 'Healthy Coral' : 'Bleached Coral';
    healthConfidenceText.textContent = `Confidence: ${health.confidence !== undefined ? health.confidence : '--'}%`;

    const probs = health.probabilities || {};
    const healthyProb = probs.healthy !== undefined ? probs.healthy : (isHealthy ? health.confidence : (100 - health.confidence));
    const bleachedProb = probs.bleached !== undefined ? probs.bleached : (!isHealthy ? health.confidence : (100 - health.confidence));

    probHealthyBar.style.width = `${Math.min(100, Math.max(0, healthyProb))}%`;
    probHealthyVal.textContent = `${healthyProb}%`;

    probBleachedBar.style.width = `${Math.min(100, Math.max(0, bleachedProb))}%`;
    probBleachedVal.textContent = `${bleachedProb}%`;

    // 2. Species / Reef Category Card
    const species = data.species || {};
    const info = data.info || {};
    const dominant = species.dominant_class || 'Unknown';
    
    speciesCommonName.textContent = info.common_name || formatClassName(dominant);
    speciesRawClass.textContent = `Class ID: ${dominant}`;

    // Find dominant confidence from top_predictions
    const topPredictions = species.top_predictions || [];
    let dominantConf = 0;
    if (topPredictions.length > 0) {
      dominantConf = topPredictions[0].confidence;
    }
    speciesConfidenceVal.textContent = `Confidence: ${dominantConf}%`;

    // Info Tags
    speciesConservationTag.textContent = `Status: ${info.conservation || 'N/A'}`;
    speciesRiskTag.textContent = `Bleaching Risk: ${info.bleaching_risk || 'N/A'}`;
    speciesDescription.textContent = info.description || 'No description available for this category.';

    // Top Predictions breakdown list
    topSpeciesList.innerHTML = '';
    topPredictions.forEach((pred) => {
      const row = document.createElement('div');
      row.className = 'prob-row';
      row.innerHTML = `
        <div class="prob-label-row">
          <span class="prob-name">${pred.common_name || formatClassName(pred.class)}</span>
          <span class="prob-val">${pred.confidence}%</span>
        </div>
        <div class="prob-track">
          <div class="prob-fill" style="width: ${pred.confidence}%;"></div>
        </div>
      `;
      topSpeciesList.appendChild(row);
    });

    // Composition Breakdown Chips
    compositionChips.innerHTML = '';
    const comp = species.composition || {};
    const compEntries = Object.entries(comp);
    if (compEntries.length > 0) {
      compEntries.forEach(([clsName, pct]) => {
        const chip = document.createElement('span');
        chip.className = 'comp-chip';
        chip.innerHTML = `${formatClassName(clsName)}: <strong>${pct}%</strong>`;
        compositionChips.appendChild(chip);
      });
    } else {
      compositionChips.innerHTML = '<span class="text-dim">No detected composition above threshold</span>';
    }

    // 3. YOLO Coral Health Detection Card
    const detection = data.detection || {};
    const totalDets = detection.total !== undefined ? detection.total : 0;
    const healthyDets = detection.healthy_count !== undefined ? detection.healthy_count : 0;
    const bleachedDets = detection.bleached_count !== undefined ? detection.bleached_count : 0;
    const detsList = detection.detections || [];

    // Header badge & counters
    yoloDetectedCountBadge.textContent = `${totalDets} Detected`;
    yoloTotalCount.textContent = totalDets;
    yoloHealthyCount.textContent = healthyDets;
    yoloBleachedCount.textContent = bleachedDets;

    // Bleaching ratio
    let bleachIncidencePct = 0;
    if (totalDets > 0) {
      bleachIncidencePct = Math.round((bleachedDets / totalDets) * 100);
    }
    yoloBleachRatio.textContent = `${bleachIncidencePct}%`;

    // Dominant Condition Pill
    const dominantCond = detection.dominant_condition || (totalDets > 0 ? (bleachedDets > healthyDets ? 'Bleached Dominant' : 'Healthy Dominant') : 'No Corals Detected');
    yoloDominantConditionText.textContent = dominantCond;
    
    if (dominantCond.toLowerCase().includes('bleached')) {
      yoloOverallStatusPill.className = 'yolo-status-pill bleached';
    } else if (dominantCond.toLowerCase().includes('healthy')) {
      yoloOverallStatusPill.className = 'yolo-status-pill healthy';
    } else {
      yoloOverallStatusPill.className = 'yolo-status-pill neutral';
    }

    // Annotated Image Preview
    if (detection.annotated_image_b64) {
      yoloAnnotatedImg.src = `data:image/jpeg;base64,${detection.annotated_image_b64}`;
      yoloAnnotatedImg.style.display = 'block';
      yoloNoDetections.style.display = 'none';
    } else if (previewImg.src) {
      yoloAnnotatedImg.src = previewImg.src;
      yoloAnnotatedImg.style.display = 'block';
      yoloNoDetections.style.display = totalDets === 0 ? 'flex' : 'none';
    } else {
      yoloAnnotatedImg.style.display = 'none';
      yoloNoDetections.style.display = 'flex';
    }

    // Detected Colonies List
    yoloBadgeSummary.textContent = `${totalDets} ${totalDets === 1 ? 'Colony' : 'Colonies'}`;
    yoloDetectionsList.innerHTML = '';

    if (detsList.length > 0) {
      detsList.forEach((det, idx) => {
        const item = document.createElement('div');
        const isBleached = (det.class || '').toLowerCase().includes('bleach');
        item.className = `yolo-detection-item ${isBleached ? 'bleached-item' : 'healthy-item'}`;

        const boxStr = det.bbox ? `[${det.bbox[0]}, ${det.bbox[1]}, ${det.bbox[2]}, ${det.bbox[3]}]` : 'N/A';

        item.innerHTML = `
          <div class="det-item-left">
            <span class="det-index-badge">#${idx + 1}</span>
            <div class="det-title-group">
              <span class="det-class-title ${isBleached ? 'text-bleached' : 'text-healthy'}">
                ${isBleached ? '⚠️ ' : '🪸 '} ${det.class}
              </span>
              <span class="det-coords">bbox: ${boxStr}</span>
            </div>
          </div>
          <div class="det-item-right">
            <span class="det-conf-badge ${isBleached ? 'bleached-badge' : 'healthy-badge'}">
              ${det.confidence}%
            </span>
          </div>
        `;
        yoloDetectionsList.appendChild(item);
      });
    } else {
      yoloDetectionsList.innerHTML = `
        <div class="yolo-empty-list-msg">
          <span>No individual coral colonies detected at the current threshold. The benthic area may consist primarily of substrate or diffuse reef structures.</span>
        </div>
      `;
    }

    // 4. Grad-CAM Visualization
    // Original uploaded preview
    originalCompareImg.src = previewImg.src;

    if (data.heatmap) {
      gradcamHeatmapImg.src = `data:image/jpeg;base64,${data.heatmap}`;
      gradcamHeatmapImg.style.display = 'block';
      gradcamEmptyNotice.style.display = 'none';
    } else {
      gradcamHeatmapImg.style.display = 'none';
      gradcamEmptyNotice.style.display = 'block';
    }

    // Reveal results and scroll smoothly
    resultsContainer.style.display = 'block';
    resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // Helper formatting for class labels
  function formatClassName(str) {
    if (!str) return 'Unknown';
    return str
      .replace(/_/g, ' ')
      .replace(/\b\w/g, (char) => char.toUpperCase());
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorAlert.style.display = 'block';
  }

  function hideError() {
    errorAlert.style.display = 'none';
    errorMessage.textContent = '';
  }

  // Smooth active link toggling for Analyze and About
  const navLinks = document.querySelectorAll('.nav-link');
  window.addEventListener('scroll', () => {
    const aboutSection = document.getElementById('about');
    if (!aboutSection) return;
    const scrollPos = window.scrollY + 200;
    const aboutTop = aboutSection.offsetTop;

    navLinks.forEach(link => {
      const href = link.getAttribute('href');
      if (scrollPos >= aboutTop && href === '#about') {
        link.classList.add('active');
      } else if (scrollPos < aboutTop && href === '#analyze') {
        link.classList.add('active');
      } else {
        link.classList.remove('active');
      }
    });
  });
});
