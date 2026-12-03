import {
  renderZeroFilterLevels,
  renderSineBandingCheck,
  samplePatchMedianRgb,
  runBilateralCpu,
} from './compute-core.mjs';

const els = {
  fileUpload: document.getElementById('file-upload'),
  jpegWarning: document.getElementById('jpeg-warning'),
  dropzone: document.getElementById('dropzone'),
  emptyPrompt: document.getElementById('empty-prompt'),
  viewportFrame: document.getElementById('viewport-frame'),
  canvasStack: document.getElementById('canvas-stack'),
  canvasMain: document.getElementById('canvas-main'),
  canvasOrigOverlay: document.getElementById('canvas-orig-overlay'),
  splitDivider: document.getElementById('split-divider'),
  probeMarker: document.getElementById('probe-marker'),
  chkInspectCleaned: document.getElementById('chk-inspect-cleaned'),
  chkSplitCompare: document.getElementById('chk-split-compare'),
  btnZoomFit: document.getElementById('btn-zoom-fit'),
  btnZoom100: document.getElementById('btn-zoom-100'),
  btnZoom200: document.getElementById('btn-zoom-200'),
  engineStatus: document.getElementById('engine-status'),
  refSwatch: document.getElementById('ref-swatch'),
  refRgbText: document.getElementById('ref-rgb-text'),
  refCoordText: document.getElementById('ref-coord-text'),
  rngLevelsGain: document.getElementById('rng-levels-gain'),
  outLevelsGain: document.getElementById('out-levels-gain'),
  btnAddSpot: document.getElementById('btn-add-spot'),
  spotList: document.getElementById('spot-list'),
  metricStripe: document.getElementById('metric-stripe'),
  metricChroma: document.getElementById('metric-chroma'),
  rngRadius: document.getElementById('rng-radius'),
  outRadius: document.getElementById('out-radius'),
  rngChromaSigma: document.getElementById('rng-chroma-sigma'),
  outChromaSigma: document.getElementById('out-chroma-sigma'),
  rngLumaSigma: document.getElementById('rng-luma-sigma'),
  outLumaSigma: document.getElementById('out-luma-sigma'),
  rngChromaBoost: document.getElementById('rng-chroma-boost'),
  outChromaBoost: document.getElementById('out-chroma-boost'),
  chkDither: document.getElementById('chk-dither'),
  chkFlattenBg: document.getElementById('chk-flatten-bg'),
  btnRerunClean: document.getElementById('btn-rerun-clean'),
  btnExportCleaned: document.getElementById('btn-export-cleaned'),
  btnExportEvidence: document.getElementById('btn-export-evidence'),
  btnExportView: document.getElementById('btn-export-view'),
  evidenceDialog: document.getElementById('evidence-dialog'),
  evidencePreviewImg: document.getElementById('evidence-preview-img'),
  btnDownloadDialogPng: document.getElementById('btn-download-dialog-png'),
};

const state = {
  fileName: 'image',
  width: 0,
  height: 0,
  origRgba: null,
  cleanedRgba: null,
  naturalBoostRgba: null,
  isolatedMapRgba: null,
  viewMode: 'levels',
  refRgb: [239, 189, 166],
  probeCoord: null, // { x, y }
  spots: [], // [{ label, x, y, rgb, gain }]
  zoomMode: 'fit', // 'fit' | 1 | 2
  splitPct: 50,
  jobCounter: 0,
  latestEvidenceBlobUrl: null,
};

// Progressive enhancement range progress fill when accent-color is unsupported
if (!CSS.supports('accent-color', 'auto')) {
  document.querySelectorAll('input[type="range"]').forEach((slider) => {
    const syncProgress = () => {
      const min = Number(slider.min || 0);
      const max = Number(slider.max || 100);
      const val = Number(slider.value || 0);
      const pct = ((val - min) / Math.max(1e-6, max - min)) * 100;
      slider.style.setProperty('--progress', `${pct}%`);
    };
    slider.addEventListener('input', syncProgress);
    syncProgress();
  });
}

// Set up WebGPU / CPU Worker
let computeWorker = null;
try {
  computeWorker = new Worker(new URL('./compute-worker.mjs', import.meta.url), {
    type: 'module',
  });
  computeWorker.addEventListener('message', ({ data }) => {
    if (data.jobId !== state.jobCounter) return;
    if (data.error) {
      els.engineStatus.textContent = `エラー: ${data.error}`;
      return;
    }
    applyComputedBuffers(
      new Uint8ClampedArray(data.cleanedBuffer),
      new Uint8ClampedArray(data.naturalBoostBuffer),
      new Uint8ClampedArray(data.isolatedMapBuffer),
      data.beforeMetrics,
      data.afterMetrics,
      `${data.backend} (${data.elapsedMs} ms)`
    );
  });
} catch {
  computeWorker = null;
}

function applyComputedBuffers(cleaned, boost, map, beforeMetrics, afterMetrics, statusLabel) {
  state.cleanedRgba = cleaned;
  state.naturalBoostRgba = boost;
  state.isolatedMapRgba = map;

  const sBefore = beforeMetrics.stripeScore;
  const sAfter = afterMetrics.stripeScore;
  const dropPct = sBefore > 0.01 ? Math.round(((sBefore - sAfter) / sBefore) * 100) : 0;
  els.metricStripe.textContent = `${sBefore.toFixed(2)} → ${sAfter.toFixed(2)} (${dropPct >= 0 ? '-' : '+'}${Math.abs(dropPct)}%)`;
  els.metricChroma.textContent = `${beforeMetrics.chromaStd.toFixed(2)} → ${afterMetrics.chromaStd.toFixed(2)}`;

  els.engineStatus.textContent = statusLabel;
  els.btnExportCleaned.disabled = false;
  els.btnExportEvidence.disabled = false;
  els.btnExportView.disabled = false;

  renderActiveView();
}

function getOptionsFromControls() {
  const chromaBoost = Number(els.rngChromaBoost.value);
  return {
    radius: Number(els.rngRadius.value),
    stride: 4,
    lumaSigma: Number(els.rngLumaSigma.value),
    chromaSigma: Number(els.rngChromaSigma.value),
    lumaBoost: Math.round(chromaBoost * 0.6),
    chromaBoost,
    dither: els.chkDither.checked,
    flattenBg: els.chkFlattenBg.checked,
    bgTolerance: 16,
  };
}

function triggerCompute() {
  if (!state.origRgba) return;
  const jobId = ++state.jobCounter;
  const options = getOptionsFromControls();
  els.engineStatus.textContent = '解析・クレンジング演算中…';

  if (computeWorker) {
    const copy = new Uint8ClampedArray(state.origRgba);
    computeWorker.postMessage(
      {
        jobId,
        rgbaBuffer: copy.buffer,
        width: state.width,
        height: state.height,
        options,
      },
      [copy.buffer]
    );
  } else {
    requestAnimationFrame(() => {
      const t0 = performance.now();
      const out = runBilateralCpu(state.origRgba, state.width, state.height, options);
      const ms = Math.round(performance.now() - t0);
      applyComputedBuffers(
        out.cleanedRgba,
        out.naturalBoostRgba,
        out.isolatedMapRgba,
        out.beforeMetrics,
        out.afterMetrics,
        `CPU Main (${ms} ms)`
      );
    });
  }
}

function setRefPoint(x, y, customLabel = null) {
  if (!state.origRgba) return;
  const cx = Math.max(0, Math.min(state.width - 1, Math.round(x)));
  const cy = Math.max(0, Math.min(state.height - 1, Math.round(y)));
  const rgb = samplePatchMedianRgb(state.origRgba, state.width, state.height, cx, cy, 10);

  state.refRgb = rgb;
  state.probeCoord = { x: cx, y: cy };

  els.refSwatch.style.setProperty('--swatch-rgb', `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`);
  els.refRgbText.textContent = `RGB(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  els.refCoordText.textContent = customLabel
    ? `${customLabel} — 座標 (${cx}, ${cy})`
    : `座標 (${cx}, ${cy}) 周辺中央値`;

  updateProbeMarkerPosition();
  if (state.viewMode === 'levels') {
    renderActiveView();
  }
}

function updateProbeMarkerPosition() {
  if (!state.probeCoord || !state.width) {
    els.probeMarker.hidden = true;
    return;
  }
  els.probeMarker.hidden = false;
  const pctX = (state.probeCoord.x / state.width) * 100;
  const pctY = (state.probeCoord.y / state.height) * 100;
  els.probeMarker.style.left = `${pctX}%`;
  els.probeMarker.style.top = `${pctY}%`;
}

function findTonePresetPoint(kind) {
  if (!state.origRgba) return null;
  const { origRgba: d, width: w, height: h } = state;

  if (kind === 'bg') {
    return { x: 16, y: 16, label: 'グレー背景' };
  }

  const step = Math.max(4, Math.floor(Math.min(w, h) / 120));
  let best = null;
  let bestScore = -1e9;

  for (let y = step * 2; y < h - step * 2; y += step) {
    for (let x = step * 2; x < w - step * 2; x += step) {
      const o = (y * w + x) * 4;
      const r = d[o], g = d[o + 1], b = d[o + 2];
      // Check local flatness over ±4px
      const o2 = ((y + 4) * w + (x + 4)) * 4;
      const diff = Math.abs(r - d[o2]) + Math.abs(g - d[o2 + 1]) + Math.abs(b - d[o2 + 2]);
      if (diff > 10) continue;

      let score = -1e9;
      if (kind === 'skin' && r > 210 && g > 160 && r - b > 35 && r - g > 20) {
        score = 300 - diff * 5 - Math.abs(x - w * 0.22) * 0.05;
      } else if (kind === 'white' && r > 212 && g > 208 && b > 208 && Math.max(r, g, b) - Math.min(r, g, b) < 22) {
        score = r + g + b - diff * 6;
      } else if (kind === 'dark' && Math.max(r, g, b) < 88 && Math.max(r, g, b) > 18) {
        score = 180 - diff * 6;
      }

      if (score > bestScore) {
        bestScore = score;
        best = { x, y };
      }
    }
  }
  const labels = { skin: '肌トーン', white: '白シャツ', dark: '黒髪・濃色' };
  return best ? { ...best, label: labels[kind] } : { x: w >> 1, y: h >> 1, label: labels[kind] };
}

function seedInitialSpots() {
  state.spots = [];
  const candidates = [
    { kind: 'skin', title: '肌（顔・脚）' },
    { kind: 'white', title: '白シャツ・明部' },
    { kind: 'dark', title: '髪・濃色部' },
  ];

  for (const c of candidates) {
    const pt = findTonePresetPoint(c.kind);
    if (pt) {
      const rgb = samplePatchMedianRgb(state.origRgba, state.width, state.height, pt.x, pt.y, 10);
      state.spots.push({
        label: c.title,
        x: pt.x,
        y: pt.y,
        rgb,
        gain: Number(els.rngLevelsGain.value),
      });
    }
  }
  renderSpotList();
}

function renderSpotList() {
  els.spotList.innerHTML = '';
  state.spots.forEach((spot, idx) => {
    const li = document.createElement('li');
    li.className = 'spot-item';

    const jumpBtn = document.createElement('button');
    jumpBtn.type = 'button';
    jumpBtn.className = 'spot-jump';
    jumpBtn.textContent = `${idx + 1}. ${spot.label} (${spot.x}, ${spot.y}) — x${spot.gain}`;
    jumpBtn.addEventListener('click', () => {
      els.rngLevelsGain.value = String(spot.gain);
      syncLabels();
      setRefPoint(spot.x, spot.y, spot.label);
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'spot-del';
    delBtn.setAttribute('aria-label', `${spot.label} を削除`);
    delBtn.textContent = '✕';
    delBtn.addEventListener('click', () => {
      state.spots.splice(idx, 1);
      renderSpotList();
    });

    li.append(jumpBtn, delBtn);
    els.spotList.appendChild(li);
  });
  els.btnAddSpot.disabled = !state.origRgba || state.spots.length >= 4;
}

function applyCanvasDisplaySize() {
  if (!state.width || !state.height) return;
  let dispW = state.width;
  let dispH = state.height;

  if (state.zoomMode === 'fit') {
    const availW = Math.max(320, els.dropzone.clientWidth - 36);
    const availH = Math.max(300, els.dropzone.clientHeight - 36);
    const scale = Math.min(1.0, availW / state.width, availH / state.height);
    dispW = Math.round(state.width * scale);
    dispH = Math.round(state.height * scale);
  } else {
    dispW = Math.round(state.width * state.zoomMode);
    dispH = Math.round(state.height * state.zoomMode);
  }

  els.canvasMain.style.width = `${dispW}px`;
  els.canvasMain.style.height = `${dispH}px`;
  els.canvasOrigOverlay.style.width = `${dispW}px`;
  els.canvasOrigOverlay.style.height = `${dispH}px`;
}

function renderActiveView() {
  if (!state.origRgba) return;
  const { width: w, height: h } = state;

  if (els.canvasMain.width !== w || els.canvasMain.height !== h) {
    els.canvasMain.width = w;
    els.canvasMain.height = h;
    els.canvasOrigOverlay.width = w;
    els.canvasOrigOverlay.height = h;
    const oCtx = els.canvasOrigOverlay.getContext('2d');
    oCtx.putImageData(new ImageData(state.origRgba, w, h), 0, 0);
    applyCanvasDisplaySize();
  }

  const useCleanedSource = els.chkInspectCleaned.checked && state.cleanedRgba;
  const activeSource = useCleanedSource ? state.cleanedRgba : state.origRgba;
  const gain = Number(els.rngLevelsGain.value);

  let pixels = state.origRgba;
  if (state.viewMode === 'levels') {
    pixels = renderZeroFilterLevels(activeSource, w, h, state.refRgb, gain);
  } else if (state.viewMode === 'boost') {
    if (useCleanedSource && state.cleanedRgba) {
      pixels = renderZeroFilterLevels(state.cleanedRgba, w, h, state.refRgb, gain);
    } else if (state.naturalBoostRgba) {
      pixels = state.naturalBoostRgba;
    }
  } else if (state.viewMode === 'map') {
    pixels = state.isolatedMapRgba || state.origRgba;
  } else if (state.viewMode === 'sine') {
    pixels = renderSineBandingCheck(activeSource, w, h, 10);
  } else if (state.viewMode === 'cleaned') {
    pixels = state.cleanedRgba || state.origRgba;
  }

  const ctx = els.canvasMain.getContext('2d');
  ctx.putImageData(new ImageData(pixels, w, h), 0, 0);

  const showSplit = els.chkSplitCompare.checked;
  els.canvasOrigOverlay.hidden = !showSplit;
  els.splitDivider.hidden = !showSplit;
}

async function loadImageSource(blobOrUrl, nameHint = 'image.png', mimeHint = '') {
  const isJpeg =
    /\.jpe?g$/i.test(nameHint) || mimeHint === 'image/jpeg' || mimeHint === 'image/webp';
  els.jpegWarning.hidden = !isJpeg;

  const img = new Image();
  let objectUrl = null;
  if (typeof blobOrUrl === 'string') {
    img.src = blobOrUrl;
  } else {
    objectUrl = URL.createObjectURL(blobOrUrl);
    img.src = objectUrl;
  }

  await img.decode();
  if (objectUrl) URL.revokeObjectURL(objectUrl);

  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const off = document.createElement('canvas');
  off.width = w;
  off.height = h;
  const offCtx = off.getContext('2d', { willReadFrequently: true });
  offCtx.drawImage(img, 0, 0);
  const imgData = offCtx.getImageData(0, 0, w, h);

  state.fileName = nameHint.replace(/\.[^.]+$/, '') || 'image';
  state.width = w;
  state.height = h;
  state.origRgba = new Uint8ClampedArray(imgData.data);
  state.cleanedRgba = null;
  state.naturalBoostRgba = null;
  state.isolatedMapRgba = null;

  els.emptyPrompt.hidden = true;
  els.viewportFrame.hidden = false;
  els.canvasMain.width = 0; // Force resize refresh

  const skinPt = findTonePresetPoint('skin');
  if (skinPt) {
    setRefPoint(skinPt.x, skinPt.y, skinPt.label);
  } else {
    setRefPoint(w >> 1, h >> 1);
  }
  seedInitialSpots();
  renderActiveView();
  triggerCompute();
}

// Build 4-Column Evidence Comparison Card PNG
function buildEvidencePanelCanvas() {
  if (!state.origRgba || !state.cleanedRgba) return null;
  const spots =
    state.spots.length > 0
      ? state.spots
      : [
          {
            label: 'Selected Region',
            x: state.probeCoord?.x ?? (state.width >> 1),
            y: state.probeCoord?.y ?? (state.height >> 1),
            rgb: state.refRgb,
            gain: Number(els.rngLevelsGain.value),
          },
        ];

  const tw = Math.min(340, state.width);
  const th = Math.min(210, state.height);
  const pad = 16;
  const hdr = 30;
  const topBanner = 54;
  const cardW = tw * 4 + pad * 5;
  const cardH = topBanner + (th + hdr + pad) * spots.length + pad;

  const outCanvas = document.createElement('canvas');
  outCanvas.width = cardW;
  outCanvas.height = cardH;
  const ctx = outCanvas.getContext('2d');

  ctx.fillStyle = '#161922';
  ctx.fillRect(0, 0, cardW, cardH);

  ctx.fillStyle = '#eef2f9';
  ctx.font = 'bold 16px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillText(
    `AI Generation-Burn & Chromatic Stripe Report — ${state.fileName} (${state.width}×${state.height} PNG)`,
    pad,
    26
  );
  ctx.fillStyle = '#9aa6bd';
  ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `Zero-Filter Per-Channel RGB Stretch Proof  |  Horizontal Stripe Index: ${els.metricStripe.textContent}  |  Flat Chroma σ: ${els.metricChroma.textContent}`,
    pad,
    45
  );

  const origCanvas = document.createElement('canvas');
  origCanvas.width = state.width;
  origCanvas.height = state.height;
  origCanvas.getContext('2d').putImageData(new ImageData(state.origRgba, state.width, state.height), 0, 0);

  const cleanCanvas = document.createElement('canvas');
  cleanCanvas.width = state.width;
  cleanCanvas.height = state.height;
  cleanCanvas.getContext('2d').putImageData(new ImageData(state.cleanedRgba, state.width, state.height), 0, 0);

  spots.forEach((sp, rIdx) => {
    const x1 = Math.max(0, Math.min(state.width - tw, Math.round(sp.x - tw / 2)));
    const y1 = Math.max(0, Math.min(state.height - th, Math.round(sp.y - th / 2)));
    const y0 = topBanner + rIdx * (th + hdr + pad);

    // Extract exact sub-box for zero-filter stretch on Original & Cleaned
    const subOrig = new Uint8ClampedArray(tw * th * 4);
    const subClean = new Uint8ClampedArray(tw * th * 4);
    for (let dy = 0; dy < th; dy++) {
      const srcStart = ((y1 + dy) * state.width + x1) * 4;
      const dstStart = dy * tw * 4;
      subOrig.set(state.origRgba.subarray(srcStart, srcStart + tw * 4), dstStart);
      subClean.set(state.cleanedRgba.subarray(srcStart, srcStart + tw * 4), dstStart);
    }

    const zfOrig = renderZeroFilterLevels(subOrig, tw, th, sp.rgb, sp.gain);
    const zfClean = renderZeroFilterLevels(subClean, tw, th, sp.rgb, sp.gain);

    const tileTemp = document.createElement('canvas');
    tileTemp.width = tw;
    tileTemp.height = th;
    const tCtx = tileTemp.getContext('2d');

    const cols = [
      { title: `${rIdx + 1}. ${sp.label} — Original (1:1)`, draw: () => ctx.drawImage(origCanvas, x1, y1, tw, th, 0, 0, tw, th) },
      { title: `Original Levels (Zero-Filter x${sp.gain})`, data: zfOrig },
      { title: `Cleaned Output (1:1)`, draw: () => ctx.drawImage(cleanCanvas, x1, y1, tw, th, 0, 0, tw, th) },
      { title: `Cleaned Levels (Zero-Filter x${sp.gain})`, data: zfClean },
    ];

    cols.forEach((col, cIdx) => {
      const x0 = pad + cIdx * (tw + pad);
      ctx.fillStyle = '#dce3f0';
      ctx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillText(col.title, x0 + 2, y0 + 20);

      if (col.data) {
        tCtx.putImageData(new ImageData(col.data, tw, th), 0, 0);
        ctx.drawImage(tileTemp, x0, y0 + hdr);
      } else {
        ctx.save();
        ctx.translate(x0, y0 + hdr);
        col.draw();
        ctx.restore();
      }

      ctx.strokeStyle = '#3b4559';
      ctx.lineWidth = 1;
      ctx.strokeRect(x0 + 0.5, y0 + hdr + 0.5, tw - 1, th - 1);
    });
  });

  return outCanvas;
}

function downloadCanvasAsPng(canvas, filename) {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }, 'image/png');
}

function syncLabels() {
  const g = Number(els.rngLevelsGain.value);
  const halfSpan = (128 / g).toFixed(1);
  els.outLevelsGain.textContent = `${g}x (±${halfSpan}階調)`;
  els.outRadius.textContent = `${els.rngRadius.value} px`;
  els.outChromaSigma.textContent = Number(els.rngChromaSigma.value).toFixed(1);
  els.outLumaSigma.textContent = Number(els.rngLumaSigma.value).toFixed(1);
  els.outChromaBoost.textContent = `${els.rngChromaBoost.value}x`;
}

// Event Listeners
els.fileUpload.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) loadImageSource(file, file.name, file.type);
});

els.dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropzone.classList.add('drag-active');
});

els.dropzone.addEventListener('dragleave', () => {
  els.dropzone.classList.remove('drag-active');
});

els.dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropzone.classList.remove('drag-active');
  const file = e.dataTransfer?.files?.[0];
  if (file && file.type.startsWith('image/')) {
    loadImageSource(file, file.name, file.type);
  }
});

window.addEventListener('paste', (e) => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const file = item.getAsFile();
      if (file) loadImageSource(file, file.name || 'pasted.png', file.type);
      break;
    }
  }
});

document.querySelectorAll('input[name="view-mode"]').forEach((radio) => {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      state.viewMode = radio.value;
      renderActiveView();
    }
  });
});

els.chkInspectCleaned.addEventListener('change', renderActiveView);
els.chkSplitCompare.addEventListener('change', renderActiveView);

els.rngLevelsGain.addEventListener('input', () => {
  syncLabels();
  renderActiveView();
});

[els.rngRadius, els.rngChromaSigma, els.rngLumaSigma, els.rngChromaBoost].forEach((el) => {
  el.addEventListener('input', syncLabels);
});

els.btnRerunClean.addEventListener('click', triggerCompute);
els.chkDither.addEventListener('change', triggerCompute);
els.chkFlattenBg.addEventListener('change', triggerCompute);

document.querySelectorAll('[data-preset]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const pt = findTonePresetPoint(btn.dataset.preset);
    if (pt) setRefPoint(pt.x, pt.y, pt.label);
  });
});

els.btnAddSpot.addEventListener('click', () => {
  if (!state.origRgba || !state.probeCoord || state.spots.length >= 4) return;
  state.spots.push({
    label: `Spot ${state.spots.length + 1}`,
    x: state.probeCoord.x,
    y: state.probeCoord.y,
    rgb: [...state.refRgb],
    gain: Number(els.rngLevelsGain.value),
  });
  renderSpotList();
});

// Canvas Eyedropper & Split Slider Dragging
let draggingSplit = false;

function updateSplitFromClientX(clientX) {
  const rect = els.canvasStack.getBoundingClientRect();
  const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / Math.max(1, rect.width)) * 100));
  state.splitPct = pct;
  els.viewportFrame.style.setProperty('--split-pct', `${pct.toFixed(1)}%`);
  els.splitDivider.setAttribute('aria-valuenow', String(Math.round(pct)));
}

els.splitDivider.addEventListener('pointerdown', (e) => {
  draggingSplit = true;
  els.splitDivider.setPointerCapture(e.pointerId);
  e.stopPropagation();
});

els.splitDivider.addEventListener('pointermove', (e) => {
  if (draggingSplit) updateSplitFromClientX(e.clientX);
});

els.splitDivider.addEventListener('pointerup', () => {
  draggingSplit = false;
});

els.splitDivider.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    const delta = e.key === 'ArrowLeft' ? -5 : 5;
    state.splitPct = Math.max(0, Math.min(100, state.splitPct + delta));
    els.viewportFrame.style.setProperty('--split-pct', `${state.splitPct}%`);
    els.splitDivider.setAttribute('aria-valuenow', String(Math.round(state.splitPct)));
  }
});

els.canvasStack.addEventListener('click', (e) => {
  if (e.target.closest('.split-divider') || !state.origRgba) return;
  const rect = els.canvasMain.getBoundingClientRect();
  const ix = ((e.clientX - rect.left) / Math.max(1, rect.width)) * state.width;
  const iy = ((e.clientY - rect.top) / Math.max(1, rect.height)) * state.height;
  setRefPoint(ix, iy);
});

els.btnZoomFit.addEventListener('click', () => {
  state.zoomMode = 'fit';
  applyCanvasDisplaySize();
});

els.btnZoom100.addEventListener('click', () => {
  state.zoomMode = 1;
  applyCanvasDisplaySize();
});

els.btnZoom200.addEventListener('click', () => {
  state.zoomMode = 2;
  applyCanvasDisplaySize();
});

window.addEventListener('resize', () => {
  if (state.zoomMode === 'fit') applyCanvasDisplaySize();
});

// Exports
els.btnExportCleaned.addEventListener('click', () => {
  if (!state.cleanedRgba) return;
  const c = document.createElement('canvas');
  c.width = state.width;
  c.height = state.height;
  c.getContext('2d').putImageData(new ImageData(state.cleanedRgba, state.width, state.height), 0, 0);
  downloadCanvasAsPng(c, `${state.fileName}_cleaned.png`);
});

els.btnExportView.addEventListener('click', () => {
  if (!state.origRgba) return;
  downloadCanvasAsPng(els.canvasMain, `${state.fileName}_${state.viewMode}_view.png`);
});

let latestPanelCanvas = null;
els.btnExportEvidence.addEventListener('click', () => {
  const panel = buildEvidencePanelCanvas();
  if (!panel) return;
  latestPanelCanvas = panel;
  panel.toBlob((blob) => {
    if (!blob) return;
    if (state.latestEvidenceBlobUrl) URL.revokeObjectURL(state.latestEvidenceBlobUrl);
    state.latestEvidenceBlobUrl = URL.createObjectURL(blob);
    els.evidencePreviewImg.width = panel.width;
    els.evidencePreviewImg.height = panel.height;
    els.evidencePreviewImg.src = state.latestEvidenceBlobUrl;
    els.evidenceDialog.showModal();
  }, 'image/png');
});

els.btnDownloadDialogPng.addEventListener('click', () => {
  if (latestPanelCanvas) {
    downloadCanvasAsPng(latestPanelCanvas, `${state.fileName}_evidence_comparison.png`);
  }
});

if (window.electronBridge?.onOpenImage) {
  window.electronBridge.onOpenImage(({ name, mime, bytes }) => {
    const blob = new Blob([bytes], { type: mime || 'image/png' });
    loadImageSource(blob, name || 'opened.png', mime || 'image/png');
  });
}

syncLabels();
