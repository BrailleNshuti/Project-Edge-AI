"use strict";

// Bump alongside sw.js's CACHE_VERSION. Shown in the model-status line so a stale
// cached copy on any device is immediately, visibly obvious instead of silently giving
// wrong predictions -- a real gap that let a stale-cache-vs-real-bug mixup happen.
const APP_VERSION = "v28";

const FACE_INPUT_SIZE = 96;
const SCRATCH_INPUT_SIZE = 48; // native FER2013 resolution, for the from-scratch expression CNN
const ELDERLY_AGE_THRESHOLD = 60;
// BlazeFace's raw box is tighter than the face crops UTKFace/FER2013 were
// trained on (which include some forehead/chin/ear context) -- expand the
// box by this fraction on each side before feeding it to the classifiers.
const FACE_CROP_MARGIN = 0.3;

const state = {
  blazeface: null,
  ageGenderModel: null,
  // Historically deployed two-model expression ensemble; the development test set
  // was reused in model selection. No independent accuracy claim is made here.
  expressionModelWide: null,
  expressionModelScratch: null,
  emotionLabels: null,
};

// ---------- model loading ----------

async function loadModels() {
  const statusEl = document.getElementById("modelStatus");

  // CPU was selected after historical WebGL discrepancies; this is a stability
  // preference, not a guarantee of numerical equality across devices.
  await tf.setBackend("cpu");
  await tf.ready();

  statusEl.textContent = "Loading face detector...";
  state.blazeface = await blazeface.load({ modelUrl: `models/blazeface/model.json` });

  statusEl.textContent = "Loading age/gender model...";
  state.ageGenderModel = await tf.loadLayersModel(`models/age_gender/model.json`);

  statusEl.textContent = "Loading expression models (1/2)...";
  state.expressionModelWide = await tf.loadLayersModel(`models/expression_wide/model.json`);

  statusEl.textContent = "Loading expression models (2/2)...";
  state.expressionModelScratch = await tf.loadLayersModel(`models/expression_scratch/model.json`);

  const res = await fetch(`models/emotion_labels.json`);
  if (!res.ok) throw new Error(`Label request failed (${res.status})`);
  state.emotionLabels = await res.json();

  statusEl.textContent = window.EDGE_AI_MOCK_MODE ? `Synthetic fixtures loaded (${APP_VERSION}). No trained models or real predictions.` : `Models loaded (${APP_VERSION}). Running fully on-device -- nothing is uploaded anywhere.`;
  const dot = document.getElementById("statusDot");
  dot.classList.remove("loading");
  dot.classList.add("ready");
}

// ---------- face detection + preprocessing ----------

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Draws imgElement onto a canvas sized to its NATURAL pixel dimensions.
 *
 * Root cause of the persistent wrong-box/wrong-gender bug: the <img> elements this
 * app actually uses (analyzePreview, benchmarkPreview) are CSS-styled inside a
 * .polaroid frame, so their on-screen/client size is often drastically smaller than
 * their natural resolution (e.g. a 900x1600 photo rendered at 169x300). Passing such
 * a live, styled <img> element straight into BlazeFace's estimateFaces() returned a
 * face box scaled to that small CSS-rendered size, not the natural pixel size --
 * while cropFaceToCanvas() below (correctly) treats box coordinates as natural-pixel.
 * The mismatch (about a 5.3x scale error in the case that exposed it) silently
 * produced a tiny, wrongly-placed crop, which is why age/gender/expression came back
 * wrong on real photos even though every model itself was fine. It went unnoticed
 * through many earlier fix attempts because every test used a detached `new Image()`
 * (never attached to the DOM, so never CSS-styled, so its client size always equals
 * its natural size) -- only testing through the real file-picker path, into the real
 * styled DOM element, reproduced it. A canvas has no such ambiguity: its pixel buffer
 * is exactly the size it's created with, so routing through one here guarantees
 * BlazeFace and cropFaceToCanvas() always agree on the coordinate space.
 */
function toNaturalSizeCanvas(imgElement) {
  const iw = imgElement.naturalWidth || imgElement.width;
  const ih = imgElement.naturalHeight || imgElement.height;
  const canvas = document.createElement("canvas");
  canvas.width = iw;
  canvas.height = ih;
  canvas.getContext("2d").drawImage(imgElement, 0, 0, iw, ih);
  return canvas;
}

/** Runs BlazeFace and returns the largest detected face's bounding box in image pixel space, or null. */
async function detectLargestFace(imgElement) {
  // Re-assert the CPU backend immediately before running BlazeFace -- found necessary
  // after a real incident: setting it once in loadModels() was silently undone by the
  // time inference actually ran (backend reported "webgl" again mid-session). Cheap
  // no-op when nothing has changed it.
  await tf.setBackend("cpu");
  const naturalCanvas = toNaturalSizeCanvas(imgElement);
  const predictions = await state.blazeface.estimateFaces(naturalCanvas, false);
  if (!predictions.length) return null;

  let best = null;
  let bestArea = -1;
  for (const p of predictions) {
    const w = p.bottomRight[0] - p.topLeft[0];
    const h = p.bottomRight[1] - p.topLeft[1];
    const area = w * h;
    if (area > bestArea) {
      bestArea = area;
      best = { left: p.topLeft[0], top: p.topLeft[1], right: p.bottomRight[0], bottom: p.bottomRight[1] };
    }
  }
  return best;
}

/** Crops [box] out of imgElement (expanded by FACE_CROP_MARGIN, clamped to bounds) and scales it onto a size x size canvas. */
function cropFaceToCanvas(imgElement, box, size = FACE_INPUT_SIZE) {
  const iw = imgElement.naturalWidth || imgElement.width;
  const ih = imgElement.naturalHeight || imgElement.height;

  const marginX = (box.right - box.left) * FACE_CROP_MARGIN;
  const marginY = (box.bottom - box.top) * FACE_CROP_MARGIN;

  const left = clamp(box.left - marginX, 0, iw - 1);
  const top = clamp(box.top - marginY, 0, ih - 1);
  const right = clamp(box.right + marginX, left + 1, iw);
  const bottom = clamp(box.bottom + marginY, top + 1, ih);

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, left, top, right - left, bottom - top, 0, 0, size, size);
  return canvas;
}

/** Matches tf.keras.applications.mobilenet_v2.preprocess_input: scales RGB to [-1, 1]. Used for age/gender and the alpha=1.0 expression model, both MobileNetV2-based. */
function canvasToModelInput(canvas) {
  return tf.tidy(() => {
    const img = tf.browser.fromPixels(canvas).toFloat();
    const scaled = img.div(127.5).sub(1);
    return scaled.expandDims(0);
  });
}

/** Matches prepare_fer2013.py's load_dataset_native: grayscale, scaled to [0, 1], no MobileNetV2 preprocessing. Used for the from-scratch expression CNN, which trains directly on native 48x48 grayscale FER2013 images. */
function canvasToScratchInput(canvas) {
  return tf.tidy(() => {
    const img = tf.browser.fromPixels(canvas).toFloat();
    const gray = tf.image.rgbToGrayscale(img);
    const scaled = gray.div(255.0);
    return scaled.expandDims(0);
  });
}

/** Mirrors a canvas horizontally onto a new canvas of the same size. */
function flipCanvasHorizontal(canvas) {
  const flipped = document.createElement("canvas");
  flipped.width = canvas.width;
  flipped.height = canvas.height;
  const ctx = flipped.getContext("2d");
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(canvas, 0, 0);
  return flipped;
}

// ---------- inference ----------

/**
 * Runs the full pipeline on an <img> element.
 * Returns { faceFound, age, genderLabel, expressionLabel, faceDetectMs, ageGenderMs, expressionMs }.
 */
async function analyzeImage(imgElement) {
  const t0 = performance.now();
  const box = await detectLargestFace(imgElement);
  const faceDetectMs = performance.now() - t0;

  if (!box) {
    return { faceFound: false, faceDetectMs };
  }

  const owned = [];
  const own = tensor => { owned.push(tensor); return tensor; };
  let age, genderRaw, ageGenderMs, expressionMs, exprProbs;
  try {
    const faceCanvas = cropFaceToCanvas(imgElement, box);
    const input = own(canvasToModelInput(faceCanvas));
    await tf.setBackend("cpu");
    const t1 = performance.now();
    const [ageTensor, genderTensor] = state.ageGenderModel.predict(input).map(own);
    age = (await ageTensor.data())[0];
    genderRaw = (await genderTensor.data())[0];
    ageGenderMs = performance.now() - t1;

    const t2 = performance.now();
    const scratchCanvas = cropFaceToCanvas(imgElement, box, SCRATCH_INPUT_SIZE);
    const flippedInput = own(canvasToModelInput(flipCanvasHorizontal(faceCanvas)));
    const scratchInput = own(canvasToScratchInput(scratchCanvas));
    const scratchFlippedInput = own(canvasToScratchInput(flipCanvasHorizontal(scratchCanvas)));
    const wideTensor = own(state.expressionModelWide.predict(input));
    const wideTensorFlipped = own(state.expressionModelWide.predict(flippedInput));
    const scratchTensor = own(state.expressionModelScratch.predict(scratchInput));
    const scratchTensorFlipped = own(state.expressionModelScratch.predict(scratchFlippedInput));
    const wideA = await wideTensor.data();
    const wideB = await wideTensorFlipped.data();
    const scratchA = await scratchTensor.data();
    const scratchB = await scratchTensorFlipped.data();
    exprProbs = wideA.map((_, i) => ((wideA[i] + wideB[i]) / 2 + (scratchA[i] + scratchB[i]) / 2) / 2);
    expressionMs = performance.now() - t2;
  } finally {
    for (const tensor of owned) tensor.dispose();
  }

  let bestIdx = 0;
  for (let i = 1; i < exprProbs.length; i++) {
    if (exprProbs[i] > exprProbs[bestIdx]) bestIdx = i;
  }

  return {
    faceFound: true,
    age,
    genderLabel: genderRaw < 0.5 ? "Male" : "Female",
    genderRaw,
    expressionLabel: state.emotionLabels[bestIdx],
    faceDetectMs,
    ageGenderMs,
    expressionMs,
    // Diagnostic info, always shown in the result text (not hidden in devtools) --
    // added after a real, hard-to-pin-down incident where the backend silently
    // reverted to webgl on one specific machine despite being explicitly set to cpu,
    // producing a wrong face-detection box and a wrong prediction. Baking this into
    // every visible result means that class of problem is diagnosable from a
    // screenshot, not a separate console command.
    backend: tf.getBackend(),
    box,
    imgSize: { w: imgElement.naturalWidth || imgElement.width, h: imgElement.naturalHeight || imgElement.height },
  };
}

function formatResult(r) {
  if (!r.faceFound) return `No face detected. (face detection: ${r.faceDetectMs.toFixed(1)}ms, backend: ${tf.getBackend()})`;
  const b = r.box;
  return (
    (window.EDGE_AI_MOCK_MODE ? "SIMULATED OUTPUT — not a prediction\n" : "") +
    `Age: ${Math.round(r.age)}\n` +
    `Gender: ${r.genderLabel}\n` +
    `Expression: ${r.expressionLabel}\n\n` +
    `Latency -- detect: ${r.faceDetectMs.toFixed(1)}ms  ` +
    `age/gender: ${r.ageGenderMs.toFixed(1)}ms  expression: ${r.expressionMs.toFixed(1)}ms\n` +
    `[diagnostic] backend: ${r.backend}  gender_raw: ${r.genderRaw.toFixed(4)}  ` +
    `image: ${r.imgSize.w}x${r.imgSize.h}  ` +
    `face_box: (${b.left.toFixed(0)},${b.top.toFixed(0)})-(${b.right.toFixed(0)},${b.bottom.toFixed(0)})`
  );
}

/** Loads a File (from a file input) into an <img> element and waits for it to decode. */
async function loadFileToImage(file, imgElement) {
  const url = URL.createObjectURL(file);
  try {
    imgElement.src = url;
    await imgElement.decode();
    imgElement.hidden = false;
  } catch (error) {
    imgElement.hidden = true;
    imgElement.removeAttribute("src");
    throw new Error("Could not decode the selected image.");
  } finally {
    URL.revokeObjectURL(url);
  }
}

// One operation at a time: decoded previews and TensorFlow backend cannot be shared
// by overlapping analysis/evaluation/benchmark operations. Keep UI unlocked on errors.
let busy = false;
let modelsReady = false;
const controls = [];
function refreshControls() {
  document.querySelectorAll('input[type="file"]').forEach(input => { input.disabled = busy || !modelsReady; });
  controls.forEach(update => update());
}
async function runOperation(result, work) {
  if (busy || !modelsReady) return;
  busy = true;
  refreshControls();
  try { await work(); }
  catch (error) { result.textContent = `Error: ${error.message}`; }
  finally { busy = false; refreshControls(); }
}

// ---------- tab switching ----------

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

// ---------- analyze tab ----------

function setupAnalyzeTab() {
  const preview = document.getElementById("analyzePreview");
  const result = document.getElementById("analyzeResult");

  async function handleFile(file) {
    if (!file) return;
    await runOperation(result, async () => {
      result.textContent = "Analyzing...";
      await loadFileToImage(file, preview);
      result.textContent = formatResult(await analyzeImage(preview));
    });
  }

  document.getElementById("analyzeCameraInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
  document.getElementById("analyzeFileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
}

// ---------- benchmark tab ----------

function setupBenchmarkTab() {
  const preview = document.getElementById("benchmarkPreview");
  const result = document.getElementById("benchmarkResult");
  const runBtn = document.getElementById("runBenchmarkBtn");

  let photoReady = false;
  controls.push(() => { runBtn.disabled = busy || !modelsReady || !photoReady; });
  document.getElementById("benchmarkFileInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    await runOperation(result, async () => {
      photoReady = false;
      await loadFileToImage(file, preview);
      photoReady = true;
      result.textContent = "Photo loaded. Ready to benchmark.";
    });
  });
  runBtn.addEventListener("click", () => runOperation(result, async () => {
    if (!photoReady) return;
    result.textContent = "Warming up...";
    await analyzeImage(preview);
    const passes = 15;
    let faceMs = 0, ageGenderMs = 0, expressionMs = 0, found = 0;
    // Inference promises cannot be cancelled. Await each pass; a timeout race would
    // unlock the UI while the same backend is still working. A slow pass may need reload.
    for (let i = 0; i < passes; i++) {
      result.textContent = `Running pass ${i + 1} of ${passes}...`;
      const r = await analyzeImage(preview);
      if (r.faceFound) {
        found++;
        faceMs += r.faceDetectMs;
        ageGenderMs += r.ageGenderMs;
        expressionMs += r.expressionMs;
      }
    }
    result.textContent = found === 0 ? "No face detected in the picked photo -- pick a clearer one." :
      (window.EDGE_AI_MOCK_MODE ? "SYNTHETIC UI timing — not model latency\n" : "") +
      `Passes: ${passes} (face found in ${found})\n` +
      `Avg face detection:      ${(faceMs / found).toFixed(1)} ms\n` +
      `Avg age/gender inference: ${(ageGenderMs / found).toFixed(1)} ms\n` +
      `Avg expression inference: ${(expressionMs / found).toFixed(1)} ms\n` +
      `Avg total pipeline:       ${((faceMs + ageGenderMs + expressionMs) / found).toFixed(1)} ms`;
  }));
}

// ---------- evaluate tab ----------

// RFC-style quoting, including doubled quotes, commas, CRLF and embedded newlines.
function parseCsv(text) {
  text = text.replace(/^\uFEFF/, "");
  const rows = [];
  let row = [], field = "", quoted = false, closed = false;
  const fieldEnd = () => { row.push(field); field = ""; closed = false; };
  const rowEnd = () => { fieldEnd(); if (row.length > 1 || row[0] !== "") rows.push(row); row = []; };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') { quoted = false; closed = true; }
      else field += c;
    } else if (c === ',') fieldEnd();
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      rowEnd();
    } else if (closed) throw new Error("Unexpected character after quoted CSV field.");
    else if (c === '"') {
      if (field !== "") throw new Error("Unexpected quote in CSV field.");
      quoted = true;
    } else field += c;
  }
  if (quoted) throw new Error("Unclosed quoted CSV field.");
  if (row.length || field || closed) rowEnd();
  return rows;
}
function csvField(value) {
  const text = String(value);
  return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}
function parseLabelsCsv(text) {
  const rows = parseCsv(text);
  const header = ["filename", "age_group", "gender", "expression"];
  if (!rows.length || rows[0].length !== header.length || rows[0].some((v, i) => v.trim() !== header[i]))
    throw new Error("Expected header: filename,age_group,gender,expression.");
  const groundTruth = new Map();
  for (const [i, parts] of rows.slice(1).entries()) {
    if (parts.length !== 4 || parts.some(p => !p.trim())) throw new Error(`Invalid labels row ${i + 2}: expected four nonempty fields.`);
    const [filename, age, gender, expression] = parts;
    if (groundTruth.has(filename)) throw new Error(`Duplicate filename in labels row ${i + 2}.`);
    const ageGroup = age.trim().toLowerCase();
    const findLabel = (label, allowed) => allowed.find(v => v.toLowerCase() === label.trim().toLowerCase());
    const genderLabel = findLabel(gender, ["Male", "Female"]);
    const expr = findLabel(expression, ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]);
    if (!['adult', 'elderly'].includes(ageGroup) || !genderLabel || !expr) throw new Error(`Invalid label in row ${i + 2}.`);
    groundTruth.set(filename, { ageGroup, gender: genderLabel, expression: expr });
  }
  if (!groundTruth.size) throw new Error("Labels CSV has no data rows.");
  return groundTruth;
}

function subgroupAccuracyReport(label, rows, groupOf, matches) {
  const overall = rows.filter(matches).length / rows.length * 100;
  let out = `${label} accuracy (overall: ${overall.toFixed(1)}%)\n`;
  const groups = new Map();
  for (const row of rows) {
    const g = groupOf(row);
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(row);
  }
  for (const g of [...groups.keys()].sort()) {
    const groupRows = groups.get(g);
    const acc = groupRows.filter(matches).length / groupRows.length * 100;
    out += `  ${g}: ${acc.toFixed(1)}% (n=${groupRows.length})\n`;
  }
  return out + "\n";
}

function setupEvaluateTab() {
  const labelsInput = document.getElementById("labelsInput");
  const photosInput = document.getElementById("photosInput");
  const runBtn = document.getElementById("runEvaluateBtn");
  const result = document.getElementById("evaluateResult");
  const downloadLink = document.getElementById("downloadResultsLink");

  let groundTruth = null;
  let photoFiles = null;

  let resultUrl = null;
  function clearDownload() {
    downloadLink.hidden = true;
    downloadLink.removeAttribute("href");
    if (resultUrl) URL.revokeObjectURL(resultUrl);
    resultUrl = null;
  }
  window.addEventListener("pagehide", clearDownload);
  controls.push(() => { runBtn.disabled = busy || !modelsReady || !(groundTruth && photoFiles?.length); });
  labelsInput.addEventListener("change", async e => {
    const file = e.target.files[0];
    if (!file) return;
    await runOperation(result, async () => {
      clearDownload();
      groundTruth = null;
      groundTruth = parseLabelsCsv(await file.text());
      result.textContent = `Loaded ${groundTruth.size} labeled rows.`;
    });
  });
  photosInput.addEventListener("change", e => {
    if (busy) return;
    clearDownload();
    photoFiles = Array.from(e.target.files);
    result.textContent = `${photoFiles.length} photo(s) selected.`;
    refreshControls();
  });
  runBtn.addEventListener("click", () => runOperation(result, async () => {
    clearDownload();
    const names = new Set(photoFiles.map(file => file.name));
    if (names.size !== photoFiles.length || names.size !== groundTruth.size || [...groundTruth.keys()].some(n => !names.has(n)))
      throw new Error("Select one photo per labels row; filenames must match exactly, with no duplicates or extras.");
    result.textContent = "Running evaluation...";
    const tempImg = new Image();
    const rows = [];
    for (const file of photoFiles) {
      const gt = groundTruth.get(file.name);
      await loadFileToImage(file, tempImg);
      const r = await analyzeImage(tempImg);
      rows.push({filename: file.name, gt, predAge: !r.faceFound ? "no-face" : r.age >= ELDERLY_AGE_THRESHOLD ? "elderly" : "adult",
        predGender: r.faceFound ? r.genderLabel : "no-face", predExpr: r.faceFound ? r.expressionLabel : "no-face"});
      result.textContent = `Evaluating ${rows.length} of ${photoFiles.length}...`;
    }
    let summary = (window.EDGE_AI_MOCK_MODE ? "SYNTHETIC metrics — fictional example, not accuracy evidence\n" : "") + `Evaluated ${rows.length} of ${groundTruth.size} labeled images.\n\n`;
    summary += subgroupAccuracyReport("Age group", rows, r => r.gt.ageGroup, r => r.predAge.toLowerCase() === r.gt.ageGroup.toLowerCase());
    summary += subgroupAccuracyReport("Gender", rows, r => r.gt.gender, r => r.predGender.toLowerCase() === r.gt.gender.toLowerCase());
    summary += subgroupAccuracyReport("Expression", rows, r => r.gt.expression, r => r.predExpr.toLowerCase() === r.gt.expression.toLowerCase());
    result.textContent = summary;
    const header = "filename,gt_age_group,pred_age_group,gt_gender,pred_gender,gt_expression,pred_expression";
    const body = rows.map(r => [r.filename, r.gt.ageGroup, r.predAge, r.gt.gender, r.predGender, r.gt.expression, r.predExpr].map(csvField).join(","));
    resultUrl = URL.createObjectURL(new Blob([[header, ...body].join("\r\n") + "\r\n"], {type: "text/csv"}));
    downloadLink.download = window.EDGE_AI_MOCK_MODE ? "synthetic-results.csv" : "results.csv";
    downloadLink.href = resultUrl;
    downloadLink.hidden = false;
  }));
}

// ---------- boot ----------

function registerServiceWorker() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js", {updateViaCache: "none"}).catch(err => console.error("Service worker registration failed:", err));
  }
}

(async function main() {
  setupTabs();
  setupAnalyzeTab();
  setupBenchmarkTab();
  setupEvaluateTab();
  refreshControls();
  registerServiceWorker();
  try {
    await loadModels();
    modelsReady = true;
    refreshControls();
  } catch (err) {
    document.getElementById("modelStatus").textContent = `Failed to load models: ${err.message}`;
    const dot = document.getElementById("statusDot");
    dot.classList.remove("loading");
    dot.classList.add("error");
    console.error(err);
  }
})();
