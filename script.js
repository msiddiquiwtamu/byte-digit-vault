const canvas = document.getElementById('drawCanvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const labelGrid = document.getElementById('labelGrid');
const clearBtn = document.getElementById('clearBtn');
const addExampleBtn = document.getElementById('addExampleBtn');
const trainBtn = document.getElementById('trainBtn');
const predictBtn = document.getElementById('predictBtn');
const resetBtn = document.getElementById('resetBtn');
const predictionBox = document.getElementById('predictionBox');
const topGuesses = document.getElementById('topGuesses');
const trainStatus = document.getElementById('trainStatus');
const dataBars = document.getElementById('dataBars');
const testCountEl = document.getElementById('testCount');
const correctCountEl = document.getElementById('correctCount');
const accuracyValueEl = document.getElementById('accuracyValue');
const markCorrectBtn = document.getElementById('markCorrectBtn');
const markWrongBtn = document.getElementById('markWrongBtn');
const exportBtn = document.getElementById('exportBtn');
const importFile = document.getElementById('importFile');
const doorGrid = document.getElementById('doorGrid');
const currentDoorTitle = document.getElementById('currentDoorTitle');
const currentDoorInstruction = document.getElementById('currentDoorInstruction');
const activeCode = document.getElementById('activeCode');
const codeProgress = document.getElementById('codeProgress');
const tryDoorBtn = document.getElementById('tryDoorBtn');
const resetGameBtn = document.getElementById('resetGameBtn');
const vaultMessage = document.getElementById('vaultMessage');
const phraseParts = document.getElementById('phraseParts');
const winnerBanner = document.getElementById('winnerBanner');

const DIGITS = ['0','1','2','3','4','5','6','7','8','9'];
const MODEL_SIZE = 28;
const INPUT_SIZE = MODEL_SIZE * MODEL_SIZE;
const EPOCHS = 25;
const AUGMENTATIONS_PER_DRAWING = 20;
const STARTER_BASE_SAMPLES_PER_DIGIT = 8;
const STARTER_AUGS_PER_BASE = 3;
const STUDENT_DRAWINGS_GOAL = 2;

const DOORS = [
  { name: 'Door 1', code: ['2', '7', '9', '5', '8'], reward: 'NEURAL' },
  { name: 'Door 2', code: ['8', '5', '2', '9', '7'], reward: 'VISION' },
  { name: 'Door 3', code: ['9', '2', '8', '7', '5'], reward: 'MASTER' }
];
const REQUIRED_DIGITS = [...new Set(DOORS.flatMap(d => d.code))];
const FONTS = ['Arial', 'Verdana', 'Trebuchet MS', 'Georgia', 'Times New Roman', 'Courier New', 'Tahoma', 'Impact'];

let selectedLabel = '0';
let examples = [];
let trained = false;
let trainingNow = false;
let model = null;
let tests = 0;
let correct = 0;
let drawing = false;
let lastPoint = null;
let currentDoorIndex = 0;
let currentDigitIndex = 0;
let openedDoors = Array(DOORS.length).fill(false);
let starterLoaded = false;

function initCanvas() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 20;
  ctx.strokeStyle = '#000000';
}

function getCanvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  const clientX = event.touches ? event.touches[0].clientX : event.clientX;
  const clientY = event.touches ? event.touches[0].clientY : event.clientY;
  return {
    x: (clientX - rect.left) * (canvas.width / rect.width),
    y: (clientY - rect.top) * (canvas.height / rect.height)
  };
}

function startDraw(event) {
  event.preventDefault();
  drawing = true;
  lastPoint = getCanvasPoint(event);
}

function draw(event) {
  if (!drawing) return;
  event.preventDefault();
  const point = getCanvasPoint(event);
  ctx.beginPath();
  ctx.moveTo(lastPoint.x, lastPoint.y);
  ctx.lineTo(point.x, point.y);
  ctx.stroke();
  lastPoint = point;
}

function stopDraw() {
  drawing = false;
  lastPoint = null;
}

canvas.addEventListener('mousedown', startDraw);
canvas.addEventListener('mousemove', draw);
window.addEventListener('mouseup', stopDraw);
canvas.addEventListener('touchstart', startDraw, { passive: false });
canvas.addEventListener('touchmove', draw, { passive: false });
window.addEventListener('touchend', stopDraw);

function createLabels() {
  DIGITS.forEach(digit => {
    const btn = document.createElement('button');
    btn.textContent = digit;
    btn.type = 'button';
    btn.addEventListener('click', () => {
      selectedLabel = digit;
      document.querySelectorAll('.label-grid button').forEach(b => b.classList.remove('selected'));
      btn.classList.add('selected');
    });
    if (digit === selectedLabel) btn.classList.add('selected');
    labelGrid.appendChild(btn);
  });
}

function clearCanvas() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function extractFeatures(sourceCanvas = canvas) {
  const small = document.createElement('canvas');
  small.width = MODEL_SIZE;
  small.height = MODEL_SIZE;
  const sctx = small.getContext('2d', { willReadFrequently: true });
  sctx.fillStyle = '#ffffff';
  sctx.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
  sctx.drawImage(sourceCanvas, 0, 0, MODEL_SIZE, MODEL_SIZE);
  const imageData = sctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
  const features = [];
  for (let i = 0; i < imageData.length; i += 4) {
    const r = imageData[i];
    const g = imageData[i + 1];
    const b = imageData[i + 2];
    const darkness = 1 - ((r + g + b) / 3) / 255;
    features.push(Math.max(0, Math.min(1, darkness)));
  }
  return features;
}

function createAugmentedCanvas(sourceCanvas, options = {}) {
  const temp = document.createElement('canvas');
  temp.width = sourceCanvas.width;
  temp.height = sourceCanvas.height;
  const tctx = temp.getContext('2d', { willReadFrequently: true });
  tctx.fillStyle = '#ffffff';
  tctx.fillRect(0, 0, temp.width, temp.height);

  const angle = options.angle ?? ((Math.random() * 20 - 10) * Math.PI / 180);
  const scale = options.scale ?? (0.88 + Math.random() * 0.24);
  const shiftX = options.shiftX ?? (Math.random() * 36 - 18);
  const shiftY = options.shiftY ?? (Math.random() * 36 - 18);

  tctx.save();
  tctx.translate(temp.width / 2 + shiftX, temp.height / 2 + shiftY);
  tctx.rotate(angle);
  tctx.scale(scale, scale);
  tctx.drawImage(sourceCanvas, -sourceCanvas.width / 2, -sourceCanvas.height / 2);
  tctx.restore();
  return temp;
}

function renderStarterDigitCanvas(digit, variantIndex) {
  const temp = document.createElement('canvas');
  temp.width = canvas.width;
  temp.height = canvas.height;
  const tctx = temp.getContext('2d', { willReadFrequently: true });
  tctx.fillStyle = '#ffffff';
  tctx.fillRect(0, 0, temp.width, temp.height);
  const font = FONTS[variantIndex % FONTS.length];
  const size = 160 + (variantIndex % 4) * 12 + Math.random() * 10;
  const angle = ((variantIndex % 5) - 2) * 4 * Math.PI / 180;
  const shiftX = (variantIndex % 3 - 1) * 10 + (Math.random() * 6 - 3);
  const shiftY = ((variantIndex + 1) % 3 - 1) * 12 + (Math.random() * 6 - 3);
  const scale = 0.92 + (variantIndex % 3) * 0.05;
  tctx.save();
  tctx.translate(temp.width / 2 + shiftX, temp.height / 2 + shiftY);
  tctx.rotate(angle);
  tctx.scale(scale, scale);
  tctx.fillStyle = '#000000';
  tctx.textAlign = 'center';
  tctx.textBaseline = 'middle';
  tctx.font = `${variantIndex % 2 === 0 ? 'bold' : 'normal'} ${size}px ${font}`;
  if (variantIndex % 3 === 0) {
    tctx.lineWidth = 5;
    tctx.strokeStyle = '#000000';
    tctx.strokeText(digit, 0, 10);
  }
  tctx.fillText(digit, 0, 10);
  tctx.restore();
  return temp;
}

function addAugmentedExamples(label) {
  let added = 0;
  examples.push({ label, features: extractFeatures(canvas), augmented: false, source: 'student' });
  added++;
  for (let i = 0; i < AUGMENTATIONS_PER_DRAWING; i++) {
    const augCanvas = createAugmentedCanvas(canvas);
    examples.push({ label, features: extractFeatures(augCanvas), augmented: true, source: 'student' });
    added++;
  }
  return added;
}

function generateStarterExamples() {
  const starter = [];
  REQUIRED_DIGITS.forEach(label => {
    for (let i = 0; i < STARTER_BASE_SAMPLES_PER_DIGIT; i++) {
      const baseCanvas = renderStarterDigitCanvas(label, i);
      starter.push({ label, features: extractFeatures(baseCanvas), augmented: false, source: 'starter' });
      for (let j = 0; j < STARTER_AUGS_PER_BASE; j++) {
        const augCanvas = createAugmentedCanvas(baseCanvas, {
          angle: ((Math.random() * 16) - 8) * Math.PI / 180,
          scale: 0.9 + Math.random() * 0.16,
          shiftX: Math.random() * 24 - 12,
          shiftY: Math.random() * 24 - 12
        });
        starter.push({ label, features: extractFeatures(augCanvas), augmented: true, source: 'starter' });
      }
    }
  });
  return starter;
}

function studentBaseDrawingCounts() {
  const counts = Object.fromEntries(DIGITS.map(d => [d, 0]));
  examples.forEach(ex => {
    if (ex.source === 'student' && !ex.augmented) counts[ex.label]++;
  });
  return counts;
}

function getCounts() {
  const counts = Object.fromEntries(DIGITS.map(d => [d, { total: 0, starter: 0, student: 0 }]));
  examples.forEach(ex => {
    counts[ex.label].total++;
    counts[ex.label][ex.source === 'starter' ? 'starter' : 'student']++;
  });
  return counts;
}

function validateTrainingData(isStartup = false) {
  if (isStartup) return '';
  const studentCounts = studentBaseDrawingCounts();
  const missing = REQUIRED_DIGITS.filter(d => studentCounts[d] < STUDENT_DRAWINGS_GOAL);
  if (missing.length > 0) {
    return `Fine-tune Byte a little more first. Add at least ${STUDENT_DRAWINGS_GOAL} handwritten drawings for each required door digit: ${missing.join(', ')}.`;
  }
  return '';
}

function createModel() {
  const nn = tf.sequential();
  nn.add(tf.layers.dense({ inputShape: [INPUT_SIZE], units: 96, activation: 'relu' }));
  nn.add(tf.layers.dropout({ rate: 0.15 }));
  nn.add(tf.layers.dense({ units: 48, activation: 'relu' }));
  nn.add(tf.layers.dense({ units: 10, activation: 'softmax' }));
  nn.compile({
    optimizer: tf.train.adam(0.006),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy']
  });
  return nn;
}

function isCanvasBlank() {
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] < 245 || data[i+1] < 245 || data[i+2] < 245) return false;
  }
  return true;
}

async function trainNeuralNetwork(options = {}) {
  const isStartup = Boolean(options.isStartup);
  const statusPrefix = isStartup ? 'Building starter model' : 'Fine-tuning neural network';

  if (typeof tf === 'undefined') {
    alert('TensorFlow.js did not load. Check the internet connection, then refresh the page.');
    return;
  }
  const error = validateTrainingData(isStartup);
  if (error) {
    alert(error);
    return;
  }
  if (!examples.length) {
    alert('No training data found.');
    return;
  }

  trainingNow = true;
  trained = false;
  trainBtn.disabled = true;
  predictBtn.disabled = true;
  tryDoorBtn.disabled = true;
  trainStatus.textContent = `${statusPrefix}...`;
  predictionBox.innerHTML = `<span class="muted">${isStartup ? 'Byte is waking up with starter knowledge.' : 'Byte is learning from your handwriting.'}</span>`;
  topGuesses.innerHTML = '';

  if (model) model.dispose();
  model = createModel();

  const xs = tf.tensor2d(examples.map(ex => ex.features), [examples.length, INPUT_SIZE]);
  const labelIndexes = examples.map(ex => Number(ex.label));
  const ys = tf.oneHot(tf.tensor1d(labelIndexes, 'int32'), 10);

  try {
    await model.fit(xs, ys, {
      epochs: isStartup ? 18 : EPOCHS,
      batchSize: Math.min(24, examples.length),
      shuffle: true,
      validationSplit: isStartup ? 0.0 : 0.1,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          const acc = logs.acc ?? logs.accuracy ?? 0;
          trainStatus.textContent = `${statusPrefix}... epoch ${epoch + 1}/${isStartup ? 18 : EPOCHS}, accuracy ${Math.round(acc * 100)}%`;
          await tf.nextFrame();
        }
      }
    });
    trained = true;
    const counts = getCounts();
    const studentBase = studentBaseDrawingCounts();
    const studentSummary = REQUIRED_DIGITS.map(d => `${d}:${studentBase[d]}`).join('  ');
    if (isStartup) {
      trainStatus.textContent = `Starter model ready. Byte already knows the door digits a little. Now fine-tune it with your handwriting for digits ${REQUIRED_DIGITS.join(', ')}.`;
      predictionBox.innerHTML = `<span class="muted">Starter training complete. Add your own handwriting examples, then click Fine-Tune / Retrain Neural Network.</span>`;
    } else {
      trainStatus.textContent = `Fine-tuned on ${examples.length} total samples. Student handwriting drawings by required digit → ${studentSummary}. Byte is ready for testing and vault doors.`;
      predictionBox.innerHTML = `<span class="muted">Fine-tuning complete. Draw a digit and click Test Byte, or start unlocking doors.</span>`;
    }
  } catch (err) {
    console.error(err);
    alert('Training failed. Try refreshing the page and using fewer examples.');
    trained = false;
    trainStatus.textContent = 'Training failed.';
  } finally {
    xs.dispose();
    ys.dispose();
    trainingNow = false;
    trainBtn.disabled = false;
    predictBtn.disabled = false;
    tryDoorBtn.disabled = false;
  }
}

function predict(features) {
  if (!trained || !model) return null;
  const probs = tf.tidy(() => {
    const input = tf.tensor2d([features], [1, INPUT_SIZE]);
    return Array.from(model.predict(input).dataSync());
  });
  return DIGITS
    .map((label, i) => ({ label, confidence: probs[i] }))
    .sort((a, b) => b.confidence - a.confidence);
}

function showPrediction(ranked) {
  if (!ranked || ranked.length === 0) {
    predictionBox.innerHTML = '<span class="muted">Byte is not ready yet. Wait for the starter model or retrain after adding examples.</span>';
    topGuesses.innerHTML = '';
    return;
  }
  const best = ranked[0];
  predictionBox.innerHTML = `<div><span class="prediction-main">${best.label}</span><span class="confidence">Byte is ${Math.round(best.confidence * 100)}% confident</span></div>`;
  topGuesses.innerHTML = ranked.slice(0, 3).map(g => `
    <div class="guess-row">
      <strong>${g.label}</strong>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.round(g.confidence * 100)}%"></div></div>
      <span>${Math.round(g.confidence * 100)}%</span>
    </div>
  `).join('');
}

function addExample() {
  if (isCanvasBlank()) {
    alert('Draw a digit before adding an example.');
    return;
  }
  const added = addAugmentedExamples(selectedLabel);
  trained = false;
  updateDataBars();
  clearCanvas();
  const studentCounts = studentBaseDrawingCounts();
  trainStatus.textContent = `Added ${added} fine-tuning samples for digit ${selectedLabel}. You have now drawn ${studentCounts[selectedLabel]} student examples of ${selectedLabel}. Retrain before testing or unlocking.`;
  predictionBox.innerHTML = `<span class="muted">Byte received ${added} fine-tuning samples for ${selectedLabel}. Aim for at least ${STUDENT_DRAWINGS_GOAL} student drawings each of digits ${REQUIRED_DIGITS.join(', ')}.</span>`;
  topGuesses.innerHTML = '';
}

function updateDataBars() {
  const counts = getCounts();
  const max = Math.max(1, ...Object.values(counts).map(v => v.total));
  dataBars.innerHTML = DIGITS.map(d => `
    <div class="data-row">
      <strong>${d}</strong>
      <div class="bar-bg"><div class="bar-fill" style="width:${(counts[d].total / max) * 100}%"></div></div>
      <span>${counts[d].total}</span>
      <small>starter ${counts[d].starter} | student ${counts[d].student}</small>
    </div>
  `).join('');
}

function updateScore() {
  testCountEl.textContent = tests;
  correctCountEl.textContent = correct;
  accuracyValueEl.textContent = tests ? `${Math.round((correct / tests) * 100)}%` : '0%';
}

function renderDoors() {
  doorGrid.innerHTML = DOORS.map((door, index) => {
    const stateClass = openedDoors[index] ? 'open' : 'locked';
    const activeClass = index === currentDoorIndex && !openedDoors[index] ? 'active' : '';
    const rewardText = openedDoors[index] ? door.reward : 'Hidden phrase part';
    return `
      <div class="door-card ${stateClass} ${activeClass}">
        <h3>${door.name}</h3>
        <p>Known 5-digit code:</p>
        <div class="door-code">${door.code.join(' - ')}</div>
        <div class="door-part">${rewardText}</div>
      </div>
    `;
  }).join('');
}

function updateVaultUI() {
  renderDoors();
  const allOpen = openedDoors.every(Boolean);
  if (allOpen) {
    currentDoorTitle.textContent = 'All Doors Open';
    currentDoorInstruction.textContent = 'Your team has completed the digit vault.';
    activeCode.textContent = 'UNLOCKED';
    codeProgress.textContent = 'Complete phrase discovered!';
    tryDoorBtn.disabled = true;
    winnerBanner.classList.remove('hidden');
  } else {
    const door = DOORS[currentDoorIndex];
    const expectedDigit = door.code[currentDigitIndex];
    currentDoorTitle.textContent = door.name;
    currentDoorInstruction.textContent = `Draw digit ${currentDigitIndex + 1} of ${door.code.length}.`;
    activeCode.textContent = door.code.join(' - ');
    codeProgress.textContent = `Next digit: ${expectedDigit}`;
    tryDoorBtn.disabled = trainingNow;
    winnerBanner.classList.add('hidden');
  }
  phraseParts.textContent = DOORS.map((door, index) => openedDoors[index] ? door.reward : '_').join('  ');
}

function tryDoorDigit() {
  if (!trained) {
    alert('Byte is not ready yet. Wait for starter training or click Fine-Tune / Retrain Neural Network first.');
    return;
  }
  if (isCanvasBlank()) {
    alert('Draw the next door-code digit first.');
    return;
  }
  const door = DOORS[currentDoorIndex];
  const expectedDigit = door.code[currentDigitIndex];
  const ranked = predict(extractFeatures());
  showPrediction(ranked);
  if (!ranked || ranked.length === 0) return;

  const best = ranked[0];
  const confidence = Math.round(best.confidence * 100);

  if (best.label === expectedDigit) {
    currentDigitIndex++;
    if (currentDigitIndex >= door.code.length) {
      openedDoors[currentDoorIndex] = true;
      vaultMessage.classList.remove('muted');
      vaultMessage.textContent = `✅ ${door.name} opened! Phrase part revealed: ${door.reward}`;
      currentDoorIndex = Math.min(currentDoorIndex + 1, DOORS.length - 1);
      currentDigitIndex = 0;
    } else {
      vaultMessage.classList.remove('muted');
      vaultMessage.textContent = `✅ Correct! Byte read ${best.label} with ${confidence}% confidence. Draw the next digit.`;
    }
  } else {
    vaultMessage.classList.remove('muted');
    vaultMessage.textContent = `❌ Door stayed locked. It needed ${expectedDigit}, but Byte read ${best.label} with ${confidence}% confidence. Add more examples of ${expectedDigit} and similar digits, then retrain.`;
  }

  clearCanvas();
  updateVaultUI();
}

function resetDoors() {
  openedDoors = Array(DOORS.length).fill(false);
  currentDoorIndex = 0;
  currentDigitIndex = 0;
  vaultMessage.classList.add('muted');
  vaultMessage.textContent = 'Door progress reset. Fine-tune Byte, then unlock Door 1.';
  updateVaultUI();
}

async function resetToStarterState() {
  examples = generateStarterExamples();
  starterLoaded = true;
  if (model) model.dispose();
  model = null;
  trained = false;
  tests = 0;
  correct = 0;
  updateScore();
  updateDataBars();
  clearCanvas();
  resetDoors();
  trainStatus.textContent = `Loading Byte's starter model for digits ${REQUIRED_DIGITS.join(', ')}...`;
  predictionBox.innerHTML = '<span class="muted">Byte is loading starter knowledge.</span>';
  topGuesses.innerHTML = '';
  await trainNeuralNetwork({ isStartup: true });
}

clearBtn.addEventListener('click', clearCanvas);
addExampleBtn.addEventListener('click', addExample);
trainBtn.addEventListener('click', () => trainNeuralNetwork({ isStartup: false }));
predictBtn.addEventListener('click', () => {
  if (!trained) {
    alert('Wait for starter training or click Fine-Tune / Retrain Neural Network first.');
    return;
  }
  if (isCanvasBlank()) {
    alert('Draw a digit to test Byte.');
    return;
  }
  showPrediction(predict(extractFeatures()));
});
resetBtn.addEventListener('click', async () => {
  if (!confirm('Reset scores, student examples, model, and door progress back to the starter-trained Byte state?')) return;
  await resetToStarterState();
});
markCorrectBtn.addEventListener('click', () => {
  tests++;
  correct++;
  updateScore();
});
markWrongBtn.addEventListener('click', () => {
  tests++;
  updateScore();
});
tryDoorBtn.addEventListener('click', tryDoorDigit);
resetGameBtn.addEventListener('click', resetDoors);

exportBtn.addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ examples, tests, correct, openedDoors, currentDoorIndex, currentDigitIndex, algorithm: 'TensorFlow.js dense neural network with starter pretraining and handwriting fine-tuning' }, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'byte-finetuned-neural-digit-vault-data.json';
  a.click();
  URL.revokeObjectURL(url);
});

importFile.addEventListener('change', async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const text = await file.text();
  try {
    const data = JSON.parse(text);
    if (!Array.isArray(data.examples)) throw new Error('Invalid file');
    examples = data.examples;
    tests = Number(data.tests || 0);
    correct = Number(data.correct || 0);
    if (model) model.dispose();
    model = null;
    trained = false;
    if (Array.isArray(data.openedDoors) && data.openedDoors.length === DOORS.length) openedDoors = data.openedDoors.map(Boolean);
    currentDoorIndex = Number.isInteger(data.currentDoorIndex) ? data.currentDoorIndex : openedDoors.findIndex(v => !v);
    if (currentDoorIndex < 0) currentDoorIndex = DOORS.length - 1;
    currentDigitIndex = Number.isInteger(data.currentDigitIndex) ? data.currentDigitIndex : 0;
    updateScore();
    updateDataBars();
    updateVaultUI();
    trainStatus.textContent = `Imported ${examples.length} examples. Click Fine-Tune / Retrain Neural Network before testing.`;
    predictionBox.innerHTML = `<span class="muted">Imported examples. The neural network must be retrained on this computer.</span>`;
  } catch (error) {
    alert('Could not import this file.');
  }
});

async function bootstrap() {
  initCanvas();
  createLabels();
  updateDataBars();
  updateScore();
  updateVaultUI();
  await resetToStarterState();
}

bootstrap();
