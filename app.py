"""
Flask backend for WasteML Classifier Web UI.
Serves the HTML frontend and exposes a /predict endpoint.
"""

import io
import os
import sys
import base64
import json

import numpy as np
from flask import Flask, request, jsonify, render_template_string, send_from_directory
from PIL import Image

# ── Lazy-load TensorFlow to keep startup fast ──────────────────────────────────
_model = None
DEFAULT_MODEL_PATH = "potatoes.h5"
DEFAULT_CLASS_NAMES = ["Colddrink_Cans", "Plastic_Bottles"]
DEFAULT_IMAGE_SIZE = (256, 256)

# ── Emoji / icon mapping per class ────────────────────────────────────────────
CLASS_META = {
    "Colddrink_Cans": {
        "icon": "🥫",
        "color": "#f97316",
        "tip": "Rinse and crush before recycling. Remove the pull-tab if possible.",
        "points": 10,
    },
    "Plastic_Bottles": {
        "icon": "♻️",
        "color": "#22d3ee",
        "tip": "Remove cap and label, rinse clean, then place in the plastic recycling bin.",
        "points": 8,
    },
}
DEFAULT_META = {
    "icon": "🗑️",
    "color": "#a78bfa",
    "tip": "Please check local recycling guidelines for this item.",
    "points": 5,
}


def get_model():
    global _model
    if _model is None:
        import tensorflow as tf
        if not os.path.exists(DEFAULT_MODEL_PATH):
            raise FileNotFoundError(
                f"Model file '{DEFAULT_MODEL_PATH}' not found in {os.getcwd()}"
            )
        _model = tf.keras.models.load_model(DEFAULT_MODEL_PATH)
    return _model


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.convert("RGB").resize(DEFAULT_IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ── HTML Template (inline for single-file simplicity) ─────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>WasteML – Smart Waste Classifier</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    /* ── Reset & Base ── */
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root {
      --bg-0: #070b14;
      --bg-1: #0d1525;
      --bg-2: #111e35;
      --glass: rgba(255,255,255,0.045);
      --glass-border: rgba(255,255,255,0.09);
      --primary: #38bdf8;
      --primary-glow: rgba(56,189,248,0.35);
      --green: #4ade80;
      --orange: #fb923c;
      --purple: #a78bfa;
      --red: #f87171;
      --text-1: #f0f4ff;
      --text-2: #94a3b8;
      --text-3: #475569;
      --radius-lg: 20px;
      --radius-md: 14px;
      --radius-sm: 8px;
      --shadow-glow: 0 0 40px rgba(56,189,248,0.12);
    }
    html { scroll-behavior: smooth; }
    body {
      font-family: 'Outfit', sans-serif;
      background: var(--bg-0);
      color: var(--text-1);
      min-height: 100vh;
      overflow-x: hidden;
    }

    /* ── Background Orbs ── */
    .orb {
      position: fixed; border-radius: 50%; filter: blur(90px);
      pointer-events: none; z-index: 0;
    }
    .orb-1 { width: 500px; height: 500px; background: rgba(56,189,248,0.07); top: -120px; left: -120px; }
    .orb-2 { width: 420px; height: 420px; background: rgba(167,139,250,0.07); bottom: -80px; right: -80px; }
    .orb-3 { width: 300px; height: 300px; background: rgba(74,222,128,0.05); top: 40%; left: 55%; }

    /* ── Layout ── */
    .wrapper {
      position: relative; z-index: 1;
      max-width: 900px; margin: 0 auto;
      padding: 40px 20px 80px;
    }

    /* ── Header ── */
    header {
      text-align: center; margin-bottom: 48px;
    }
    .logo-badge {
      display: inline-flex; align-items: center; gap: 10px;
      background: var(--glass); border: 1px solid var(--glass-border);
      border-radius: 50px; padding: 8px 20px; margin-bottom: 22px;
      font-size: 13px; color: var(--primary); letter-spacing: 1px;
      text-transform: uppercase; font-weight: 600;
      backdrop-filter: blur(12px);
      animation: fadeSlideDown 0.6s ease both;
    }
    .logo-badge span { font-size: 18px; }
    h1 {
      font-size: clamp(2rem, 5vw, 3.2rem);
      font-weight: 800; line-height: 1.15;
      background: linear-gradient(135deg, #f0f4ff 0%, #38bdf8 60%, #a78bfa 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      background-clip: text;
      animation: fadeSlideDown 0.7s ease 0.1s both;
    }
    .subtitle {
      color: var(--text-2); font-size: 1.05rem; margin-top: 12px;
      animation: fadeSlideDown 0.7s ease 0.2s both;
    }

    /* ── Drop Zone ── */
    .dropzone-card {
      background: var(--glass);
      border: 2px dashed var(--glass-border);
      border-radius: var(--radius-lg);
      backdrop-filter: blur(16px);
      padding: 48px 30px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.3s, background 0.3s, transform 0.2s, box-shadow 0.3s;
      animation: fadeSlideUp 0.7s ease 0.3s both;
      position: relative; overflow: hidden;
    }
    .dropzone-card::before {
      content: ''; position: absolute; inset: 0;
      background: linear-gradient(135deg, rgba(56,189,248,0.04), rgba(167,139,250,0.04));
      opacity: 0; transition: opacity 0.3s;
    }
    .dropzone-card:hover { border-color: var(--primary); box-shadow: var(--shadow-glow); transform: translateY(-2px); }
    .dropzone-card:hover::before { opacity: 1; }
    .dropzone-card.dragover { border-color: var(--primary); background: rgba(56,189,248,0.06); box-shadow: 0 0 60px rgba(56,189,248,0.2); }

    .dz-icon { font-size: 3.5rem; margin-bottom: 16px; display: block; transition: transform 0.3s; }
    .dropzone-card:hover .dz-icon { transform: translateY(-6px) scale(1.05); }
    .dz-title { font-size: 1.2rem; font-weight: 600; color: var(--text-1); margin-bottom: 6px; }
    .dz-sub { font-size: 0.9rem; color: var(--text-2); }
    .dz-sub strong { color: var(--primary); cursor: pointer; }
    .dz-formats { margin-top: 14px; font-size: 0.8rem; color: var(--text-3); }

    #file-input { display: none; }

    /* ── Preview ── */
    #preview-section { display: none; margin-top: 32px; animation: fadeSlideUp 0.5s ease both; }
    .preview-grid { display: grid; grid-template-columns: 1fr; gap: 24px; }
    @media(min-width: 600px) { .preview-grid { grid-template-columns: 1fr 1fr; } }

    .preview-img-card {
      background: var(--glass); border: 1px solid var(--glass-border);
      border-radius: var(--radius-lg); overflow: hidden;
      backdrop-filter: blur(16px);
    }
    .preview-img-card img {
      width: 100%; aspect-ratio: 1; object-fit: cover;
      display: block; transition: transform 0.4s ease;
    }
    .preview-img-card:hover img { transform: scale(1.03); }
    .preview-img-info { padding: 14px 16px; }
    .preview-img-name { font-weight: 600; font-size: 0.9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .preview-img-size { font-size: 0.78rem; color: var(--text-2); margin-top: 2px; }

    /* ── Classify Button ── */
    #classify-btn {
      width: 100%; margin-top: 24px;
      padding: 16px 32px; border: none; border-radius: var(--radius-md);
      font-family: 'Outfit', sans-serif; font-size: 1.05rem; font-weight: 700;
      cursor: pointer; letter-spacing: 0.5px;
      background: linear-gradient(135deg, #0ea5e9, #6366f1);
      color: #fff;
      box-shadow: 0 4px 24px rgba(56,189,248,0.3);
      transition: transform 0.2s, box-shadow 0.2s, opacity 0.2s;
      position: relative; overflow: hidden;
    }
    #classify-btn::after {
      content: ''; position: absolute; inset: 0;
      background: linear-gradient(135deg, rgba(255,255,255,0.12), transparent);
    }
    #classify-btn:hover { transform: translateY(-2px); box-shadow: 0 8px 32px rgba(56,189,248,0.45); }
    #classify-btn:active { transform: translateY(0); }
    #classify-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

    /* ── Spinner ── */
    .spinner {
      display: none; width: 44px; height: 44px;
      border: 3px solid rgba(56,189,248,0.2);
      border-top-color: var(--primary);
      border-radius: 50%; margin: 32px auto;
      animation: spin 0.8s linear infinite;
    }
    #loading-section { text-align: center; padding: 20px 0; display: none; }
    #loading-section p { color: var(--text-2); font-size: 0.9rem; margin-top: 8px; }

    /* ── Results ── */
    #result-section { display: none; margin-top: 32px; animation: fadeSlideUp 0.5s ease both; }

    .result-card {
      background: var(--glass); border: 1px solid var(--glass-border);
      border-radius: var(--radius-lg); padding: 32px;
      backdrop-filter: blur(16px);
      position: relative; overflow: hidden;
    }
    .result-card::before {
      content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
      background: linear-gradient(90deg, var(--primary), var(--purple));
    }

    .result-header { display: flex; align-items: center; gap: 16px; margin-bottom: 28px; }
    .result-icon {
      font-size: 3.5rem; line-height: 1;
      filter: drop-shadow(0 0 18px var(--primary-glow));
      animation: pulse 2s ease-in-out infinite;
    }
    .result-label-group {}
    .result-label { font-size: 1.8rem; font-weight: 800; }
    .result-sub { font-size: 0.9rem; color: var(--text-2); margin-top: 2px; }

    /* Confidence Bar */
    .confidence-section { margin-bottom: 28px; }
    .conf-label { font-size: 0.8rem; color: var(--text-2); font-weight: 500; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 8px; display: flex; justify-content: space-between; }
    .conf-label strong { color: var(--text-1); font-size: 1rem; }
    .bar-track {
      height: 10px; background: rgba(255,255,255,0.06);
      border-radius: 50px; overflow: hidden;
    }
    .bar-fill {
      height: 100%; border-radius: 50px;
      background: linear-gradient(90deg, #0ea5e9, #a78bfa);
      width: 0%; transition: width 1.2s cubic-bezier(0.23, 1, 0.32, 1);
      box-shadow: 0 0 10px rgba(56,189,248,0.5);
    }

    /* All-class Probabilities */
    .probs-section { margin-bottom: 28px; }
    .probs-title { font-size: 0.8rem; color: var(--text-2); font-weight: 500; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 12px; }
    .prob-row { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
    .prob-name { font-size: 0.85rem; width: 160px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text-2); }
    .prob-bar-track { flex: 1; height: 7px; background: rgba(255,255,255,0.06); border-radius: 50px; overflow: hidden; }
    .prob-bar-fill { height: 100%; border-radius: 50px; background: linear-gradient(90deg, #22d3ee, #6366f1); width: 0%; transition: width 1.2s cubic-bezier(0.23, 1, 0.32, 1); }
    .prob-pct { font-size: 0.82rem; color: var(--text-1); width: 44px; text-align: right; }

    /* Tip */
    .tip-card {
      background: rgba(56,189,248,0.07); border: 1px solid rgba(56,189,248,0.2);
      border-radius: var(--radius-md); padding: 16px 20px;
      display: flex; gap: 12px; align-items: flex-start; margin-bottom: 28px;
    }
    .tip-icon { font-size: 1.3rem; flex-shrink: 0; }
    .tip-text { font-size: 0.88rem; color: var(--text-2); line-height: 1.6; }

    /* Points badge */
    .points-badge {
      display: inline-flex; align-items: center; gap: 8px;
      background: linear-gradient(135deg, rgba(74,222,128,0.15), rgba(56,189,248,0.1));
      border: 1px solid rgba(74,222,128,0.3); border-radius: 50px;
      padding: 8px 18px; font-size: 0.9rem; font-weight: 700; color: var(--green);
      animation: popIn 0.5s ease 0.8s both;
    }

    /* Try Again Button */
    #try-again-btn {
      display: inline-flex; align-items: center; gap: 8px;
      margin-top: 24px; padding: 12px 24px;
      border: 1px solid var(--glass-border); border-radius: var(--radius-md);
      background: var(--glass); color: var(--text-2);
      font-family: 'Outfit', sans-serif; font-size: 0.9rem; font-weight: 500;
      cursor: pointer; transition: all 0.2s; backdrop-filter: blur(8px);
    }
    #try-again-btn:hover { border-color: var(--primary); color: var(--primary); background: rgba(56,189,248,0.06); }

    /* ── Stats Row ── */
    .stats-row {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px;
      margin-top: 48px;
      animation: fadeSlideUp 0.7s ease 0.5s both;
    }
    .stat-card {
      background: var(--glass); border: 1px solid var(--glass-border);
      border-radius: var(--radius-md); padding: 20px 16px; text-align: center;
      backdrop-filter: blur(16px); transition: transform 0.2s, box-shadow 0.2s;
    }
    .stat-card:hover { transform: translateY(-3px); box-shadow: 0 8px 24px rgba(0,0,0,0.3); }
    .stat-icon { font-size: 1.8rem; margin-bottom: 8px; }
    .stat-value { font-size: 1.5rem; font-weight: 800; color: var(--primary); }
    .stat-label { font-size: 0.78rem; color: var(--text-2); margin-top: 2px; text-transform: uppercase; letter-spacing: 0.5px; }

    /* ── Footer ── */
    footer {
      text-align: center; color: var(--text-3); font-size: 0.8rem; margin-top: 60px;
      animation: fadeSlideUp 0.7s ease 0.6s both;
    }

    /* ── Error Toast ── */
    #error-toast {
      position: fixed; bottom: 32px; left: 50%; transform: translateX(-50%) translateY(80px);
      background: rgba(248, 113, 113, 0.15); border: 1px solid rgba(248,113,113,0.4);
      color: var(--red); border-radius: var(--radius-md); padding: 14px 24px;
      font-size: 0.9rem; z-index: 999; transition: transform 0.4s ease;
      backdrop-filter: blur(12px); display: flex; align-items: center; gap: 10px;
      max-width: 400px; text-align: center;
    }
    #error-toast.show { transform: translateX(-50%) translateY(0); }

    /* ── Animations ── */
    @keyframes fadeSlideDown { from { opacity:0; transform:translateY(-18px); } to { opacity:1; transform:translateY(0); } }
    @keyframes fadeSlideUp   { from { opacity:0; transform:translateY(18px); }  to { opacity:1; transform:translateY(0); } }
    @keyframes spin          { to { transform: rotate(360deg); } }
    @keyframes pulse         { 0%,100% { transform: scale(1); } 50% { transform: scale(1.06); } }
    @keyframes popIn         { from { opacity:0; transform:scale(0.7); } to { opacity:1; transform:scale(1); } }
  </style>
</head>
<body>

<!-- Background Orbs -->
<div class="orb orb-1"></div>
<div class="orb orb-2"></div>
<div class="orb orb-3"></div>

<div class="wrapper">

  <!-- Header -->
  <header>
    <div class="logo-badge"><span>♻️</span> WasteML Classifier</div>
    <h1>Smart Waste Recognition</h1>
    <p class="subtitle">Drop an image and our AI will identify the waste type instantly.</p>
  </header>

  <!-- Drop Zone -->
  <div class="dropzone-card" id="dropzone" onclick="document.getElementById('file-input').click()">
    <span class="dz-icon">📸</span>
    <p class="dz-title">Drag & drop your image here</p>
    <p class="dz-sub">or <strong onclick="event.stopPropagation(); document.getElementById('file-input').click()">browse files</strong></p>
    <p class="dz-formats">Supports JPG, PNG, BMP, GIF · Max 10 MB</p>
  </div>
  <input type="file" id="file-input" accept="image/*">

  <!-- Image Preview -->
  <div id="preview-section">
    <div class="preview-grid">
      <div class="preview-img-card">
        <img id="preview-img" src="" alt="Preview"/>
        <div class="preview-img-info">
          <div class="preview-img-name" id="preview-name">—</div>
          <div class="preview-img-size" id="preview-size">—</div>
        </div>
      </div>
      <div style="display:flex;flex-direction:column;justify-content:center;gap:14px;">
        <button id="classify-btn">🔍 &nbsp;Classify Waste</button>
        <button id="try-again-btn" onclick="resetUI()">↩ &nbsp;Choose Another Image</button>
      </div>
    </div>
  </div>

  <!-- Loading -->
  <div id="loading-section">
    <div class="spinner" style="display:block;"></div>
    <p>Analysing image with AI model…</p>
  </div>

  <!-- Results -->
  <div id="result-section">
    <div class="result-card">
      <div class="result-header">
        <div class="result-icon" id="res-icon">♻️</div>
        <div class="result-label-group">
          <div class="result-label" id="res-label">—</div>
          <div class="result-sub" id="res-sub">Predicted waste category</div>
        </div>
      </div>

      <div class="confidence-section">
        <div class="conf-label">
          <span>Confidence</span>
          <strong id="conf-pct">—</strong>
        </div>
        <div class="bar-track"><div class="bar-fill" id="conf-bar"></div></div>
      </div>

      <div class="probs-section">
        <div class="probs-title">All Class Probabilities</div>
        <div id="prob-rows"></div>
      </div>

      <div class="tip-card">
        <span class="tip-icon">💡</span>
        <span class="tip-text" id="res-tip">—</span>
      </div>

      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">
        <div class="points-badge">🌟 &nbsp;+<span id="res-points">0</span> Eco Points Earned!</div>
        <button id="try-again-btn-2" class="" onclick="resetUI()" style="display:inline-flex;align-items:center;gap:8px;padding:10px 20px;border:1px solid rgba(255,255,255,0.1);border-radius:10px;background:rgba(255,255,255,0.05);color:#94a3b8;font-family:'Outfit',sans-serif;font-size:0.88rem;cursor:pointer;transition:all 0.2s;" onmouseover="this.style.borderColor='#38bdf8';this.style.color='#38bdf8'" onmouseout="this.style.borderColor='rgba(255,255,255,0.1)';this.style.color='#94a3b8'">↩ Classify Another</button>
      </div>
    </div>
  </div>

  <!-- Stats Row -->
  <div class="stats-row">
    <div class="stat-card">
      <div class="stat-icon">🥫</div>
      <div class="stat-value">Cans</div>
      <div class="stat-label">Cold Drink Cans</div>
    </div>
    <div class="stat-card">
      <div class="stat-icon">🤖</div>
      <div class="stat-value">256²</div>
      <div class="stat-label">Input Resolution</div>
    </div>
    <div class="stat-card">
      <div class="stat-icon">♻️</div>
      <div class="stat-value">Bottles</div>
      <div class="stat-label">Plastic Bottles</div>
    </div>
  </div>

  <footer>Built with TensorFlow · Flask · Love for the Planet 🌍</footer>
</div>

<!-- Error Toast -->
<div id="error-toast">⚠️ <span id="error-msg">Something went wrong.</span></div>

<script>
  // Ensure toast is hidden on load
  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('error-toast').classList.remove('show');
  });

  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const previewSection = document.getElementById('preview-section');
  const loadingSection = document.getElementById('loading-section');
  const resultSection = document.getElementById('result-section');
  const classifyBtn = document.getElementById('classify-btn');
  const errorToast = document.getElementById('error-toast');
  const errorMsg = document.getElementById('error-msg');

  let selectedFile = null;

  // ── Drag & Drop Handlers ──
  dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', e => {
    e.preventDefault(); dropzone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) loadFile(file);
    else showError('Please drop an image file.');
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) loadFile(fileInput.files[0]);
  });

  function loadFile(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = e => {
      document.getElementById('preview-img').src = e.target.result;
      document.getElementById('preview-name').textContent = file.name;
      document.getElementById('preview-size').textContent = formatBytes(file.size);
      previewSection.style.display = 'block';
      resultSection.style.display = 'none';
      loadingSection.style.display = 'none';
      // Animate in
      previewSection.style.animation = 'none';
      requestAnimationFrame(() => { previewSection.style.animation = 'fadeSlideUp 0.5s ease both'; });
    };
    reader.readAsDataURL(file);
  }

  function formatBytes(b) {
    if (b < 1024) return b + ' B';
    if (b < 1048576) return (b/1024).toFixed(1) + ' KB';
    return (b/1048576).toFixed(1) + ' MB';
  }

  // ── Classify ──
  classifyBtn.addEventListener('click', () => {
    if (!selectedFile) return;
    classifyBtn.disabled = true;
    loadingSection.style.display = 'block';
    previewSection.querySelector('.preview-grid').style.opacity = '0.4';

    const formData = new FormData();
    formData.append('image', selectedFile);

    fetch('/predict', { method: 'POST', body: formData })
      .then(r => r.json())
      .then(data => {
        loadingSection.style.display = 'none';
        previewSection.querySelector('.preview-grid').style.opacity = '1';
        classifyBtn.disabled = false;
        if (data.error) { showError(data.error); return; }
        renderResult(data);
      })
      .catch(err => {
        loadingSection.style.display = 'none';
        previewSection.querySelector('.preview-grid').style.opacity = '1';
        classifyBtn.disabled = false;
        showError('Network error. Is the server running?');
      });
  });

  function renderResult(data) {
    const meta = data.meta || {};
    document.getElementById('res-icon').textContent = meta.icon || '🗑️';
    document.getElementById('res-label').textContent = (data.predicted_label || '').replace(/_/g, ' ');
    document.getElementById('conf-pct').textContent = data.confidence.toFixed(1) + '%';
    document.getElementById('res-tip').textContent = meta.tip || '';
    document.getElementById('res-points').textContent = meta.points || 5;

    // Animate confidence bar
    setTimeout(() => {
      document.getElementById('conf-bar').style.width = data.confidence + '%';
    }, 100);

    // Per-class probability rows
    const container = document.getElementById('prob-rows');
    container.innerHTML = '';
    (data.class_names || []).forEach((name, i) => {
      const pct = ((data.probabilities[i] || 0) * 100).toFixed(1);
      const row = document.createElement('div');
      row.className = 'prob-row';
      row.innerHTML = `
        <span class="prob-name">${name.replace(/_/g,'&nbsp;')}</span>
        <div class="prob-bar-track"><div class="prob-bar-fill" data-pct="${pct}"></div></div>
        <span class="prob-pct">${pct}%</span>`;
      container.appendChild(row);
    });
    setTimeout(() => {
      container.querySelectorAll('.prob-bar-fill').forEach(el => {
        el.style.width = el.dataset.pct + '%';
      });
    }, 150);

    resultSection.style.display = 'block';
    resultSection.style.animation = 'none';
    requestAnimationFrame(() => { resultSection.style.animation = 'fadeSlideUp 0.5s ease both'; });
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function resetUI() {
    selectedFile = null;
    fileInput.value = '';
    previewSection.style.display = 'none';
    resultSection.style.display = 'none';
    loadingSection.style.display = 'none';
    document.getElementById('conf-bar').style.width = '0%';
  }

  function showError(msg) {
    errorMsg.textContent = msg;
    errorToast.classList.add('show');
    setTimeout(() => errorToast.classList.remove('show'), 4000);
  }
</script>
</body>
</html>
"""

# ── Flask App ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        pil_image = Image.open(io.BytesIO(file.read()))
    except Exception:
        return jsonify({"error": "Could not open image. Please try a valid JPG/PNG."}), 400

    try:
        model = get_model()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500

    batch = preprocess_image(pil_image)
    preds = model.predict(batch, verbose=0)
    probs = preds[0].tolist()

    idx = int(np.argmax(probs))
    label = DEFAULT_CLASS_NAMES[idx] if idx < len(DEFAULT_CLASS_NAMES) else f"class_{idx}"
    confidence = float(np.max(probs)) * 100.0
    meta = CLASS_META.get(label, DEFAULT_META)

    return jsonify(
        {
            "predicted_index": idx,
            "predicted_label": label,
            "confidence": confidence,
            "probabilities": probs,
            "class_names": DEFAULT_CLASS_NAMES,
            "meta": meta,
        }
    )


if __name__ == "__main__":
    print("\n[WasteML] Web UI running at --> http://localhost:5000\n")
    app.run(debug=True, port=5000)
