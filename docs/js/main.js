(() => {
  const MAX_AUDIO_BYTES = 50 * 1024 * 1024;
  const experiments = {
    spectral: {
      input: "./assets/audio/librispeech-noisy-sample.wav",
      output: "./assets/audio/librispeech-spectral-gate-sample.wav",
      title: "Speech + seeded stationary noise",
      detail: "6.205-second LibriSpeech excerpt · seed 2026",
      outputTitle: "STFT spectral-gate baseline",
      outputDetail: "Noise profile from the leading noise-only interval.",
      outputMethod: "CLASSIC DSP OUTPUT",
      metric: "./data/speech-demo-metrics.json",
      waveform: "./assets/plots/audio-waveform-comparison.png",
      spectrogram: "./assets/plots/audio-spectrogram-comparison.png",
      labels: ["Noisy input", "Spectral-gate output"],
    },
    masknet: {
      input: "./data/masknet-validation-audio/noisy.wav",
      output: "./data/masknet-validation-audio/enhanced.wav",
      title: "Held-out noisy utterance",
      detail: "2.04-second validation clip · speaker 1272",
      outputTitle: "Compact MaskNet output",
      outputDetail: "24 paired clips · 19 train / 5 validation · two CPU epochs.",
      outputMethod: "SMALL NEURAL HOLDOUT",
      metric: "./data/masknet.json",
      waveform: "./assets/plots/audio-masknet-validation.png",
      spectrogram: "./assets/plots/audio-masknet-validation.png",
      labels: ["Noisy input", "MaskNet output"],
    },
  };
  const select = document.querySelector("#experiment-select");
  const inputPlayer = document.querySelector("#input-audio");
  const outputPlayer = document.querySelector("#output-audio");
  const comparisonImage = document.querySelector("#comparison-image");
  const status = document.querySelector("#sample-status");
  const canvas = document.querySelector("#wave-canvas");
  const canvasContext = canvas.getContext("2d");
  let currentVisual = "waveform";
  let selectedFile = null;

  function setAudio(player, path) {
    player.pause();
    player.src = path;
    player.load();
  }

  async function loadExperiment() {
    const experiment = experiments[select.value];
    status.classList.remove("is-error");
    status.innerHTML = '<span class="signal-dot"></span> Loading saved experiment metrics…';
    document.querySelector("#input-sisdr").textContent = "—";
    document.querySelector("#output-sisdr").textContent = "—";
    document.querySelector("#sisdr-change").textContent = "—";
    setAudio(inputPlayer, experiment.input);
    setAudio(outputPlayer, experiment.output);
    document.querySelector("#input-title").textContent = experiment.title;
    document.querySelector("#input-detail").textContent = experiment.detail;
    document.querySelector("#output-title").textContent = experiment.outputTitle;
    document.querySelector("#output-detail").textContent = experiment.outputDetail;
    document.querySelector("#output-method").textContent = experiment.outputMethod;
    updateVisualization();
    try {
      const response = await fetch(experiment.metric);
      if (!response.ok) throw new Error("Saved metric JSON is unavailable.");
      const result = await response.json();
      const input = select.value === "spectral" ? result.input_si_sdr_db : result.mean_validation_si_sdr_input_db;
      const output = select.value === "spectral" ? result.output_si_sdr_db : result.mean_validation_si_sdr_output_db;
      const delta = output - input;
      document.querySelector("#input-sisdr").textContent = `${input.toFixed(2)} dB`;
      document.querySelector("#output-sisdr").textContent = `${output.toFixed(2)} dB`;
      document.querySelector("#sisdr-change").textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(2)} dB`;
      document.querySelector("#metric-caveat").textContent = select.value === "spectral"
        ? "One constructed mixture. SI-SDR compares against its known clean reference; it is not a listening score."
        : "Mean over five held-out clips from one speaker. SI-SDR is not a perceptual listening score.";
      status.innerHTML = `<span class="signal-dot"></span> Saved Python output loaded · ${experiment.labels.join(" vs ")}`;
    } catch (error) {
      status.classList.add("is-error"); status.textContent = `Could not load saved metrics: ${error.message}`;
    }
  }

  function updateVisualization() {
    const experiment = experiments[select.value];
    const path = currentVisual === "waveform" ? experiment.waveform : experiment.spectrogram;
    comparisonImage.src = path;
    comparisonImage.alt = `${currentVisual === "waveform" ? "Waveform" : "Spectrogram"} from the actual ${select.value === "spectral" ? "spectral-gate" : "MaskNet"} experiment output`;
    document.querySelector("#comparison-caption").textContent = select.value === "spectral"
      ? `Actual saved ${currentVisual} visualization · the browser is not running the enhancer.`
      : `Actual held-out ${currentVisual} visualization from the paired MaskNet run.`;
  }

  function drawEmpty(message) {
    const width = Math.max(320, Math.floor(canvas.clientWidth * window.devicePixelRatio));
    const height = Math.floor(width * 0.267);
    canvas.width = width; canvas.height = height;
    canvasContext.fillStyle = "#111b22"; canvasContext.fillRect(0, 0, width, height);
    canvasContext.strokeStyle = "#33474d"; canvasContext.lineWidth = 1;
    canvasContext.beginPath(); canvasContext.moveTo(0, height / 2); canvasContext.lineTo(width, height / 2); canvasContext.stroke();
    canvasContext.fillStyle = "#91a3a3"; canvasContext.font = `${Math.max(10, width / 95)}px monospace`; canvasContext.textAlign = "center";
    canvasContext.fillText(message, width / 2, height / 2 - 10);
  }

  function drawWaveform(samples) {
    const width = Math.max(320, Math.floor(canvas.clientWidth * window.devicePixelRatio));
    const height = Math.floor(width * 0.267);
    canvas.width = width; canvas.height = height;
    canvasContext.fillStyle = "#111b22"; canvasContext.fillRect(0, 0, width, height);
    canvasContext.strokeStyle = "#33474d"; canvasContext.lineWidth = 1;
    canvasContext.beginPath(); canvasContext.moveTo(0, height / 2); canvasContext.lineTo(width, height / 2); canvasContext.stroke();
    const step = Math.max(1, Math.floor(samples.length / width));
    canvasContext.strokeStyle = "#60c6b5"; canvasContext.lineWidth = 1.2; canvasContext.beginPath();
    for (let x = 0; x < width; x += 1) {
      let low = 1, high = -1;
      for (let i = x * step; i < Math.min(samples.length, (x + 1) * step); i += 1) {
        low = Math.min(low, samples[i]); high = Math.max(high, samples[i]);
      }
      const top = height / 2 - high * height * .43;
      const bottom = height / 2 - low * height * .43;
      canvasContext.moveTo(x, top); canvasContext.lineTo(x, bottom);
    }
    canvasContext.stroke();
  }

  function analyzeDecoded(buffer, label) {
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, index) => buffer.getChannelData(index));
    const count = buffer.length;
    let sumSquares = 0, peak = 0, clipped = 0;
    for (let channel = 0; channel < channels.length; channel += 1) {
      const samples = channels[channel];
      for (let i = 0; i < samples.length; i += 1) {
        const abs = Math.abs(samples[i]); sumSquares += samples[i] * samples[i];
        if (abs > peak) peak = abs; if (abs >= .999) clipped += 1;
      }
    }
    const totalSamples = count * channels.length;
    const rms = Math.sqrt(sumSquares / Math.max(totalSamples, 1));
    const channel = channels[0];
    drawWaveform(channel);
    document.querySelector("#filename-label").textContent = label;
    document.querySelector("#file-duration").textContent = `${buffer.duration.toFixed(2)} s`;
    document.querySelector("#file-rms").textContent = `${rms > 0 ? (20 * Math.log10(rms)).toFixed(1) : "−∞"} dBFS`;
    document.querySelector("#file-peak").textContent = `${peak.toFixed(3)}${clipped ? ` · ${clipped} clipped` : ""}`;
    document.querySelector("#file-format").textContent = `${buffer.sampleRate.toLocaleString()} Hz · ${buffer.numberOfChannels} ch`;
    const state = document.querySelector("#analysis-state"); state.classList.remove("is-error");
    state.textContent = `Decoded locally. ${totalSamples.toLocaleString()} channel samples inspected; no enhancement was applied.`;
  }

  function resetFileMetrics() {
    document.querySelector("#file-duration").textContent = "—";
    document.querySelector("#file-rms").textContent = "—";
    document.querySelector("#file-peak").textContent = "—";
    document.querySelector("#file-format").textContent = "—";
  }

  select.addEventListener("change", loadExperiment);
  document.querySelectorAll(".visual-tab").forEach((button) => button.addEventListener("click", () => {
    currentVisual = button.dataset.visual;
    document.querySelectorAll(".visual-tab").forEach((tab) => { const active = tab === button; tab.classList.toggle("is-active", active); tab.setAttribute("aria-pressed", String(active)); });
    updateVisualization();
  }));
  document.querySelector("#audio-file").addEventListener("change", (event) => {
    selectedFile = event.target.files?.[0] || null;
    if (selectedFile && selectedFile.size > MAX_AUDIO_BYTES) {
      selectedFile = null; event.target.value = "";
      document.querySelector("#analyze-local").disabled = true;
      document.querySelector("#analysis-state").classList.add("is-error");
      document.querySelector("#analysis-state").textContent = "Choose an audio file smaller than 50 MB for local browser analysis.";
      resetFileMetrics(); drawEmpty("File exceeds the local analysis limit"); return;
    }
    document.querySelector("#analyze-local").disabled = !selectedFile;
    resetFileMetrics();
    if (selectedFile) {
      document.querySelector("#filename-label").textContent = selectedFile.name;
      document.querySelector("#analysis-state").classList.remove("is-error");
      document.querySelector("#analysis-state").textContent = `${(selectedFile.size / 1024 / 1024).toFixed(2)} MB selected. Analysis runs only after you press the button.`;
    }
  });
  document.querySelector("#analyze-local").addEventListener("click", async () => {
    if (!selectedFile) return;
    const button = document.querySelector("#analyze-local");
    const state = document.querySelector("#analysis-state");
    button.disabled = true; button.textContent = "Decoding locally…"; state.classList.remove("is-error");
    resetFileMetrics();
    let context;
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass) throw new Error("This browser does not support Web Audio decoding.");
      context = new AudioContextClass();
      const bytes = await selectedFile.arrayBuffer();
      const buffer = await context.decodeAudioData(bytes.slice(0));
      analyzeDecoded(buffer, selectedFile.name);
    } catch (error) {
      state.classList.add("is-error"); state.textContent = `Could not decode this audio file: ${error.message}`;
      drawEmpty("Select a browser-supported audio file");
    } finally {
      if (context) await context.close().catch(() => {});
      button.disabled = !selectedFile; button.innerHTML = 'Analyze locally <span aria-hidden="true">→</span>';
    }
  });
  document.querySelectorAll("audio").forEach((player) => player.setAttribute("preload", "none"));
  window.addEventListener("resize", () => { if (!selectedFile) drawEmpty("Choose a local file to inspect its waveform"); });
  drawEmpty("Choose a local file to inspect its waveform");
  loadExperiment();
})();
