/**
 * DrowsinessDetector 웹 데모
 *
 * - MediaPipe Face Landmarker(Tasks JS)로 얼굴 랜드마크와 머리 자세 행렬을 얻고
 * - EAR(눈 감김)과 pitch(고개 숙임)를 파이썬 앱과 같은 규칙으로 판정한다.
 * - 카메라가 없어도 '데모 실행'으로 같은 흐름을 볼 수 있다.
 *
 * 외부 의존: @mediapipe/tasks-vision(jsDelivr), face_landmarker.task(Google 저장소)
 */

import {
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";

// 파이썬 앱(config.yaml)과 같은 기본값
const CONFIG = {
  earThreshold: 0.21,
  eyeSuspectSeconds: 0.4,
  eyeDrowsySeconds: 1.5,
  perclosWindowSeconds: 60,
  perclosMinSeconds: 5,
  perclosSuspect: 20,
  perclosDrowsy: 35,
  headPitchThreshold: 20,
  headDuration: 1.5,
  headSuspectRatio: 0.7,
  pitchSmoothing: 0.35,
  autoCalibrateSeconds: 1.5,
  alarmCooldownSeconds: 3.0,
  flashSeconds: 0.8,
};

const EYE_LEFT = [33, 160, 158, 133, 153, 144];
const EYE_RIGHT = [362, 385, 387, 263, 373, 380];

const NORMAL = "정상";
const SUSPICIOUS = "졸음 의심";
const DROWSY = "졸음";
const SIGNAL_EYE = "눈 감김";
const SIGNAL_HEAD = "고개 숙임";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const video = $("video");

/* ------------------------------------------------------------------ 상태 판정 */
class DrowsinessMonitor {
  constructor(config) {
    this.cfg = config;
    this.reset();
  }

  reset() {
    this.closedSince = null;
    this.headSince = null;
    this.window = [];
    this.pitchSmooth = null;
    this.yawSmooth = null;
    this.rollSmooth = null;
    this.pitchOffset = 0;
    this.calibrated = false;
    this.calibValues = [];
    this.firstFaceTime = null;
    this.lastAlertTime = -1e9;
    this.alertCount = 0;
    this.detected = 0;
  }

  recalibrate() {
    this.pitchOffset = 0;
    this.calibrated = false;
    this.calibValues = [];
    this.firstFaceTime = null;
  }

  _perclos(t, closed) {
    if (closed !== null) this.window.push([t, closed]);
    const cutoff = t - this.cfg.perclosWindowSeconds;
    while (this.window.length && this.window[0][0] < cutoff) this.window.shift();
    if (!this.window.length) return 0;
    const span = this.window[this.window.length - 1][0] - this.window[0][0];
    if (span < this.cfg.perclosMinSeconds) return 0;
    const closedCount = this.window.filter(([, c]) => c).length;
    return (100 * closedCount) / this.window.length;
  }

  update(t, ear, pose, found) {
    if (!found) {
      this.closedSince = null;
      this.headSince = null;
      this.pitchSmooth = this.yawSmooth = this.rollSmooth = null;
      this._perclos(t, null);
      return { t, found: false, status: NORMAL, risk: 0, signals: [], alarm: false };
    }

    this.detected += 1;

    // 정면 자세 자동 보정
    if (!this.calibrated && pose) {
      if (this.firstFaceTime === null) this.firstFaceTime = t;
      this.calibValues.push(pose.pitch);
      if (
        t - this.firstFaceTime >= this.cfg.autoCalibrateSeconds &&
        this.calibValues.length >= 5
      ) {
        const sorted = [...this.calibValues].sort((a, b) => a - b);
        this.pitchOffset = sorted[Math.floor(sorted.length / 2)];
        this.calibrated = true;
      }
    }

    const smooth = (prev, cur) =>
      cur === null ? prev : prev === null ? cur : this.cfg.pitchSmoothing * cur + (1 - this.cfg.pitchSmoothing) * prev;

    if (pose) {
      this.pitchSmooth = smooth(this.pitchSmooth, pose.pitch);
      this.yawSmooth = smooth(this.yawSmooth, pose.yaw);
      this.rollSmooth = smooth(this.rollSmooth, pose.roll);
    }
    const pitch = this.pitchSmooth === null ? null : this.pitchSmooth - this.pitchOffset;

    // 눈 감김
    const closed = ear !== null && ear < this.cfg.earThreshold;
    if (closed) {
      if (this.closedSince === null) this.closedSince = t;
    } else {
      this.closedSince = null;
    }
    const closedSeconds = this.closedSince === null ? 0 : Math.max(0, t - this.closedSince);
    const perclos = this._perclos(t, closed);

    // 고개 숙임
    const headDown = pitch !== null && pitch >= this.cfg.headPitchThreshold;
    if (headDown) {
      if (this.headSince === null) this.headSince = t;
    } else {
      this.headSince = null;
    }
    const headSeconds = this.headSince === null ? 0 : Math.max(0, t - this.headSince);

    // 신호별 점수와 위험도
    const eyeScore =
      100 *
      Math.max(
        Math.min(closedSeconds / this.cfg.eyeDrowsySeconds, 1),
        Math.min(perclos / this.cfg.perclosDrowsy, 1)
      );
    let headScore = 0;
    if (pitch !== null) {
      const angleRatio = Math.max(0, Math.min(pitch / this.cfg.headPitchThreshold, 1));
      const durationRatio = Math.min(headSeconds / this.cfg.headDuration, 1);
      headScore = 100 * (0.4 * angleRatio + 0.6 * durationRatio);
    }
    const risk = Math.round(100 * (1 - (1 - eyeScore / 100) * (1 - headScore / 100)));

    const eyeDrowsy = closedSeconds >= this.cfg.eyeDrowsySeconds;
    const headDrowsy = headSeconds >= this.cfg.headDuration;
    const eyeSuspect =
      closedSeconds >= this.cfg.eyeSuspectSeconds || perclos >= this.cfg.perclosSuspect;
    const headSuspect =
      (pitch !== null && pitch >= this.cfg.headPitchThreshold * this.cfg.headSuspectRatio) ||
      headSeconds >= this.cfg.headDuration * this.cfg.headSuspectRatio;

    const signals = [];
    let status = NORMAL;
    if (eyeDrowsy || headDrowsy) {
      status = DROWSY;
      if (eyeDrowsy) signals.push(SIGNAL_EYE);
      if (headDrowsy) signals.push(SIGNAL_HEAD);
    } else if (eyeSuspect || headSuspect || perclos >= this.cfg.perclosSuspect) {
      status = SUSPICIOUS;
      if (eyeSuspect) signals.push(SIGNAL_EYE);
      if (headSuspect) signals.push(SIGNAL_HEAD);
    }

    let alarm = false;
    if (status === DROWSY && t - this.lastAlertTime >= this.cfg.alarmCooldownSeconds) {
      alarm = true;
      this.lastAlertTime = t;
      this.alertCount += 1;
    }

    return {
      t,
      found: true,
      status,
      risk,
      signals,
      alarm,
      ear,
      closedSeconds,
      perclos,
      pitch,
      yaw: this.yawSmooth,
      roll: this.rollSmooth,
      headSeconds,
      alertCount: this.alertCount,
      calibrated: this.calibrated,
      pitchOffset: this.pitchOffset,
    };
  }
}

/* ------------------------------------------------------------------ 모델 */
class FaceModel {
  constructor() {
    this.landmarker = null;
    this.loading = null;
  }

  async load() {
    if (this.loading) return this.loading;
    this.loading = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
      this.landmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFacialTransformationMatrixes: true,
      });
      return this.landmarker;
    })();
    return this.loading;
  }

  static ear(points) {
    const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
    const width = d(points[0], points[3]);
    if (width < 1e-6) return 0;
    return (d(points[1], points[5]) + d(points[2], points[4])) / (2 * width);
  }

  /**
   * 얼굴 행렬에서 머리 자세를 구한다.
   * MediaPipe 정준 얼굴 모델은 +Z가 얼굴 바깥(카메라 쪽)을 향하므로,
   * 행렬의 3번째 축(z)이 얼굴이 바라보는 방향이다.
   */
  static poseFromMatrix(data) {
    const fx = data[8];
    const fy = data[9];
    const fz = data[10];
    const pitch = (Math.asin(Math.max(-1, Math.min(1, -fy))) * 180) / Math.PI;
    const yaw = (Math.atan2(fx, fz) * 180) / Math.PI;
    return { pitch, yaw, roll: 0 };
  }

  detect(source, timestampMs) {
    if (!this.landmarker) return null;
    const result = this.landmarker.detectForVideo(source, timestampMs);
    if (!result.faceLandmarks || !result.faceLandmarks.length) return null;
    const landmarks = result.faceLandmarks[0];
    const ear = (FaceModel.ear(EYE_LEFT.map((i) => landmarks[i])) +
      FaceModel.ear(EYE_RIGHT.map((i) => landmarks[i]))) / 2;

    let pose = null;
    if (result.facialTransformationMatrixes && result.facialTransformationMatrixes.length) {
      pose = FaceModel.poseFromMatrix(result.facialTransformationMatrixes[0].data);
    }
    // roll은 눈을 잇는 선에서 구한다 (행렬 없이도 안정적)
    const left = landmarks[EYE_LEFT[0]];
    const right = landmarks[EYE_RIGHT[3]];
    if (pose) {
      pose.roll = (Math.atan2(right.y - left.y, right.x - left.x) * 180) / Math.PI;
    }
    return { landmarks, ear, pose };
  }
}

/* ------------------------------------------------------------------ 데모 대본 */
const DEMO_TIMELINE = [
  // [시작 시각, EAR, pitch]
  [0.0, 0.30, 0],
  [4.0, 0.10, 0],
  [4.25, 0.30, 0],
  [8.0, 0.09, 2],
  [12.5, 0.30, 0],
  [16.0, 0.26, 30],
  [21.0, 0.30, 0],
  [24.0, 0.08, 31],
  [31.0, 0.30, 0],
  [34.0, 0.30, 0],
];

function demoState(t) {
  const ramp = 0.3;
  let prev = DEMO_TIMELINE[0];
  for (let i = 1; i < DEMO_TIMELINE.length; i += 1) {
    const cur = DEMO_TIMELINE[i];
    if (t < cur[0]) {
      const start = Math.max(prev[0], cur[0] - ramp);
      if (t < start) return [prev[1], prev[2]];
      const ratio = (t - start) / Math.max(1e-6, cur[0] - start);
      return [prev[1] + (cur[1] - prev[1]) * ratio, prev[2] + (cur[2] - prev[2]) * ratio];
    }
    prev = cur;
  }
  return [prev[1], prev[2]];
}

/* ------------------------------------------------------------------ 그리기 */
function drawCameraFrame(source) {
  const w = canvas.width;
  const h = canvas.height;
  ctx.save();
  ctx.translate(w, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(source, 0, 0, w, h);
  ctx.restore();
}

function drawEyes(landmarks, ear) {
  if (!landmarks) return;
  const w = canvas.width;
  const h = canvas.height;
  const color = ear < CONFIG.earThreshold ? "#ff5a4f" : "#39d98a";
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  for (const eye of [EYE_LEFT, EYE_RIGHT]) {
    ctx.beginPath();
    eye.forEach((idx, i) => {
      // 셀카처럼 좌우 반전해 그린다
      const x = (1 - landmarks[idx].x) * w;
      const y = landmarks[idx].y * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
    for (const idx of eye) {
      const x = (1 - landmarks[idx].x) * w;
      const y = landmarks[idx].y * h;
      ctx.beginPath();
      ctx.arc(x, y, 1.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function drawDemoFrame(t, ear, pitch) {
  const w = canvas.width;
  const h = canvas.height;
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, "#2a2825");
  bg.addColorStop(1, "#141313");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // 책상과 모니터 불빛
  ctx.fillStyle = "#201e1c";
  ctx.fillRect(0, h * 0.8, w, h * 0.2);
  const glow = ctx.createRadialGradient(w * 0.28, h * 0.55, 40, w * 0.28, h * 0.55, w * 0.45);
  glow.addColorStop(0, "rgba(120,140,160,0.35)");
  glow.addColorStop(1, "rgba(120,140,160,0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);

  const faceW = w * 0.15;
  const faceH = h * 0.225 * Math.max(0.68, 1 - pitch / 150);
  const cx = w * 0.5;
  const cy = h * 0.44 + pitch * 2.4;

  // 머리카락(뒤)
  ctx.fillStyle = "#26242a";
  ctx.beginPath();
  ctx.ellipse(cx, cy - faceH * 0.18, faceW * 1.2, faceH * 1.26, 0, 0, Math.PI * 2);
  ctx.fill();

  // 목
  ctx.fillStyle = "#7c90a8";
  ctx.fillRect(cx - faceW * 0.3, cy + faceH * 0.6, faceW * 0.6, faceH * 1.0);

  // 어깨
  ctx.fillStyle = "#5c5e64";
  ctx.beginPath();
  ctx.ellipse(cx, cy + faceH * 2.3, faceW * 2.4, faceH * 1.15, 0, Math.PI, Math.PI * 2);
  ctx.fill();

  // 얼굴
  ctx.fillStyle = "#98adca";
  ctx.beginPath();
  ctx.ellipse(cx, cy, faceW, faceH, 0, 0, Math.PI * 2);
  ctx.fill();

  // 눈썹
  ctx.strokeStyle = "#26242a";
  ctx.lineWidth = 5;
  for (const sign of [-1, 1]) {
    const bx = cx + sign * faceW * 0.4;
    const by = cy - faceH * 0.24;
    ctx.beginPath();
    ctx.moveTo(bx - faceW * 0.21, by + 3);
    ctx.lineTo(bx + faceW * 0.19, by - 2);
    ctx.stroke();
  }

  // 눈
  const openness = Math.max(0, Math.min(1, (ear - 0.06) / 0.26));
  for (const sign of [-1, 1]) {
    const ex = cx + sign * faceW * 0.4;
    const ey = cy - faceH * 0.08;
    const ew = faceW * 0.21;
    ctx.strokeStyle = "#3e3a40";
    ctx.lineWidth = 2;
    if (openness < 0.18) {
      ctx.beginPath();
      ctx.ellipse(ex, ey - 2, ew, Math.max(2, ew * 0.16), 0, 0, Math.PI);
      ctx.stroke();
    } else {
      ctx.fillStyle = "#f6f6f6";
      ctx.beginPath();
      ctx.ellipse(ex, ey, ew, Math.max(3, ew * 0.52 * openness), 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#3a3434";
      ctx.beginPath();
      ctx.arc(ex, ey, Math.max(2, ew * 0.22), 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#4a4042";
      ctx.beginPath();
      ctx.ellipse(ex, ey, ew, Math.max(3, ew * 0.52 * openness), 0, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // 코와 입
  ctx.strokeStyle = "#7c90a8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, cy - faceH * 0.02);
  ctx.lineTo(cx, cy + faceH * 0.18);
  ctx.stroke();
  ctx.strokeStyle = "#6f5a68";
  ctx.beginPath();
  ctx.ellipse(cx, cy + faceH * 0.38, faceW * 0.24, faceH * 0.06, 0, 0.1, Math.PI - 0.1);
  ctx.stroke();

  ctx.fillStyle = "rgba(150,150,150,0.65)";
  ctx.font = "14px system-ui";
  ctx.fillText("DEMO · synthetic feed", w - 190, h - 16);
}

/* ------------------------------------------------------------------ 화면 */
const model = new FaceModel();
let monitor = new DrowsinessMonitor(CONFIG);
let mode = "idle"; // idle | camera | demo
let stream = null;
let startedAt = 0;
let lastTimestampMs = 0;
let flashUntil = 0;
let soundOn = true;
let csvRows = [];
let latest = null;
let loopRunning = false;

function setStatus(snap) {
  const card = $("statusCard");
  const label = $("statusLabel");
  const risk = $("statusRisk");
  const fill = $("riskFill");
  if (!snap || !snap.found) {
    card.dataset.state = NORMAL;
    label.textContent = mode === "idle" ? "대기" : "얼굴 찾는 중";
    risk.textContent = "위험도 0";
    fill.style.width = "0%";
    fill.style.background = "#2ecc71";
    return;
  }
  card.dataset.state = snap.status;
  label.textContent = snap.status;
  risk.textContent = `위험도 ${snap.risk}`;
  fill.style.width = `${Math.max(2, snap.risk)}%`;
  fill.style.background = snap.status === DROWSY ? "#e74c3c" : snap.status === SUSPICIOUS ? "#f1c40f" : "#2ecc71";
}

function updatePanel(snap) {
  if (!snap || !snap.found) {
    $("valEar").textContent = "-";
    $("valPerclos").textContent = "0.0%";
    $("valPitch").textContent = "-";
    $("valYawRoll").textContent = "- / -";
    return;
  }
  $("valEar").textContent = snap.ear.toFixed(3);
  $("valClosed").textContent = snap.closedSeconds.toFixed(1);
  $("valPerclos").textContent = `${snap.perclos.toFixed(1)}%`;
  $("valPitch").textContent = snap.pitch === null ? "-" : `${snap.pitch.toFixed(1)}°`;
  $("valHead").textContent = snap.headSeconds.toFixed(1);
  $("valYawRoll").textContent =
    snap.pitch === null ? "- / -" : `${snap.yaw.toFixed(1)}° / ${snap.roll.toFixed(1)}°`;
  $("valSignals").textContent = snap.signals.length
    ? snap.signals.length === 2
      ? "눈 감김+고개 숙임"
      : snap.signals[0]
    : "-";
  $("valAlerts").textContent = `${snap.alertCount}회`;
  $("calibBox").textContent = snap.calibrated
    ? `정면 보정: ${snap.pitchOffset >= 0 ? "+" : ""}${snap.pitchOffset.toFixed(1)}° 기준`
    : "정면 보정 중... 정면을 바라봐 주세요";
}

function handleAlert(snap) {
  flashUntil = snap.t + CONFIG.flashSeconds;
  $("flash").classList.add("on");
  $("banner").classList.add("on");
  if (soundOn) beep();
  // 경고 순간을 CSV에도 강조해서 남긴다
  if (csvRows.length) csvRows[csvRows.length - 1].alert = snap.alertCount;
}

function clearFlash(t) {
  if (t >= flashUntil) {
    $("flash").classList.remove("on");
    $("banner").classList.remove("on");
  }
}

let audioCtx = null;
function beep() {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const now = audioCtx.currentTime;
    [880, 1320].forEach((freq, i) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.frequency.value = freq;
      osc.type = "sine";
      gain.gain.setValueAtTime(0.0001, now + i * 0.18);
      gain.gain.exponentialRampToValueAtTime(0.18, now + i * 0.18 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.18 + 0.16);
      osc.connect(gain).connect(audioCtx.destination);
      osc.start(now + i * 0.18);
      osc.stop(now + i * 0.18 + 0.18);
    });
  } catch (err) {
    /* 소리를 낼 수 없는 환경은 무시 */
  }
}

function appendCsv(snap, elapsed) {
  if (!snap || !snap.found) return;
  csvRows.push({
    time: new Date().toISOString(),
    elapsed,
    ear: snap.ear,
    eyeClosed: snap.closedSeconds,
    perclos: snap.perclos,
    pitch: snap.pitch,
    yaw: snap.yaw,
    roll: snap.roll,
    headDown: snap.headSeconds,
    risk: snap.risk,
    status: snap.status,
    signals: snap.signals.length === 2 ? "눈 감김+고개 숙임" : snap.signals[0] || "-",
    alert: snap.alertCount,
  });
}

/* ------------------------------------------------------------------ 루프 */
function startLoop() {
  if (loopRunning) return;
  loopRunning = true;
  requestAnimationFrame(loop);
}

function loop(now) {
  if (mode === "idle") {
    loopRunning = false;
    return;
  }
  const t = (now - startedAt) / 1000;

  let snap = null;
  if (mode === "camera") {
    if (video.readyState >= 2) {
      drawCameraFrame(video);
      const result = model.detect(video, now - lastTimestampMs > 0 ? now : now + 1);
      lastTimestampMs = now;
      const found = !!result;
      snap = monitor.update(t, result ? result.ear : null, result ? result.pose : null, found);
      drawEyes(result ? result.landmarks : null, result ? result.ear : 1);
      $("stageNote").classList.add("hidden");
    }
  } else if (mode === "demo") {
    const [ear, pitch] = demoState(t);
    drawDemoFrame(t, ear, pitch);
    snap = monitor.update(t, ear, { pitch, yaw: 0, roll: 0 }, true);
  }

  if (snap) {
    latest = snap;
    setStatus(snap);
    updatePanel(snap);
    if (snap.alarm) handleAlert(snap);
    clearFlash(t);
    appendCsv(snap, t);
  }

  requestAnimationFrame(loop);
}

/* ------------------------------------------------------------------ 시작·정지 */
async function startCamera() {
  try {
    stopAll(false);
    $("stageNote").textContent = "모델을 불러오는 중입니다...";
    $("stageNote").classList.remove("hidden");
    await model.load();

    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 960, height: 720, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();

    monitor = new DrowsinessMonitor(CONFIG);
    csvRows = [];
    mode = "camera";
    startedAt = performance.now();
    $("stageNote").classList.add("hidden");
    setRunningUI(true);
    startLoop();
  } catch (err) {
    console.error(err);
    mode = "idle";
    $("stageNote").classList.remove("hidden");
    $("stageNote").textContent =
      err && err.name === "NotAllowedError"
        ? "카메라 권한이 거부되었습니다. 브라우저 주소창의 카메라 아이콘에서 허용해 주세요."
        : "카메라를 열지 못했습니다. 웹캠이 없으면 '데모 실행'을 눌러 주세요.";
  }
}

function startDemo() {
  stopAll(false);
  const seek = Number(new URLSearchParams(location.search).get("t") || 0);
  monitor = new DrowsinessMonitor(CONFIG);
  // 데모 대본의 pitch는 이미 '정면=0' 기준이므로 자동 보정을 건너뛴다
  monitor.calibrated = true;
  monitor.pitchOffset = 0;
  csvRows = [];
  mode = "demo";
  startedAt = performance.now() - seek * 1000;
  $("stageNote").classList.add("hidden");
  setRunningUI(true);
  startLoop();
}

function stopAll(showNote = true) {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  mode = "idle";
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#0a0d11";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  $("flash").classList.remove("on");
  $("banner").classList.remove("on");
  setStatus(null);
  updatePanel(null);
  setRunningUI(false);
  if (showNote) {
    $("stageNote").classList.remove("hidden");
    $("stageNote").textContent = "카메라를 켜거나 데모를 실행하세요";
  }
}

function setRunningUI(running) {
  $("btnCamera").disabled = running;
  $("btnDemo").disabled = running;
  $("btnStop").disabled = !running;
  $("btnCalibrate").disabled = !running;
  $("btnCsv").disabled = csvRows.length === 0;
}

/* ------------------------------------------------------------------ 내보내기 */
function downloadCsv() {
  if (!csvRows.length) return;
  const header = [
    "timestamp", "elapsed_s", "ear", "eye_closed_s", "perclos",
    "pitch_deg", "yaw_deg", "roll_deg", "head_down_s", "risk",
    "status", "signals", "alert_count",
  ];
  const lines = [header.join(",")];
  for (const row of csvRows) {
    lines.push([
      row.time, row.elapsed.toFixed(2), row.ear.toFixed(4),
      row.eyeClosed.toFixed(2), row.perclos.toFixed(1),
      row.pitch === null ? "" : row.pitch.toFixed(1),
      row.yaw === null ? "" : row.yaw.toFixed(1),
      row.roll === null ? "" : row.roll.toFixed(1),
      row.headDown.toFixed(2), row.risk, row.status, row.signals,
      row.alert,
    ].join(","));
  }
  const blob = new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  a.download = `webdemo_session_${stamp}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

/* ------------------------------------------------------------------ 이벤트 */
$("btnCamera").addEventListener("click", startCamera);
$("btnDemo").addEventListener("click", startDemo);
$("btnStop").addEventListener("click", () => stopAll(true));
$("btnCsv").addEventListener("click", downloadCsv);
$("btnCalibrate").addEventListener("click", () => monitor.recalibrate());
$("btnSound").addEventListener("click", (event) => {
  soundOn = !soundOn;
  event.currentTarget.textContent = soundOn ? "소리 켜짐" : "소리 꺼짐";
  event.currentTarget.setAttribute("aria-pressed", String(soundOn));
});
window.addEventListener("keydown", (event) => {
  if (event.key === "c" || event.key === "C") monitor.recalibrate();
  if (event.key === "m" || event.key === "M") $("btnSound").click();
});

setInterval(() => {
  $("btnCsv").disabled = csvRows.length === 0;
}, 1000);
