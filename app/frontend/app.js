/**
 * Giám sát an toàn hồ bơi — Frontend Controller (Real-Time Direct Reference)
 * - Video và Camera phát trực tiếp 60 FPS ngay lập tức (không chờ nạp từng frame).
 * - Luồng AI quét liên tục bất đồng bộ qua WebSocket và vẽ lớp tham chiếu (ROI, BoT-SORT, Kết luận)
 *   trực tiếp lên luồng hình ảnh thời gian thực.
 */

'use strict';

const CONFIG = {
  WS_BASE: `ws://${location.hostname}:8000/ws`,
  API_BASE: `http://${location.hostname}:8000/api`,
  VIDEO_WS: null,
  DANGER_THRESHOLD: 0.55,
  WARN_THRESHOLD: 0.35,
  ALERT_SOUND: true,
  FPS_WINDOW: 20,
  STREAM_MAX_WIDTH: 640,
};

CONFIG.VIDEO_WS = `${CONFIG.WS_BASE}/video`;

const SKELETON_PAIRS = [
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [11, 12], [5, 11], [6, 12], [11, 13], [13, 15], [12, 14], [14, 16]
];

const state = {
  ws: null,
  wsInFlight: false,
  needTrackerReset: false,
  mode: 'idle', // 'idle' | 'upload' | 'video' | 'camera'
  frameCount: 0,
  fpsBuffer: [],
  totalAlerts: 0,
  alerts: [],
  cameraStream: null,
  cameraVideoEl: null,
  rafId: null,
  lastAlertModalTime: 0,
  lastRenderedImage: null,
  drawingROI: false,
  roiPoints: [],
  liveOverlay: {
    detections: [],
    roiContours: [],
    showPose: false,
    updatedAt: 0,
  },
};

const dom = {
  canvas:          document.getElementById('videoCanvas'),
  videoOverlay:    document.getElementById('videoOverlay'),
  roiBanner:       document.getElementById('roiBanner'),
  roiModeBadge:    document.getElementById('roiModeBadge'),
  btnUpload:       document.getElementById('btnUpload'),
  btnUploadVideo:  document.getElementById('btnUploadVideo'),
  btnCamera:       document.getElementById('btnCamera'),
  btnDrawROI:      document.getElementById('btnDrawROI'),
  btnSaveROI:      document.getElementById('btnSaveROI'),
  btnCancelROI:    document.getElementById('btnCancelROI'),
  btnResetROI:     document.getElementById('btnResetROI'),
  chkTiling:       document.getElementById('chkTiling'),
  chkShowROI:      document.getElementById('chkShowROI'),
  chkShowPose:     document.getElementById('chkShowPose'),
  inpDisappearSec: document.getElementById('inpDisappearSec'),
  inpSubmergeSec:  document.getElementById('inpSubmergeSec'),
  fileInput:       document.getElementById('fileInput'),
  videoFileInput:  document.getElementById('videoFileInput'),
  uploadedVideo:   document.getElementById('uploadedVideo'),
  videoPlayerBar:  document.getElementById('videoPlayerBar'),
  vbarPlayPause:   document.getElementById('vbarPlayPause'),
  vbarTime:        document.getElementById('vbarTime'),
  vbarProgress:    document.getElementById('vbarProgress'),
  vbarStop:        document.getElementById('vbarStop'),
  statusDot:       document.getElementById('statusDot'),
  statusText:      document.getElementById('statusText'),
  modeLabel:       document.getElementById('modeLabel'),
  headerTime:      document.getElementById('headerTime'),
  fpsDisplay:      document.getElementById('fpsDisplay'),
  frameCount:      document.getElementById('frameCount'),
  personCount:     document.getElementById('personCount'),
  innerCount:      document.getElementById('innerCount'),
  edgeCount:       document.getElementById('edgeCount'),
  deckCount:       document.getElementById('deckCount'),
  vanishedCount:   document.getElementById('vanishedCount'),
  verdictCard:     document.getElementById('verdictCard'),
  verdictHeadline: document.getElementById('verdictHeadline'),
  verdictDetail:   document.getElementById('verdictDetail'),
  detectionList:   document.getElementById('detectionList'),
  detectionBadge:  document.getElementById('detectionBadge'),
  alertList:       document.getElementById('alertList'),
  alertModal:      document.getElementById('alertModal'),
  modalBody:       document.getElementById('modalBody'),
  modalClose:      document.getElementById('modalClose'),
  footerStats:     document.getElementById('footerStats'),
};

const ctx = dom.canvas.getContext('2d');
const captureCanvas = document.createElement('canvas');
const captureCtx = captureCanvas.getContext('2d');
let isScrubbing = false;

function init() {
  bindEvents();
  startClock();
  syncBackendStatusAndConfig();
  drawIdleFrame();
}

function bindEvents() {
  dom.btnUpload.addEventListener('click', () => dom.fileInput.click());
  dom.fileInput.addEventListener('change', handleFileUpload);
  dom.btnUploadVideo.addEventListener('click', () => dom.videoFileInput.click());
  dom.videoFileInput.addEventListener('change', handleVideoFileUpload);

  dom.vbarPlayPause.addEventListener('click', toggleVideoPlayPause);
  dom.vbarStop.addEventListener('click', stopVideoStream);
  dom.vbarProgress.addEventListener('mousedown', () => { isScrubbing = true; });
  dom.vbarProgress.addEventListener('mouseup', () => { isScrubbing = false; });
  dom.vbarProgress.addEventListener('input', seekVideoProgress);

  dom.btnCamera.addEventListener('click', toggleCamera);
  dom.modalClose.addEventListener('click', closeAlertModal);
  document.getElementById('btnClearAlerts').addEventListener('click', clearAlerts);

  dom.btnDrawROI.addEventListener('click', startROIDrawing);
  dom.btnSaveROI.addEventListener('click', saveROIPolygon);
  dom.btnCancelROI.addEventListener('click', cancelROIDrawing);
  dom.btnResetROI.addEventListener('click', resetROIToAuto);
  dom.canvas.addEventListener('click', handleCanvasROIClick);

  dom.chkTiling.addEventListener('change', pushPipelineConfig);
  dom.chkShowROI.addEventListener('change', pushPipelineConfig);
  dom.chkShowPose.addEventListener('change', pushPipelineConfig);
  dom.inpDisappearSec.addEventListener('change', pushPipelineConfig);
  dom.inpSubmergeSec.addEventListener('change', pushPipelineConfig);

  dom.alertModal.addEventListener('click', (e) => {
    if (e.target === dom.alertModal) closeAlertModal();
  });
}

function startClock() {
  const tick = () => {
    dom.headerTime.textContent = new Date().toLocaleTimeString('vi-VN', { hour12: false });
  };
  tick();
  setInterval(tick, 1000);
}

async function syncBackendStatusAndConfig() {
  try {
    const [statusResp, cfgResp] = await Promise.all([
      fetch(`${CONFIG.API_BASE}/status`, { signal: AbortSignal.timeout(3500) }),
      fetch(`${CONFIG.API_BASE}/config`, { signal: AbortSignal.timeout(3500) }),
    ]);

    if (statusResp.ok) {
      const sData = await statusResp.json();
      setStatus('online', 'Trực tuyến');
      dom.modeLabel.textContent = sData.mode;
      dom.roiModeBadge.textContent = `Vùng nước: ${sData.roi_mode}`;
    }

    if (cfgResp.ok) {
      const cfg = await cfgResp.json();
      dom.chkTiling.checked = Boolean(cfg.enable_tiling);
      dom.chkShowROI.checked = Boolean(cfg.show_roi);
      dom.chkShowPose.checked = Boolean(cfg.show_pose);
      if (cfg.disappear_crit_sec) dom.inpDisappearSec.value = cfg.disappear_crit_sec;
      if (cfg.submerge_crit_sec) dom.inpSubmergeSec.value = cfg.submerge_crit_sec;
    }
  } catch (e) {
    setStatus('error', 'Mất kết nối máy chủ');
    dom.modeLabel.textContent = 'Ngoại tuyến';
  }
}

function setStatus(type, text) {
  dom.statusDot.className = `status-dot ${type}`;
  dom.statusText.textContent = text;
}

function formatTime(sec) {
  if (isNaN(sec) || !isFinite(sec)) return '00:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m < 10 ? '0' : ''}${m}:${s < 10 ? '0' : ''}${s}`;
}

// ─── Interactive Pool ROI Drawing ───────────────────────────────────────────
function startROIDrawing() {
  if (state.mode === 'idle') hideOverlay();
  if (state.mode === 'video' && !dom.uploadedVideo.paused) {
    dom.uploadedVideo.pause();
    dom.vbarPlayPause.textContent = 'Tiếp tục';
  }
  state.drawingROI = true;
  state.roiPoints = [];
  dom.canvas.classList.add('roi-drawing');
  dom.roiBanner.style.display = 'block';
  dom.btnDrawROI.classList.add('active');
  dom.btnSaveROI.style.display = 'inline-block';
  dom.btnCancelROI.style.display = 'inline-block';
  if (state.mode === 'upload' || state.mode === 'idle') {
    redrawStaticWithDraftROI();
  }
}

function cancelROIDrawing() {
  state.drawingROI = false;
  state.roiPoints = [];
  dom.canvas.classList.remove('roi-drawing');
  dom.roiBanner.style.display = 'none';
  dom.btnDrawROI.classList.remove('active');
  dom.btnSaveROI.style.display = 'none';
  dom.btnCancelROI.style.display = 'none';
  if (state.mode === 'upload' || state.mode === 'idle') {
    redrawStaticWithDraftROI();
  }
}

function handleCanvasROIClick(e) {
  if (!state.drawingROI) return;
  const rect = dom.canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  state.roiPoints.push([nx, ny]);
  if (state.mode === 'upload' || state.mode === 'idle') {
    redrawStaticWithDraftROI();
  }
}

function drawDraftROIOverlay(w, h) {
  if (!state.drawingROI || state.roiPoints.length === 0) return;
  ctx.save();
  ctx.strokeStyle = '#E6ECEF';
  ctx.fillStyle = 'rgba(230, 236, 239, 0.14)';
  ctx.lineWidth = 2;

  ctx.beginPath();
  state.roiPoints.forEach(([nx, ny], idx) => {
    const px = nx * w, py = ny * h;
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  if (state.roiPoints.length >= 3) {
    ctx.closePath();
    ctx.fill();
  }
  ctx.stroke();

  state.roiPoints.forEach(([nx, ny], idx) => {
    const px = nx * w, py = ny * h;
    ctx.fillStyle = '#E6ECEF';
    ctx.fillRect(px - 4, py - 4, 8, 8);
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText(String(idx + 1), px + 8, py - 6);
  });
  ctx.restore();
}

function redrawStaticWithDraftROI() {
  const w = dom.canvas.width, h = dom.canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (state.lastRenderedImage) {
    ctx.drawImage(state.lastRenderedImage, 0, 0, w, h);
  } else {
    ctx.fillStyle = '#0D1012';
    ctx.fillRect(0, 0, w, h);
  }
  drawDraftROIOverlay(w, h);
}

async function saveROIPolygon() {
  if (state.roiPoints.length < 3) {
    setStatus('error', 'Cần chọn tối thiểu 3 đỉnh bao quanh mặt nước');
    return;
  }
  try {
    const resp = await fetch(`${CONFIG.API_BASE}/roi`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ points: state.roiPoints }),
    });
    if (!resp.ok) throw new Error(`Mã lỗi ${resp.status}`);
    const data = await resp.json();
    dom.roiModeBadge.textContent = `Vùng nước: ${data.roi_mode}`;
    cancelROIDrawing();
    state.needTrackerReset = true;
    setStatus('online', 'Đã lưu đa giác vùng nước Pool ROI');
    if (data.refreshed && state.mode === 'upload') applyRefreshedResult(data.refreshed);
  } catch (err) {
    setStatus('error', `Lưu ROI thất bại: ${err.message}`);
  }
}

async function resetROIToAuto() {
  cancelROIDrawing();
  try {
    const resp = await fetch(`${CONFIG.API_BASE}/roi`, { method: 'DELETE' });
    if (resp.ok) {
      const data = await resp.json();
      dom.roiModeBadge.textContent = `Vùng nước: ${data.roi_mode}`;
      state.needTrackerReset = true;
      setStatus('online', 'Đã chuyển về tự động nhận diện mặt nước');
      if (data.refreshed && state.mode === 'upload') applyRefreshedResult(data.refreshed);
    }
  } catch (err) {
    setStatus('error', `Không đặt lại được ROI: ${err.message}`);
  }
}

async function pushPipelineConfig() {
  const payload = {
    enable_tiling: dom.chkTiling.checked,
    show_roi: dom.chkShowROI.checked,
    show_pose: dom.chkShowPose.checked,
    disappear_crit_sec: parseFloat(dom.inpDisappearSec.value) || 7.5,
    submerge_crit_sec: parseFloat(dom.inpSubmergeSec.value) || 9.0,
  };
  try {
    const resp = await fetch(`${CONFIG.API_BASE}/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (resp.ok) {
      const data = await resp.json();
      setStatus('online', 'Đã áp dụng cấu hình mới');
      if (data.refreshed && state.mode === 'upload') {
        applyRefreshedResult(data.refreshed);
      }
    }
  } catch (err) {
    setStatus('error', 'Không cập nhật được cấu hình');
  }
}

function applyRefreshedResult(ref) {
  const imgEl = new Image();
  imgEl.onload = () => {
    state.lastRenderedImage = imgEl;
    dom.canvas.width = imgEl.naturalWidth;
    dom.canvas.height = imgEl.naturalHeight;
    ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
    ctx.drawImage(imgEl, 0, 0);
  };
  imgEl.src = `data:image/jpeg;base64,${ref.processed_image}`;
  updateDetections(ref.detections || [], ref.zone_counts || null);
}

// ─── Real-Time Direct Stream Engine (Dùng chung cho cả Video & Camera) ──────
function getActiveVideoElement() {
  if (state.mode === 'video') return dom.uploadedVideo;
  if (state.mode === 'camera') return state.cameraVideoEl;
  return null;
}

function startLiveRenderAndScanLoop() {
  if (state.rafId) cancelAnimationFrame(state.rafId);

  const renderStep = () => {
    if (state.mode !== 'video' && state.mode !== 'camera') return;
    const vid = getActiveVideoElement();

    if (vid && vid.readyState >= 2) {
      const vw = vid.videoWidth || 960;
      const vh = vid.videoHeight || 540;
      if (dom.canvas.width !== vw || dom.canvas.height !== vh) {
        dom.canvas.width = vw;
        dom.canvas.height = vh;
      }

      // 1. Vẽ trực tiếp khung hình Video gốc ở tốc độ 60 FPS không trễ
      ctx.drawImage(vid, 0, 0, vw, vh);

      // 2. Vẽ lớp tham chiếu AI trực tiếp (ROI + Khung đối tượng + Quỹ đạo + Kết luận)
      drawLiveReferenceOverlay(vw, vh);

      // 3. Vẽ đa giác nháp nếu người dùng đang chấm chọn ROI
      drawDraftROIOverlay(vw, vh);

      // 4. Cập nhật thanh tiến trình thời gian thực nếu đang phát file Video
      if (state.mode === 'video' && !isScrubbing && vid.duration) {
        dom.vbarProgress.value = (vid.currentTime / vid.duration) * 100;
        dom.vbarTime.textContent = `${formatTime(vid.currentTime)} / ${formatTime(vid.duration)}`;
      }

      // 5. Kích hoạt gửi tham chiếu liên tục nếu luồng WebSocket đang rảnh
      pumpNextScanFrame(vid);
    }

    state.rafId = requestAnimationFrame(renderStep);
  };

  state.rafId = requestAnimationFrame(renderStep);
}

function drawLiveReferenceOverlay(w, h) {
  const ov = state.liveOverlay;

  // Vẽ đường biên mặt nước Pool ROI
  if (dom.chkShowROI.checked && ov.roiContours && ov.roiContours.length > 0) {
    ctx.save();
    ctx.strokeStyle = 'rgba(220, 226, 230, 0.72)';
    ctx.lineWidth = 1.5;
    ov.roiContours.forEach(poly => {
      if (poly.length < 3) return;
      ctx.beginPath();
      poly.forEach(([nx, ny], idx) => {
        if (idx === 0) ctx.moveTo(nx * w, ny * h);
        else ctx.lineTo(nx * w, ny * h);
      });
      ctx.closePath();
      ctx.stroke();
    });
    ctx.restore();
  }

  if (!ov.detections || ov.detections.length === 0) return;

  ctx.save();
  ov.detections.forEach(det => {
    const nb = det.norm_bbox;
    if (!nb) return;
    const x1 = nb[0] * w, y1 = nb[1] * h, x2 = nb[2] * w, y2 = nb[3] * h;
    const risk = det.risk_score || 0;
    const zone = det.zone || 'INNER_WATER';
    const isVanished = Boolean(det.is_vanished);

    let stroke = '#E6ECEF';
    let tagBg = 'rgba(25, 30, 34, 0.9)';
    let tagFg = '#E6ECEF';

    if (zone === 'DECK') {
      stroke = '#8A969E';
      tagBg = 'rgba(25, 30, 34, 0.85)';
      tagFg = '#C3C9CE';
    } else if (risk >= CONFIG.DANGER_THRESHOLD || isVanished) {
      stroke = '#D93829';
      tagBg = '#D93829';
      tagFg = '#FFFFFF';
    } else if (risk >= CONFIG.WARN_THRESHOLD) {
      stroke = '#C88A2B';
      tagBg = '#C88A2B';
      tagFg = '#FFFFFF';
    }

    ctx.strokeStyle = stroke;
    ctx.lineWidth = (risk >= CONFIG.DANGER_THRESHOLD || isVanished) ? 3 : 2;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    // Vẽ đường quỹ đạo BoT-SORT
    const hist = det.norm_history || [];
    if (hist.length >= 2) {
      ctx.beginPath();
      hist.forEach(([hx, hy], idx) => {
        if (idx === 0) ctx.moveTo(hx * w, hy * h);
        else ctx.lineTo(hx * w, hy * h);
      });
      ctx.stroke();
    }

    // Vẽ điểm tâm theo dõi
    if (zone !== 'DECK') {
      ctx.fillStyle = stroke;
      ctx.beginPath();
      ctx.arc((x1 + x2) / 2, (y1 + y2) / 2, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Vẽ khớp phụ trợ nếu bật Debug Pose
    if (dom.chkShowPose.checked && zone !== 'DECK' && det.norm_keypoints && det.kp_conf) {
      const nk = det.norm_keypoints;
      const kc = det.kp_conf;
      ctx.lineWidth = 1.2;
      SKELETON_PAIRS.forEach(([a, b]) => {
        if (a < nk.length && b < nk.length && kc[a] > 0.15 && kc[b] > 0.15) {
          ctx.beginPath();
          ctx.moveTo(nk[a][0] * w, nk[a][1] * h);
          ctx.lineTo(nk[b][0] * w, nk[b][1] * h);
          ctx.stroke();
        }
      });
    }

    // Nhãn kết luận trực tiếp trên khung đối tượng
    let label = '';
    const pct = Math.round(risk * 100);
    if (isVanished) {
      label = `MẤT DẤU ID #${det.id} (${pct}%)`;
    } else if (zone === 'DECK') {
      label = 'Trên bờ | An toàn (đã lọc)';
    } else if (risk >= CONFIG.DANGER_THRESHOLD) {
      label = `ID #${det.id} ${det.zone_vi || 'Lòng hồ'} | ĐUỐI NƯỚC (${pct}%)`;
    } else if (risk >= CONFIG.WARN_THRESHOLD) {
      label = `ID #${det.id} ${det.zone_vi || 'Lòng hồ'} | THEO DÕI (${pct}%)`;
    } else {
      label = `ID #${det.id} ${det.zone_vi || 'Lòng hồ'} | AN TOÀN (${pct}%)`;
    }

    ctx.font = '500 12px "IBM Plex Sans", sans-serif';
    const tw = Math.ceil(ctx.measureText(label).width);
    const th = 22;
    const ty = Math.max(0, y1 - th - 2);
    ctx.fillStyle = tagBg;
    ctx.fillRect(x1, ty, tw + 12, th);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1;
    ctx.strokeRect(x1, ty, tw + 12, th);
    ctx.fillStyle = tagFg;
    ctx.fillText(label, x1 + 6, ty + 15);
  });
  ctx.restore();
}

function pumpNextScanFrame(vid) {
  if (state.wsInFlight || state.drawingROI) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  if (state.mode === 'video' && vid.paused) return;

  const vw = vid.videoWidth;
  const vh = vid.videoHeight;
  if (!vw || !vh) return;

  state.wsInFlight = true;
  const scale = Math.min(1.0, CONFIG.STREAM_MAX_WIDTH / vw);
  const sw = Math.max(64, Math.round(vw * scale));
  const sh = Math.max(64, Math.round(vh * scale));

  captureCanvas.width = sw;
  captureCanvas.height = sh;
  captureCtx.drawImage(vid, 0, 0, sw, sh);

  const ts = state.mode === 'video' ? vid.currentTime : (performance.now() / 1000);
  const resetFlag = state.needTrackerReset;
  state.needTrackerReset = false;

  captureCanvas.toBlob(async (blob) => {
    if (!blob || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
      state.wsInFlight = false;
      return;
    }
    try {
      const bytes = new Uint8Array(await blob.arrayBuffer());
      let binary = '';
      const chunkSize = 0x8000;
      for (let i = 0; i < bytes.length; i += chunkSize) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
      }
      state.ws.send(JSON.stringify({
        type: 'frame',
        data: btoa(binary),
        timestamp: Number(ts.toFixed(3)),
        reset: resetFlag,
        overlay_only: true,
      }));
    } catch (e) {
      state.wsInFlight = false;
    }
  }, 'image/jpeg', 0.76);
}

// ─── Video File Real-Time Playback & Direct Scanning ────────────────────────
function handleVideoFileUpload(e) {
  const file = e.target.files[0];
  if (!file) return;
  startRealtimeVideoFile(URL.createObjectURL(file), file.name);
  dom.videoFileInput.value = '';
}

function startRealtimeVideoFile(videoUrl, fileName) {
  stopAll();
  state.mode = 'video';
  state.needTrackerReset = true;
  state.liveOverlay = { detections: [], roiContours: [], showPose: false, updatedAt: 0 };

  hideOverlay();
  dom.videoPlayerBar.style.display = 'flex';
  dom.btnUploadVideo.classList.add('active');
  dom.vbarPlayPause.textContent = 'Tạm dừng';
  setStatus('online', `Đang phát và quét trực tiếp: ${fileName}`);

  const vid = dom.uploadedVideo;
  vid.src = videoUrl;
  vid.loop = true;
  vid.muted = true;
  vid.playsInline = true;

  vid.onseeked = () => {
    // Khi tua video hoặc lặp lại từ đầu, làm mới quỹ đạo BoT-SORT khớp tức thì
    if (isScrubbing || vid.currentTime < 0.25) {
      state.needTrackerReset = true;
    }
  };

  vid.onloadedmetadata = async () => {
    connectWebSocket(CONFIG.VIDEO_WS, handleLiveStreamResult);
    startLiveRenderAndScanLoop();
    try {
      await vid.play();
    } catch (err) {
      setStatus('error', `Không thể tự phát video: ${err.message}`);
    }
  };
}

function toggleVideoPlayPause() {
  if (state.mode !== 'video') return;
  const vid = dom.uploadedVideo;
  if (vid.paused) {
    vid.play();
    dom.vbarPlayPause.textContent = 'Tạm dừng';
    setStatus('online', 'Đang phát và quét trực tiếp');
  } else {
    vid.pause();
    dom.vbarPlayPause.textContent = 'Tiếp tục';
    setStatus('online', 'Đã tạm dừng video');
  }
}

function seekVideoProgress(e) {
  if (state.mode !== 'video') return;
  const vid = dom.uploadedVideo;
  if (!vid.duration) return;
  const pct = parseFloat(e.target.value) / 100;
  vid.currentTime = pct * vid.duration;
  state.needTrackerReset = true;
  dom.vbarTime.textContent = `${formatTime(vid.currentTime)} / ${formatTime(vid.duration)}`;
}

function stopVideoStream() {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
  state.wsInFlight = false;
  const vid = dom.uploadedVideo;
  vid.pause();
  vid.removeAttribute('src');
  vid.load();

  dom.videoPlayerBar.style.display = 'none';
  dom.btnUploadVideo.classList.remove('active');
  state.liveOverlay = { detections: [], roiContours: [], showPose: false, updatedAt: 0 };
  state.mode = 'idle';
  setStatus('online', 'Trực tuyến');
  showOverlay();
  drawIdleFrame();
}

// ─── Live Camera Stream ─────────────────────────────────────────────────────
async function toggleCamera() {
  if (state.mode === 'camera') stopCamera();
  else {
    stopAll();
    await startCamera();
  }
}

async function startCamera() {
  try {
    state.cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 960, height: 540, facingMode: 'environment' }
    });

    const video = document.createElement('video');
    video.srcObject = state.cameraStream;
    video.autoplay = true;
    video.playsInline = true;
    state.cameraVideoEl = video;

    video.onloadedmetadata = () => {
      state.mode = 'camera';
      state.needTrackerReset = true;
      state.liveOverlay = { detections: [], roiContours: [], showPose: false, updatedAt: 0 };
      dom.btnCamera.textContent = 'Đóng camera';
      dom.btnCamera.classList.add('active');
      hideOverlay();
      setStatus('online', 'Đang quét trực tiếp từ camera');

      connectWebSocket(CONFIG.VIDEO_WS, handleLiveStreamResult);
      startLiveRenderAndScanLoop();
    };

    await video.play();
  } catch (err) {
    setStatus('error', `Không mở được camera: ${err.message}`);
  }
}

function stopCamera() {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach(t => t.stop());
    state.cameraStream = null;
  }
  state.cameraVideoEl = null;
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
  state.wsInFlight = false;
  state.mode = 'idle';
  dom.btnCamera.textContent = 'Mở camera';
  dom.btnCamera.classList.remove('active');
  setStatus('online', 'Trực tuyến');
  showOverlay();
  drawIdleFrame();
}

// ─── Single Image Upload ────────────────────────────────────────────────────
async function handleFileUpload(e) {
  const file = e.target.files[0];
  if (!file) return;

  stopAll();
  state.mode = 'upload';
  setStatus('online', `Đang phân tích ${file.name}...`);
  hideOverlay();

  const w = 960, h = 540;
  dom.canvas.width = w;
  dom.canvas.height = h;
  ctx.fillStyle = '#0D1012';
  ctx.fillRect(0, 0, w, h);
  ctx.font = '500 14px "IBM Plex Sans", sans-serif';
  ctx.fillStyle = '#E6ECEF';
  ctx.textAlign = 'center';
  ctx.fillText('Đang chạy RF-DETR Large & phân vùng Pool ROI...', w / 2, h / 2 - 6);
  ctx.font = '400 12px "IBM Plex Sans", sans-serif';
  ctx.fillStyle = '#8A969E';
  ctx.fillText('Tách đối tượng dưới nước khỏi vùng bờ khô', w / 2, h / 2 + 18);
  ctx.textAlign = 'left';

  const formData = new FormData();
  formData.append('file', file);

  try {
    const resp = await fetch(`${CONFIG.API_BASE}/detect/image`, { method: 'POST', body: formData });
    if (!resp.ok) throw new Error(`Mã lỗi ${resp.status}`);
    const data = await resp.json();

    state.mode = 'upload';
    const imgEl = new Image();
    imgEl.onload = () => {
      state.lastRenderedImage = imgEl;
      dom.canvas.width = imgEl.naturalWidth;
      dom.canvas.height = imgEl.naturalHeight;
      ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
      ctx.drawImage(imgEl, 0, 0);
    };
    imgEl.src = `data:image/jpeg;base64,${data.processed_image}`;

    state.frameCount += 1;
    dom.frameCount.textContent = state.frameCount;
    updateDetections(data.detections || [], data.zone_counts || null);

    if (data.alerts && data.alerts.length > 0) {
      data.alerts.forEach(a => addAlertItem(a));
      showAlertModal(data.alerts[0]);
    }

    const zc = data.zone_counts || { inner_water: 0, edge: 0, deck: 0 };
    setStatus('online', `Hoàn tất: ${zc.inner_water + zc.edge} người dưới nước, ${zc.deck} trên bờ`);
  } catch (err) {
    setStatus('error', `Phân tích thất bại: ${err.message}`);
  }

  dom.fileInput.value = '';
}

// ─── WebSocket Handler ──────────────────────────────────────────────────────
function connectWebSocket(url, messageHandler) {
  if (state.ws) state.ws.close();
  state.wsInFlight = false;

  try {
    state.ws = new WebSocket(url);
    state.ws.onopen = () => {
      state.wsInFlight = false;
      setStatus('online', state.mode === 'video' ? 'Đang phát & quét tham chiếu trực tiếp' : 'Đang truyền luồng camera');
    };
    state.ws.onmessage = (event) => {
      state.wsInFlight = false;
      try {
        messageHandler(JSON.parse(event.data));
      } catch (e) {
        console.error(e);
      }
    };
    state.ws.onerror = () => {
      state.wsInFlight = false;
      setStatus('error', 'Lỗi kết nối luồng quét trực tiếp');
    };
    state.ws.onclose = () => {
      state.wsInFlight = false;
      if (state.mode === 'camera' || state.mode === 'video') {
        setTimeout(() => {
          if (state.mode === 'camera' || state.mode === 'video') {
            connectWebSocket(url, messageHandler);
          }
        }, 1500);
      }
    };
  } catch (e) {
    setStatus('error', 'Không mở được WebSocket');
  }
}

function handleLiveStreamResult(data) {
  if (data.type !== 'result') return;

  state.liveOverlay = {
    detections: data.detections || [],
    roiContours: data.roi_contours || [],
    showPose: Boolean(data.show_pose),
    updatedAt: performance.now(),
  };

  state.frameCount += 1;
  dom.frameCount.textContent = state.frameCount;

  updateDetections(data.detections || [], data.zone_counts || null);
  if (data.stats && data.stats.total_alerts !== undefined) {
    state.totalAlerts = data.stats.total_alerts;
    dom.footerStats.textContent = `Lượt cảnh báo: ${state.totalAlerts}`;
  }
  processNewAlerts(data.new_alerts || []);
  updateFPS();
}

function drawIdleFrame() {
  state.lastRenderedImage = null;
  ctx.fillStyle = '#0D1012';
  ctx.fillRect(0, 0, dom.canvas.width, dom.canvas.height);
}

// ─── Inspector Updates ──────────────────────────────────────────────────────
function updateDetections(detections, zoneCounts) {
  const waterSwimmers = detections.filter(d => d.zone !== 'DECK');
  dom.detectionBadge.textContent = waterSwimmers.length;
  dom.personCount.textContent = waterSwimmers.length;

  let inner = 0, edge = 0, deck = 0, vanished = 0;
  if (zoneCounts) {
    inner = zoneCounts.inner_water || 0;
    edge = zoneCounts.edge || 0;
    deck = zoneCounts.deck || 0;
    vanished = zoneCounts.vanished || 0;
  } else {
    detections.forEach(d => {
      if (d.is_vanished) vanished++;
      else if (d.zone === 'DECK') deck++;
      else if (d.zone === 'EDGE') edge++;
      else inner++;
    });
  }

  dom.innerCount.textContent = inner;
  dom.edgeCount.textContent = edge;
  dom.deckCount.textContent = deck;
  dom.vanishedCount.textContent = vanished;
  dom.vanishedCount.classList.toggle('has-alert', vanished > 0);

  const dangerItems = waterSwimmers.filter(d => (d.risk_score || 0) >= CONFIG.DANGER_THRESHOLD || d.is_vanished);
  const warnItems = waterSwimmers.filter(d => (d.risk_score || 0) >= CONFIG.WARN_THRESHOLD && (d.risk_score || 0) < CONFIG.DANGER_THRESHOLD);

  if (dangerItems.length > 0) {
    const worst = dangerItems.slice().sort((a, b) => (b.risk_score || 0) - (a.risk_score || 0))[0];
    const reason = (worst.risk_factors && worst.risk_factors[0]) || 'Phát hiện dấu hiệu nguy hiểm dưới nước';
    dom.verdictCard.className = 'verdict-card danger';
    dom.verdictHeadline.textContent = `CẢNH BÁO ĐUỐI NƯỚC (${dangerItems.length} đối tượng nguy hiểm)`;
    dom.verdictDetail.textContent = `Đối tượng ID #${worst.id} tại ${worst.zone_vi || 'Lòng hồ'} (${Math.round(worst.risk_score * 100)}%): ${reason}.`;
  } else if (warnItems.length > 0) {
    const topW = warnItems[0];
    const reason = (topW.risk_factors && topW.risk_factors[0]) || 'Tư thế chưa ổn định';
    dom.verdictCard.className = 'verdict-card warn';
    dom.verdictHeadline.textContent = `Cần theo dõi sát (${warnItems.length} đối tượng)`;
    dom.verdictDetail.textContent = `Đối tượng ID #${topW.id} tại ${topW.zone_vi || 'Lòng hồ'} (${Math.round(topW.risk_score * 100)}%): ${reason}.`;
  } else if (waterSwimmers.length > 0) {
    const maxPct = Math.round(Math.max(...waterSwimmers.map(d => d.risk_score || 0)) * 100);
    dom.verdictCard.className = 'verdict-card';
    dom.verdictHeadline.textContent = 'Kết quả: An toàn (Đang bơi bình thường)';
    dom.verdictDetail.textContent = `Có ${waterSwimmers.length} người dưới nước hoạt động ổn định${deck > 0 ? `, đã lọc ${deck} người trên bờ` : ''} (rủi ro cao nhất: ${maxPct}%).`;
  } else if (deck > 0) {
    dom.verdictCard.className = 'verdict-card';
    dom.verdictHeadline.textContent = 'Kết quả: An toàn (Không có người dưới nước)';
    dom.verdictDetail.textContent = `Đã phát hiện và lọc ${deck} người đứng trên bờ khô ráo.`;
  } else {
    dom.verdictCard.className = 'verdict-card';
    dom.verdictHeadline.textContent = 'Kết quả: Không phát hiện người trong khung hình';
    dom.verdictDetail.textContent = 'Mặt hồ hiện đang trống hoặc đối tượng bị khuất hoàn toàn.';
  }

  if (detections.length === 0) {
    dom.detectionList.innerHTML = '<div class="empty-note">Không phát hiện đối tượng trong khung hình</div>';
    return;
  }

  dom.detectionList.innerHTML = detections.map(d => {
    const cls = statusClass(d.status);
    const pct = Math.round((d.risk_score || 0) * 100);
    const reasonText = d.risk_factors && d.risk_factors.length > 0
      ? d.risk_factors.join('; ')
      : 'Hoạt động bình thường';

    if (d.zone === 'DECK') {
      return `
        <div class="detection-item safe">
          <div class="det-top">
            <span class="det-name">Đối tượng ${d.id} — Trên bờ khô</span>
            <span class="det-risk">An toàn (Đã lọc)</span>
          </div>
          <div class="det-sub">${reasonText}</div>
        </div>
      `;
    }

    const traj = d.trajectory || {};
    const spd = traj.speed_px_s !== undefined ? `${traj.speed_px_s} px/s` : '--';
    const disp = traj.net_displacement_ratio !== undefined ? `${traj.net_displacement_ratio}x` : '--';
    const subSec = traj.head_submerged_sec !== undefined ? `${traj.head_submerged_sec}s` : '0s';
    const rgbState = d.rgb_gated_on ? 'Bật' : 'Chờ';
    const verdictTag = d.action_label || (cls === 'danger' ? 'Nguy cơ đuối nước' : (cls === 'warn' ? 'Cần theo dõi' : 'An toàn'));

    return `
      <div class="detection-item ${cls}">
        <div class="det-top">
          <span class="det-name">ID #${d.id} — ${d.zone_vi || 'Lòng hồ'}</span>
          <span class="det-risk ${cls}">${verdictTag} (${pct}%)</span>
        </div>
        <div class="det-telemetry">
          <span>Vận tốc: ${spd}</span>
          <span>Tịnh tiến: ${disp}</span>
          <span>Đầu chìm: ${subSec}</span>
          <span>Luồng RGB: ${rgbState}</span>
        </div>
        <div class="det-sub">${reasonText}</div>
        <div class="risk-bar">
          <div class="risk-fill ${cls}" style="width:${pct}%"></div>
        </div>
      </div>
    `;
  }).join('');
}

function processNewAlerts(alerts) {
  if (!alerts || alerts.length === 0) return;
  alerts.forEach(a => {
    addAlertItem(a);
    state.totalAlerts += 1;
  });
  dom.footerStats.textContent = `Lượt cảnh báo: ${state.totalAlerts}`;

  const now = Date.now();
  if (now - state.lastAlertModalTime > 15000) {
    state.lastAlertModalTime = now;
    showAlertModal(alerts[0]);
  }
}

function addAlertItem(alert) {
  state.alerts.unshift(alert);
  if (state.alerts.length > 50) state.alerts.pop();

  const emptyNote = dom.alertList.querySelector('.empty-note');
  if (emptyNote) emptyNote.remove();

  const item = document.createElement('div');
  item.className = 'alert-item';
  item.innerHTML = `
    <div class="alert-header">
      <span class="alert-zone">ID #${alert.person_id} — ${alert.zone}</span>
      <span class="alert-time">${alert.time}</span>
    </div>
    <div class="alert-detail">
      ${alert.reason || 'Phát hiện nguy cơ đuối nước'} (rủi ro ${alert.confidence}%)
    </div>
  `;
  dom.alertList.insertBefore(item, dom.alertList.firstChild);
  const items = dom.alertList.querySelectorAll('.alert-item');
  if (items.length > 20) items[items.length - 1].remove();
}

function updateFPS() {
  const now = performance.now();
  state.fpsBuffer.push(now);
  if (state.fpsBuffer.length > CONFIG.FPS_WINDOW) state.fpsBuffer.shift();
  if (state.fpsBuffer.length >= 2) {
    const elapsed = (state.fpsBuffer[state.fpsBuffer.length - 1] - state.fpsBuffer[0]) / 1000;
    dom.fpsDisplay.textContent = ((state.fpsBuffer.length - 1) / elapsed).toFixed(1);
  }
}

function showAlertModal(alert) {
  dom.modalBody.innerHTML = `
    Đối tượng: <strong>ID #${alert.person_id}</strong> (${alert.zone})<br>
    Nguyên nhân: <strong>${alert.reason || 'Nguy cơ đuối nước'}</strong><br>
    Mức rủi ro: <strong>${alert.confidence}%</strong> · Lúc ${alert.time}
  `;
  dom.alertModal.style.display = 'flex';
  setTimeout(closeAlertModal, 8000);
  playAlertSound();
}

function closeAlertModal() {
  dom.alertModal.style.display = 'none';
}

function playAlertSound() {
  if (!CONFIG.ALERT_SOUND) return;
  try {
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, audioCtx.currentTime);
    osc.frequency.setValueAtTime(660, audioCtx.currentTime + 0.2);
    gain.gain.setValueAtTime(0.25, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.6);
    osc.start(audioCtx.currentTime);
    osc.stop(audioCtx.currentTime + 0.6);
  } catch (e) {}
}

function clearAlerts() {
  state.alerts = [];
  dom.alertList.innerHTML = '<div class="empty-note">Chưa ghi nhận sự cố nào</div>';
}

function showOverlay() { dom.videoOverlay.classList.remove('hidden'); }
function hideOverlay() { dom.videoOverlay.classList.add('hidden'); }

function stopAll() {
  cancelROIDrawing();
  if (state.mode === 'camera') stopCamera();
  if (state.mode === 'video') stopVideoStream();
  state.mode = 'idle';
}

function statusClass(status) {
  if (!status) return 'safe';
  if (status.includes('NGUY HIỂM') || status.includes('danger')) return 'danger';
  if (status.includes('CẢNH BÁO') || status.includes('warn')) return 'warn';
  return 'safe';
}

document.addEventListener('DOMContentLoaded', init);
