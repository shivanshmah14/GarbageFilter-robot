import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Clock,
  Cpu,
  Download,
  Eye,
  Images,
  Loader2,
  Pause,
  Play,
  PlusCircle,
  RotateCcw,
  Scan,
  Trash2,
  Upload,
  Video,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import JSZip from 'jszip';
import {
  CATEGORY_COLORS,
  DetectedBoxObject,
  sharedLocalClassifier,
} from '../lib/localClassifier';
import {
  SavedAnalyzedSnapshot,
  clearSavedSnapshots,
  deleteSavedSnapshot,
  getAllSavedSnapshots,
  saveAnalyzedSnapshot,
} from '../lib/snapshotHistory';
import {
  Brain,
  ColorClassifier,
  ColorDetector,
  Drive,
  FinderMode,
  HeuristicFloorClassifier,
  State,
  createConfig,
  drawDebugOverlay,
} from '../lib/ecobot';
import { HsvRanges, maskToImageData } from '../lib/vision';
import {
  SimWorld,
  createDefaultWorld,
  renderRobotCamera,
  stepSimPhysics,
} from '../lib/simulator';

interface EcoBotRunnerProps {
  hsvRanges: HsvRanges;
}

type InputSource = 'simulator' | 'webcam' | 'image';
type SpawnKind = 'plastic' | 'paper' | 'cardboard';
type ScanIntervalMode = 'manual' | '20s' | '10s' | 'live';

const STATES_ORDER: State[] = [
  State.SEARCH,
  State.APPROACH,
  State.CARRY,
  State.DEPOSIT,
  State.BACK_OFF,
  State.TURN_AROUND,
];

function drawBoundingBoxes(
  ctx: CanvasRenderingContext2D,
  boxes: DetectedBoxObject[],
  scaleX = 1,
  scaleY = 1
) {
  for (const obj of boxes) {
    const [rawX, rawY, rawW, rawH] = obj.bbox;
    const bx = rawX * scaleX;
    const by = rawY * scaleY;
    const bw = rawW * scaleX;
    const bh = rawH * scaleY;

    ctx.strokeStyle = obj.color;
    ctx.lineWidth = obj.label === 'gun' || obj.label === 'knife' ? 3.5 : 2.5;
    ctx.strokeRect(bx, by, bw, bh);

    const tag = `${obj.label.toUpperCase()} ${(obj.confidence * 100).toFixed(0)}%`;
    ctx.font = 'bold 12px ui-monospace, SFMono-Regular, monospace';
    const tw = ctx.measureText(tag).width;
    const ty = by > 18 ? by - 2 : by + 16;
    ctx.fillStyle = obj.color;
    ctx.fillRect(bx, ty - 14, tw + 8, 16);
    ctx.fillStyle = '#020617';
    ctx.fillText(tag, bx + 4, ty - 2);
  }
}

function playDangerSiren() {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    const tones = [980, 680, 980, 680];
    tones.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(freq, now + idx * 0.14);
      gain.gain.setValueAtTime(0.18, now + idx * 0.14);
      gain.gain.exponentialRampToValueAtTime(0.01, now + idx * 0.14 + 0.13);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + idx * 0.14);
      osc.stop(now + idx * 0.14 + 0.135);
    });
    window.setTimeout(() => {
      void ctx.close().catch(() => {});
    }, 800);
  } catch {
    // ignore Web Audio restrictions
  }
}

export const EcoBotRunner: React.FC<EcoBotRunnerProps> = ({ hsvRanges }) => {
  const [source, setSource] = useState<InputSource>('simulator');
  const [running, setRunning] = useState(true);
  const [finder, setFinder] = useState<FinderMode>('color');
  const [showMask, setShowMask] = useState(false);
  const [floorThresh, setFloorThresh] = useState(25);
  const [spawnKind, setSpawnKind] = useState<SpawnKind>('plastic');

  const [telemetry, setTelemetry] = useState({
    state: State.SEARCH,
    label: null as string | null,
    vx: 0,
    vz: 0,
    blobs: 0,
    logs: [] as Array<{ time: number; state: State; message: string }>,
    depositedCount: 0,
    totalCount: 4,
  });
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const [classifyLoading, setClassifyLoading] = useState(false);
  const [classifyResult, setClassifyResult] = useState<{
    label: string;
    confidence: number;
    itemDescription: string;
    reason: string;
    dropZone: string;
  } | null>(null);
  const [classifyError, setClassifyError] = useState<string | null>(null);
  const [uploadedImg, setUploadedImg] = useState<HTMLImageElement | null>(null);

  const [aiBoxesEnabled, setAiBoxesEnabled] = useState(false);
  const [scanMode, setScanMode] = useState<ScanIntervalMode>('20s');
  const [countdownSec, setCountdownSec] = useState<number>(20);
  const [snapshotAnalyzing, setSnapshotAnalyzing] = useState(false);
  const [snapshotMeta, setSnapshotMeta] = useState<{
    takenAt: string;
    width: number;
    height: number;
    count: number;
  } | null>(null);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [detectedObjects, setDetectedObjects] = useState<DetectedBoxObject[]>([]);
  const [selectedObjIdx, setSelectedObjIdx] = useState<number | null>(null);
  const [voiceLogs, setVoiceLogs] = useState<
    Array<{ time: string; text: string; danger?: boolean }>
  >([]);
  const [modelReadyLabel, setModelReadyLabel] = useState<string>('Preparing Recursive DB Model...');
  const [savedSnapshots, setSavedSnapshots] = useState<SavedAnalyzedSnapshot[]>([]);
  const [inspectedSaved, setInspectedSaved] = useState<SavedAnalyzedSnapshot | null>(null);
  const [inspectedObjIdx, setInspectedObjIdx] = useState<number | null>(null);
  const [exportingZip, setExportingZip] = useState(false);

  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const snapshotCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const snapshotScratchRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const arenaCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const cropScratchRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const detectedObjectsRef = useRef<DetectedBoxObject[]>([]);
  const detectedDimsRef = useRef<{ w: number; h: number }>({ w: 320, h: 240 });
  const lastSpokenAtRef = useRef<number>(0);
  const lastSpokenKeyRef = useRef<string>('');
  const voiceEnabledRef = useRef<boolean>(voiceEnabled);

  useEffect(() => {
    voiceEnabledRef.current = voiceEnabled;
  }, [voiceEnabled]);

  useEffect(() => {
    void getAllSavedSnapshots().then(setSavedSnapshots);
  }, []);

  const worldRef = useRef<SimWorld>(createDefaultWorld());
  const driveRef = useRef<Drive>(new Drive(true));
  const simTimeRef = useRef<number>(0);

  const brainRef = useRef<Brain>(
    (() => {
      const cfg = createConfig({ hsv: structuredClone(hsvRanges), finder, floorThresh });
      return new Brain(
        cfg,
        new ColorDetector(cfg),
        finder === 'floor' ? new HeuristicFloorClassifier() : new ColorClassifier()
      );
    })()
  );

  // Sync HSV ranges, finder mode, and floor threshold into Brain config
  useEffect(() => {
    const b = brainRef.current;
    b.cfg.hsv = structuredClone(hsvRanges);
    b.cfg.finder = finder;
    b.cfg.floorThresh = floorThresh;
    b.clf = finder === 'floor' ? new HeuristicFloorClassifier() : new ColorClassifier();
  }, [hsvRanges, finder, floorThresh]);

  // Auto-enable multi-object AI boxes when turning on Webcam or Uploaded Image
  useEffect(() => {
    if (source === 'webcam' || source === 'image') {
      setAiBoxesEnabled(true);
    }
  }, [source]);

  // Ensure Trained Recursive Database Model is ready when Multi-Object AI turns on
  useEffect(() => {
    if (!aiBoxesEnabled) return;
    let active = true;
    sharedLocalClassifier
      .ensureTrained((p) => {
        if (active) setModelReadyLabel(p.message);
      })
      .then((stats) => {
        if (!active) return;
        const count = sharedLocalClassifier.getReferences().length;
        setModelReadyLabel(
          stats
            ? `Trained Recursive DB Model active (${count} photos, ${(
                stats.overallAccuracy * 100
              ).toFixed(0)}% acc)`
            : `Local DB active (${count} photos)`
        );
      })
      .catch(() => {
        if (active) setModelReadyLabel('Database model load error');
      });
    return () => {
      active = false;
    };
  }, [aiBoxesEnabled]);

  const speakAlert = useCallback(
    (phrase: string, key: string, options?: { danger?: boolean; force?: boolean }) => {
      const isDanger = options?.danger ?? false;
      const now = Date.now();
      const cooldown = options?.force
        ? 0
        : isDanger
        ? 2500
        : key === lastSpokenKeyRef.current
        ? 7000
        : 3500;

      if (now - lastSpokenAtRef.current < cooldown && !(isDanger && lastSpokenKeyRef.current !== key)) {
        return;
      }
      lastSpokenAtRef.current = now;
      lastSpokenKeyRef.current = key;

      const timestamp = new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
      setVoiceLogs((prev) =>
        [{ time: timestamp, text: phrase, danger: isDanger }, ...prev].slice(0, 20)
      );

      if (voiceEnabledRef.current && isDanger) {
        playDangerSiren();
      }

      if (
        voiceEnabledRef.current &&
        typeof window !== 'undefined' &&
        'speechSynthesis' in window
      ) {
        try {
          if (isDanger) {
            window.speechSynthesis.cancel();
          }
          if (isDanger || !window.speechSynthesis.speaking) {
            const utter = new SpeechSynthesisUtterance(phrase);
            utter.volume = 1.0;
            utter.rate = isDanger ? 1.2 : 1.0;
            utter.pitch = isDanger ? 1.35 : 1.0;
            window.speechSynthesis.speak(utter);
          }
        } catch {
          // ignore speech synthesis errors
        }
      }
    },
    []
  );

  const evaluateVoiceRules = useCallback(
    (boxes: DetectedBoxObject[], fromSnapshot = false) => {
      const hasGun = boxes.some((b) => b.label === 'gun');
      const hasKnife = boxes.some((b) => b.label === 'knife');

      if (hasGun && hasKnife) {
        speakAlert(
          'DANGER! DANGER! Gun and knife detected! Please stay safe!',
          'danger-both',
          { danger: true, force: fromSnapshot }
        );
        return;
      }
      if (hasGun) {
        speakAlert(
          'DANGER! DANGER! Gun detected! DANGER! DANGER!',
          'danger-gun',
          { danger: true, force: fromSnapshot }
        );
        return;
      }
      if (hasKnife) {
        speakAlert(
          'DANGER! DANGER! Knife detected! DANGER! DANGER!',
          'danger-knife',
          { danger: true, force: fromSnapshot }
        );
      }
    },
    [speakAlert]
  );

  /**
   * Takes a crisp still photograph (up to 640x480 from webcam or current source)
   * and runs deep full-scene Trained Recursive Model analysis on everything inside it.
   */
  const captureAndAnalyzeSnapshot = useCallback(async () => {
    if (!cropScratchRef.current) {
      cropScratchRef.current = document.createElement('canvas');
      cropScratchRef.current.width = 224;
      cropScratchRef.current.height = 224;
    }
    if (!snapshotScratchRef.current) {
      snapshotScratchRef.current = document.createElement('canvas');
    }

    const scratch = snapshotScratchRef.current;
    let w = 640;
    let h = 480;

    if (source === 'webcam' && videoRef.current && videoRef.current.readyState >= 2) {
      const vw = videoRef.current.videoWidth || 640;
      const vh = videoRef.current.videoHeight || 480;
      const scale = Math.min(1, 640 / Math.max(vw, vh));
      w = Math.max(320, Math.round(vw * scale));
      h = Math.max(240, Math.round(vh * scale));
      scratch.width = w;
      scratch.height = h;
      const sCtx = scratch.getContext('2d');
      sCtx?.drawImage(videoRef.current, 0, 0, w, h);
    } else if (source === 'image' && uploadedImg) {
      const scale = Math.min(1, 640 / Math.max(uploadedImg.width, uploadedImg.height));
      w = Math.max(320, Math.round(uploadedImg.width * scale));
      h = Math.max(240, Math.round(uploadedImg.height * scale));
      scratch.width = w;
      scratch.height = h;
      const sCtx = scratch.getContext('2d');
      sCtx?.drawImage(uploadedImg, 0, 0, w, h);
    } else if (offscreenRef.current) {
      w = offscreenRef.current.width;
      h = offscreenRef.current.height;
      scratch.width = w;
      scratch.height = h;
      const sCtx = scratch.getContext('2d');
      sCtx?.drawImage(offscreenRef.current, 0, 0, w, h);
    } else {
      return;
    }

    setSnapshotAnalyzing(true);
    try {
      const boxes = await sharedLocalClassifier.detectObjectsInFrame(
        scratch,
        cropScratchRef.current,
        { deepScan: true }
      );

      detectedObjectsRef.current = boxes;
      detectedDimsRef.current = { w, h };
      setDetectedObjects(boxes);
      setSelectedObjIdx((prev) => (prev !== null && prev < boxes.length ? prev : null));

      let imageDataUrl = '';
      const snapCanvas = snapshotCanvasRef.current;
      if (snapCanvas) {
        snapCanvas.width = w;
        snapCanvas.height = h;
        const ctx = snapCanvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(scratch, 0, 0, w, h);
          drawBoundingBoxes(ctx, boxes, 1, 1);
          imageDataUrl = snapCanvas.toDataURL('image/jpeg', 0.88);
        }
      } else {
        const exportCanvas = document.createElement('canvas');
        exportCanvas.width = w;
        exportCanvas.height = h;
        const ctx = exportCanvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(scratch, 0, 0, w, h);
          drawBoundingBoxes(ctx, boxes, 1, 1);
          imageDataUrl = exportCanvas.toDataURL('image/jpeg', 0.88);
        }
      }

      const takenAt = new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });

      setSnapshotMeta({
        takenAt,
        width: w,
        height: h,
        count: boxes.length,
      });

      if (imageDataUrl) {
        const entry: SavedAnalyzedSnapshot = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          createdAt: new Date().toISOString(),
          timestampLabel: takenAt,
          source,
          scanMode,
          imageDataUrl,
          width: w,
          height: h,
          hasDanger: boxes.some((b) => b.label === 'gun' || b.label === 'knife'),
          objects: boxes,
        };
        const updated = await saveAnalyzedSnapshot(entry);
        setSavedSnapshots(updated);
      }

      evaluateVoiceRules(boxes, true);
    } finally {
      setSnapshotAnalyzing(false);
    }
  }, [source, scanMode, uploadedImg, evaluateVoiceRules]);

  // Scheduled 20s / 10s snapshot timer OR continuous live detection loop
  useEffect(() => {
    if (!aiBoxesEnabled) {
      detectedObjectsRef.current = [];
      setDetectedObjects([]);
      return;
    }

    if (!cropScratchRef.current) {
      cropScratchRef.current = document.createElement('canvas');
      cropScratchRef.current.width = 224;
      cropScratchRef.current.height = 224;
    }

    // In Manual Only mode, never take or retake pictures automatically — only analyze when clicked
    if (scanMode === 'manual') {
      return;
    }

    // For static uploaded image (in auto/live modes), analyze immediately once
    if (source === 'image') {
      void captureAndAnalyzeSnapshot();
      return;
    }

    if (scanMode !== 'live') {
      const intervalSec = scanMode === '20s' ? 20 : 10;
      setCountdownSec(intervalSec);

      // Take an initial snapshot shortly after camera starts so user doesn't stare at empty screen
      const initialTimer = window.setTimeout(() => {
        void captureAndAnalyzeSnapshot();
      }, 1500);

      let remaining = intervalSec;
      const tickId = window.setInterval(() => {
        remaining -= 1;
        if (remaining <= 0) {
          remaining = intervalSec;
          setCountdownSec(intervalSec);
          void captureAndAnalyzeSnapshot();
        } else {
          setCountdownSec(remaining);
        }
      }, 1000);

      return () => {
        window.clearTimeout(initialTimer);
        window.clearInterval(tickId);
      };
    }

    // Live Continuous detection loop
    let cancelled = false;
    let timerId: number | undefined;

    const runLive = async () => {
      if (cancelled) return;
      const srcCanvas = offscreenRef.current;
      const cropCanvas = cropScratchRef.current;
      if (srcCanvas && cropCanvas && srcCanvas.width > 0 && srcCanvas.height > 0) {
        try {
          const boxes = await sharedLocalClassifier.detectObjectsInFrame(
            srcCanvas,
            cropCanvas,
            { deepScan: false }
          );
          if (!cancelled) {
            detectedObjectsRef.current = boxes;
            detectedDimsRef.current = { w: srcCanvas.width, h: srcCanvas.height };
            setDetectedObjects(boxes);
            evaluateVoiceRules(boxes, false);
          }
        } catch {
          // ignore transient frame error
        }
      }
      if (!cancelled) {
        timerId = window.setTimeout(runLive, 260);
      }
    };

    timerId = window.setTimeout(runLive, 200);
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [aiBoxesEnabled, scanMode, source, captureAndAnalyzeSnapshot, evaluateVoiceRules]);

  // Handle webcam lifecycle (request sharp 640x480 resolution for snapshots)
  useEffect(() => {
    let active = true;
    const stopStream = () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };

    if (source === 'webcam') {
      setWebcamError(null);
      navigator.mediaDevices
        ?.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } } })
        .then((stream) => {
          if (!active) {
            stream.getTracks().forEach((t) => t.stop());
            return;
          }
          streamRef.current = stream;
          if (videoRef.current) {
            videoRef.current.srcObject = stream;
            videoRef.current.play().catch(() => {});
          }
        })
        .catch((err) => {
          if (active) {
            setWebcamError(
              err instanceof Error ? err.message : 'Unable to access camera in browser.'
            );
          }
        });
    } else {
      stopStream();
    }

    return () => {
      active = false;
      stopStream();
    };
  }, [source]);

  // Main animation loop (mirrors ecobot.py main loop)
  useEffect(() => {
    if (!offscreenRef.current) {
      const c = document.createElement('canvas');
      c.width = 320;
      c.height = 240;
      offscreenRef.current = c;
    }

    let rafId = 0;
    let lastTs = performance.now();
    let lastUiUpdate = 0;

    const drawArena = (world: SimWorld, state: State) => {
      const canvas = arenaCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const W = canvas.width;
      const H = canvas.height;
      const scaleX = W / world.width;
      const scaleY = H / world.height;

      ctx.fillStyle = '#1e293b';
      ctx.fillRect(0, 0, W, H);

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = 1;
      for (let gx = 0; gx <= world.width; gx += 0.5) {
        ctx.beginPath();
        ctx.moveTo(gx * scaleX, 0);
        ctx.lineTo(gx * scaleX, H);
        ctx.stroke();
      }
      for (let gy = 0; gy <= world.height; gy += 0.5) {
        ctx.beginPath();
        ctx.moveTo(0, gy * scaleY);
        ctx.lineTo(W, gy * scaleY);
        ctx.stroke();
      }

      for (const z of world.zones) {
        ctx.fillStyle =
          z.colorName === 'yellow' ? 'rgba(250, 204, 21, 0.35)' : 'rgba(59, 130, 246, 0.35)';
        ctx.strokeStyle = z.colorName === 'yellow' ? '#facc15' : '#3b82f6';
        ctx.lineWidth = 2;
        ctx.fillRect(z.x * scaleX, z.y * scaleY, z.w * scaleX, z.h * scaleY);
        ctx.strokeRect(z.x * scaleX, z.y * scaleY, z.w * scaleX, z.h * scaleY);
        ctx.fillStyle = '#f8fafc';
        ctx.font = 'bold 11px ui-monospace, monospace';
        ctx.fillText(
          `${z.label.toUpperCase()} ZONE`,
          z.x * scaleX + 8,
          z.y * scaleY + 18
        );
      }

      for (const it of world.items) {
        const px = it.x * scaleX;
        const py = it.y * scaleY;
        const r = Math.max(6, it.radius * scaleX);
        ctx.fillStyle = `rgb(${it.colorRgb[0]}, ${it.colorRgb[1]}, ${it.colorRgb[2]})`;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = it.deposited ? '#4ade80' : '#0f172a';
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      const r = world.robot;
      const rx = r.x * scaleX;
      const ry = r.y * scaleY;

      ctx.save();
      ctx.translate(rx, ry);
      ctx.rotate(r.heading);

      ctx.fillStyle = 'rgba(74, 222, 128, 0.12)';
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.arc(0, 0, 120, -0.52, 0.52);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = state === State.DEPOSIT ? '#facc15' : '#4ade80';
      ctx.lineWidth = 2.5;
      ctx.fillRect(-16, -12, 32, 24);
      ctx.strokeRect(-16, -12, 32, 24);

      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(16, -9);
      ctx.lineTo(24, -11);
      ctx.moveTo(16, 9);
      ctx.lineTo(24, 11);
      ctx.stroke();

      ctx.fillStyle = '#4ade80';
      ctx.beginPath();
      ctx.moveTo(12, 0);
      ctx.lineTo(2, -5);
      ctx.lineTo(2, 5);
      ctx.closePath();
      ctx.fill();

      ctx.restore();
    };

    const tick = (ts: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;

      const offscreen = offscreenRef.current!;
      const offCtx = offscreen.getContext('2d', { willReadFrequently: true })!;
      let frame: ImageData | null = null;

      if (source === 'simulator') {
        frame = renderRobotCamera(worldRef.current, offscreen);
      } else if (source === 'webcam' && videoRef.current && videoRef.current.readyState >= 2) {
        offCtx.drawImage(videoRef.current, 0, 0, offscreen.width, offscreen.height);
        frame = offCtx.getImageData(0, 0, offscreen.width, offscreen.height);
      } else if (source === 'image' && uploadedImg) {
        offCtx.fillStyle = '#3c3c3c';
        offCtx.fillRect(0, 0, offscreen.width, offscreen.height);
        offCtx.drawImage(uploadedImg, 0, 0, offscreen.width, offscreen.height);
        frame = offCtx.getImageData(0, 0, offscreen.width, offscreen.height);
      }

      if (frame) {
        if (running) {
          simTimeRef.current += dt;
          const [rawVx, rawVz] = brainRef.current.step(frame, simTimeRef.current);
          const [vx, vz] = driveRef.current.move(rawVx, rawVz);
          if (source === 'simulator') {
            stepSimPhysics(worldRef.current, vx, vz, brainRef.current.state, dt);
          }
        }

        const camCanvas = camCanvasRef.current;
        if (camCanvas) {
          const camCtx = camCanvas.getContext('2d');
          if (camCtx) {
            camCtx.putImageData(frame, 0, 0);
            if (!aiBoxesEnabled) {
              drawDebugOverlay(camCtx, brainRef.current);
            } else {
              const dims = detectedDimsRef.current;
              const sx = camCanvas.width / (dims.w || camCanvas.width);
              const sy = camCanvas.height / (dims.h || camCanvas.height);
              drawBoundingBoxes(camCtx, detectedObjectsRef.current, sx, sy);
            }
          }
        }

        if (showMask && maskCanvasRef.current && brainRef.current.det.lastFloorMask) {
          const mCtx = maskCanvasRef.current.getContext('2d');
          if (mCtx) {
            mCtx.putImageData(
              maskToImageData(brainRef.current.det.lastFloorMask, frame.width, frame.height),
              0,
              0
            );
          }
        }
      }

      if (source === 'simulator') {
        drawArena(worldRef.current, brainRef.current.state);
      }

      if (ts - lastUiUpdate > 100) {
        lastUiUpdate = ts;
        const items = worldRef.current.items;
        setTelemetry({
          state: brainRef.current.state,
          label: brainRef.current.label,
          vx: driveRef.current.lastVx,
          vz: driveRef.current.lastVz,
          blobs: brainRef.current.debug.length,
          logs: [...brainRef.current.logs],
          depositedCount: items.filter((i) => i.deposited).length,
          totalCount: items.length,
        });
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [source, running, showMask, uploadedImg, aiBoxesEnabled]);

  const handleReset = () => {
    worldRef.current = createDefaultWorld();
    simTimeRef.current = 0;
    const cfg = createConfig({ hsv: structuredClone(hsvRanges), finder, floorThresh });
    brainRef.current = new Brain(
      cfg,
      new ColorDetector(cfg),
      finder === 'floor' ? new HeuristicFloorClassifier() : new ColorClassifier()
    );
    driveRef.current.stop();
  };

  const handleArenaClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = arenaCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const wx = ((e.clientX - rect.left) / rect.width) * worldRef.current.width;
    const wy = ((e.clientY - rect.top) / rect.height) * worldRef.current.height;
    const colorMap: Record<SpawnKind, [number, number, number]> = {
      plastic: [250, 230, 15],
      paper: [20, 70, 240],
      cardboard: [165, 95, 45],
    };
    const kind = spawnKind === 'cardboard' ? 'paper' : spawnKind;
    worldRef.current.items.push({
      id: worldRef.current.nextId++,
      x: wx,
      y: wy,
      kind,
      colorRgb: colorMap[spawnKind],
      radius: 0.08,
      deposited: false,
    });
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      setUploadedImg(img);
      setSource('image');
    };
    img.src = url;
  };

  const handleCanvasBoxClick = (
    e: React.MouseEvent<HTMLCanvasElement>,
    sourceW: number,
    sourceH: number
  ) => {
    if (!aiBoxesEnabled || detectedObjects.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const clickX = ((e.clientX - rect.left) / rect.width) * sourceW;
    const clickY = ((e.clientY - rect.top) / rect.height) * sourceH;

    // Pick smallest matching box so nested objects (e.g. pen inside person box) are easy to click
    let hitIdx: number | null = null;
    let smallestArea = Infinity;
    detectedObjects.forEach((obj, idx) => {
      const [bx, by, bw, bh] = obj.bbox;
      if (clickX >= bx && clickX <= bx + bw && clickY >= by - 16 && clickY <= by + bh) {
        const area = bw * bh;
        if (area < smallestArea) {
          smallestArea = area;
          hitIdx = idx;
        }
      }
    });
    if (hitIdx !== null) {
      setSelectedObjIdx((prev) => (prev === hitIdx ? null : hitIdx));
    }
  };

  const dangerDetected = detectedObjects.some(
    (d) => d.label === 'gun' || d.label === 'knife'
  );
  const dangerItems = detectedObjects.filter(
    (d) => d.label === 'gun' || d.label === 'knife'
  );
  const selectedObject =
    selectedObjIdx !== null && selectedObjIdx < detectedObjects.length
      ? detectedObjects[selectedObjIdx]
      : null;

  const handleDownloadSavedJpg = (snap: SavedAnalyzedSnapshot) => {
    const a = document.createElement('a');
    a.href = snap.imageDataUrl;
    a.download = `ecobot-analyzed-${snap.createdAt.replace(/[:.]/g, '-')}.jpg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const handleDownloadAllZip = async () => {
    if (savedSnapshots.length === 0) return;
    setExportingZip(true);
    try {
      const zip = new JSZip();
      const logEntries: Array<{
        file: string;
        createdAt: string;
        source: string;
        scanMode: string;
        hasDanger: boolean;
        objects: Array<{
          category: string;
          confidence: number;
          subItem: string;
          subConfidence: number;
        }>;
      }> = [];

      savedSnapshots.forEach((snap, i) => {
        const base64 = snap.imageDataUrl.split(',')[1] ?? '';
        const filename = `snapshot-${String(i + 1).padStart(3, '0')}-${snap.createdAt.replace(/[:.]/g, '-')}.jpg`;
        zip.file(filename, base64, { base64: true });
        logEntries.push({
          file: filename,
          createdAt: snap.createdAt,
          source: snap.source,
          scanMode: snap.scanMode,
          hasDanger: snap.hasDanger,
          objects: snap.objects.map((o) => ({
            category: o.label,
            confidence: o.confidence,
            subItem: o.subLabel,
            subConfidence: o.subConfidence,
          })),
        });
      });

      zip.file('analysis_log.json', JSON.stringify(logEntries, null, 2));
      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `ecobot-analyzed-pictures-${new Date().toISOString().slice(0, 10)}.zip`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } finally {
      setExportingZip(false);
    }
  };

  const handleDeleteSavedSnapshot = async (id: string) => {
    await deleteSavedSnapshot(id);
    setSavedSnapshots((prev) => prev.filter((s) => s.id !== id));
    if (inspectedSaved?.id === id) {
      setInspectedSaved(null);
      setInspectedObjIdx(null);
    }
  };

  const handleClearAllSavedSnapshots = async () => {
    await clearSavedSnapshots();
    setSavedSnapshots([]);
    setInspectedSaved(null);
    setInspectedObjIdx(null);
  };

  return (
    <div className="space-y-4">
      {/* Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/80 p-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setSource('simulator')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
              source === 'simulator'
                ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/50'
                : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
            }`}
          >
            <Video className="h-4 w-4" />
            2D Arena Sim
          </button>
          <button
            type="button"
            onClick={() => setSource('webcam')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
              source === 'webcam'
                ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/50'
                : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
            }`}
          >
            <Camera className="h-4 w-4" />
            Webcam
          </button>
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-sm font-medium text-slate-300 transition hover:bg-slate-700">
            <Upload className="h-4 w-4" />
            Upload Frame
            <input type="file" accept="image/*" onChange={handleImageUpload} className="hidden" />
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 rounded-lg bg-slate-950 p-1 text-xs">
            <span className="px-1.5 text-slate-400">Scan:</span>
            {(
              [
                ['manual', 'Manual Only'],
                ['20s', 'Every 20s'],
                ['10s', 'Every 10s'],
                ['live', 'Live'],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => setScanMode(mode)}
                className={`rounded px-2 py-1 font-medium ${
                  scanMode === mode
                    ? 'bg-purple-500/25 text-purple-200 ring-1 ring-purple-500/50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1.5 rounded-lg bg-slate-950 p-1 text-xs">
            <span className="px-2 text-slate-400">Finder:</span>
            <button
              type="button"
              onClick={() => setFinder('color')}
              className={`rounded px-2.5 py-1 font-medium ${
                finder === 'color'
                  ? 'bg-amber-500/20 text-amber-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              color
            </button>
            <button
              type="button"
              onClick={() => setFinder('floor')}
              className={`rounded px-2.5 py-1 font-medium ${
                finder === 'floor'
                  ? 'bg-sky-500/20 text-sky-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              floor
            </button>
          </div>

          {finder === 'floor' && (
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <span>floor_thresh: {floorThresh}</span>
              <input
                type="range"
                min={10}
                max={50}
                value={floorThresh}
                onChange={(e) => setFloorThresh(Number(e.target.value))}
                className="w-24 accent-sky-400"
              />
            </label>
          )}

          {finder === 'floor' && (
            <button
              type="button"
              onClick={() => setShowMask((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium ${
                showMask
                  ? 'bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/50'
                  : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
              }`}
            >
              <Eye className="h-3.5 w-3.5" />
              --mask
            </button>
          )}

          <button
            type="button"
            onClick={() => setAiBoxesEnabled((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium ${
              aiBoxesEnabled
                ? 'bg-purple-500/20 text-purple-300 ring-1 ring-purple-500/50'
                : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
            }`}
          >
            <Scan className="h-3.5 w-3.5" />
            Multi-Object AI
          </button>

          <button
            type="button"
            onClick={() => setVoiceEnabled((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium ${
              voiceEnabled
                ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/50'
                : 'bg-slate-800 text-slate-400 hover:text-slate-200'
            }`}
          >
            {voiceEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
            Voice {voiceEnabled ? 'ON' : 'OFF'}
          </button>

          <button
            type="button"
            onClick={() => setRunning((r) => !r)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-500"
          >
            {running ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            {running ? 'Pause' : 'Run'}
          </button>

          {source === 'simulator' && (
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-sm font-medium text-slate-200 hover:bg-slate-700"
            >
              <RotateCcw className="h-4 w-4" />
              Reset
            </button>
          )}
        </div>
      </div>

      {/* Weapon Danger Banner */}
      {dangerDetected && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border-2 border-rose-500 bg-rose-600/25 px-4 py-3 text-rose-100 shadow-lg shadow-rose-950/50 animate-pulse">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="h-6 w-6 shrink-0 text-rose-400" />
            <div>
              <div className="font-mono text-sm font-extrabold tracking-wide uppercase">
                DANGER! DANGER! WEAPON DETECTED!
              </div>
              <div className="text-xs text-rose-200">
                Detected:{' '}
                {dangerItems
                  .map((d) => `${d.label.toUpperCase()} (${(d.confidence * 100).toFixed(0)}%)`)
                  .join(', ')}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => evaluateVoiceRules(detectedObjects, true)}
            className="rounded-lg bg-rose-600 px-3 py-1.5 font-mono text-xs font-bold uppercase text-white hover:bg-rose-500"
          >
            Sound Alarm
          </button>
        </div>
      )}

      {/* State Machine Strip */}
      <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
        {STATES_ORDER.map((st) => {
          const active = telemetry.state === st;
          return (
            <div
              key={st}
              className={`rounded-lg border px-2.5 py-2 text-center font-mono text-xs font-semibold transition ${
                active
                  ? 'border-emerald-400 bg-emerald-500/20 text-emerald-300 shadow-sm shadow-emerald-500/20'
                  : 'border-slate-800 bg-slate-900/60 text-slate-500'
              }`}
            >
              {st}
            </div>
          );
        })}
      </div>

      {/* Main Viewport Grid */}
      <div className="grid gap-4 lg:grid-cols-12">
        {/* Left: Live Camera View + Snapshot Control */}
        <div className="space-y-3 lg:col-span-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
              <span className="font-mono font-semibold text-slate-200">
                EcoBot Live Camera
              </span>
              {aiBoxesEnabled && scanMode === 'manual' ? (
                <span className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-200">
                  <Camera className="h-3 w-3" />
                  {snapshotAnalyzing ? 'Analyzing photo...' : 'Manual mode • click to analyze'}
                </span>
              ) : aiBoxesEnabled && scanMode !== 'live' && source !== 'image' ? (
                <span className="inline-flex items-center gap-1 rounded bg-purple-500/20 px-2 py-0.5 font-mono text-[11px] font-semibold text-purple-200">
                  <Clock className="h-3 w-3" />
                  {snapshotAnalyzing ? 'Analyzing snapshot...' : `Next photo in ${countdownSec}s`}
                </span>
              ) : (
                <span>
                  {telemetry.blobs} blob{telemetry.blobs === 1 ? '' : 's'}
                  {telemetry.label ? ` • locked: ${telemetry.label}` : ''}
                </span>
              )}
            </div>

            <video ref={videoRef} className="hidden" muted playsInline />
            {webcamError && source === 'webcam' ? (
              <div className="flex aspect-[4/3] items-center justify-center rounded-lg bg-slate-950 p-4 text-center text-sm text-rose-400">
                {webcamError}
              </div>
            ) : (
              <canvas
                ref={camCanvasRef}
                width={320}
                height={240}
                onClick={(e) =>
                  handleCanvasBoxClick(
                    e,
                    detectedDimsRef.current.w || 320,
                    detectedDimsRef.current.h || 240
                  )
                }
                className={`w-full rounded-lg border border-slate-800 bg-black ${
                  aiBoxesEnabled && detectedObjects.length > 0 ? 'cursor-pointer' : ''
                }`}
              />
            )}

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
              {aiBoxesEnabled ? (
                <button
                  type="button"
                  disabled={snapshotAnalyzing}
                  onClick={() => void captureAndAnalyzeSnapshot()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-purple-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-purple-500 disabled:opacity-50"
                >
                  {snapshotAnalyzing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Camera className="h-3.5 w-3.5" />
                  )}
                  {snapshotAnalyzing ? 'Analyzing Everything...' : 'Take Picture & Analyze Now'}
                </button>
              ) : (
                <button
                  type="button"
                  disabled={classifyLoading}
                  onClick={async () => {
                    const sourceCanvas = offscreenRef.current ?? camCanvasRef.current;
                    if (!sourceCanvas) return;
                    setClassifyLoading(true);
                    setClassifyError(null);
                    try {
                      const pred = await sharedLocalClassifier.classify(sourceCanvas);
                      const resultObj = {
                        label: pred.label,
                        confidence: pred.confidence,
                        itemDescription: pred.itemDescription,
                        reason: pred.reason,
                        dropZone:
                          pred.label === 'plastic'
                            ? 'yellow'
                            : pred.label === 'paper'
                            ? 'blue'
                            : 'none',
                      };
                      setClassifyResult(resultObj);

                      const dataUrl = sourceCanvas.toDataURL('image/jpeg', 0.88);
                      const takenAt = new Date().toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                        second: '2-digit',
                      });
                      const entry: SavedAnalyzedSnapshot = {
                        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
                        createdAt: new Date().toISOString(),
                        timestampLabel: takenAt,
                        source,
                        scanMode,
                        imageDataUrl: dataUrl,
                        width: sourceCanvas.width,
                        height: sourceCanvas.height,
                        hasDanger: pred.label === 'gun' || pred.label === 'knife',
                        objects: [
                          {
                            label: pred.label,
                            subLabel: pred.subLabel,
                            subConfidence: pred.subConfidence,
                            subGuesses: pred.subGuesses,
                            rawCocoClass: 'full-frame',
                            confidence: pred.confidence,
                            similarity: pred.confidence,
                            bbox: [0, 0, sourceCanvas.width, sourceCanvas.height],
                            color: CATEGORY_COLORS[pred.label],
                          },
                        ],
                      };
                      const updated = await saveAnalyzedSnapshot(entry);
                      setSavedSnapshots(updated);
                    } catch (err) {
                      setClassifyError(
                        err instanceof Error ? err.message : 'Local classification failed.'
                      );
                    } finally {
                      setClassifyLoading(false);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600/90 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                >
                  {classifyLoading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Cpu className="h-3.5 w-3.5" />
                  )}
                  {classifyLoading ? 'Classifying...' : 'Classify Frame (Recursive DB)'}
                </button>
              )}

              {classifyResult && !aiBoxesEnabled && (
                <span
                  className={`rounded px-2 py-1 font-mono text-xs font-bold uppercase ${
                    classifyResult.label === 'plastic'
                      ? 'bg-amber-500/20 text-amber-300'
                      : classifyResult.label === 'paper'
                      ? 'bg-sky-500/20 text-sky-300'
                      : 'bg-slate-800 text-slate-300'
                  }`}
                >
                  {classifyResult.label} ({(classifyResult.confidence * 100).toFixed(0)}%)
                </span>
              )}
            </div>

            {aiBoxesEnabled && (
              <div className="mt-2 rounded-lg bg-slate-950 px-2.5 py-1.5 font-mono text-[11px] text-slate-400">
                {modelReadyLabel}
              </div>
            )}

            {classifyResult && !aiBoxesEnabled && (
              <div className="mt-2 rounded-lg bg-slate-950 p-2 text-xs text-slate-300">
                <span className="font-semibold text-slate-100">
                  {classifyResult.itemDescription}:
                </span>{' '}
                {classifyResult.reason}
              </div>
            )}
            {classifyError && (
              <div className="mt-2 rounded-lg bg-rose-500/10 p-2 text-xs text-rose-300">
                {classifyError}
              </div>
            )}
          </div>

          {showMask && finder === 'floor' && (
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <div className="mb-2 text-xs font-mono font-semibold text-slate-300">
                floor mask (--mask)
              </div>
              <canvas
                ref={maskCanvasRef}
                width={320}
                height={240}
                className="w-full rounded-lg border border-slate-800 bg-black"
              />
            </div>
          )}

          {/* Dry-run Drive Telemetry */}
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-mono text-xs font-semibold text-slate-300">
                Drive (--dry-run)
              </span>
              <span className="font-mono text-xs text-emerald-400">
                vx={telemetry.vx >= 0 ? '+' : ''}
                {telemetry.vx.toFixed(2)} m/s &nbsp; vz={telemetry.vz >= 0 ? '+' : ''}
                {telemetry.vz.toFixed(2)} rad/s
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2 font-mono text-xs">
              <div className="rounded-lg bg-slate-950 p-2">
                <div className="text-slate-500">Forward (MAX {Drive.MAX_V})</div>
                <div className="mt-1 text-base font-bold text-slate-100">
                  {telemetry.vx.toFixed(2)} m/s
                </div>
              </div>
              <div className="rounded-lg bg-slate-950 p-2">
                <div className="text-slate-500">Turn (MAX {Drive.MAX_W})</div>
                <div className="mt-1 text-base font-bold text-slate-100">
                  {telemetry.vz.toFixed(2)} rad/s
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Still Snapshot Analysis + 2D Arena Map + Voice & State Logs */}
        <div className="space-y-3 lg:col-span-7">
          {/* Crisp Still Snapshot Panel (Every 20s Anti-Blur Full Scene Analysis) */}
          {aiBoxesEnabled && (
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-mono text-xs font-semibold text-slate-100">
                    Snapshot Full-Scene Analysis (
                    {scanMode === 'manual'
                      ? 'Manual Click Only'
                      : scanMode === 'live'
                      ? 'Live'
                      : `Every ${scanMode}`}
                    )
                  </span>
                  {snapshotMeta && (
                    <span className="ml-2 font-mono text-[11px] text-slate-400">
                      Captured {snapshotMeta.takenAt} ({snapshotMeta.width}×{snapshotMeta.height}) •{' '}
                      {snapshotMeta.count} object{snapshotMeta.count === 1 ? '' : 's'}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  disabled={snapshotAnalyzing}
                  onClick={() => void captureAndAnalyzeSnapshot()}
                  className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 font-mono text-[11px] text-purple-300 hover:bg-slate-700 disabled:opacity-50"
                >
                  <Camera className="h-3 w-3" />
                  Capture Now
                </button>
              </div>

              <div className="grid gap-3 md:grid-cols-12">
                <div className="md:col-span-7">
                  <canvas
                    ref={snapshotCanvasRef}
                    width={640}
                    height={480}
                    onClick={(e) =>
                      handleCanvasBoxClick(
                        e,
                        snapshotCanvasRef.current?.width || 640,
                        snapshotCanvasRef.current?.height || 480
                      )
                    }
                    className={`w-full rounded-lg border border-slate-800 bg-slate-950 ${
                      detectedObjects.length > 0 ? 'cursor-pointer' : ''
                    }`}
                  />
                </div>
                <div className="flex flex-col justify-between space-y-2 md:col-span-5">
                  <div className="space-y-1.5">
                    <div className="font-mono text-[11px] font-semibold uppercase text-slate-400">
                      Click Any Category To Inspect Item
                    </div>
                    {detectedObjects.length === 0 ? (
                      <div className="rounded-lg bg-slate-950 p-2.5 font-mono text-xs text-slate-500">
                        {snapshotAnalyzing
                          ? 'Scanning snapshot across all trained database classes...'
                          : scanMode === 'manual'
                          ? 'Manual mode active — nothing is analyzed automatically. Click "Take Picture & Analyze Now" whenever you want to capture and save a photo.'
                          : 'Waiting for snapshot capture — press "Take Picture & Analyze Now" or wait for the timer.'}
                      </div>
                    ) : (
                      <div className="flex max-h-48 flex-col gap-1.5 overflow-y-auto pr-1">
                        {detectedObjects.map((obj, idx) => {
                          const isSelected = selectedObjIdx === idx;
                          return (
                            <button
                              key={idx}
                              type="button"
                              onClick={() =>
                                setSelectedObjIdx((prev) => (prev === idx ? null : idx))
                              }
                              className={`flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-left font-mono text-xs transition ${
                                isSelected
                                  ? 'border-white/60 bg-slate-800 ring-1 ring-white/30'
                                  : 'border-slate-800 bg-slate-950 hover:border-slate-600'
                              }`}
                            >
                              <span className="inline-flex items-center gap-2 font-bold uppercase text-slate-100">
                                <span
                                  className="inline-block h-3 w-3 rounded-xs"
                                  style={{ backgroundColor: CATEGORY_COLORS[obj.label] }}
                                />
                                {obj.label}
                              </span>
                              <span className="text-slate-400">
                                {(obj.confidence * 100).toFixed(0)}% • inspect ▾
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {selectedObject ? (
                    <div className="rounded-lg border border-slate-700 bg-slate-950 p-2.5 font-mono text-xs">
                      <div className="flex items-center justify-between">
                        <span
                          className="rounded px-1.5 py-0.5 text-[10px] font-bold uppercase text-slate-950"
                          style={{ backgroundColor: CATEGORY_COLORS[selectedObject.label] }}
                        >
                          {selectedObject.label}
                        </span>
                        <span className="text-[11px] text-slate-400">
                          Click again to close
                        </span>
                      </div>
                      <div className="mt-1.5 text-xs text-slate-200">
                        Model thinks this is:{' '}
                        <span className="font-bold uppercase text-emerald-300">
                          {selectedObject.subLabel}
                        </span>{' '}
                        <span className="text-slate-400">
                          ({(selectedObject.subConfidence * 100).toFixed(0)}%)
                        </span>
                      </div>
                      {selectedObject.subGuesses.length > 1 && (
                        <div className="mt-1.5 flex flex-wrap gap-1">
                          {selectedObject.subGuesses.slice(0, 4).map((g) => (
                            <span
                              key={g.subLabel}
                              className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300"
                            >
                              {g.subLabel}: {(g.confidence * 100).toFixed(0)}%
                            </span>
                          ))}
                        </div>
                      )}
                      {selectedObject.subGuesses[0]?.matchUrl && (
                        <div className="mt-2 flex items-center gap-2 border-t border-slate-800 pt-2">
                          <img
                            src={selectedObject.subGuesses[0].matchUrl}
                            alt={selectedObject.subLabel}
                            className="h-9 w-9 rounded border border-slate-700 object-cover"
                          />
                          <div className="min-w-0 text-[10px] text-slate-400">
                            <div className="text-slate-300">Closest DB reference:</div>
                            <div className="truncate">
                              {selectedObject.subGuesses[0].matchFileName}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="rounded-lg bg-slate-950 p-2 font-mono text-[10px] text-slate-400">
                      Click any detected box or category (e.g. PLASTIC, PAPER, FOOD) to see what specific item the model thinks it is.
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {source === 'simulator' && (
            <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs">
                  <span className="font-mono font-semibold text-slate-200">
                    Top-Down Arena (4.0m × 3.0m)
                  </span>
                  <span className="ml-2 text-slate-400">
                    Sorted: {telemetry.depositedCount}/{telemetry.totalCount}
                  </span>
                </div>
                <div className="flex items-center gap-1.5 text-xs">
                  <PlusCircle className="h-3.5 w-3.5 text-slate-400" />
                  <span className="text-slate-400">Click arena to drop:</span>
                  {(['plastic', 'paper', 'cardboard'] as SpawnKind[]).map((k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setSpawnKind(k)}
                      className={`rounded px-2 py-0.5 font-medium capitalize ${
                        spawnKind === k
                          ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                          : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {k}
                    </button>
                  ))}
                </div>
              </div>
              <canvas
                ref={arenaCanvasRef}
                width={560}
                height={420}
                onClick={handleArenaClick}
                className="w-full cursor-crosshair rounded-lg border border-slate-800"
              />
            </div>
          )}

          {/* Live Danger Alert Log */}
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-xs font-semibold text-slate-200">
                Weapon Danger Alert Log
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    lastSpokenAtRef.current = 0;
                    speakAlert(
                      'DANGER! DANGER! Weapon detected! DANGER! DANGER!',
                      'test-danger',
                      { danger: true, force: true }
                    );
                  }}
                  className="inline-flex items-center gap-1 rounded bg-rose-950/70 px-2 py-1 font-mono text-[11px] text-rose-300 ring-1 ring-rose-500/40 hover:bg-rose-900/70"
                >
                  <AlertTriangle className="h-3 w-3" />
                  Test Danger
                </button>
              </div>
            </div>

            <div className="max-h-32 space-y-1 overflow-y-auto rounded-lg bg-slate-950 p-2 font-mono text-xs">
              {voiceLogs.length === 0 ? (
                <div className="text-slate-500">
                  Screams &quot;DANGER! DANGER!&quot; whenever a gun or knife is detected.
                </div>
              ) : (
                voiceLogs.map((v, i) => (
                  <div
                    key={i}
                    className={v.danger ? 'font-bold text-rose-400' : 'text-amber-300'}
                  >
                    <span className="text-slate-500">{v.time}</span> {v.text}
                  </div>
                ))
              )}
            </div>
          </div>

          {/* State Transition Log */}
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div className="mb-2 text-xs font-mono font-semibold text-slate-300">
              Brain State Log
            </div>
            <div className="max-h-36 space-y-1 overflow-y-auto rounded-lg bg-slate-950 p-2.5 font-mono text-xs">
              {telemetry.logs.length === 0 ? (
                <div className="text-slate-500">
                  [SEARCH] scanning floor for items...
                </div>
              ) : (
                telemetry.logs.map((entry, idx) => (
                  <div key={idx} className="flex items-center gap-2 text-slate-300">
                    <span className="text-slate-500">{entry.time.toFixed(1)}s</span>
                    <span className="text-emerald-400">{entry.message}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Saved Analyzed Pictures Gallery */}
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Images className="h-4 w-4 text-purple-400" />
            <span className="font-mono text-sm font-semibold text-slate-100">
              Saved Analyzed Pictures ({savedSnapshots.length})
            </span>
            <span className="text-xs text-slate-400">
              Every analyzed photo is saved locally in your browser (up to 100 photos).
            </span>
          </div>
          {savedSnapshots.length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={exportingZip}
                onClick={() => void handleDownloadAllZip()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-purple-600/90 px-3 py-1.5 font-mono text-xs font-semibold text-white hover:bg-purple-500 disabled:opacity-50"
              >
                {exportingZip ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Download className="h-3.5 w-3.5" />
                )}
                Download All (.zip)
              </button>
              <button
                type="button"
                onClick={() => void handleClearAllSavedSnapshots()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 font-mono text-xs font-medium text-rose-300 hover:bg-slate-700"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear All
              </button>
            </div>
          )}
        </div>

        {inspectedSaved && (
          <div className="mb-4 rounded-xl border border-purple-500/40 bg-slate-950 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="font-mono text-xs text-slate-300">
                <span className="font-bold text-slate-100">
                  Saved Photo • {inspectedSaved.timestampLabel}
                </span>{' '}
                <span className="text-slate-400">
                  ({inspectedSaved.source}, {inspectedSaved.scanMode} mode, {inspectedSaved.width}×
                  {inspectedSaved.height})
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleDownloadSavedJpg(inspectedSaved)}
                  className="inline-flex items-center gap-1 rounded bg-emerald-600 px-2.5 py-1 font-mono text-[11px] font-semibold text-white hover:bg-emerald-500"
                >
                  <Download className="h-3 w-3" />
                  Download JPG
                </button>
                <button
                  type="button"
                  onClick={() => void handleDeleteSavedSnapshot(inspectedSaved.id)}
                  className="inline-flex items-center gap-1 rounded bg-rose-950 px-2.5 py-1 font-mono text-[11px] text-rose-300 hover:bg-rose-900"
                >
                  <Trash2 className="h-3 w-3" />
                  Delete
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setInspectedSaved(null);
                    setInspectedObjIdx(null);
                  }}
                  className="rounded bg-slate-800 p-1 text-slate-400 hover:text-slate-100"
                  aria-label="Close saved photo preview"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="grid gap-3 md:grid-cols-12">
              <div className="md:col-span-7">
                <img
                  src={inspectedSaved.imageDataUrl}
                  alt={`Saved analysis from ${inspectedSaved.timestampLabel}`}
                  className="w-full rounded-lg border border-slate-800 object-contain"
                />
              </div>
              <div className="space-y-2 md:col-span-5">
                <div className="font-mono text-[11px] font-semibold uppercase text-slate-400">
                  Detected Objects ({inspectedSaved.objects.length})
                </div>
                {inspectedSaved.objects.length === 0 ? (
                  <div className="rounded-lg border border-slate-800 bg-slate-900 p-2 font-mono text-xs text-slate-500">
                    No objects passed the confidence threshold in this photo.
                  </div>
                ) : (
                  <div className="flex max-h-44 flex-col gap-1.5 overflow-y-auto pr-1">
                    {inspectedSaved.objects.map((obj, idx) => {
                      const active = inspectedObjIdx === idx;
                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() =>
                            setInspectedObjIdx((prev) => (prev === idx ? null : idx))
                          }
                          className={`flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-left font-mono text-xs ${
                            active
                              ? 'border-white/60 bg-slate-800'
                              : 'border-slate-800 bg-slate-900 hover:border-slate-600'
                          }`}
                        >
                          <span className="inline-flex items-center gap-2 font-bold uppercase text-slate-100">
                            <span
                              className="inline-block h-3 w-3 rounded-xs"
                              style={{ backgroundColor: CATEGORY_COLORS[obj.label] }}
                            />
                            {obj.label}
                          </span>
                          <span className="text-slate-400">
                            {(obj.confidence * 100).toFixed(0)}% • inspect ▾
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}

                {inspectedObjIdx !== null && inspectedSaved.objects[inspectedObjIdx] && (
                  <div className="rounded-lg border border-slate-700 bg-slate-900 p-2.5 font-mono text-xs">
                    <div className="text-slate-200">
                      Specific item guess:{' '}
                      <span className="font-bold uppercase text-emerald-300">
                        {inspectedSaved.objects[inspectedObjIdx].subLabel}
                      </span>{' '}
                      <span className="text-slate-400">
                        ({(inspectedSaved.objects[inspectedObjIdx].subConfidence * 100).toFixed(0)}%)
                      </span>
                    </div>
                    {inspectedSaved.objects[inspectedObjIdx].subGuesses.length > 1 && (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {inspectedSaved.objects[inspectedObjIdx].subGuesses.slice(0, 4).map((g) => (
                          <span
                            key={g.subLabel}
                            className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300"
                          >
                            {g.subLabel}: {(g.confidence * 100).toFixed(0)}%
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {savedSnapshots.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-800 bg-slate-950/60 p-6 text-center font-mono text-xs text-slate-500">
            No analyzed photos saved yet. Click &quot;Take Picture &amp; Analyze Now&quot; (or run a scan) and every picture will appear here automatically.
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
            {savedSnapshots.map((snap) => {
              const isSelected = inspectedSaved?.id === snap.id;
              return (
                <div
                  key={snap.id}
                  onClick={() => {
                    setInspectedSaved(snap);
                    setInspectedObjIdx(snap.objects.length > 0 ? 0 : null);
                  }}
                  className={`group cursor-pointer overflow-hidden rounded-lg border bg-slate-950 transition ${
                    isSelected
                      ? 'border-purple-400 ring-1 ring-purple-400/60'
                      : 'border-slate-800 hover:border-slate-600'
                  }`}
                >
                  <div className="relative aspect-[4/3] bg-black">
                    <img
                      src={snap.imageDataUrl}
                      alt={`Analyzed at ${snap.timestampLabel}`}
                      className="h-full w-full object-cover"
                    />
                    {snap.hasDanger && (
                      <span className="absolute top-1.5 left-1.5 rounded bg-rose-600 px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                        DANGER
                      </span>
                    )}
                    <span className="absolute right-1.5 bottom-1.5 rounded bg-slate-950/85 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                      {snap.objects.length} obj
                    </span>
                  </div>
                  <div className="flex items-center justify-between px-2 py-1.5 font-mono text-[10px] text-slate-400">
                    <span className="truncate">{snap.timestampLabel}</span>
                    <span className="rounded bg-slate-800 px-1 py-0.5 text-[9px] uppercase text-slate-300">
                      {snap.source}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
