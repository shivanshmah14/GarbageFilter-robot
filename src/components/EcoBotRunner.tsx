import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  Pause,
  Play,
  RotateCcw,
  Upload,
  Video,
  Eye,
  PlusCircle,
  Cpu,
  Loader2,
  Volume2,
  VolumeX,
  Scan,
} from 'lucide-react';
import {
  CATEGORY_COLORS,
  DetectedBoxObject,
  sharedLocalClassifier,
} from '../lib/localClassifier';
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

const STATES_ORDER: State[] = [
  State.SEARCH,
  State.APPROACH,
  State.CARRY,
  State.DEPOSIT,
  State.BACK_OFF,
  State.TURN_AROUND,
];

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
  const [geminiLoading, setGeminiLoading] = useState(false);
  const [geminiResult, setGeminiResult] = useState<{
    label: string;
    confidence: number;
    itemDescription: string;
    reason: string;
    dropZone: string;
  } | null>(null);
  const [geminiError, setGeminiError] = useState<string | null>(null);
  const [uploadedImg, setUploadedImg] = useState<HTMLImageElement | null>(null);
  const [aiBoxesEnabled, setAiBoxesEnabled] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [detectedObjects, setDetectedObjects] = useState<DetectedBoxObject[]>([]);
  const [voiceLogs, setVoiceLogs] = useState<Array<{ time: string; text: string }>>([]);

  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const arenaCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const cropScratchRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const detectedObjectsRef = useRef<DetectedBoxObject[]>([]);
  const lastSpokenAtRef = useRef<number>(0);
  const lastSpokenKeyRef = useRef<string>('');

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

  // Helper to speak voice alerts with cooldown
  const speakAlert = (phrase: string, key: string) => {
    const now = Date.now();
    const cooldown = key === lastSpokenKeyRef.current ? 7000 : 3500;
    if (now - lastSpokenAtRef.current < cooldown) return;
    lastSpokenAtRef.current = now;
    lastSpokenKeyRef.current = key;

    const timestamp = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
    setVoiceLogs((prev) => [{ time: timestamp, text: phrase }, ...prev].slice(0, 20));

    if (voiceEnabled && typeof window !== 'undefined' && 'speechSynthesis' in window) {
      try {
        if (!window.speechSynthesis.speaking) {
          const utter = new SpeechSynthesisUtterance(phrase);
          utter.rate = 1.0;
          utter.pitch = 1.0;
          window.speechSynthesis.speak(utter);
        }
      } catch {
        // ignore speech synthesis errors
      }
    }
  };

  // Non-blocking multi-object detection loop (COCO-SSD + 11-database MobileNetV2)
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

    let cancelled = false;
    let timerId: number | undefined;

    const runDetection = async () => {
      if (cancelled) return;
      const srcCanvas = offscreenRef.current;
      const cropCanvas = cropScratchRef.current;
      if (srcCanvas && cropCanvas && srcCanvas.width > 0 && srcCanvas.height > 0) {
        try {
          const boxes = await sharedLocalClassifier.detectObjectsInFrame(
            srcCanvas,
            cropCanvas
          );
          if (!cancelled) {
            detectedObjectsRef.current = boxes;
            setDetectedObjects(boxes);

            const hasHuman = boxes.some((b) => b.label === 'human');
            const hasPlastic = boxes.some((b) => b.label === 'plastic');
            const hasPaper = boxes.some((b) => b.label === 'paper');

            if (hasHuman && hasPlastic && hasPaper) {
              speakAlert(
                'There is plastic and paper near you! Please pick them up and put them in the bin!',
                'human+plastic+paper'
              );
            } else if (hasHuman && hasPlastic) {
              speakAlert(
                'There is plastic near you! Please pick it up and put it in the bin!',
                'human+plastic'
              );
            } else if (hasHuman && hasPaper) {
              speakAlert(
                'There is paper near you! Please pick it up and put it in the bin!',
                'human+paper'
              );
            }
          }
        } catch {
          // ignore transient model load/frame errors
        }
      }
      if (!cancelled) {
        timerId = window.setTimeout(runDetection, 220);
      }
    };

    timerId = window.setTimeout(runDetection, 150);
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [aiBoxesEnabled, voiceEnabled]);

  // Handle webcam lifecycle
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
        ?.getUserMedia({ video: { width: 320, height: 240 } })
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

      // Grid lines (0.5m)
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

      // Drop zones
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

      // Items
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

      // Robot FOV cone & chassis
      const r = world.robot;
      const rx = r.x * scaleX;
      const ry = r.y * scaleY;

      ctx.save();
      ctx.translate(rx, ry);
      ctx.rotate(r.heading);

      // Camera FOV cone
      ctx.fillStyle = 'rgba(74, 222, 128, 0.12)';
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.arc(0, 0, 120, -0.52, 0.52);
      ctx.closePath();
      ctx.fill();

      // Chassis
      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = state === State.DEPOSIT ? '#facc15' : '#4ade80';
      ctx.lineWidth = 2.5;
      ctx.fillRect(-16, -12, 32, 24);
      ctx.strokeRect(-16, -12, 32, 24);

      // Front sweeper forks
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(16, -9);
      ctx.lineTo(24, -11);
      ctx.moveTo(16, 9);
      ctx.lineTo(24, 11);
      ctx.stroke();

      // Heading arrow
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

        // Draw camera canvas + overlay
        const camCanvas = camCanvasRef.current;
        if (camCanvas) {
          const camCtx = camCanvas.getContext('2d');
          if (camCtx) {
            camCtx.putImageData(frame, 0, 0);
            if (!aiBoxesEnabled) {
              drawDebugOverlay(camCtx, brainRef.current);
            } else {
              // Draw colored square + object name for every detected item
              for (const obj of detectedObjectsRef.current) {
                const [bx, by, bw, bh] = obj.bbox;
                camCtx.strokeStyle = obj.color;
                camCtx.lineWidth = 2.5;
                camCtx.strokeRect(bx, by, bw, bh);

                const tag = `${obj.label.toUpperCase()} ${(obj.confidence * 100).toFixed(0)}%`;
                camCtx.font = 'bold 12px ui-monospace, SFMono-Regular, monospace';
                const tw = camCtx.measureText(tag).width;
                const ty = by > 18 ? by - 2 : by + 16;
                camCtx.fillStyle = obj.color;
                camCtx.fillRect(bx, ty - 14, tw + 8, 16);
                camCtx.fillStyle = '#020617';
                camCtx.fillText(tag, bx + 4, ty - 2);
              }
            }
          }
        }

        // Draw optional floor mask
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

        <div className="flex flex-wrap items-center gap-3">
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
                : 'bg-slate-800 text-slate-400 hover:bg-slate-700'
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
        {/* Left: Robot Camera View + Optional Floor Mask */}
        <div className="space-y-3 lg:col-span-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
              <span className="font-mono font-semibold text-slate-200">
                EcoBot Camera (--show)
              </span>
              <span>
                {telemetry.blobs} blob{telemetry.blobs === 1 ? '' : 's'}
                {telemetry.label ? ` • locked: ${telemetry.label}` : ''}
              </span>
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
                className="w-full rounded-lg border border-slate-800 bg-black"
              />
            )}

            <div className="mt-2.5 flex items-center justify-between gap-2">
              <button
                type="button"
                disabled={geminiLoading}
                onClick={async () => {
                  const sourceCanvas = offscreenRef.current ?? camCanvasRef.current;
                  if (!sourceCanvas) return;
                  setGeminiLoading(true);
                  setGeminiError(null);
                  try {
                    const pred = await sharedLocalClassifier.classify(sourceCanvas);
                    setGeminiResult({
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
                    });
                  } catch (err) {
                    setGeminiError(
                      err instanceof Error ? err.message : 'Local classification failed.'
                    );
                  } finally {
                    setGeminiLoading(false);
                  }
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600/90 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                {geminiLoading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Cpu className="h-3.5 w-3.5" />
                )}
                {geminiLoading ? 'Classifying...' : 'Classify Frame (Local MobileNet)'}
              </button>

              {geminiResult && (
                <span
                  className={`rounded px-2 py-1 font-mono text-xs font-bold uppercase ${
                    geminiResult.label === 'plastic'
                      ? 'bg-amber-500/20 text-amber-300'
                      : geminiResult.label === 'paper'
                      ? 'bg-sky-500/20 text-sky-300'
                      : 'bg-slate-800 text-slate-300'
                  }`}
                >
                  {geminiResult.label} ({(geminiResult.confidence * 100).toFixed(0)}%)
                </span>
              )}
            </div>

            {geminiResult && (
              <div className="mt-2 rounded-lg bg-slate-950 p-2 text-xs text-slate-300">
                <span className="font-semibold text-slate-100">
                  {geminiResult.itemDescription}:
                </span>{' '}
                {geminiResult.reason}
              </div>
            )}
            {geminiError && (
              <div className="mt-2 rounded-lg bg-rose-500/10 p-2 text-xs text-rose-300">
                {geminiError}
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

        {/* Right: 2D Arena Map + State Log */}
        <div className="space-y-3 lg:col-span-7">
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

          {/* Live Multi-Object Detections & Voice Alert Panel */}
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-xs font-semibold text-slate-200">
                Multi-Object Detector &amp; Voice Alerts
              </span>
              <button
                type="button"
                onClick={() => {
                  lastSpokenAtRef.current = 0;
                  speakAlert(
                    'There is plastic near you! Please pick it up and put it in the bin!',
                    'test'
                  );
                }}
                className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 font-mono text-[11px] text-emerald-300 hover:bg-slate-700"
              >
                <Volume2 className="h-3 w-3" />
                Test Voice
              </button>
            </div>

            {aiBoxesEnabled ? (
              <div className="mb-3 flex flex-wrap gap-1.5">
                {detectedObjects.length === 0 ? (
                  <span className="font-mono text-xs text-slate-500">
                    Scanning camera for human, plastic, paper, food, metal, clothes, dog, cat, gun, knife...
                  </span>
                ) : (
                  detectedObjects.map((obj, idx) => (
                    <span
                      key={idx}
                      className="inline-flex items-center gap-1.5 rounded px-2 py-0.5 font-mono text-xs font-bold uppercase text-slate-950"
                      style={{ backgroundColor: CATEGORY_COLORS[obj.label] }}
                    >
                      {obj.label} {(obj.confidence * 100).toFixed(0)}%
                    </span>
                  ))
                )}
              </div>
            ) : (
              <div className="mb-3 font-mono text-xs text-slate-500">
                Turn on Webcam or click &quot;Multi-Object AI&quot; above to draw colored boxes for each object and speak alerts.
              </div>
            )}

            <div className="max-h-32 space-y-1 overflow-y-auto rounded-lg bg-slate-950 p-2 font-mono text-xs">
              {voiceLogs.length === 0 ? (
                <div className="text-slate-500">
                  Voice triggers when human + plastic or human + paper appear together.
                </div>
              ) : (
                voiceLogs.map((v, i) => (
                  <div key={i} className="text-amber-300">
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
            <div className="max-h-40 space-y-1 overflow-y-auto rounded-lg bg-slate-950 p-2.5 font-mono text-xs">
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
    </div>
  );
};
