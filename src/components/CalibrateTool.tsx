import React, { useEffect, useRef, useState } from 'react';
import { Camera, Download, RotateCcw, Save, Upload } from 'lucide-react';
import {
  DEFAULT_CONFIG_HSV,
  DETECTOR_EXPANDED_HSV,
  REPO_HSV_RANGES,
} from '../lib/ecobot';
import {
  HsvRange,
  HsvRanges,
  blurRgba,
  inRangeHsv,
  maskToImageData,
} from '../lib/vision';

interface CalibrateToolProps {
  hsvRanges: HsvRanges;
  onSaveRanges: (next: HsvRanges) => void;
}

const SLIDER_META = [
  { key: 'hLow', label: 'H low', max: 179 },
  { key: 'hHigh', label: 'H high', max: 179 },
  { key: 'sLow', label: 'S low', max: 255 },
  { key: 'sHigh', label: 'S high', max: 255 },
  { key: 'vLow', label: 'V low', max: 255 },
  { key: 'vHigh', label: 'V high', max: 255 },
] as const;

type SliderKey = (typeof SLIDER_META)[number]['key'];

function getVal(r: HsvRange, k: SliderKey): number {
  switch (k) {
    case 'hLow':
      return r.lower[0];
    case 'hHigh':
      return r.upper[0];
    case 'sLow':
      return r.lower[1];
    case 'sHigh':
      return r.upper[1];
    case 'vLow':
      return r.lower[2];
    case 'vHigh':
      return r.upper[2];
  }
}

function setVal(r: HsvRange, k: SliderKey, v: number): HsvRange {
  const next: HsvRange = {
    lower: [...r.lower],
    upper: [...r.upper],
  };
  switch (k) {
    case 'hLow':
      next.lower[0] = v;
      break;
    case 'hHigh':
      next.upper[0] = v;
      break;
    case 'sLow':
      next.lower[1] = v;
      break;
    case 'sHigh':
      next.upper[1] = v;
      break;
    case 'vLow':
      next.lower[2] = v;
      break;
    case 'vHigh':
      next.upper[2] = v;
      break;
  }
  return next;
}

export const CalibrateTool: React.FC<CalibrateToolProps> = ({
  hsvRanges,
  onSaveRanges,
}) => {
  const [draft, setDraft] = useState<HsvRanges>(() => structuredClone(hsvRanges));
  const [inputMode, setInputMode] = useState<'sample' | 'webcam' | 'image'>('sample');
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [uploadedImg, setUploadedImg] = useState<HTMLImageElement | null>(null);
  const [webcamError, setWebcamError] = useState<string | null>(null);

  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const yellowCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const blueCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    setDraft(structuredClone(hsvRanges));
  }, [hsvRanges]);

  useEffect(() => {
    let active = true;
    const stopStream = () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
    if (inputMode === 'webcam') {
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
              err instanceof Error ? err.message : 'Unable to access webcam.'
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
  }, [inputMode]);

  useEffect(() => {
    let rafId = 0;

    const renderSampleScene = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
      // Wall + grey floor
      ctx.fillStyle = '#e5e7eb';
      ctx.fillRect(0, 0, w, h * 0.3);
      ctx.fillStyle = '#4b5563';
      ctx.fillRect(0, h * 0.3, w, h * 0.7);
      // Yellow items & sheet
      ctx.fillStyle = '#facc15';
      ctx.fillRect(28, 120, 44, 38);
      ctx.fillStyle = '#eab308';
      ctx.fillRect(92, 165, 34, 30);
      ctx.fillStyle = '#fde047';
      ctx.fillRect(20, 48, 70, 52);
      // Blue items & sheet
      ctx.fillStyle = '#2563eb';
      ctx.fillRect(190, 125, 48, 40);
      ctx.fillStyle = '#1d4ed8';
      ctx.fillRect(245, 170, 38, 30);
      ctx.fillStyle = '#3b82f6';
      ctx.fillRect(215, 50, 75, 52);
      // Distractor brown cardboard
      ctx.fillStyle = '#a16207';
      ctx.fillRect(140, 130, 32, 26);
    };

    const tick = () => {
      const camC = camCanvasRef.current;
      const yC = yellowCanvasRef.current;
      const bC = blueCanvasRef.current;
      if (camC && yC && bC) {
        const ctx = camC.getContext('2d', { willReadFrequently: true });
        const yCtx = yC.getContext('2d');
        const bCtx = bC.getContext('2d');
        if (ctx && yCtx && bCtx) {
          const w = camC.width;
          const h = camC.height;
          if (inputMode === 'sample') {
            renderSampleScene(ctx, w, h);
          } else if (
            inputMode === 'webcam' &&
            videoRef.current &&
            videoRef.current.readyState >= 2
          ) {
            ctx.drawImage(videoRef.current, 0, 0, w, h);
          } else if (inputMode === 'image' && uploadedImg) {
            ctx.fillStyle = '#111827';
            ctx.fillRect(0, 0, w, h);
            ctx.drawImage(uploadedImg, 0, 0, w, h);
          }

          const frame = ctx.getImageData(0, 0, w, h);
          const blurred = blurRgba(frame.data, w, h, 2);
          const yMask = inRangeHsv(blurred, w, h, draft.yellow);
          const bMask = inRangeHsv(blurred, w, h, draft.blue);
          yCtx.putImageData(maskToImageData(yMask, w, h), 0, 0);
          bCtx.putImageData(maskToImageData(bMask, w, h), 0, 0);
        }
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [draft, inputMode, uploadedImg]);

  const handleSave = () => {
    onSaveRanges(structuredClone(draft));
    setSavedNotice('Saved to browser storage (synced with EcoBot Runner)');
    setTimeout(() => setSavedNotice(null), 2500);
  };

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(draft, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'hsv_ranges.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      setUploadedImg(img);
      setInputMode('image');
    };
    img.src = url;
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/80 p-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setInputMode('sample')}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
              inputMode === 'sample'
                ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
            }`}
          >
            Sample Calibration Scene
          </button>
          <button
            type="button"
            onClick={() => setInputMode('webcam')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium ${
              inputMode === 'webcam'
                ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
            }`}
          >
            <Camera className="h-4 w-4" />
            Webcam
          </button>
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-sm font-medium text-slate-300 hover:bg-slate-700">
            <Upload className="h-4 w-4" />
            Upload Image
            <input type="file" accept="image/*" onChange={handleImageUpload} className="hidden" />
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setDraft(structuredClone(REPO_HSV_RANGES))}
            className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            hsv_ranges.json
          </button>
          <button
            type="button"
            onClick={() => setDraft(structuredClone(DEFAULT_CONFIG_HSV))}
            className="rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700"
          >
            ecobot.py Defaults
          </button>
          <button
            type="button"
            onClick={() => setDraft(structuredClone(DETECTOR_EXPANDED_HSV))}
            className="rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700"
          >
            detector.py Expanded
          </button>
          <button
            type="button"
            onClick={handleSave}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-500"
          >
            <Save className="h-4 w-4" />
            Save (s)
          </button>
          <button
            type="button"
            onClick={handleDownloadJson}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-sm font-medium text-slate-200 hover:bg-slate-700"
          >
            <Download className="h-4 w-4" />
            Export JSON
          </button>
        </div>
      </div>

      {savedNotice && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-300">
          {savedNotice}
        </div>
      )}

      {webcamError && inputMode === 'webcam' && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
          {webcamError}
        </div>
      )}

      <video ref={videoRef} className="hidden" muted playsInline />

      {/* 3-Panel Preview matching calibrate.py ("camera | yellow mask | blue mask") */}
      <div className="grid gap-3 md:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-2.5">
          <div className="mb-1.5 font-mono text-xs font-semibold text-emerald-400">camera</div>
          <canvas
            ref={camCanvasRef}
            width={320}
            height={240}
            className="w-full rounded-lg border border-slate-800 bg-black"
          />
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-2.5">
          <div className="mb-1.5 font-mono text-xs font-semibold text-amber-400">
            yellow mask
          </div>
          <canvas
            ref={yellowCanvasRef}
            width={320}
            height={240}
            className="w-full rounded-lg border border-slate-800 bg-black"
          />
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-2.5">
          <div className="mb-1.5 font-mono text-xs font-semibold text-sky-400">blue mask</div>
          <canvas
            ref={blueCanvasRef}
            width={320}
            height={240}
            className="w-full rounded-lg border border-slate-800 bg-black"
          />
        </div>
      </div>

      {/* Trackbars matching calibrate.py */}
      <div className="grid gap-4 md:grid-cols-2">
        {(['yellow', 'blue'] as const).map((color) => (
          <div
            key={color}
            className="rounded-xl border border-slate-800 bg-slate-900 p-4"
          >
            <div className="mb-3 flex items-center justify-between">
              <h3
                className={`font-mono text-sm font-bold ${
                  color === 'yellow' ? 'text-amber-400' : 'text-sky-400'
                }`}
              >
                {color} sliders
              </h3>
              <span className="font-mono text-xs text-slate-400">
                [{draft[color].lower.join(', ')}] → [{draft[color].upper.join(', ')}]
              </span>
            </div>
            <div className="space-y-2.5">
              {SLIDER_META.map((s) => {
                const val = getVal(draft[color], s.key);
                return (
                  <div key={s.key} className="grid grid-cols-12 items-center gap-2 text-xs">
                    <span className="col-span-3 font-mono text-slate-300">{s.label}</span>
                    <input
                      type="range"
                      min={0}
                      max={s.max}
                      value={val}
                      onChange={(e) => {
                        const num = Number(e.target.value);
                        setDraft((prev) => ({
                          ...prev,
                          [color]: setVal(prev[color], s.key, num),
                        }));
                      }}
                      className={`col-span-7 ${
                        color === 'yellow' ? 'accent-amber-400' : 'accent-sky-400'
                      }`}
                    />
                    <span className="col-span-2 text-right font-mono text-slate-200">{val}</span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
