import React, { useEffect, useRef, useState } from 'react';
import JSZip from 'jszip';
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  FolderPlus,
  Loader2,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  ALL_CATEGORIES,
  CATEGORY_COLORS,
  ObjectCategory,
  ReferenceSample,
  loadHtmlImage,
  sharedLocalClassifier,
} from '../lib/localClassifier';

export type WasteClass = ObjectCategory;
type EngineMode = 'local' | 'gemini';

export interface BatchImageItem {
  id: string;
  fileName: string;
  previewUrl: string;
  classifyBase64: string;
  trainCropBase64: string;
  groundTruth: WasteClass | null;
  predicted: WasteClass | null;
  confidence: number | null;
  itemDescription: string | null;
  reason: string | null;
  manualOverride: WasteClass | null;
  status: 'pending' | 'classifying' | 'done' | 'error';
  errorMsg?: string;
}

interface ClassifyApiResponse {
  label: WasteClass;
  confidence: number;
  itemDescription: string;
  reason: string;
}

type FilterView = 'all' | 'pending' | 'mismatch' | ObjectCategory;

async function prepareImagePayloads(file: File): Promise<{
  previewUrl: string;
  classifyBase64: string;
  trainCropBase64: string;
}> {
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error(`Could not decode image: ${file.name}`));
      el.src = objectUrl;
    });

    const maxDim = 512;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const cw = Math.max(1, Math.round(img.width * scale));
    const ch = Math.max(1, Math.round(img.height * scale));
    const cCanvas = document.createElement('canvas');
    cCanvas.width = cw;
    cCanvas.height = ch;
    cCanvas.getContext('2d')!.drawImage(img, 0, 0, cw, ch);
    const classifyDataUrl = cCanvas.toDataURL('image/jpeg', 0.85);
    const classifyBase64 = classifyDataUrl.split(',')[1];

    const tCanvas = document.createElement('canvas');
    tCanvas.width = 224;
    tCanvas.height = 224;
    tCanvas.getContext('2d')!.drawImage(img, 0, 0, 224, 224);
    const trainDataUrl = tCanvas.toDataURL('image/jpeg', 0.95);
    const trainCropBase64 = trainDataUrl.split(',')[1];

    return {
      previewUrl: classifyDataUrl,
      classifyBase64,
      trainCropBase64,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function fetchUrlAs224Base64(url: string): Promise<string> {
  const img = await loadHtmlImage(url);
  const c = document.createElement('canvas');
  c.width = 224;
  c.height = 224;
  c.getContext('2d')!.drawImage(img, 0, 0, 224, 224);
  return c.toDataURL('image/jpeg', 0.95).split(',')[1];
}

export const DatasetClassifier: React.FC = () => {
  const [engine, setEngine] = useState<EngineMode>('local');
  const [modelStatus, setModelStatus] = useState<{
    ready: boolean;
    loading: boolean;
    progress: string;
    error: string | null;
  }>({
    ready: false,
    loading: true,
    progress: 'Loading local MobileNetV2 & multi-category databases...',
    error: null,
  });
  const [builtinRefs, setBuiltinRefs] = useState<ReferenceSample[]>([]);
  const [showBuiltinDb, setShowBuiltinDb] = useState(true);
  const [dbFilter, setDbFilter] = useState<ObjectCategory | 'all'>('all');
  const [uploadBucketCategory, setUploadBucketCategory] = useState<ObjectCategory>('plastic');

  const [items, setItems] = useState<BatchImageItem[]>([]);
  const [autoClassify, setAutoClassify] = useState(true);
  const [includeBuiltinInZip, setIncludeBuiltinInZip] = useState(true);
  const [isRunning, setIsRunning] = useState(false);
  const [isExporting, setIsExporting] = useState(false);
  const [filter, setFilter] = useState<FilterView>('all');
  const [apiError, setApiError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const cancelRef = useRef(false);

  useEffect(() => {
    let mounted = true;
    sharedLocalClassifier
      .loadBuiltinDataset((done, total) => {
        if (mounted) {
          setModelStatus((prev) => ({
            ...prev,
            progress: `Indexing 11 built-in databases (${done}/${total})...`,
          }));
        }
      })
      .then((refs) => {
        if (!mounted) return;
        setBuiltinRefs(refs.filter((r) => r.source === 'builtin'));
        setModelStatus({
          ready: true,
          loading: false,
          progress: `Local MobileNetV2 ready (${refs.length} reference photos across ${ALL_CATEGORIES.length} databases)`,
          error: null,
        });
      })
      .catch((err) => {
        if (!mounted) return;
        setModelStatus({
          ready: false,
          loading: false,
          progress: '',
          error:
            err instanceof Error
              ? err.message
              : 'Failed to load local MobileNetV2 model.',
        });
      });
    return () => {
      mounted = false;
    };
  }, []);

  const classifyIds = async (targetItems: BatchImageItem[], activeEngine = engine) => {
    if (targetItems.length === 0) return;
    setIsRunning(true);
    setApiError(null);
    cancelRef.current = false;

    if (activeEngine === 'local') {
      await sharedLocalClassifier.ensureModel();
      for (const current of targetItems) {
        if (cancelRef.current) break;
        setItems((prev) =>
          prev.map((it) =>
            it.id === current.id ? { ...it, status: 'classifying', errorMsg: undefined } : it
          )
        );
        try {
          const img = await loadHtmlImage(current.previewUrl);
          const pred = await sharedLocalClassifier.classify(img);
          setItems((prev) =>
            prev.map((it) =>
              it.id === current.id
                ? {
                    ...it,
                    status: 'done',
                    predicted: pred.label,
                    confidence: pred.confidence,
                    itemDescription: pred.itemDescription,
                    reason: pred.reason,
                  }
                : it
            )
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'Local classification failed.';
          setItems((prev) =>
            prev.map((it) =>
              it.id === current.id ? { ...it, status: 'error', errorMsg: msg } : it
            )
          );
        }
      }
      setIsRunning(false);
      return;
    }

    const queue = [...targetItems];
    const concurrency = 4;
    const worker = async () => {
      while (queue.length > 0 && !cancelRef.current) {
        const current = queue.shift();
        if (!current) break;

        setItems((prev) =>
          prev.map((it) =>
            it.id === current.id ? { ...it, status: 'classifying', errorMsg: undefined } : it
          )
        );

        try {
          const resp = await fetch('/api/classify', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              mimeType: 'image/jpeg',
              data: current.classifyBase64,
            }),
          });
          const data = (await resp.json()) as ClassifyApiResponse & { error?: string };
          if (!resp.ok) {
            throw new Error(data.error || `HTTP ${resp.status}`);
          }

          setItems((prev) =>
            prev.map((it) =>
              it.id === current.id
                ? {
                    ...it,
                    status: 'done',
                    predicted: data.label,
                    confidence: data.confidence,
                    itemDescription: data.itemDescription,
                    reason: data.reason,
                  }
                : it
            )
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'Classification failed.';
          setApiError(msg);
          setItems((prev) =>
            prev.map((it) =>
              it.id === current.id ? { ...it, status: 'error', errorMsg: msg } : it
            )
          );
        }
      }
    };

    await Promise.all(Array.from({ length: concurrency }, () => worker()));
    setIsRunning(false);
  };

  const ingestFiles = async (fileList: FileList | File[], groundTruth: WasteClass | null) => {
    const files = Array.from(fileList).filter((f) => f.type.startsWith('image/'));
    if (files.length === 0) return;

    const prepared: BatchImageItem[] = [];
    for (const file of files) {
      try {
        const payloads = await prepareImagePayloads(file);
        const id = `${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;

        if (groundTruth !== null) {
          try {
            const imgEl = await loadHtmlImage(payloads.previewUrl);
            await sharedLocalClassifier.addUserReference(
              id,
              file.name,
              groundTruth,
              payloads.previewUrl,
              imgEl
            );
          } catch {
            // ignore embedding error
          }
        }

        prepared.push({
          id,
          fileName: file.name,
          previewUrl: payloads.previewUrl,
          classifyBase64: payloads.classifyBase64,
          trainCropBase64: payloads.trainCropBase64,
          groundTruth,
          predicted: null,
          confidence: null,
          itemDescription: null,
          reason: null,
          manualOverride: null,
          status: 'pending',
        });
      } catch {
        // skip unreadable image
      }
    }

    if (prepared.length === 0) return;
    setItems((prev) => [...prepared, ...prev]);

    if (groundTruth !== null) {
      const totalRefs = sharedLocalClassifier.getReferences().length;
      setModelStatus((prev) => ({
        ...prev,
        progress: prev.ready
          ? `Local MobileNetV2 ready (${totalRefs} reference photos across ${ALL_CATEGORIES.length} databases)`
          : prev.progress,
      }));
    }

    if (autoClassify) {
      await classifyIds(prepared);
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files?.length) {
      await ingestFiles(e.dataTransfer.files, null);
    }
  };

  const handleClassifyPending = async () => {
    const targets = items.filter((it) => it.status === 'pending' || it.status === 'error');
    await classifyIds(targets);
  };

  const handleReclassifyAll = async () => {
    await classifyIds(items);
  };

  const handleOverride = async (id: string, cls: WasteClass) => {
    const target = items.find((it) => it.id === id);
    setItems((prev) =>
      prev.map((it) => (it.id === id ? { ...it, manualOverride: cls } : it))
    );
    if (target) {
      try {
        const imgEl = await loadHtmlImage(target.previewUrl);
        await sharedLocalClassifier.addUserReference(
          id,
          target.fileName,
          cls,
          target.previewUrl,
          imgEl
        );
      } catch {
        // ignore
      }
    }
  };

  const handleRemove = (id: string) => {
    sharedLocalClassifier.removeUserReference(id);
    setItems((prev) => prev.filter((it) => it.id !== id));
  };

  const handleClearAll = () => {
    cancelRef.current = true;
    sharedLocalClassifier.clearUserReferences();
    setItems([]);
    setApiError(null);
  };

  const effectiveLabel = (it: BatchImageItem): WasteClass | null =>
    it.manualOverride ?? it.predicted ?? it.groundTruth;

  const handleExportZip = async () => {
    const userExportable = items.filter((it) => effectiveLabel(it) !== null);
    if (userExportable.length === 0 && !includeBuiltinInZip) return;
    setIsExporting(true);
    try {
      const zip = new JSZip();
      const root = zip.folder('dataset')!;
      for (const cls of ALL_CATEGORIES) {
        root.folder(cls);
      }

      if (includeBuiltinInZip) {
        for (const ref of builtinRefs) {
          try {
            const b64 = await fetchUrlAs224Base64(ref.url);
            root.folder(ref.label)!.file(`web_${ref.fileName}`, b64, { base64: true });
          } catch {
            // skip
          }
        }
      }

      userExportable.forEach((it, idx) => {
        const cls = effectiveLabel(it)!;
        const safeBase = it.fileName
          .replace(/[^a-zA-Z0-9._-]/g, '_')
          .replace(/\.[^.]+$/, '');
        root.folder(cls)!.file(`user_${idx + 1}_${safeBase}.jpg`, it.trainCropBase64, {
          base64: true,
        });
      });

      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'ecobot_dataset.zip';
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setIsExporting(false);
    }
  };

  const pendingCount = items.filter(
    (it) => it.status === 'pending' || it.status === 'classifying' || it.status === 'error'
  ).length;
  const evaluated = items.filter((it) => it.groundTruth !== null && it.predicted !== null);
  const correctCount = evaluated.filter((it) => it.groundTruth === it.predicted).length;
  const accuracyPct =
    evaluated.length > 0 ? ((correctCount / evaluated.length) * 100).toFixed(1) : null;

  const filteredItems = items.filter((it) => {
    const lbl = effectiveLabel(it);
    if (filter === 'all') return true;
    if (filter === 'pending') return it.status === 'pending' || it.status === 'error';
    if (filter === 'mismatch')
      return it.groundTruth !== null && it.predicted !== null && it.groundTruth !== it.predicted;
    return lbl === filter;
  });

  const dbCounts = Object.fromEntries(
    ALL_CATEGORIES.map((c) => [c, builtinRefs.filter((r) => r.label === c).length])
  ) as Record<ObjectCategory, number>;

  const visibleDbRefs =
    dbFilter === 'all' ? builtinRefs : builtinRefs.filter((r) => r.label === dbFilter);

  return (
    <div className="space-y-4">
      {/* Header / Engine Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/80 p-3">
        <div>
          <h2 className="font-mono text-sm font-bold text-slate-100">
            Multi-Category Databases &amp; Offline AI Classifier
          </h2>
          <p className="text-xs text-slate-400">
            Preserves your existing plastic/paper/other database and adds food, metal, clothes, human, dog, cat, gun, and knife databases — all usable offline in the camera detector and exportable as a ZIP.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 rounded-lg bg-slate-950 p-1 text-xs">
            <button
              type="button"
              onClick={() => setEngine('local')}
              className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-medium ${
                engine === 'local'
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              Local MobileNet (No Key)
            </button>
            <button
              type="button"
              onClick={() => setEngine('gemini')}
              className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-medium ${
                engine === 'gemini'
                  ? 'bg-sky-500/20 text-sky-300'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              Gemini AI (Optional Key)
            </button>
          </div>

          <label className="flex cursor-pointer items-center gap-2 rounded-lg bg-slate-950 px-3 py-1.5 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={autoClassify}
              onChange={(e) => setAutoClassify(e.target.checked)}
              className="accent-emerald-500"
            />
            Auto-classify
          </label>

          {isRunning ? (
            <button
              type="button"
              onClick={() => {
                cancelRef.current = true;
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-rose-500"
            >
              <Loader2 className="h-4 w-4 animate-spin" />
              Stop Batch
            </button>
          ) : (
            <button
              type="button"
              onClick={pendingCount > 0 ? handleClassifyPending : handleReclassifyAll}
              disabled={items.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {engine === 'local' ? (
                <Cpu className="h-4 w-4" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {pendingCount > 0 ? `Classify (${pendingCount})` : 'Re-classify All'}
            </button>
          )}

          <button
            type="button"
            onClick={handleExportZip}
            disabled={isExporting || (items.length === 0 && !includeBuiltinInZip)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Download className="h-4 w-4" />
            {isExporting ? 'Zipping...' : 'Export Dataset (.zip)'}
          </button>

          {items.length > 0 && (
            <button
              type="button"
              onClick={handleClearAll}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-sm font-medium text-slate-300 hover:bg-slate-700"
            >
              <Trash2 className="h-4 w-4" />
              Clear Uploads
            </button>
          )}
        </div>
      </div>

      {/* Model Status Banner */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs">
        <div className="flex items-center gap-2">
          {modelStatus.loading ? (
            <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
          ) : modelStatus.ready ? (
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          ) : (
            <AlertCircle className="h-4 w-4 text-rose-400" />
          )}
          <span className="font-mono text-slate-200">
            {modelStatus.error || modelStatus.progress}
          </span>
        </div>
        <div className="flex items-center gap-3">
          <label className="flex cursor-pointer items-center gap-1.5 text-slate-400">
            <input
              type="checkbox"
              checked={includeBuiltinInZip}
              onChange={(e) => setIncludeBuiltinInZip(e.target.checked)}
              className="accent-sky-500"
            />
            Include all 11 built-in databases in ZIP
          </label>
          <button
            type="button"
            onClick={() => setShowBuiltinDb((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-2.5 py-1 font-medium text-slate-200 hover:bg-slate-700"
          >
            <Database className="h-3.5 w-3.5 text-emerald-400" />
            {showBuiltinDb ? 'Hide' : 'Show'} Databases ({builtinRefs.length})
          </button>
        </div>
      </div>

      {apiError && (
        <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <div className="font-semibold">Gemini Classification Error</div>
            <div className="mt-0.5 text-rose-200/90">
              {apiError} — Switch to <span className="font-semibold">Local MobileNet (No Key)</span> above to classify offline without an API key.
            </div>
          </div>
        </div>
      )}

      {/* Built-in 11-Category Database Browser */}
      {showBuiltinDb && builtinRefs.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-3">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-xs font-semibold text-slate-100">
              Built-in Multi-Category Image Databases ({ALL_CATEGORIES.length} classes, {builtinRefs.length} photos)
            </span>
            <div className="flex flex-wrap items-center gap-1">
              <button
                type="button"
                onClick={() => setDbFilter('all')}
                className={`rounded-md px-2 py-1 font-mono text-[11px] ${
                  dbFilter === 'all'
                    ? 'bg-emerald-600 text-white'
                    : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                all ({builtinRefs.length})
              </button>
              {ALL_CATEGORIES.map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setDbFilter(k)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2 py-1 font-mono text-[11px] capitalize ${
                    dbFilter === k
                      ? 'bg-slate-700 text-white ring-1 ring-slate-500'
                      : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <span
                    className="inline-block h-2 w-2 rounded-xs"
                    style={{ backgroundColor: CATEGORY_COLORS[k] }}
                  />
                  {k} ({dbCounts[k]})
                </button>
              ))}
            </div>
          </div>

          <div className="grid max-h-64 grid-cols-4 gap-2 overflow-y-auto pr-1 sm:grid-cols-6 md:grid-cols-9 lg:grid-cols-12">
            {visibleDbRefs.map((ref) => (
              <div
                key={ref.id}
                className="relative aspect-square overflow-hidden rounded-lg border border-slate-800 bg-black"
                title={`${ref.label}: ${ref.fileName}`}
              >
                <img
                  src={ref.url}
                  alt={ref.fileName}
                  className="h-full w-full object-cover"
                  loading="lazy"
                />
                <span
                  className="absolute bottom-1 left-1 rounded px-1 py-0.5 font-mono text-[9px] font-bold uppercase text-slate-950"
                  style={{ backgroundColor: CATEGORY_COLORS[ref.label] }}
                >
                  {ref.label}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Mass Upload Dropzone + Custom Target Database Bucket */}
      <div className="grid gap-3 lg:grid-cols-12">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition lg:col-span-6 ${
            dragActive
              ? 'border-emerald-400 bg-emerald-500/10'
              : 'border-slate-700 bg-slate-900/50 hover:border-slate-600'
          }`}
        >
          <Upload className="mb-2 h-7 w-7 text-emerald-400" />
          <div className="text-sm font-semibold text-slate-100">
            Drop Mixed Photos Here (Auto-Classify Across All 11 Databases)
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Select dozens or hundreds of photos — classified offline with MobileNetV2 across plastic, paper, food, metal, clothes, human, dog, cat, gun, knife &amp; other.
          </p>
          <label className="mt-3 inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500">
            <Upload className="h-3.5 w-3.5" />
            Select Mixed Pictures
            <input
              type="file"
              accept="image/*"
              multiple
              onChange={(e) => {
                if (e.target.files) void ingestFiles(e.target.files, null);
                e.target.value = '';
              }}
              className="hidden"
            />
          </label>
        </div>

        {/* Add Mass Labeled Photos to Any Database */}
        <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900 p-4 lg:col-span-6">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <FolderPlus className="h-4 w-4 text-emerald-400" />
              Mass Upload Into a Specific Database
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Pick any category below and mass-upload photos to teach the local MobileNet classifier immediately (and test accuracy).
            </p>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {ALL_CATEGORIES.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setUploadBucketCategory(cat)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-mono text-xs capitalize transition ${
                    uploadBucketCategory === cat
                      ? 'bg-slate-700 text-white ring-1 ring-emerald-400'
                      : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <span
                    className="inline-block h-2.5 w-2.5 rounded-xs"
                    style={{ backgroundColor: CATEGORY_COLORS[cat] }}
                  />
                  {cat}
                </button>
              ))}
            </div>
          </div>

          <label className="mt-4 inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-slate-800 px-4 py-2.5 text-xs font-semibold text-slate-100 ring-1 ring-slate-700 hover:bg-slate-700">
            <FolderPlus className="h-4 w-4 text-emerald-400" />
            Upload Photos to &quot;{uploadBucketCategory}&quot; Database
            <input
              type="file"
              accept="image/*"
              multiple
              onChange={(e) => {
                if (e.target.files) void ingestFiles(e.target.files, uploadBucketCategory);
                e.target.value = '';
              }}
              className="hidden"
            />
          </label>
        </div>
      </div>

      {/* Uploaded Summary */}
      {items.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900 p-3 text-xs">
          <div className="font-mono text-slate-200">
            Uploaded: <span className="font-bold">{items.length}</span>
            {accuracyPct !== null && (
              <span className="ml-3 text-emerald-400">
                Accuracy on labeled batch: {accuracyPct}% ({correctCount}/{evaluated.length})
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-1">
            {(['all', 'pending', 'mismatch'] as const).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setFilter(k)}
                className={`rounded-md px-2.5 py-1 font-mono text-xs capitalize ${
                  filter === k
                    ? 'bg-emerald-600 text-white'
                    : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {k}
              </button>
            ))}
            {ALL_CATEGORIES.filter((c) => items.some((i) => effectiveLabel(i) === c)).map(
              (c) => (
                <button
                  key={c}
                  type="button"
                  onClick={() => setFilter(c)}
                  className={`rounded-md px-2.5 py-1 font-mono text-xs capitalize ${
                    filter === c
                      ? 'bg-emerald-600 text-white'
                      : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {c}
                </button>
              )
            )}
          </div>
        </div>
      )}

      {/* Uploaded Image Grid */}
      {filteredItems.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
          {filteredItems.map((it) => {
            const active = effectiveLabel(it);
            const isMismatch =
              it.groundTruth !== null &&
              it.predicted !== null &&
              it.groundTruth !== it.predicted;

            return (
              <div
                key={it.id}
                className={`flex flex-col overflow-hidden rounded-xl border bg-slate-900 ${
                  isMismatch ? 'border-rose-500/60' : 'border-slate-800'
                }`}
              >
                <div className="relative aspect-square bg-black">
                  <img
                    src={it.previewUrl}
                    alt={it.fileName}
                    className="h-full w-full object-cover"
                  />
                  <button
                    type="button"
                    onClick={() => handleRemove(it.id)}
                    className="absolute right-2 top-2 rounded-md bg-slate-950/80 p-1 text-slate-400 hover:text-rose-400"
                    title="Remove photo"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                  {it.groundTruth && (
                    <span className="absolute left-2 top-2 rounded bg-slate-950/80 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                      actual: {it.groundTruth}
                    </span>
                  )}
                </div>

                <div className="flex flex-1 flex-col justify-between space-y-2 p-3">
                  <div>
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate font-mono text-xs text-slate-300">
                        {it.fileName}
                      </span>
                      {it.status === 'classifying' && (
                        <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-emerald-400" />
                      )}
                      {it.status === 'done' && (
                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      )}
                    </div>

                    {it.status === 'done' && active && (
                      <div className="mt-1.5 space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span
                            className="rounded px-1.5 py-0.5 font-mono font-bold uppercase text-slate-950"
                            style={{ backgroundColor: CATEGORY_COLORS[active] }}
                          >
                            {active}
                            {it.manualOverride ? ' (edited)' : ''}
                          </span>
                          <span className="font-mono text-slate-400">
                            {((it.confidence ?? 0) * 100).toFixed(0)}%
                          </span>
                        </div>
                        {it.itemDescription && (
                          <div className="text-xs font-medium text-slate-200">
                            {it.itemDescription}
                          </div>
                        )}
                        {it.reason && (
                          <div className="text-[11px] leading-snug text-slate-400">
                            {it.reason}
                          </div>
                        )}
                      </div>
                    )}

                    {it.status === 'error' && (
                      <div className="mt-1 text-[11px] text-rose-400">
                        {it.errorMsg || 'Classification failed'}
                      </div>
                    )}
                  </div>

                  {/* Category Override Selector */}
                  <div className="pt-1">
                    <select
                      value={active ?? 'none'}
                      onChange={(e) =>
                        void handleOverride(it.id, e.target.value as ObjectCategory)
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200"
                    >
                      {ALL_CATEGORIES.map((c) => (
                        <option key={c} value={c}>
                          Label: {c}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
