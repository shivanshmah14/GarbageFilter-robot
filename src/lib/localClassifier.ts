import * as tf from '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';
import * as cocoSsd from '@tensorflow-models/coco-ssd';

export const ALL_CATEGORIES = [
  'plastic',
  'paper',
  'food',
  'metal',
  'clothes',
  'electronics',
  'human',
  'dog',
  'cat',
  'gun',
  'knife',
  'none',
] as const;

export type ObjectCategory = (typeof ALL_CATEGORIES)[number];
export type LocalWasteClass = ObjectCategory;

export const CATEGORY_COLORS: Record<ObjectCategory, string> = {
  plastic: '#facc15', // yellow
  paper: '#3b82f6', // blue
  food: '#f97316', // orange
  metal: '#06b6d4', // cyan
  clothes: '#a855f7', // purple
  electronics: '#14b8a6', // teal
  human: '#22c55e', // emerald green
  dog: '#d97706', // warm amber
  cat: '#ec4899', // pink
  gun: '#ef4444', // red
  knife: '#f43f5e', // rose
  none: '#94a3b8', // slate
};

export const CATEGORY_SUBITEMS: Record<ObjectCategory, string[]> = {
  plastic: [
    'plastic bottle',
    'pen',
    'stapler',
    'glue stick',
    'bottle cap',
    'plastic bag',
    'plastic cup',
    'plastic container',
    'toothbrush',
  ],
  paper: [
    'cardboard',
    'newspaper',
    'paper bag',
    'paper cup',
    'notebook',
    'envelope',
    'sticky note',
    'paper ball',
  ],
  food: ['apple', 'banana', 'orange', 'bread', 'pizza', 'tomato'],
  metal: ['cutlery', 'keys', 'coins', 'scissors', 'bolts & nuts'],
  clothes: ['jeans', 't-shirt', 'jacket', 'shoes', 'hat'],
  electronics: [
    'charger',
    'phone',
    'tablet',
    'laptop',
    'watch',
    'fridge',
    'microwave',
    'washing machine',
  ],
  human: ['person'],
  dog: ['dog'],
  cat: ['cat'],
  gun: ['handgun'],
  knife: ['kitchen knife', 'pocket knife'],
  none: ['soda can', 'glass bottle', 'ceramic mug'],
};

export interface SubLabelGuess {
  subLabel: string;
  confidence: number;
  matchUrl?: string;
  matchFileName?: string;
}

export interface ReferenceSample {
  id: string;
  fileName: string;
  label: ObjectCategory;
  subLabel: string;
  url: string;
  source: 'builtin' | 'user';
  embedding?: Float32Array;
}

export interface LocalPrediction {
  label: ObjectCategory;
  subLabel: string;
  subConfidence: number;
  subGuesses: SubLabelGuess[];
  confidence: number;
  itemDescription: string;
  reason: string;
  usedTrainedModel: boolean;
  nearestMatches: Array<{
    fileName: string;
    label: ObjectCategory;
    subLabel: string;
    similarity: number;
    url: string;
  }>;
}

export interface DetectedBoxObject {
  bbox: [number, number, number, number]; // x, y, w, h
  label: ObjectCategory;
  subLabel: string;
  subConfidence: number;
  subGuesses: SubLabelGuess[];
  rawCocoClass: string;
  confidence: number;
  similarity: number;
  color: string;
  fromGrid?: boolean;
}

export interface TrainingProgress {
  pass: number;
  totalPasses: number;
  epoch: number;
  totalEpochs: number;
  loss: number;
  accuracy: number;
  message: string;
}

export interface TrainingStats {
  trainedAt: string;
  totalSamples: number;
  builtinCount: number;
  userCount: number;
  recursiveDepth: number;
  passes: number;
  epochsPerPass: number;
  finalLoss: number;
  overallAccuracy: number;
  perClassAccuracy: Record<ObjectCategory, { correct: number; total: number }>;
}

interface StoredUserSample {
  id: string;
  fileName: string;
  label: ObjectCategory;
  subLabel?: string;
  url: string;
  embedding: number[];
}

const USER_IDB_NAME = 'ecobot_user_database_v1';
const USER_IDB_STORE = 'samples';
const MODEL_IDB_URL = 'indexeddb://ecobot-recursive-model-v3';
const MODEL_META_KEY = 'ecobot_recursive_model_meta_v3';

function openUserDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(USER_IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(USER_IDB_STORE)) {
        db.createObjectStore(USER_IDB_STORE, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

async function idbGetAllUserSamples(): Promise<StoredUserSample[]> {
  try {
    const db = await openUserDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(USER_IDB_STORE, 'readonly');
      const store = tx.objectStore(USER_IDB_STORE);
      const req = store.getAll();
      req.onsuccess = () => resolve((req.result as StoredUserSample[]) || []);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

async function idbPutUserSample(sample: StoredUserSample): Promise<void> {
  try {
    const db = await openUserDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(USER_IDB_STORE, 'readwrite');
      tx.objectStore(USER_IDB_STORE).put(sample);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // ignore storage quota errors
  }
}

async function idbDeleteUserSample(id: string): Promise<void> {
  try {
    const db = await openUserDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(USER_IDB_STORE, 'readwrite');
      tx.objectStore(USER_IDB_STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // ignore
  }
}

async function idbClearUserSamples(): Promise<void> {
  try {
    const db = await openUserDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(USER_IDB_STORE, 'readwrite');
      tx.objectStore(USER_IDB_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // ignore
  }
}

function l2Normalize(vec: Float32Array): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq) || 1;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] / norm;
  }
  return out;
}

function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  const len = Math.min(a.length, b.length);
  let dot = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
  }
  return dot;
}

function boxIoU(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const ax1 = a[0];
  const ay1 = a[1];
  const ax2 = a[0] + a[2];
  const ay2 = a[1] + a[3];
  const bx1 = b[0];
  const by1 = b[1];
  const bx2 = b[0] + b[2];
  const by2 = b[1] + b[3];

  const ix1 = Math.max(ax1, bx1);
  const iy1 = Math.max(ay1, by1);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}

function hasVisualDetail(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number
): boolean {
  const data = ctx.getImageData(0, 0, w, h).data;
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let i = 0; i < data.length; i += 32) {
    const luma = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    sum += luma;
    sumSq += luma * luma;
    count++;
  }
  if (count === 0) return false;
  const mean = sum / count;
  const variance = sumSq / count - mean * mean;
  return variance > 140;
}

export function loadHtmlImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

export class LocalMobileNetClassifier {
  private model: mobilenet.MobileNet | null = null;
  private cocoModel: cocoSsd.ObjectDetection | null = null;
  private recursiveHead: tf.LayersModel | null = null;
  private loadingPromise: Promise<mobilenet.MobileNet> | null = null;
  private cocoLoadingPromise: Promise<cocoSsd.ObjectDetection> | null = null;
  private datasetPromise: Promise<ReferenceSample[]> | null = null;
  private trainingPromise: Promise<TrainingStats> | null = null;
  private references: ReferenceSample[] = [];
  private builtinLoaded = false;
  private embeddingDim = 1280;
  private trainingStats: TrainingStats | null = null;
  private needsRetrain = false;

  async ensureModel(): Promise<mobilenet.MobileNet> {
    if (this.model) return this.model;
    if (!this.loadingPromise) {
      this.loadingPromise = mobilenet.load({ version: 2, alpha: 1.0 }).then((m) => {
        this.model = m;
        return m;
      });
    }
    return this.loadingPromise;
  }

  async ensureCocoModel(): Promise<cocoSsd.ObjectDetection> {
    if (this.cocoModel) return this.cocoModel;
    if (!this.cocoLoadingPromise) {
      this.cocoLoadingPromise = cocoSsd
        .load({ base: 'lite_mobilenet_v2' })
        .then((m) => {
          this.cocoModel = m;
          return m;
        });
    }
    return this.cocoLoadingPromise;
  }

  async embedImage(
    input: HTMLImageElement | HTMLCanvasElement | ImageData | ImageBitmap
  ): Promise<Float32Array> {
    const model = await this.ensureModel();
    const tensor = model.infer(input as HTMLImageElement, true);
    const raw = (await tensor.data()) as Float32Array;
    tensor.dispose();
    const norm = l2Normalize(new Float32Array(raw));
    if (norm.length > 0) {
      this.embeddingDim = norm.length;
    }
    return norm;
  }

  async loadBuiltinDataset(
    onProgress?: (done: number, total: number) => void
  ): Promise<ReferenceSample[]> {
    if (this.builtinLoaded && this.references.some((r) => r.source === 'builtin')) {
      return this.references;
    }
    if (this.datasetPromise) {
      return this.datasetPromise;
    }

    this.datasetPromise = (async () => {
      const resp = await fetch('/dataset/manifest.json');
      if (!resp.ok) {
        throw new Error('Built-in dataset manifest not found.');
      }
      const manifest = (await resp.json()) as Array<{
        id: string;
        fileName: string;
        label: ObjectCategory;
        subLabel?: string;
        url: string;
      }>;

      await this.ensureModel();
      const loaded: ReferenceSample[] = [];
      let done = 0;

      for (const entry of manifest) {
        try {
          const img = await loadHtmlImage(entry.url);
          const embedding = await this.embedImage(img);
          loaded.push({
            id: entry.id,
            fileName: entry.fileName,
            label: entry.label,
            subLabel: entry.subLabel || entry.label,
            url: entry.url,
            source: 'builtin',
            embedding,
          });
        } catch {
          // skip broken entry
        }
        done++;
        onProgress?.(done, manifest.length);
      }

      const storedUser = await idbGetAllUserSamples();
      const restoredUser: ReferenceSample[] = storedUser.map((u) => ({
        id: u.id,
        fileName: u.fileName,
        label: u.label,
        subLabel: u.subLabel || u.label,
        url: u.url,
        source: 'user',
        embedding: l2Normalize(new Float32Array(u.embedding)),
      }));

      const inMemUser = this.references.filter((r) => r.source === 'user');
      const mergedUserMap = new Map<string, ReferenceSample>();
      for (const s of restoredUser) mergedUserMap.set(s.id, s);
      for (const s of inMemUser) mergedUserMap.set(s.id, s);

      this.references = [...loaded, ...Array.from(mergedUserMap.values())];
      this.builtinLoaded = true;

      await this.tryRestoreTrainedHead();
      return this.references;
    })();

    return this.datasetPromise;
  }

  private async tryRestoreTrainedHead(): Promise<boolean> {
    try {
      const metaRaw = localStorage.getItem(MODEL_META_KEY);
      if (!metaRaw) return false;
      const meta = JSON.parse(metaRaw) as TrainingStats;
      if (meta.totalSamples !== this.references.length) {
        this.needsRetrain = true;
        return false;
      }
      const loaded = await tf.loadLayersModel(MODEL_IDB_URL);
      loaded.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy'],
      });
      this.recursiveHead = loaded;
      this.trainingStats = meta;
      this.needsRetrain = false;
      return true;
    } catch {
      return false;
    }
  }

  async addUserReference(
    id: string,
    fileName: string,
    label: ObjectCategory,
    url: string,
    input: HTMLImageElement | HTMLCanvasElement | ImageBitmap,
    subLabel?: string,
    precomputedEmbedding?: Float32Array
  ): Promise<void> {
    const embedding = precomputedEmbedding ?? (await this.embedImage(input));
    const resolvedSub = subLabel?.trim() || label;
    const existingIdx = this.references.findIndex((r) => r.id === id);
    const sample: ReferenceSample = {
      id,
      fileName,
      label,
      subLabel: resolvedSub,
      url,
      source: 'user',
      embedding,
    };
    if (existingIdx >= 0) {
      this.references[existingIdx] = sample;
    } else {
      this.references.push(sample);
    }
    this.needsRetrain = true;
    await idbPutUserSample({
      id,
      fileName,
      label,
      subLabel: resolvedSub,
      url,
      embedding: Array.from(embedding),
    });
  }

  removeUserReference(id: string) {
    this.references = this.references.filter((r) => r.id !== id);
    this.needsRetrain = true;
    void idbDeleteUserSample(id);
  }

  clearUserReferences() {
    this.references = this.references.filter((r) => r.source === 'builtin');
    this.needsRetrain = true;
    void idbClearUserSamples();
  }

  getReferences(): ReferenceSample[] {
    return this.references;
  }

  getTrainingStats(): TrainingStats | null {
    return this.trainingStats;
  }

  isTrained(): boolean {
    return this.recursiveHead !== null;
  }

  hasPendingRetrain(): boolean {
    return this.needsRetrain || this.recursiveHead === null;
  }

  private buildRecursiveNetwork(inputDim: number, numClasses: number): tf.LayersModel {
    const recursiveDepth = 3;
    const hiddenUnits = 192;

    const inp = tf.input({ shape: [inputDim] });
    const proj = tf.layers
      .dense({ units: hiddenUnits, activation: 'relu', name: 'feature_proj' })
      .apply(inp) as tf.SymbolicTensor;
    let h = tf.layers.dropout({ rate: 0.2 }).apply(proj) as tf.SymbolicTensor;

    const recursiveBlock = tf.layers.dense({
      units: hiddenUnits,
      activation: 'relu',
      name: 'recursive_refinement',
    });
    const recursiveGate = tf.layers.dense({
      units: hiddenUnits,
      activation: 'sigmoid',
      name: 'recursive_gate',
    });

    for (let step = 0; step < recursiveDepth; step++) {
      const update = recursiveBlock.apply(h) as tf.SymbolicTensor;
      const gate = recursiveGate.apply(h) as tf.SymbolicTensor;
      const gated = tf.layers.multiply().apply([gate, update]) as tf.SymbolicTensor;
      h = tf.layers.add().apply([h, gated]) as tf.SymbolicTensor;
    }

    const outDropout = tf.layers.dropout({ rate: 0.25 }).apply(h) as tf.SymbolicTensor;
    const logits = tf.layers
      .dense({ units: numClasses, activation: 'softmax', name: 'class_logits' })
      .apply(outDropout) as tf.SymbolicTensor;

    const model = tf.model({ inputs: inp, outputs: logits });
    model.compile({
      optimizer: tf.train.adam(0.0012),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });
    return model;
  }

  async trainRecursiveModel(
    onProgress?: (p: TrainingProgress) => void
  ): Promise<TrainingStats> {
    if (this.trainingPromise) {
      return this.trainingPromise;
    }

    this.trainingPromise = (async () => {
      if (this.references.length === 0) {
        await this.loadBuiltinDataset();
      }

      const validSamples = this.references.filter(
        (r): r is ReferenceSample & { embedding: Float32Array } =>
          r.embedding !== undefined
      );
      if (validSamples.length === 0) {
        throw new Error('No database samples available to train.');
      }

      const dim = validSamples[0].embedding.length;
      this.embeddingDim = dim;
      const numClasses = ALL_CATEGORIES.length;

      if (this.recursiveHead) {
        this.recursiveHead.dispose();
        this.recursiveHead = null;
      }

      const model = this.buildRecursiveNetwork(dim, numClasses);
      const totalPasses = 3;
      const epochsPerPass = 12;
      let latestLoss = 0;
      let latestAcc = 0;

      const byClass = new Map<
        ObjectCategory,
        Array<ReferenceSample & { embedding: Float32Array }>
      >();
      for (const c of ALL_CATEGORIES) byClass.set(c, []);
      for (const s of validSamples) byClass.get(s.label)!.push(s);

      const maxPerClass = Math.max(
        28,
        ...ALL_CATEGORIES.map((c) => byClass.get(c)!.length)
      );

      const hardBoost = new Map<string, number>();
      for (const s of validSamples) hardBoost.set(s.id, 1);

      const buildAugmentedTensors = () => {
        const xsRows: Float32Array[] = [];
        const ysIndices: number[] = [];

        for (let cIdx = 0; cIdx < numClasses; cIdx++) {
          const cat = ALL_CATEGORIES[cIdx];
          const pool = byClass.get(cat)!;
          if (pool.length === 0) continue;

          for (const s of pool) {
            const repeats = hardBoost.get(s.id) ?? 1;
            for (let r = 0; r < repeats; r++) {
              xsRows.push(s.embedding);
              ysIndices.push(cIdx);
            }
          }

          const needed = Math.max(0, maxPerClass - pool.length);
          for (let n = 0; n < needed; n++) {
            const a = pool[n % pool.length];
            const b = pool[(n + 1) % pool.length];
            const mix = new Float32Array(dim);
            const alpha = 0.72 + Math.random() * 0.25;
            for (let j = 0; j < dim; j++) {
              const jitter = (Math.random() - 0.5) * 0.035;
              mix[j] = alpha * a.embedding[j] + (1 - alpha) * b.embedding[j] + jitter;
            }
            xsRows.push(l2Normalize(mix));
            ysIndices.push(cIdx);
          }
        }

        const order = Array.from({ length: xsRows.length }, (_, i) => i);
        for (let i = order.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [order[i], order[j]] = [order[j], order[i]];
        }

        const flatX = new Float32Array(order.length * dim);
        const flatY = new Float32Array(order.length * numClasses);
        for (let i = 0; i < order.length; i++) {
          const idx = order[i];
          flatX.set(xsRows[idx], i * dim);
          flatY[i * numClasses + ysIndices[idx]] = 1;
        }

        return {
          xs: tf.tensor2d(flatX, [order.length, dim]),
          ys: tf.tensor2d(flatY, [order.length, numClasses]),
        };
      };

      for (let pass = 1; pass <= totalPasses; pass++) {
        if (pass === 3) {
          model.compile({
            optimizer: tf.train.adam(0.00045),
            loss: 'categoricalCrossentropy',
            metrics: ['accuracy'],
          });
        }

        const { xs, ys } = buildAugmentedTensors();
        await model.fit(xs, ys, {
          epochs: epochsPerPass,
          batchSize: Math.min(32, xs.shape[0]),
          shuffle: true,
          callbacks: {
            onEpochEnd: async (epoch, logs) => {
              latestLoss = Number(logs?.loss ?? 0);
              latestAcc = Number(logs?.acc ?? logs?.accuracy ?? 0);
              onProgress?.({
                pass,
                totalPasses,
                epoch: epoch + 1,
                totalEpochs: epochsPerPass,
                loss: latestLoss,
                accuracy: latestAcc,
                message: `Recursive Pass ${pass}/${totalPasses} • Epoch ${
                  epoch + 1
                }/${epochsPerPass} • Loss ${latestLoss.toFixed(3)} • Acc ${(
                  latestAcc * 100
                ).toFixed(1)}%`,
              });
              await tf.nextFrame();
            },
          },
        });
        xs.dispose();
        ys.dispose();

        if (pass < totalPasses) {
          const refMat = tf.tensor2d(
            (() => {
              const buf = new Float32Array(validSamples.length * dim);
              validSamples.forEach((s, i) => buf.set(s.embedding, i * dim));
              return buf;
            })(),
            [validSamples.length, dim]
          );
          const predTensor = model.predict(refMat) as tf.Tensor2D;
          const probs = await predTensor.data();
          refMat.dispose();
          predTensor.dispose();

          for (let i = 0; i < validSamples.length; i++) {
            const s = validSamples[i];
            const trueIdx = ALL_CATEGORIES.indexOf(s.label);
            let bestIdx = 0;
            let bestProb = -1;
            for (let c = 0; c < numClasses; c++) {
              const p = probs[i * numClasses + c];
              if (p > bestProb) {
                bestProb = p;
                bestIdx = c;
              }
            }
            const trueProb = probs[i * numClasses + trueIdx];
            if (bestIdx !== trueIdx || trueProb < 0.78) {
              hardBoost.set(s.id, Math.min(4, (hardBoost.get(s.id) ?? 1) + 2));
            }
          }
        }
      }

      const evalBuf = new Float32Array(validSamples.length * dim);
      validSamples.forEach((s, i) => evalBuf.set(s.embedding, i * dim));
      const evalX = tf.tensor2d(evalBuf, [validSamples.length, dim]);
      const evalPred = model.predict(evalX) as tf.Tensor2D;
      const evalProbs = await evalPred.data();
      evalX.dispose();
      evalPred.dispose();

      const perClassAccuracy = Object.fromEntries(
        ALL_CATEGORIES.map((c) => [c, { correct: 0, total: 0 }])
      ) as Record<ObjectCategory, { correct: number; total: number }>;

      let correctTotal = 0;
      for (let i = 0; i < validSamples.length; i++) {
        const trueLabel = validSamples[i].label;
        perClassAccuracy[trueLabel].total++;
        let bestIdx = 0;
        let bestProb = -1;
        for (let c = 0; c < numClasses; c++) {
          const p = evalProbs[i * numClasses + c];
          if (p > bestProb) {
            bestProb = p;
            bestIdx = c;
          }
        }
        if (ALL_CATEGORIES[bestIdx] === trueLabel) {
          correctTotal++;
          perClassAccuracy[trueLabel].correct++;
        }
      }

      this.recursiveHead = model;
      this.needsRetrain = false;

      const stats: TrainingStats = {
        trainedAt: new Date().toLocaleTimeString(),
        totalSamples: validSamples.length,
        builtinCount: validSamples.filter((s) => s.source === 'builtin').length,
        userCount: validSamples.filter((s) => s.source === 'user').length,
        recursiveDepth: 3,
        passes: totalPasses,
        epochsPerPass,
        finalLoss: latestLoss,
        overallAccuracy: validSamples.length > 0 ? correctTotal / validSamples.length : 0,
        perClassAccuracy,
      };
      this.trainingStats = stats;

      try {
        await model.save(MODEL_IDB_URL);
        localStorage.setItem(MODEL_META_KEY, JSON.stringify(stats));
      } catch {
        // ignore persistence failures
      }

      return stats;
    })();

    try {
      return await this.trainingPromise;
    } finally {
      this.trainingPromise = null;
    }
  }

  async ensureTrained(
    onProgress?: (p: TrainingProgress) => void
  ): Promise<TrainingStats | null> {
    if (this.references.length === 0) {
      await this.loadBuiltinDataset();
    }
    if (this.recursiveHead && !this.needsRetrain) {
      return this.trainingStats;
    }
    return this.trainRecursiveModel(onProgress);
  }

  /**
   * Level 2 Hierarchical Classifier:
   * Given a predicted parent category (e.g. "plastic", "paper", "food"),
   * ranks specific everyday sub-items (e.g. "stapler", "pen", "glue stick", "bottle cap")
   * fairly using top-match + mean top-2 similarity per sub-item in that category.
   */
  private scoreSubLabelWithinCategory(
    queryEmbedding: Float32Array,
    parentLabel: ObjectCategory
  ): { subLabel: string; subConfidence: number; subGuesses: SubLabelGuess[] } {
    const inCategory = this.references.filter(
      (r) => r.label === parentLabel && r.embedding !== undefined
    );
    if (inCategory.length === 0) {
      return {
        subLabel: parentLabel,
        subConfidence: 1,
        subGuesses: [{ subLabel: parentLabel, confidence: 1 }],
      };
    }

    const bySub = new Map<
      string,
      Array<{ sim: number; url: string; fileName: string; source: 'builtin' | 'user' }>
    >();

    for (const sample of inCategory) {
      const sub = sample.subLabel || parentLabel;
      const sim = cosineSimilarity(queryEmbedding, sample.embedding!);
      const list = bySub.get(sub) || [];
      list.push({
        sim,
        url: sample.url,
        fileName: sample.fileName,
        source: sample.source,
      });
      bySub.set(sub, list);
    }

    const rawScores: Array<{
      subLabel: string;
      logit: number;
      matchUrl: string;
      matchFileName: string;
    }> = [];

    for (const [subLabel, matches] of bySub.entries()) {
      matches.sort((a, b) => b.sim - a.sim);
      const top1 = matches[0];
      const top2 = matches[1] ?? top1;
      const blendedSim = 0.65 * top1.sim + 0.35 * top2.sim;
      rawScores.push({
        subLabel,
        logit: blendedSim * 14,
        matchUrl: top1.url,
        matchFileName: top1.fileName,
      });
    }

    const maxLogit = Math.max(...rawScores.map((s) => s.logit));
    const exps = rawScores.map((s) => Math.exp(s.logit - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0) || 1;

    const guesses: SubLabelGuess[] = rawScores
      .map((s, idx) => ({
        subLabel: s.subLabel,
        confidence: exps[idx] / sumExp,
        matchUrl: s.matchUrl,
        matchFileName: s.matchFileName,
      }))
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, 4);

    return {
      subLabel: guesses[0]?.subLabel ?? parentLabel,
      subConfidence: guesses[0]?.confidence ?? 1,
      subGuesses: guesses,
    };
  }

  private scoreNearestNeighbors(queryEmbedding: Float32Array) {
    const scored = this.references
      .filter((r) => r.embedding !== undefined)
      .map((r) => ({
        fileName: r.fileName,
        label: r.label,
        subLabel: r.subLabel || r.label,
        similarity: cosineSimilarity(queryEmbedding, r.embedding!),
        source: r.source,
        url: r.url,
      }))
      .sort((a, b) => b.similarity - a.similarity);

    const k = Math.min(7, scored.length);
    const topK = scored.slice(0, k);

    const classScores = Object.fromEntries(
      ALL_CATEGORIES.map((c) => [c, 0])
    ) as Record<ObjectCategory, number>;

    for (const m of topK) {
      const weight = Math.exp(m.similarity * 12) * (m.source === 'user' ? 1.25 : 1.0);
      classScores[m.label] += weight;
    }

    let totalScore = 0;
    for (const c of ALL_CATEGORIES) totalScore += classScores[c];
    totalScore = totalScore || 1;

    let bestLabel: ObjectCategory = 'none';
    let bestProb = -1;
    for (const c of ALL_CATEGORIES) {
      const p = classScores[c] / totalScore;
      if (p > bestProb) {
        bestProb = p;
        bestLabel = c;
      }
    }

    const bestSimByClass = Object.fromEntries(
      ALL_CATEGORIES.map((c) => [c, 0])
    ) as Record<ObjectCategory, number>;
    for (const s of scored) {
      if (s.similarity > bestSimByClass[s.label]) {
        bestSimByClass[s.label] = s.similarity;
      }
    }

    return { bestLabel, bestProb, topK, bestSimByClass };
  }

  private async scoreWithRecursiveModel(queryEmbedding: Float32Array): Promise<{
    label: ObjectCategory;
    subLabel: string;
    subConfidence: number;
    subGuesses: SubLabelGuess[];
    confidence: number;
    probs: Float32Array;
    similarityToPred: number;
    topK: Array<{
      fileName: string;
      label: ObjectCategory;
      subLabel: string;
      similarity: number;
      url: string;
    }>;
    usedTrainedModel: boolean;
  }> {
    const knn = this.scoreNearestNeighbors(queryEmbedding);

    let label: ObjectCategory = knn.bestLabel;
    let confidence = knn.bestProb;
    let probs = new Float32Array(ALL_CATEGORIES.length);
    let usedTrainedModel = false;

    if (this.recursiveHead && queryEmbedding.length === this.embeddingDim) {
      const predTensor = tf.tidy(() => {
        const input = tf.tensor2d(queryEmbedding, [1, this.embeddingDim]);
        return this.recursiveHead!.predict(input) as tf.Tensor2D;
      });
      probs = new Float32Array(await predTensor.data());
      predTensor.dispose();

      let bestIdx = 0;
      let bestProb = -1;
      for (let i = 0; i < ALL_CATEGORIES.length; i++) {
        if (probs[i] > bestProb) {
          bestProb = probs[i];
          bestIdx = i;
        }
      }

      label = ALL_CATEGORIES[bestIdx];
      confidence = Math.max(0, Math.min(1, bestProb));
      usedTrainedModel = true;
    }

    const sub = this.scoreSubLabelWithinCategory(queryEmbedding, label);

    return {
      label,
      subLabel: sub.subLabel,
      subConfidence: sub.subConfidence,
      subGuesses: sub.subGuesses,
      confidence,
      probs,
      similarityToPred: knn.bestSimByClass[label] ?? 0,
      topK: knn.topK,
      usedTrainedModel,
    };
  }

  async classify(
    input: HTMLImageElement | HTMLCanvasElement | ImageData | ImageBitmap
  ): Promise<LocalPrediction> {
    await this.ensureTrained();

    const queryEmbedding = await this.embedImage(input);
    const result = await this.scoreWithRecursiveModel(queryEmbedding);
    const topMatch = result.topK[0];

    const reason = result.usedTrainedModel
      ? `Recursive Model (${this.references.length} DB photos) → ${result.label.toUpperCase()} (${result.subLabel}, ${(
          result.subConfidence * 100
        ).toFixed(0)}%) • Closest: "${topMatch?.fileName ?? 'db'}".`
      : `Closest match: "${topMatch?.fileName ?? 'db'}" (${result.subLabel}).`;

    return {
      label: result.label,
      subLabel: result.subLabel,
      subConfidence: result.subConfidence,
      subGuesses: result.subGuesses,
      confidence: result.confidence,
      itemDescription: `${result.subLabel.toUpperCase()} (${result.label})`,
      reason,
      usedTrainedModel: result.usedTrainedModel,
      nearestMatches: result.topK.slice(0, 3).map(({ fileName, label, subLabel, similarity, url }) => ({
        fileName,
        label,
        subLabel,
        similarity,
        url,
      })),
    };
  }

  async detectObjectsInFrame(
    canvas: HTMLCanvasElement,
    cropScratchCanvas: HTMLCanvasElement,
    options?: { deepScan?: boolean }
  ): Promise<DetectedBoxObject[]> {
    const deepScan = options?.deepScan ?? false;
    const [coco] = await Promise.all([
      this.ensureCocoModel(),
      this.ensureTrained(),
    ]);

    cropScratchCanvas.width = 224;
    cropScratchCanvas.height = 224;
    const cropCtx = cropScratchCanvas.getContext('2d', { willReadFrequently: true });
    if (!cropCtx) return [];

    const W = canvas.width;
    const H = canvas.height;
    const candidates: Array<{
      bbox: [number, number, number, number];
      rawCocoClass: string;
      fromGrid: boolean;
      cocoScore: number;
    }> = [];

    const cocoPreds = await coco.detect(canvas, 14, 0.25);
    for (const p of cocoPreds) {
      const [bx, by, bw, bh] = p.bbox;
      const x = Math.max(0, Math.round(bx));
      const y = Math.max(0, Math.round(by));
      const w = Math.min(W - x, Math.round(bw));
      const h = Math.min(H - y, Math.round(bh));
      if (w >= 16 && h >= 16) {
        candidates.push({
          bbox: [x, y, w, h],
          rawCocoClass: p.class,
          fromGrid: false,
          cocoScore: p.score,
        });

        if (p.class === 'person' && h > w * 1.15) {
          const headH = Math.max(24, Math.round(h * 0.42));
          candidates.push({
            bbox: [x, y, w, headH],
            rawCocoClass: 'person-head',
            fromGrid: false,
            cocoScore: p.score,
          });
        }
      }
    }

    const gridBoxes: Array<[number, number, number, number]> = [
      [Math.round(W * 0.2), Math.round(H * 0.18), Math.round(W * 0.6), Math.round(H * 0.64)],
    ];
    if (deepScan || candidates.length === 0) {
      const qw = Math.round(W * 0.54);
      const qh = Math.round(H * 0.54);
      gridBoxes.push(
        [0, 0, qw, qh],
        [W - qw, 0, qw, qh],
        [0, H - qh, qw, qh],
        [W - qw, H - qh, qw, qh]
      );
    }
    if (deepScan) {
      const tw = Math.round(W * 0.4);
      const th = Math.round(H * 0.4);
      const xs = [0, Math.round((W - tw) / 2), W - tw];
      const ys = [0, Math.round((H - th) / 2), H - th];
      for (const gx of xs) {
        for (const gy of ys) {
          gridBoxes.push([gx, gy, tw, th]);
        }
      }
    }

    for (const gb of gridBoxes) {
      const [gx, gy, gw, gh] = gb;
      const overlapsStrongCoco = candidates.some(
        (c) => !c.fromGrid && boxIoU(c.bbox, gb) > 0.55
      );
      if (!overlapsStrongCoco && gw >= 24 && gh >= 24) {
        candidates.push({
          bbox: [gx, gy, gw, gh],
          rawCocoClass: 'scene-tile',
          fromGrid: true,
          cocoScore: 0,
        });
      }
    }

    const rawDetections: DetectedBoxObject[] = [];

    for (const cand of candidates) {
      const [x, y, w, h] = cand.bbox;
      cropCtx.clearRect(0, 0, 224, 224);
      cropCtx.drawImage(canvas, x, y, w, h, 0, 0, 224, 224);

      if (cand.fromGrid && !hasVisualDetail(cropCtx, 224, 224)) {
        continue;
      }

      const emb = await this.embedImage(cropScratchCanvas);
      const res = await this.scoreWithRecursiveModel(emb);

      const isWeapon = res.label === 'gun' || res.label === 'knife';

      if (cand.fromGrid) {
        if (res.label === 'none') continue;
        const minProb = isWeapon ? 0.8 : 0.72;
        const minSim = isWeapon ? 0.52 : 0.48;
        if (res.confidence < minProb || res.similarityToPred < minSim) continue;
      } else {
        const minProb = isWeapon ? 0.56 : 0.4;
        const minSim = isWeapon ? 0.46 : 0.34;
        if (res.confidence < minProb || res.similarityToPred < minSim) continue;
      }

      rawDetections.push({
        bbox: [x, y, w, h],
        label: res.label,
        subLabel: res.subLabel,
        subConfidence: res.subConfidence,
        subGuesses: res.subGuesses,
        rawCocoClass: cand.rawCocoClass,
        confidence: res.confidence,
        similarity: res.similarityToPred,
        color: CATEGORY_COLORS[res.label],
        fromGrid: cand.fromGrid,
      });
    }

    rawDetections.sort((a, b) => {
      const scoreA = a.confidence + (a.fromGrid ? -0.08 : 0.08);
      const scoreB = b.confidence + (b.fromGrid ? -0.08 : 0.08);
      return scoreB - scoreA;
    });

    const finalBoxes: DetectedBoxObject[] = [];
    for (const det of rawDetections) {
      const sameClassOverlap = finalBoxes.some(
        (kept) => kept.label === det.label && boxIoU(kept.bbox, det.bbox) > 0.35
      );
      const anyTightOverlap = finalBoxes.some(
        (kept) => boxIoU(kept.bbox, det.bbox) > 0.72
      );
      if (!sameClassOverlap && !anyTightOverlap) {
        finalBoxes.push(det);
      }
      if (finalBoxes.length >= 10) break;
    }

    return finalBoxes;
  }
}

export const sharedLocalClassifier = new LocalMobileNetClassifier();
