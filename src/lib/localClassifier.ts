import '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';
import * as cocoSsd from '@tensorflow-models/coco-ssd';

export const ALL_CATEGORIES = [
  'plastic',
  'paper',
  'food',
  'metal',
  'clothes',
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
  human: '#22c55e', // emerald green
  dog: '#d97706', // warm amber
  cat: '#ec4899', // pink
  gun: '#ef4444', // red
  knife: '#f43f5e', // rose
  none: '#94a3b8', // slate
};

export interface ReferenceSample {
  id: string;
  fileName: string;
  label: ObjectCategory;
  url: string;
  source: 'builtin' | 'user';
  embedding?: Float32Array;
}

export interface LocalPrediction {
  label: ObjectCategory;
  confidence: number;
  itemDescription: string;
  reason: string;
  nearestMatches: Array<{ fileName: string; label: ObjectCategory; similarity: number }>;
}

export interface DetectedBoxObject {
  bbox: [number, number, number, number]; // x, y, w, h
  label: ObjectCategory;
  rawCocoClass: string;
  confidence: number;
  color: string;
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

export function loadHtmlImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

const COCO_DIRECT_MAP: Record<string, ObjectCategory> = {
  person: 'human',
  dog: 'dog',
  cat: 'cat',
  knife: 'knife',
  apple: 'food',
  banana: 'food',
  orange: 'food',
  broccoli: 'food',
  carrot: 'food',
  sandwich: 'food',
  pizza: 'food',
  donut: 'food',
  cake: 'food',
  'hot dog': 'food',
  fork: 'metal',
  spoon: 'metal',
  scissors: 'metal',
  tie: 'clothes',
};

const COCO_REFINE_HINT: Record<string, ObjectCategory> = {
  bottle: 'plastic',
  cup: 'paper',
  bowl: 'food',
  book: 'paper',
  backpack: 'clothes',
  handbag: 'clothes',
  suitcase: 'clothes',
};

export class LocalMobileNetClassifier {
  private model: mobilenet.MobileNet | null = null;
  private cocoModel: cocoSsd.ObjectDetection | null = null;
  private loadingPromise: Promise<mobilenet.MobileNet> | null = null;
  private cocoLoadingPromise: Promise<cocoSsd.ObjectDetection> | null = null;
  private datasetPromise: Promise<ReferenceSample[]> | null = null;
  private references: ReferenceSample[] = [];
  private builtinLoaded = false;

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
    input: HTMLImageElement | HTMLCanvasElement | ImageData
  ): Promise<Float32Array> {
    const model = await this.ensureModel();
    const tensor = model.infer(input, true);
    const raw = (await tensor.data()) as Float32Array;
    tensor.dispose();
    return l2Normalize(new Float32Array(raw));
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
            ...entry,
            source: 'builtin',
            embedding,
          });
        } catch {
          // skip broken entry
        }
        done++;
        onProgress?.(done, manifest.length);
      }

      this.references = [
        ...loaded,
        ...this.references.filter((r) => r.source === 'user'),
      ];
      this.builtinLoaded = true;
      return this.references;
    })();

    return this.datasetPromise;
  }

  async addUserReference(
    id: string,
    fileName: string,
    label: ObjectCategory,
    url: string,
    input: HTMLImageElement | HTMLCanvasElement
  ): Promise<void> {
    const embedding = await this.embedImage(input);
    const existingIdx = this.references.findIndex((r) => r.id === id);
    const sample: ReferenceSample = {
      id,
      fileName,
      label,
      url,
      source: 'user',
      embedding,
    };
    if (existingIdx >= 0) {
      this.references[existingIdx] = sample;
    } else {
      this.references.push(sample);
    }
  }

  removeUserReference(id: string) {
    this.references = this.references.filter((r) => r.id !== id);
  }

  clearUserReferences() {
    this.references = this.references.filter((r) => r.source === 'builtin');
  }

  getReferences(): ReferenceSample[] {
    return this.references;
  }

  private scoreEmbedding(queryEmbedding: Float32Array) {
    const scored = this.references
      .filter((r) => r.embedding !== undefined)
      .map((r) => ({
        fileName: r.fileName,
        label: r.label,
        similarity: cosineSimilarity(queryEmbedding, r.embedding!),
        source: r.source,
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

    return { bestLabel, bestProb, topK };
  }

  async classify(
    input: HTMLImageElement | HTMLCanvasElement | ImageData
  ): Promise<LocalPrediction> {
    const model = await this.ensureModel();
    if (this.references.length === 0) {
      await this.loadBuiltinDataset();
    }

    const queryEmbedding = await this.embedImage(input);
    const imagenetTop = await model.classify(input, 3);
    const itemDescription = imagenetTop
      .slice(0, 2)
      .map((p) => p.className.split(',')[0])
      .join(', ');

    const { bestLabel, bestProb, topK } = this.scoreEmbedding(queryEmbedding);
    const topMatch = topK[0];
    const reason = topMatch
      ? `Closest match: "${topMatch.fileName}" (${(topMatch.similarity * 100).toFixed(0)}% similarity across ${this.references.length} database photos).`
      : 'Classified using local MobileNetV2 embeddings.';

    return {
      label: bestLabel,
      confidence: Math.max(0, Math.min(1, bestProb)),
      itemDescription: itemDescription || 'Object',
      reason,
      nearestMatches: topK.slice(0, 3).map(({ fileName, label, similarity }) => ({
        fileName,
        label,
        similarity,
      })),
    };
  }

  /**
   * Detect multiple objects in a camera frame with COCO-SSD bounding boxes,
   * refining ambiguous objects (bottles, cups, books, bags, unknown items)
   * against our 11-category MobileNetV2 reference database.
   */
  async detectObjectsInFrame(
    canvas: HTMLCanvasElement,
    cropScratchCanvas: HTMLCanvasElement
  ): Promise<DetectedBoxObject[]> {
    const [coco] = await Promise.all([
      this.ensureCocoModel(),
      this.references.length === 0 ? this.loadBuiltinDataset() : Promise.resolve(),
    ]);

    const preds = await coco.detect(canvas, 12, 0.35);
    const results: DetectedBoxObject[] = [];
    const cropCtx = cropScratchCanvas.getContext('2d');

    for (const p of preds) {
      const [bx, by, bw, bh] = p.bbox;
      const x = Math.max(0, Math.round(bx));
      const y = Math.max(0, Math.round(by));
      const w = Math.min(canvas.width - x, Math.round(bw));
      const h = Math.min(canvas.height - y, Math.round(bh));
      if (w < 8 || h < 8) continue;

      let finalLabel: ObjectCategory | undefined = COCO_DIRECT_MAP[p.class];
      let finalConf = p.score;

      if (!finalLabel && cropCtx && this.references.length > 0) {
        cropScratchCanvas.width = 224;
        cropScratchCanvas.height = 224;
        cropCtx.drawImage(canvas, x, y, w, h, 0, 0, 224, 224);
        const emb = await this.embedImage(cropScratchCanvas);
        const { bestLabel, bestProb } = this.scoreEmbedding(emb);

        // If COCO gave a strong bottle/cup/book/clothes hint and KNN is uncertain, blend cleanly
        const hint = COCO_REFINE_HINT[p.class];
        if (bestLabel !== 'none' && bestProb >= 0.35) {
          finalLabel = bestLabel;
          finalConf = Math.max(p.score * 0.5 + bestProb * 0.5, bestProb);
        } else if (hint) {
          finalLabel = hint;
          finalConf = p.score;
        } else {
          finalLabel = bestLabel;
          finalConf = bestProb;
        }
      }

      if (!finalLabel) {
        finalLabel = COCO_REFINE_HINT[p.class] ?? 'none';
      }

      results.push({
        bbox: [x, y, w, h],
        label: finalLabel,
        rawCocoClass: p.class,
        confidence: finalConf,
        color: CATEGORY_COLORS[finalLabel],
      });
    }

    return results;
  }
}

export const sharedLocalClassifier = new LocalMobileNetClassifier();
