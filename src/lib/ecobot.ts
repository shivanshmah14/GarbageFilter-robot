import {
  Blob,
  HsvRanges,
  blurRgba,
  dilateMask,
  extractBlobs,
  inRangeHsv,
  morphClose,
  morphOpen,
  rgbToOpencvLab,
} from './vision';

/** Exact values from the repository's hsv_ranges.json */
export const REPO_HSV_RANGES: HsvRanges = {
  yellow: { lower: [20, 49, 100], upper: [35, 255, 255] },
  blue: { lower: [100, 100, 60], upper: [130, 255, 255] },
};

/** Default starting ranges from ecobot.py Config */
export const DEFAULT_CONFIG_HSV: HsvRanges = {
  yellow: { lower: [20, 100, 100], upper: [35, 255, 255] },
  blue: { lower: [100, 100, 60], upper: [130, 255, 255] },
};

/** Expanded ranges from detector.py */
export const DETECTOR_EXPANDED_HSV: HsvRanges = {
  yellow: { lower: [15, 40, 40], upper: [35, 255, 255] },
  blue: { lower: [90, 40, 40], upper: [140, 255, 255] },
};

export type FinderMode = 'color' | 'floor';
export type WasteLabel = 'plastic' | 'paper';

export interface EcoBotConfig {
  hsv: HsvRanges;
  itemMinFrac: number;
  itemMaxFrac: number;
  zoneMinFrac: number;
  zoneArriveFrac: number;
  captureYFrac: number;
  finder: FinderMode;
  floorThresh: number;
  roiTopFrac: number;
  ignoreBottomFrac: number;
  zoneFor: Record<WasteLabel, 'yellow' | 'blue'>;
  approachSpeed: number;
  carrySpeed: number;
  steerGain: number;
  searchSpin: number;
  carrySpin: number;
  lostTimeout: number;
  carryTimeout: number;
  depositTime: number;
  backoffTime: number;
  turnSpeed: number;
  turnTime: number;
}

export function createConfig(overrides: Partial<EcoBotConfig> = {}): EcoBotConfig {
  return {
    hsv: structuredClone(DEFAULT_CONFIG_HSV),
    itemMinFrac: 0.002,
    itemMaxFrac: 0.08,
    zoneMinFrac: 0.1,
    zoneArriveFrac: 0.35,
    captureYFrac: 0.8,
    finder: 'color',
    floorThresh: 25.0,
    roiTopFrac: 0.35,
    ignoreBottomFrac: 0.0,
    zoneFor: { plastic: 'yellow', paper: 'blue' },
    approachSpeed: 0.12,
    carrySpeed: 0.1,
    steerGain: 0.8,
    searchSpin: 0.5,
    carrySpin: 0.3,
    lostTimeout: 1.5,
    carryTimeout: 30.0,
    depositTime: 1.0,
    backoffTime: 1.5,
    turnSpeed: 0.8,
    turnTime: 3.9,
    ...overrides,
  };
}

export class ColorDetector {
  cfg: EcoBotConfig;
  lastFloorMask: Uint8Array | null = null;

  constructor(cfg: EcoBotConfig) {
    this.cfg = cfg;
  }

  private colorMask(frame: ImageData, color: string): Uint8Array {
    const blurred = blurRgba(frame.data, frame.width, frame.height, 2);
    const range = this.cfg.hsv[color];
    const raw = inRangeHsv(blurred, frame.width, frame.height, range);
    const opened = morphOpen(raw, frame.width, frame.height, 2);
    return morphClose(opened, frame.width, frame.height, 2);
  }

  private blobs(frame: ImageData, color: string, minFrac: number, maxFrac = 1.0): Blob[] {
    const mask = this.colorMask(frame, color);
    return extractBlobs(mask, frame.width, frame.height, color, minFrac, maxFrac);
  }

  private floorBlobs(frame: ImageData, minFrac: number, maxFrac = 1.0): Blob[] {
    const { width: w, height: h, data } = frame;
    const cfg = this.cfg;
    const top = Math.floor(cfg.roiTopFrac * h);
    const bottom = Math.floor((1.0 - cfg.ignoreBottomFrac) * h);
    const blurred = blurRgba(data, w, h, 3);

    const labData = new Float32Array(w * h * 3);
    const lSamples: number[] = [];
    const aSamples: number[] = [];
    const bSamples: number[] = [];

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const p = idx * 4;
        const [ll, aa, bb] = rgbToOpencvLab(blurred[p], blurred[p + 1], blurred[p + 2]);
        const o = idx * 3;
        labData[o] = ll;
        labData[o + 1] = aa;
        labData[o + 2] = bb;
        if (y >= top && y < bottom && (y - top) % 4 === 0 && x % 4 === 0) {
          lSamples.push(ll);
          aSamples.push(aa);
          bSamples.push(bb);
        }
      }
    }

    const median = (arr: number[]) => {
      if (arr.length === 0) return 0;
      const sorted = [...arr].sort((a, b) => a - b);
      return sorted[(sorted.length / 2) | 0];
    };
    const refL = median(lSamples);
    const refA = median(aSamples);
    const refB = median(bSamples);

    const mask = new Uint8Array(w * h);
    const threshSq = cfg.floorThresh * cfg.floorThresh;
    for (let y = top; y < bottom; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const o = idx * 3;
        const dL = labData[o] - refL;
        const dA = labData[o + 1] - refA;
        const dB = labData[o + 2] - refB;
        if (dL * dL + dA * dA + dB * dB > threshSq) {
          mask[idx] = 255;
        }
      }
    }

    // Blank out big yellow / blue drop-zone sheets (and a 15px border around them)
    for (const color of ['yellow', 'blue'] as const) {
      const zoneMask = this.colorMask(frame, color);
      const zoneBlobs = extractBlobs(zoneMask, w, h, color, cfg.zoneMinFrac, 1.0);
      if (zoneBlobs.length > 0) {
        // Blank only components meeting zoneMinFrac by dilating those pixels
        const largeOnly = new Uint8Array(w * h);
        for (const zb of zoneBlobs) {
          const [bx, by, bw, bh] = zb.bbox;
          for (let yy = by; yy < by + bh; yy++) {
            for (let xx = bx; xx < bx + bw; xx++) {
              const pIdx = yy * w + xx;
              if (zoneMask[pIdx] !== 0) {
                largeOnly[pIdx] = 255;
              }
            }
          }
        }
        const dilated = dilateMask(largeOnly, w, h, 8);
        for (let i = 0; i < mask.length; i++) {
          if (dilated[i] !== 0) mask[i] = 0;
        }
      }
    }

    const opened = morphOpen(mask, w, h, 4);
    const closed = morphClose(opened, w, h, 4);
    this.lastFloorMask = closed;
    return extractBlobs(closed, w, h, 'item', minFrac, maxFrac);
  }

  findItems(frame: ImageData): Blob[] {
    if (this.cfg.finder === 'floor') {
      return this.floorBlobs(frame, this.cfg.itemMinFrac, this.cfg.itemMaxFrac);
    }
    const items: Blob[] = [
      ...this.blobs(frame, 'yellow', this.cfg.itemMinFrac, this.cfg.itemMaxFrac),
      ...this.blobs(frame, 'blue', this.cfg.itemMinFrac, this.cfg.itemMaxFrac),
    ];
    return items.sort((a, b) => b.area - a.area);
  }

  findColor(frame: ImageData, color: string): Blob[] {
    if (color === 'item') {
      return this.floorBlobs(frame, this.cfg.itemMinFrac, 1.0);
    }
    return this.blobs(frame, color, this.cfg.itemMinFrac, 1.0);
  }

  findZones(frame: ImageData, color: string): Blob[] {
    return this.blobs(frame, color, this.cfg.zoneMinFrac, 1.0);
  }
}

export interface ItemClassifier {
  classify(frame: ImageData, blob: Blob): WasteLabel | null;
}

export class ColorClassifier implements ItemClassifier {
  classify(_frame: ImageData, blob: Blob): WasteLabel | null {
    if (blob.color === 'yellow') return 'plastic';
    if (blob.color === 'blue') return 'paper';
    return null;
  }
}

/**
 * Browser-safe heuristic stand-in when running --finder floor without PyTorch model.pt:
 * classifies warm/brownish/reddish/cardboard tones as 'paper' and bright/cool/plastic tones as 'plastic'.
 */
export class HeuristicFloorClassifier implements ItemClassifier {
  classify(frame: ImageData, blob: Blob): WasteLabel | null {
    const [x, y, w, h] = blob.bbox;
    const cx = Math.min(frame.width - 1, Math.max(0, x + ((w / 2) | 0)));
    const cy = Math.min(frame.height - 1, Math.max(0, y + ((h / 2) | 0)));
    const p = (cy * frame.width + cx) * 4;
    const r = frame.data[p];
    const g = frame.data[p + 1];
    const b = frame.data[p + 2];
    const isPaper = (r > 100 && b < 85 && r > b + 35) || (b > r + 40 && b > g + 20);
    const label: WasteLabel = isPaper ? 'paper' : 'plastic';
    blob.text = `${label} (floor)`;
    return label;
  }
}

export interface DriveCommand {
  time: number;
  vx: number;
  vz: number;
  state: State;
}

export class Drive {
  static readonly MAX_V = 0.25;
  static readonly MAX_W = 1.5;

  dryRun: boolean;
  lastVx = 0;
  lastVz = 0;

  constructor(dryRun = true) {
    this.dryRun = dryRun;
  }

  move(vx: number, vz: number): [number, number] {
    const clampedVx = Math.max(-Drive.MAX_V, Math.min(Drive.MAX_V, vx));
    const clampedVz = Math.max(-Drive.MAX_W, Math.min(Drive.MAX_W, vz));
    this.lastVx = clampedVx;
    this.lastVz = clampedVz;
    return [clampedVx, clampedVz];
  }

  stop(): [number, number] {
    this.lastVx = 0;
    this.lastVz = 0;
    return [0, 0];
  }
}

export enum State {
  SEARCH = 'SEARCH',
  APPROACH = 'APPROACH',
  CARRY = 'CARRY',
  DEPOSIT = 'DEPOSIT',
  BACK_OFF = 'BACK_OFF',
  TURN_AROUND = 'TURN_AROUND',
}

export interface StateLogEntry {
  time: number;
  state: State;
  message: string;
}

export class Brain {
  cfg: EcoBotConfig;
  det: ColorDetector;
  clf: ItemClassifier;
  state: State = State.SEARCH;
  label: WasteLabel | null = null;
  itemColor: string | null = null;
  lastXY: [number, number] | null = null;
  tState = 0;
  tSeen = 0;
  debug: Blob[] = [];
  logs: StateLogEntry[] = [];

  constructor(cfg: EcoBotConfig, detector: ColorDetector, classifier: ItemClassifier) {
    this.cfg = cfg;
    this.det = detector;
    this.clf = classifier;
  }

  private go(state: State, now: number) {
    const msg = `[${state}]${this.label ? ` carrying ${this.label}` : ''}`;
    this.logs.unshift({ time: now, state, message: msg });
    if (this.logs.length > 50) this.logs.pop();
    this.state = state;
    this.tState = now;
  }

  private static error(blob: Blob, width: number): number {
    return (blob.cx - width / 2) / (width / 2);
  }

  step(frame: ImageData, now: number): [number, number] {
    const cfg = this.cfg;
    const h = frame.height;
    const w = frame.width;
    const s = this.state;
    this.debug = [];

    if (s === State.SEARCH) {
      const items = this.det.findItems(frame);
      this.debug = items;
      for (const it of items.slice(0, 5)) {
        const label = this.clf.classify(frame, it);
        if (label) {
          this.label = label;
          this.itemColor = it.color;
          this.lastXY = [it.cx, it.cy];
          this.tSeen = now;
          this.go(State.APPROACH, now);
          return [0.0, 0.0];
        }
      }
      return [0.0, cfg.searchSpin];
    }

    if (s === State.APPROACH) {
      const blobs = this.det.findColor(frame, this.itemColor ?? 'yellow');
      this.debug = blobs;
      if (blobs.length === 0) {
        if (now - this.tSeen > cfg.lostTimeout) {
          this.label = null;
          this.go(State.SEARCH, now);
        }
        return [0.0, 0.0];
      }
      const [lx, ly] = this.lastXY ?? [w / 2, h / 2];
      let it = blobs[0];
      let bestDist = Infinity;
      for (const b of blobs) {
        const d = (b.cx - lx) ** 2 + (b.cy - ly) ** 2;
        if (d < bestDist) {
          bestDist = d;
          it = b;
        }
      }
      this.lastXY = [it.cx, it.cy];
      this.tSeen = now;
      it.text = `locked: ${this.label}`;
      const err = Brain.error(it, w);
      if (it.cy > cfg.captureYFrac * h && Math.abs(err) < 0.3) {
        this.go(State.CARRY, now);
        return [0.0, 0.0];
      }
      return [cfg.approachSpeed, -cfg.steerGain * err];
    }

    if (s === State.CARRY) {
      const targetColor = this.label ? cfg.zoneFor[this.label] : 'yellow';
      const zones = this.det.findZones(frame, targetColor);
      this.debug = zones;
      if (now - this.tState > cfg.carryTimeout) {
        this.logs.unshift({
          time: now,
          state: State.BACK_OFF,
          message: 'could not find the drop zone - giving up',
        });
        this.go(State.BACK_OFF, now);
        return [0.0, 0.0];
      }
      if (zones.length === 0) {
        return [0.0, cfg.carrySpin];
      }
      const z = zones[0];
      if (z.area / (w * h) >= cfg.zoneArriveFrac) {
        this.go(State.DEPOSIT, now);
        return [0.0, 0.0];
      }
      return [cfg.carrySpeed, -cfg.steerGain * Brain.error(z, w)];
    }

    if (s === State.DEPOSIT) {
      if (now - this.tState > cfg.depositTime) {
        this.go(State.BACK_OFF, now);
        return [0.0, 0.0];
      }
      return [cfg.carrySpeed, 0.0];
    }

    if (s === State.BACK_OFF) {
      if (now - this.tState > cfg.backoffTime) {
        this.go(State.TURN_AROUND, now);
        return [0.0, 0.0];
      }
      return [-0.15, 0.0];
    }

    if (s === State.TURN_AROUND) {
      if (now - this.tState > cfg.turnTime) {
        this.label = null;
        this.itemColor = null;
        this.go(State.SEARCH, now);
        return [0.0, 0.0];
      }
      return [0.0, cfg.turnSpeed];
    }

    return [0.0, 0.0];
  }
}

export function drawDebugOverlay(ctx: CanvasRenderingContext2D, brain: Brain) {
  for (const b of brain.debug) {
    const [x, y, w, h] = b.bbox;
    const col =
      b.color === 'yellow' ? '#facc15' : b.color === 'blue' ? '#3b82f6' : '#22c55e';
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    if (b.text) {
      ctx.font = 'bold 13px ui-monospace, SFMono-Regular, monospace';
      ctx.fillStyle = 'rgba(0, 0, 0, 0.65)';
      const tw = ctx.measureText(b.text).width;
      const ty = Math.max(16, y - 4);
      ctx.fillRect(x, ty - 14, tw + 8, 17);
      ctx.fillStyle = col;
      ctx.fillText(b.text, x + 4, ty - 1);
    }
  }
  ctx.font = 'bold 16px ui-monospace, SFMono-Regular, monospace';
  ctx.fillStyle = 'rgba(0, 0, 0, 0.65)';
  ctx.fillRect(8, 8, 150, 26);
  ctx.fillStyle = '#4ade80';
  ctx.fillText(brain.state, 14, 26);
}
