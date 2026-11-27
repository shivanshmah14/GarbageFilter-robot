export interface HsvRange {
  lower: [number, number, number];
  upper: [number, number, number];
}

export interface HsvRanges {
  yellow: HsvRange;
  blue: HsvRange;
  [key: string]: HsvRange;
}

export interface Blob {
  color: string;
  cx: number;
  cy: number;
  area: number;
  bbox: [number, number, number, number]; // x, y, w, h
  text: string;
}

/**
 * Convert sRGB (0..255) to OpenCV HSV:
 * H in [0, 179], S in [0, 255], V in [0, 255].
 */
export function rgbToOpencvHsv(r: number, g: number, b: number): [number, number, number] {
  const max = r > g ? (r > b ? r : b) : g > b ? g : b;
  const min = r < g ? (r < b ? r : b) : g < b ? g : b;
  const diff = max - min;
  const v = max;
  const s = max === 0 ? 0 : Math.round((diff * 255) / max);
  let h = 0;
  if (diff !== 0) {
    if (max === r) {
      h = (30 * (g - b)) / diff;
    } else if (max === g) {
      h = 60 + (30 * (b - r)) / diff;
    } else {
      h = 120 + (30 * (r - g)) / diff;
    }
    if (h < 0) h += 180;
  }
  return [Math.round(h) % 180, s, v];
}

/**
 * Convert sRGB (0..255) to OpenCV 8-bit CIE Lab (L, a, b in 0..255).
 */
export function rgbToOpencvLab(r: number, g: number, b: number): [number, number, number] {
  let rn = r / 255;
  let gn = g / 255;
  let bn = b / 255;

  rn = rn > 0.04045 ? Math.pow((rn + 0.055) / 1.055, 2.4) : rn / 12.92;
  gn = gn > 0.04045 ? Math.pow((gn + 0.055) / 1.055, 2.4) : gn / 12.92;
  bn = bn > 0.04045 ? Math.pow((bn + 0.055) / 1.055, 2.4) : bn / 12.92;

  // D65 reference white
  const x = (rn * 0.412453 + gn * 0.357580 + bn * 0.180423) / 0.950456;
  const y = rn * 0.212671 + gn * 0.715160 + bn * 0.072169;
  const z = (rn * 0.019334 + gn * 0.119193 + bn * 0.950227) / 1.088754;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  const l = y > 0.008856 ? 116 * fy - 16 : 903.3 * y;
  const a = 500 * (fx - fy);
  const bLab = 200 * (fy - fz);

  return [
    Math.max(0, Math.min(255, (l * 255) / 100)),
    Math.max(0, Math.min(255, a + 128)),
    Math.max(0, Math.min(255, bLab + 128)),
  ];
}

/**
 * Separable 3x3 box blur approximation (fast, preserves edges enough for mask smoothing).
 */
export function blurRgba(src: Uint8ClampedArray, w: number, h: number, radius = 1): Uint8ClampedArray {
  const len = w * h * 4;
  const tmp = new Uint8ClampedArray(len);
  const dst = new Uint8ClampedArray(len);

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let r = 0,
        g = 0,
        b = 0,
        cnt = 0;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      for (let kx = x0; kx <= x1; kx++) {
        const idx = (row + kx) * 4;
        r += src[idx];
        g += src[idx + 1];
        b += src[idx + 2];
        cnt++;
      }
      const out = (row + x) * 4;
      tmp[out] = (r / cnt) | 0;
      tmp[out + 1] = (g / cnt) | 0;
      tmp[out + 2] = (b / cnt) | 0;
      tmp[out + 3] = 255;
    }
  }

  // Vertical pass
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      let r = 0,
        g = 0,
        b = 0,
        cnt = 0;
      for (let ky = y0; ky <= y1; ky++) {
        const idx = (ky * w + x) * 4;
        r += tmp[idx];
        g += tmp[idx + 1];
        b += tmp[idx + 2];
        cnt++;
      }
      const out = (y * w + x) * 4;
      dst[out] = (r / cnt) | 0;
      dst[out + 1] = (g / cnt) | 0;
      dst[out + 2] = (b / cnt) | 0;
      dst[out + 3] = 255;
    }
  }
  return dst;
}

export function inRangeHsv(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  range: HsvRange
): Uint8Array {
  const [hL, sL, vL] = range.lower;
  const [hU, sU, vU] = range.upper;
  const mask = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
    const [hh, ss, vv] = rgbToOpencvHsv(rgba[p], rgba[p + 1], rgba[p + 2]);
    if (hh >= hL && hh <= hU && ss >= sL && ss <= sU && vv >= vL && vv <= vU) {
      mask[i] = 255;
    }
  }
  return mask;
}

function morphPass(
  src: Uint8Array,
  w: number,
  h: number,
  radius: number,
  isDilate: boolean
): Uint8Array {
  const tmp = new Uint8Array(w * h);
  const dst = new Uint8Array(w * h);
  const target = isDilate ? 255 : 0;
  const fallback = isDilate ? 0 : 255;

  // Horizontal
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      let hit = false;
      for (let kx = x0; kx <= x1; kx++) {
        if (src[row + kx] === target) {
          hit = true;
          break;
        }
      }
      tmp[row + x] = hit ? target : fallback;
    }
  }

  // Vertical
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      let hit = false;
      for (let ky = y0; ky <= y1; ky++) {
        if (tmp[ky * w + x] === target) {
          hit = true;
          break;
        }
      }
      dst[y * w + x] = hit ? target : fallback;
    }
  }
  return dst;
}

export function morphOpen(mask: Uint8Array, w: number, h: number, radius = 2): Uint8Array {
  const eroded = morphPass(mask, w, h, radius, false);
  return morphPass(eroded, w, h, radius, true);
}

export function morphClose(mask: Uint8Array, w: number, h: number, radius = 2): Uint8Array {
  const dilated = morphPass(mask, w, h, radius, true);
  return morphPass(dilated, w, h, radius, false);
}

export function dilateMask(mask: Uint8Array, w: number, h: number, radius: number): Uint8Array {
  return morphPass(mask, w, h, radius, true);
}

/**
 * Connected-component blob extraction matching cv2.findContours + moments + boundingRect.
 */
export function extractBlobs(
  mask: Uint8Array,
  w: number,
  h: number,
  color: string,
  minFrac: number,
  maxFrac = 1.0
): Blob[] {
  const visited = new Uint8Array(w * h);
  const frameArea = w * h;
  const blobs: Blob[] = [];
  const stack = new Int32Array(w * h);

  for (let i = 0; i < w * h; i++) {
    if (mask[i] === 0 || visited[i] !== 0) continue;

    let top = 0;
    stack[top++] = i;
    visited[i] = 1;

    let area = 0;
    let sumX = 0;
    let sumY = 0;
    let minX = w;
    let maxX = 0;
    let minY = h;
    let maxY = 0;

    while (top > 0) {
      const idx = stack[--top];
      const y = (idx / w) | 0;
      const x = idx - y * w;
      area++;
      sumX += x;
      sumY += y;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      // 4-connectivity (fast and clean for rectangular/solid masks)
      if (x > 0 && mask[idx - 1] !== 0 && visited[idx - 1] === 0) {
        visited[idx - 1] = 1;
        stack[top++] = idx - 1;
      }
      if (x + 1 < w && mask[idx + 1] !== 0 && visited[idx + 1] === 0) {
        visited[idx + 1] = 1;
        stack[top++] = idx + 1;
      }
      if (y > 0 && mask[idx - w] !== 0 && visited[idx - w] === 0) {
        visited[idx - w] = 1;
        stack[top++] = idx - w;
      }
      if (y + 1 < h && mask[idx + w] !== 0 && visited[idx + w] === 0) {
        visited[idx + w] = 1;
        stack[top++] = idx + w;
      }
    }

    const frac = area / frameArea;
    if (frac >= minFrac && frac <= maxFrac && area > 0) {
      blobs.push({
        color,
        cx: Math.round(sumX / area),
        cy: Math.round(sumY / area),
        area,
        bbox: [minX, minY, maxX - minX + 1, maxY - minY + 1],
        text: '',
      });
    }
  }

  return blobs.sort((a, b) => b.area - a.area);
}

export function maskToImageData(mask: Uint8Array, w: number, h: number): ImageData {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
    const v = mask[i];
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
  }
  return new ImageData(out, w, h);
}
