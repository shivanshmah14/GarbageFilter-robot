import {
  Brain,
  ColorClassifier,
  ColorDetector,
  EcoBotConfig,
  ItemClassifier,
  State,
  WasteLabel,
  createConfig,
} from './ecobot';
import { Blob } from './vision';

export interface TestCaseResult {
  name: string;
  suite: 'color' | 'floor';
  passed: boolean;
  detail: string;
}

const H = 480;
const W = 640;

type RectSpec = [number, number, number, number, [number, number, number]];

const YEL_RGB: [number, number, number] = [255, 255, 0];
const BLU_RGB: [number, number, number] = [0, 0, 255];

function fillRect(
  data: Uint8ClampedArray,
  rx: number,
  ry: number,
  rw: number,
  rh: number,
  rgb: [number, number, number]
) {
  const x0 = Math.max(0, rx);
  const y0 = Math.max(0, ry);
  const x1 = Math.min(W, rx + rw);
  const y1 = Math.min(H, ry + rh);
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const p = (y * W + x) * 4;
      data[p] = rgb[0];
      data[p + 1] = rgb[1];
      data[p + 2] = rgb[2];
      data[p + 3] = 255;
    }
  }
}

function makeFrame(...rects: RectSpec[]): ImageData {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = 60;
    data[i + 1] = 60;
    data[i + 2] = 60;
    data[i + 3] = 255;
  }
  for (const [x, y, w, h, rgb] of rects) {
    fillRect(data, x, y, w, h, rgb);
  }
  return new ImageData(data, W, H);
}

function makeFloorFrame(...rects: RectSpec[]): ImageData {
  const data = new Uint8ClampedArray(W * H * 4);
  // Deterministic pseudo-random noise matching test logic.py
  let seed = 1337;
  const randDelta = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed % 13) - 6;
  };
  for (let i = 0; i < W * H; i++) {
    const p = i * 4;
    // BGR (110, 120, 130) -> RGB (130, 120, 110)
    data[p] = Math.max(0, Math.min(255, 130 + randDelta()));
    data[p + 1] = Math.max(0, Math.min(255, 120 + randDelta()));
    data[p + 2] = Math.max(0, Math.min(255, 110 + randDelta()));
    data[p + 3] = 255;
  }
  // Bright wall band at top (y: 0..120)
  fillRect(data, 0, 0, W, 120, [230, 230, 230]);
  for (const [x, y, w, h, rgb] of rects) {
    fillRect(data, x, y, w, h, rgb);
  }
  return new ImageData(data, W, H);
}

class StubML implements ItemClassifier {
  classify(frame: ImageData, blob: Blob): WasteLabel | null {
    const [x, y, w, h] = blob.bbox;
    const cx = x + ((w / 2) | 0);
    const cy = y + ((h / 2) | 0);
    const p = (cy * frame.width + cx) * 4;
    const r = frame.data[p];
    const b = frame.data[p + 2];
    return r > 100 && b < 80 ? 'paper' : 'plastic';
  }
}

export function runLogicTestSuite(): TestCaseResult[] {
  const results: TestCaseResult[] = [];
  const check = (suite: 'color' | 'floor', name: string, cond: boolean, detail: string) => {
    results.push({ suite, name, passed: cond, detail });
  };

  const newBrain = (): [Brain, EcoBotConfig] => {
    const cfg = createConfig();
    return [new Brain(cfg, new ColorDetector(cfg), new ColorClassifier()), cfg];
  };

  // --- Color mode tests (1..14) ---
  let [b, cfg] = newBrain();
  const t = 0.0;

  let [vx, vz] = b.step(makeFrame(), t);
  check(
    'color',
    'empty floor: spins',
    b.state === State.SEARCH && vz !== 0 && vx === 0,
    `state=${b.state}, vx=${vx.toFixed(2)}, vz=${vz.toFixed(2)}`
  );

  [vx, vz] = b.step(makeFrame([100, 100, 300, 250, YEL_RGB]), t);
  check(
    'color',
    'big yellow sheet ignored during search',
    b.state === State.SEARCH,
    `state=${b.state}`
  );

  [vx, vz] = b.step(makeFrame([450, 200, 40, 40, YEL_RGB]), t);
  check(
    'color',
    'yellow item locked as plastic',
    b.state === State.APPROACH && b.label === 'plastic',
    `state=${b.state}, label=${b.label}`
  );

  [vx, vz] = b.step(makeFrame([450, 200, 40, 40, YEL_RGB]), t + 0.1);
  check(
    'color',
    'steers right and drives forward',
    vx > 0 && vz < 0,
    `vx=${vx.toFixed(2)}, vz=${vz.toFixed(2)}`
  );

  [vx, vz] = b.step(makeFrame([300, 410, 40, 40, YEL_RGB]), t + 0.2);
  check('color', 'item in sweeper -> CARRY', b.state === State.CARRY, `state=${b.state}`);

  [vx, vz] = b.step(makeFrame([50, 50, 250, 200, BLU_RGB]), t + 0.3);
  check(
    'color',
    'carrying plastic ignores blue sheet',
    vz > 0 && vx === 0,
    `vx=${vx.toFixed(2)}, vz=${vz.toFixed(2)}`
  );

  [vx, vz] = b.step(makeFrame([20, 100, 220, 200, YEL_RGB]), t + 0.4);
  check(
    'color',
    'steers to yellow sheet',
    vx > 0 && vz > 0,
    `vx=${vx.toFixed(2)}, vz=${vz.toFixed(2)}`
  );

  [vx, vz] = b.step(makeFrame([0, 0, 600, 400, YEL_RGB]), t + 0.5);
  check('color', 'sheet fills view -> DEPOSIT', b.state === State.DEPOSIT, `state=${b.state}`);

  b.step(makeFrame(), t + 0.5 + cfg.depositTime + 0.1);
  check('color', '-> BACK_OFF', b.state === State.BACK_OFF, `state=${b.state}`);

  b.step(makeFrame(), t + 3.2);
  check('color', '-> TURN_AROUND', b.state === State.TURN_AROUND, `state=${b.state}`);

  b.step(makeFrame(), t + 7.5);
  check(
    'color',
    '-> SEARCH again, item cleared',
    b.state === State.SEARCH && b.label === null,
    `state=${b.state}, label=${String(b.label)}`
  );

  // Paper goes to blue
  [b, cfg] = newBrain();
  b.step(makeFrame([300, 200, 40, 40, BLU_RGB]), 0);
  check('color', 'blue item = paper', b.label === 'paper', `label=${b.label}`);
  b.step(makeFrame([300, 410, 40, 40, BLU_RGB]), 0.1);
  b.step(makeFrame([20, 100, 220, 200, YEL_RGB]), 0.2);
  [vx, vz] = b.step(makeFrame([20, 100, 220, 200, YEL_RGB]), 0.3);
  check(
    'color',
    'paper ignores yellow sheet',
    vx === 0 && vz > 0,
    `vx=${vx.toFixed(2)}, vz=${vz.toFixed(2)}`
  );

  // Carry timeout
  [b, cfg] = newBrain();
  b.step(makeFrame([300, 200, 40, 40, YEL_RGB]), 0);
  b.step(makeFrame([300, 410, 40, 40, YEL_RGB]), 0.1);
  b.step(makeFrame(), 0.2 + cfg.carryTimeout);
  check('color', 'carry timeout -> BACK_OFF', b.state === State.BACK_OFF, `state=${b.state}`);

  // Lost item timeout
  [b, cfg] = newBrain();
  b.step(makeFrame([300, 200, 40, 40, YEL_RGB]), 0);
  b.step(makeFrame(), 0.1 + cfg.lostTimeout);
  check('color', 'lost item -> SEARCH', b.state === State.SEARCH, `state=${b.state}`);

  // --- Floor mode tests ---
  const newFloorBrain = (): [Brain, EcoBotConfig] => {
    const fCfg = createConfig({ finder: 'floor' });
    return [new Brain(fCfg, new ColorDetector(fCfg), new StubML()), fCfg];
  };

  [b, cfg] = newFloorBrain();
  [vx, vz] = b.step(makeFloorFrame(), 0);
  check(
    'floor',
    'floor mode: empty noisy floor + wall = no false item',
    b.state === State.SEARCH,
    `state=${b.state}`
  );

  b.step(makeFloorFrame([20, 150, 560, 300, YEL_RGB]), 0.05);
  check(
    'floor',
    'floor mode: big yellow sheet is not an item',
    b.state === State.SEARCH,
    `state=${b.state}`
  );

  // BGR (30, 60, 150) -> RGB (150, 60, 30)
  const BROWN_RGB: [number, number, number] = [150, 60, 30];
  b.step(makeFloorFrame([450, 280, 50, 50, BROWN_RGB]), 0.1);
  check(
    'floor',
    'floor mode: uncoloured item found and classified',
    b.state === State.APPROACH && b.label === 'paper',
    `state=${b.state}, label=${b.label}`
  );

  [vx, vz] = b.step(makeFloorFrame([450, 280, 50, 50, BROWN_RGB]), 0.2);
  check(
    'floor',
    'floor mode: steers right towards it',
    vx > 0 && vz < 0,
    `vx=${vx.toFixed(2)}, vz=${vz.toFixed(2)}`
  );

  b.step(makeFloorFrame([300, 410, 50, 40, BROWN_RGB]), 0.3);
  check(
    'floor',
    'floor mode: item low in view -> CARRY (paper)',
    b.state === State.CARRY && b.label === 'paper',
    `state=${b.state}, label=${b.label}`
  );

  [vx, vz] = b.step(makeFloorFrame([20, 150, 300, 250, BLU_RGB]), 0.4);
  check(
    'floor',
    'floor mode: paper goes to the BLUE sheet',
    vx > 0 && vz > 0,
    `vx=${vx.toFixed(2)}, vz=${vz.toFixed(2)}`
  );

  [b, cfg] = newFloorBrain();
  b.step(makeFloorFrame([100, 30, 60, 60, BROWN_RGB]), 0);
  check(
    'floor',
    'floor mode: things above the horizon line ignored',
    b.state === State.SEARCH,
    `state=${b.state}`
  );

  return results;
}
