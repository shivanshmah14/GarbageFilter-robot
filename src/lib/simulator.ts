import { State } from './ecobot';

export interface SimItem {
  id: number;
  x: number; // meters in arena (0..4.0)
  y: number; // meters in arena (0..3.0)
  kind: 'plastic' | 'paper' | 'cardboard' | 'bottle';
  colorRgb: [number, number, number];
  radius: number; // meters
  deposited: boolean;
}

export interface SimZone {
  label: 'plastic' | 'paper';
  colorName: 'yellow' | 'blue';
  colorRgb: [number, number, number];
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface SimWorld {
  width: number;
  height: number;
  robot: {
    x: number;
    y: number;
    heading: number; // radians, 0 = +x, +pi/2 = +y (down in top-down view)
    carryingId: number | null;
  };
  zones: SimZone[];
  items: SimItem[];
  nextId: number;
}

export function createDefaultWorld(): SimWorld {
  return {
    width: 4.0,
    height: 3.0,
    robot: {
      x: 2.0,
      y: 1.5,
      heading: -0.4,
      carryingId: null,
    },
    zones: [
      {
        label: 'plastic',
        colorName: 'yellow',
        colorRgb: [245, 225, 20],
        x: 0.25,
        y: 0.25,
        w: 0.85,
        h: 0.75,
      },
      {
        label: 'paper',
        colorName: 'blue',
        colorRgb: [25, 75, 235],
        x: 2.9,
        y: 2.0,
        w: 0.85,
        h: 0.75,
      },
    ],
    items: [
      { id: 1, x: 2.75, y: 1.15, kind: 'plastic', colorRgb: [250, 230, 15], radius: 0.08, deposited: false },
      { id: 2, x: 1.25, y: 2.15, kind: 'paper', colorRgb: [20, 70, 240], radius: 0.085, deposited: false },
      { id: 3, x: 2.85, y: 0.75, kind: 'plastic', colorRgb: [245, 220, 20], radius: 0.075, deposited: false },
      { id: 4, x: 1.05, y: 1.2, kind: 'paper', colorRgb: [30, 80, 230], radius: 0.08, deposited: false },
    ],
    nextId: 5,
  };
}

export function stepSimPhysics(
  world: SimWorld,
  vx: number,
  vz: number,
  state: State,
  dt: number
) {
  const r = world.robot;
  // +vz is left turn -> decreases angle in +y-down canvas coordinates
  r.heading -= vz * dt;
  const speedScale = 2.0; // slightly brisker sim pace so cycles complete smoothly
  r.x += Math.cos(r.heading) * vx * speedScale * dt;
  r.y += Math.sin(r.heading) * vx * speedScale * dt;

  // Keep robot inside arena walls
  const margin = 0.22;
  r.x = Math.max(margin, Math.min(world.width - margin, r.x));
  r.y = Math.max(margin, Math.min(world.height - margin, r.y));

  // Sweeper capture / release logic synced to Brain state
  const sweeperX = r.x + Math.cos(r.heading) * 0.22;
  const sweeperY = r.y + Math.sin(r.heading) * 0.22;

  if (state === State.CARRY && r.carryingId === null) {
    // Pick up nearest non-deposited item near sweeper
    let best: SimItem | null = null;
    let bestDist = 0.45;
    for (const item of world.items) {
      if (item.deposited) continue;
      const d = Math.hypot(item.x - sweeperX, item.y - sweeperY);
      if (d < bestDist) {
        bestDist = d;
        best = item;
      }
    }
    if (best) {
      r.carryingId = best.id;
    }
  }

  if (r.carryingId !== null) {
    const carried = world.items.find((it) => it.id === r.carryingId);
    if (carried) {
      if (state === State.CARRY || state === State.DEPOSIT) {
        carried.x = sweeperX;
        carried.y = sweeperY;
      } else if (state === State.BACK_OFF || state === State.TURN_AROUND || state === State.SEARCH) {
        carried.deposited = true;
        r.carryingId = null;
      }
    } else {
      r.carryingId = null;
    }
  }
}

/**
 * Render a 320x240 first-person perspective camera view from the robot's front camera.
 * Top 35% is wall/horizon; bottom 65% is grey floor with drop-zone sheets and items.
 */
export function renderRobotCamera(
  world: SimWorld,
  canvas: HTMLCanvasElement
): ImageData {
  const W = canvas.width;
  const H = canvas.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  const horizonY = Math.floor(H * 0.34);

  // Wall / ceiling band
  ctx.fillStyle = '#dcdcdc';
  ctx.fillRect(0, 0, W, horizonY);
  // Subtle baseboard line
  ctx.fillStyle = '#9ca3af';
  ctx.fillRect(0, horizonY - 3, W, 3);
  // Floor
  ctx.fillStyle = '#5a5f66';
  ctx.fillRect(0, horizonY, W, H - horizonY);

  const rx = world.robot.x;
  const ry = world.robot.y;
  const cosH = Math.cos(world.robot.heading);
  const sinH = Math.sin(world.robot.heading);
  const camHeight = 0.24;
  const focal = W * 0.85;

  const projectPoint = (wx: number, wy: number, wz = 0) => {
    const dx = wx - rx;
    const dy = wy - ry;
    const fwd = dx * cosH + dy * sinH;
    const right = -dx * sinH + dy * cosH;
    if (fwd <= 0.08) return null;
    const sx = W / 2 + (right / fwd) * focal;
    const sy = horizonY + ((camHeight - wz) / fwd) * focal * 0.72;
    return { sx, sy, fwd };
  };

  // Draw drop-zone sheets as projected quads on the floor
  for (const z of world.zones) {
    const corners = [
      projectPoint(z.x, z.y, 0),
      projectPoint(z.x + z.w, z.y, 0),
      projectPoint(z.x + z.w, z.y + z.h, 0),
      projectPoint(z.x, z.y + z.h, 0),
    ];
    // Clip/skip only if all corners are behind camera
    const visible = corners.filter((c): c is NonNullable<typeof c> => c !== null);
    if (visible.length < 3) {
      // Check if robot is directly over or right in front of the sheet
      const center = projectPoint(z.x + z.w / 2, z.y + z.h / 2, 0);
      if (!center && Math.hypot(rx - (z.x + z.w / 2), ry - (z.y + z.h / 2)) < 0.9) {
        // Fill lower portion when very close to sheet
        ctx.fillStyle = `rgb(${z.colorRgb[0]}, ${z.colorRgb[1]}, ${z.colorRgb[2]})`;
        ctx.fillRect(0, horizonY + 12, W, H - horizonY - 12);
      }
      continue;
    }

    // Clamp partially-behind corners by projecting along edge if needed
    const pts: Array<{ sx: number; sy: number }> = [];
    const rawPts: Array<[number, number]> = [
      [z.x, z.y],
      [z.x + z.w, z.y],
      [z.x + z.w, z.y + z.h],
      [z.x, z.y + z.h],
    ];
    for (let i = 0; i < 4; i++) {
      const [px, py] = rawPts[i];
      const dx = px - rx;
      const dy = py - ry;
      const fwd = Math.max(0.12, dx * cosH + dy * sinH);
      const right = -dx * sinH + dy * cosH;
      pts.push({
        sx: W / 2 + (right / fwd) * focal,
        sy: horizonY + (camHeight / fwd) * focal * 0.72,
      });
    }

    ctx.fillStyle = `rgb(${z.colorRgb[0]}, ${z.colorRgb[1]}, ${z.colorRgb[2]})`;
    ctx.beginPath();
    ctx.moveTo(pts[0].sx, pts[0].sy);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
    ctx.closePath();
    ctx.fill();
  }

  // Draw items sorted back-to-front
  const projectedItems = world.items
    .filter((it) => it.id !== world.robot.carryingId)
    .map((it) => ({ it, p: projectPoint(it.x, it.y, it.radius * 0.65) }))
    .filter((entry): entry is { it: SimItem; p: { sx: number; sy: number; fwd: number } } => entry.p !== null)
    .sort((a, b) => b.p.fwd - a.p.fwd);

  for (const { it, p } of projectedItems) {
    const size = Math.max(4, (it.radius / p.fwd) * focal * 0.9);
    const w = size * 1.4;
    const h = size * 1.1;
    const x = p.sx - w / 2;
    const y = Math.min(H - h * 0.5, p.sy - h / 2);
    if (x + w < 0 || x > W || y > H || y + h < horizonY) continue;
    ctx.fillStyle = `rgb(${it.colorRgb[0]}, ${it.colorRgb[1]}, ${it.colorRgb[2]})`;
    ctx.fillRect(x, y, w, h);
  }

  return ctx.getImageData(0, 0, W, H);
}
