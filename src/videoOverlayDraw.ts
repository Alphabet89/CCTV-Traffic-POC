import type { DetectedObject } from '@tensorflow-models/coco-ssd';

const VEHICLE_CLASSES = ['car', 'truck', 'bus', 'motorcycle'] as const;

/**
 * Draw human (green) and vehicle (blue) boxes in **video pixel** coordinates
 * (full-frame canvas matching videoWidth × videoHeight).
 */
export function drawHumanVehicleBoxesVideoPixels(
  ctx: CanvasRenderingContext2D,
  videoWidth: number,
  videoHeight: number,
  predictions: DetectedObject[]
): void {
  const lw = Math.max(2, Math.round(Math.max(videoWidth, videoHeight) / 500));
  const fs = Math.max(12, Math.round(videoHeight / 52));
  ctx.lineWidth = lw;
  ctx.font = `bold ${fs}px sans-serif`;

  for (const p of predictions) {
    const isPerson = p.class === 'person';
    const isVehicle = (VEHICLE_CLASSES as readonly string[]).includes(p.class);
    if (!isPerson && !isVehicle) continue;
    const [x, y, w, h] = p.bbox as [number, number, number, number];
    ctx.strokeStyle = isPerson ? '#22c55e' : '#3b82f6';
    ctx.fillStyle = isPerson ? '#22c55e' : '#3b82f6';
    ctx.strokeRect(x, y, w, h);
    const label = isPerson ? 'Human' : p.class;
    ctx.fillText(label, x, y > fs + 2 ? y - 4 : fs + 2);
  }
}

/**
 * Letterboxed overlay on top of a displayed `<video>` (matches `object-contain` layout).
 */
export function drawHumanVehicleBoxesLetterboxed(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  predictions: DetectedObject[]
): void {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const cw = video.clientWidth;
  const ch = video.clientHeight;
  if (!vw || !vh || !cw || !ch) return;

  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const scale = Math.min(cw / vw, ch / vh);
  const dispW = vw * scale;
  const dispH = vh * scale;
  const offsetX = (cw - dispW) / 2;
  const offsetY = (ch - dispH) / 2;

  ctx.clearRect(0, 0, cw, ch);
  ctx.lineWidth = Math.max(2, Math.round(Math.max(cw, ch) / 400));
  ctx.font = 'bold 11px sans-serif';

  for (const p of predictions) {
    const isPerson = p.class === 'person';
    const isVehicle = (VEHICLE_CLASSES as readonly string[]).includes(p.class);
    if (!isPerson && !isVehicle) continue;
    const [x, y, w, h] = p.bbox as [number, number, number, number];
    const sx = offsetX + x * scale;
    const sy = offsetY + y * scale;
    const sw = w * scale;
    const sh = h * scale;
    ctx.strokeStyle = isPerson ? '#22c55e' : '#3b82f6';
    ctx.fillStyle = isPerson ? '#22c55e' : '#3b82f6';
    ctx.strokeRect(sx, sy, sw, sh);
    const label = isPerson ? 'Human' : p.class;
    ctx.fillText(label, sx, sy > 14 ? sy - 4 : 12);
  }
}
