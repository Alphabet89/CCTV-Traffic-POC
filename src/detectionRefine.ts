import type { DetectedObject } from '@tensorflow-models/coco-ssd';
import type { DetectionRuntimeConfig } from './detectionTuning';
import { DEFAULT_DETECTION_RUNTIME_CONFIG } from './detectionTuning';

/** Backwards-compatible defaults for one-off calls (prefer passing full config from App). */
export const DETECT_MAX_BOXES = DEFAULT_DETECTION_RUNTIME_CONFIG.detectMaxBoxes;
export const DETECT_MIN_SCORE = DEFAULT_DETECTION_RUNTIME_CONFIG.detectMinScore;

const VEHICLE_CLASSES = new Set(['car', 'truck', 'bus', 'motorcycle']);

const SCREEN_DEVICE_CLASSES = new Set([
  'tv',
  'laptop',
  'cell phone',
  'keyboard',
  'remote',
  'microwave',
  'oven',
  'clock',
]);

function bboxArea(bbox: [number, number, number, number]): number {
  return Math.max(0, bbox[2]) * Math.max(0, bbox[3]);
}

/** IoU for axis-aligned boxes [x, y, w, h] in the same coordinate space (e.g. image pixels). */
export function bboxIou(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const [ax, ay, aw, ah] = a;
  const [bx, by, bw, bh] = b;
  const x1 = Math.max(ax, bx);
  const y1 = Math.max(ay, by);
  const x2 = Math.min(ax + aw, bx + bw);
  const y2 = Math.min(ay + ah, by + bh);
  const iw = Math.max(0, x2 - x1);
  const ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  const union = aw * ah + bw * bh - inter;
  return union > 1e-6 ? inter / union : 0;
}

function looksLikeWideSignageOrScreen(
  bb: [number, number, number, number],
  frac: number,
  score: number
): boolean {
  const [, , w, h] = bb;
  const wh = w / Math.max(h, 1e-6);
  if (wh >= 3.5 && frac >= 0.01) return true;
  if (wh >= 2.75 && frac >= 0.038) return true;
  if (wh >= 2.35 && frac >= 0.07 && score < 0.46) return true;
  if (wh >= 2.15 && frac >= 0.11 && score < 0.52) return true;
  return false;
}

function looksLikeTrashOrBagBlob(
  bb: [number, number, number, number],
  frac: number,
  score: number
): boolean {
  const [, , w, h] = bb;
  const wh = w / Math.max(h, 1e-6);
  if (frac < 0.0009 && score < 0.26) return true;
  if (frac < 0.002 && wh >= 0.5 && wh <= 2.1 && score < 0.25) return true;
  if (frac < 0.0014 && wh >= 0.45 && wh <= 2.4 && score < 0.22) return true;
  return false;
}

function personOverlapsScreenOrDevice(
  personBb: [number, number, number, number],
  predictions: DetectedObject[],
  minIou: number
): boolean {
  for (const o of predictions) {
    if (o.class === 'person' || !SCREEN_DEVICE_CLASSES.has(o.class)) continue;
    if (bboxIou(personBb, o.bbox as [number, number, number, number]) >= minIou) {
      return true;
    }
  }
  return false;
}

function nmsDedup(
  items: DetectedObject[],
  iouThreshold: number
): DetectedObject[] {
  const sorted = [...items].sort((a, b) => b.score - a.score);
  const keep: DetectedObject[] = [];
  for (const item of sorted) {
    const bb = item.bbox as [number, number, number, number];
    if (
      keep.every(
        (k) => bboxIou(bb, k.bbox as [number, number, number, number]) < iouThreshold
      )
    ) {
      keep.push(item);
    }
  }
  return keep;
}

export function refineDetectedObjects(
  predictions: DetectedObject[],
  frameWidth: number,
  frameHeight: number,
  config: DetectionRuntimeConfig = DEFAULT_DETECTION_RUNTIME_CONFIG
): { humans: DetectedObject[]; vehicles: DetectedObject[]; forOverlay: DetectedObject[] } {
  const c = config;

  if (
    !Number.isFinite(frameWidth) ||
    !Number.isFinite(frameHeight) ||
    frameWidth < 2 ||
    frameHeight < 2
  ) {
    const humans = nmsDedup(
      predictions
        .filter((p) => p.class === 'person' && p.score >= c.fallbackPersonMinScore)
        .filter(
          (p) =>
            !personOverlapsScreenOrDevice(
              p.bbox as [number, number, number, number],
              predictions,
              c.personScreenOverlapIou
            )
        ),
      c.fallbackNmsIou
    );
    const vehicles = nmsDedup(
      predictions.filter(
        (p) => VEHICLE_CLASSES.has(p.class) && p.score >= c.fallbackVehicleMinScore
      ),
      c.fallbackNmsIou
    );
    return { humans, vehicles, forOverlay: [...humans, ...vehicles] };
  }

  const frameArea = Math.max(1, frameWidth * frameHeight);

  const personCand = predictions.filter((p) => p.class === 'person');
  const vehicleCand = predictions.filter((p) => VEHICLE_CLASSES.has(p.class));

  const personScoreMin = (frac: number) => {
    if (frac < c.personSmallBoxFrac) return c.personScoreSmall;
    if (frac < c.personMediumBoxFrac) return c.personScoreMedium;
    return c.personScoreLarge;
  };

  const vehicleScoreMin = (frac: number) => {
    if (frac < c.vehicleSmallBoxFrac) return c.vehicleScoreSmall;
    if (frac < c.vehicleMediumBoxFrac) return c.vehicleScoreMedium;
    return c.vehicleScoreLarge;
  };

  const keepPerson = (p: DetectedObject): boolean => {
    const bb = p.bbox as [number, number, number, number];
    const frac = bboxArea(bb) / frameArea;
    if (frac < c.minPersonAreaFrac || frac > c.maxPersonAreaFrac) return false;
    if (p.score < personScoreMin(frac)) return false;
    if (looksLikeWideSignageOrScreen(bb, frac, p.score)) return false;
    if (looksLikeTrashOrBagBlob(bb, frac, p.score)) return false;
    return true;
  };

  const keepVehicle = (p: DetectedObject): boolean => {
    const bb = p.bbox as [number, number, number, number];
    const frac = bboxArea(bb) / frameArea;
    if (frac < c.minVehicleAreaFrac || frac > c.maxVehicleAreaFrac) return false;
    return p.score >= vehicleScoreMin(frac);
  };

  const humansAfterShape = personCand.filter(keepPerson);
  const humansNoScreen = humansAfterShape.filter(
    (p) =>
      !personOverlapsScreenOrDevice(
        p.bbox as [number, number, number, number],
        predictions,
        c.personScreenOverlapIou
      )
  );
  const humans = nmsDedup(humansNoScreen, c.personNmsIou);
  const vehicles = nmsDedup(vehicleCand.filter(keepVehicle), c.vehicleNmsIou);

  return { humans, vehicles, forOverlay: [...humans, ...vehicles] };
}
