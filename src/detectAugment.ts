import type { DetectedObject, ObjectDetection } from '@tensorflow-models/coco-ssd';
import { bboxIou } from './detectionRefine';
import type { AugmentDetectPick } from './detectionTuning';

function getFrameSize(
  source: HTMLImageElement | HTMLVideoElement
): { w: number; h: number } {
  if (source instanceof HTMLVideoElement) {
    return { w: source.videoWidth, h: source.videoHeight };
  }
  return { w: source.naturalWidth, h: source.naturalHeight };
}

/** Merge overlapping boxes from multiple passes (same class); keep best score. */
function mergeLayersByClass(
  layers: DetectedObject[][],
  mergeIou: number
): DetectedObject[] {
  const byClass = new Map<string, DetectedObject[]>();
  for (const layer of layers) {
    for (const p of layer) {
      const list = byClass.get(p.class) ?? [];
      list.push(p);
      byClass.set(p.class, list);
    }
  }
  const out: DetectedObject[] = [];
  for (const items of byClass.values()) {
    const sorted = [...items].sort((a, b) => b.score - a.score);
    const keep: DetectedObject[] = [];
    for (const item of sorted) {
      const bb = item.bbox as [number, number, number, number];
      if (
        keep.every(
          (k) => bboxIou(bb, k.bbox as [number, number, number, number]) < mergeIou
        )
      ) {
        keep.push(item);
      }
    }
    out.push(...keep);
  }
  return out;
}

/**
 * Runs COCO-SSD on the original frame plus canvas variants tuned for:
 * - Overexposed / blown highlights (vehicles): lower brightness, higher contrast
 * - Flat / low-contrast seated figures: lift brightness & contrast slightly
 *
 * Merges results so a miss on one pass can be recovered from another.
 */
export async function detectWithAugmentedPasses(
  model: ObjectDetection,
  source: HTMLImageElement | HTMLVideoElement,
  tuning: AugmentDetectPick
): Promise<DetectedObject[]> {
  const maxNumBoxes = tuning.detectMaxBoxes;
  const minScore = tuning.detectMinScore;
  const mergeIou = tuning.augmentMergeLayerIou;

  const { w, h } = getFrameSize(source);
  if (w < 8 || h < 8) {
    return model.detect(source, maxNumBoxes, minScore);
  }

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return model.detect(source, maxNumBoxes, minScore);
  }

  const runFiltered = async (filter: string): Promise<DetectedObject[]> => {
    ctx.save();
    ctx.filter = filter;
    ctx.drawImage(source, 0, 0, w, h);
    ctx.restore();
    ctx.filter = 'none';
    return model.detect(canvas, maxNumBoxes, minScore);
  };

  const [raw, crushHighlights, liftMids] = await Promise.all([
    model.detect(source, maxNumBoxes, minScore),
    runFiltered('brightness(0.68) contrast(1.38) saturate(1.15)'),
    runFiltered('brightness(1.14) contrast(1.12) saturate(1.05)'),
  ]);

  return mergeLayersByClass([raw, crushHighlights, liftMids], mergeIou);
}
