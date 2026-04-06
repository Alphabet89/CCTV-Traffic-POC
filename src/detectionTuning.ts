/**
 * User-tunable detection + live-tracking parameters (persisted in localStorage).
 */

export const DETECTION_CONFIG_STORAGE_KEY = 'cctv-traffic-detection-config-v1';

export interface DetectionRuntimeConfig {
  detectMaxBoxes: number;
  detectMinScore: number;
  /** Merge IoU when combining original + augmented COCO-SSD passes (lower = merge more). */
  augmentMergeLayerIou: number;

  personSmallBoxFrac: number;
  personMediumBoxFrac: number;
  vehicleSmallBoxFrac: number;
  vehicleMediumBoxFrac: number;

  personScoreLarge: number;
  personScoreMedium: number;
  personScoreSmall: number;

  vehicleScoreLarge: number;
  vehicleScoreMedium: number;
  vehicleScoreSmall: number;

  minPersonAreaFrac: number;
  maxPersonAreaFrac: number;
  minVehicleAreaFrac: number;
  maxVehicleAreaFrac: number;

  personNmsIou: number;
  vehicleNmsIou: number;

  /** Suppress "person" if IoU with tv/laptop/phone etc. exceeds this. */
  personScreenOverlapIou: number;

  fallbackPersonMinScore: number;
  fallbackVehicleMinScore: number;
  fallbackNmsIou: number;

  liveTracking: {
    confirmationFrames: number;
    iouMatchMin: number;
    maxMissingMs: number;
    humanDistMinPx: number;
    humanDistFrac: number;
    vehicleDistMinPx: number;
    vehicleDistFrac: number;
  };
}

export const DEFAULT_DETECTION_RUNTIME_CONFIG: DetectionRuntimeConfig = {
  detectMaxBoxes: 150,
  detectMinScore: 0.075,
  augmentMergeLayerIou: 0.36,

  personSmallBoxFrac: 0.005,
  personMediumBoxFrac: 0.022,
  vehicleSmallBoxFrac: 0.004,
  vehicleMediumBoxFrac: 0.014,

  personScoreLarge: 0.25,
  personScoreMedium: 0.19,
  personScoreSmall: 0.15,

  vehicleScoreLarge: 0.2,
  vehicleScoreMedium: 0.14,
  vehicleScoreSmall: 0.1,

  minPersonAreaFrac: 0.00008,
  maxPersonAreaFrac: 0.68,
  minVehicleAreaFrac: 0.00006,
  maxVehicleAreaFrac: 0.95,

  personNmsIou: 0.52,
  vehicleNmsIou: 0.54,

  personScreenOverlapIou: 0.16,

  fallbackPersonMinScore: 0.22,
  fallbackVehicleMinScore: 0.18,
  fallbackNmsIou: 0.52,

  liveTracking: {
    confirmationFrames: 3,
    iouMatchMin: 0.08,
    maxMissingMs: 6000,
    humanDistMinPx: 300,
    humanDistFrac: 0.26,
    vehicleDistMinPx: 400,
    vehicleDistFrac: 0.34,
  },
};

function deepMerge(
  base: DetectionRuntimeConfig,
  patch: Partial<DetectionRuntimeConfig> & { liveTracking?: Partial<DetectionRuntimeConfig['liveTracking']> }
): DetectionRuntimeConfig {
  return {
    ...base,
    ...patch,
    liveTracking: {
      ...base.liveTracking,
      ...(patch.liveTracking ?? {}),
    },
  };
}

export function loadDetectionConfig(): DetectionRuntimeConfig {
  try {
    const raw = localStorage.getItem(DETECTION_CONFIG_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_DETECTION_RUNTIME_CONFIG };
    const p = JSON.parse(raw) as Partial<DetectionRuntimeConfig>;
    return deepMerge(DEFAULT_DETECTION_RUNTIME_CONFIG, p);
  } catch {
    return { ...DEFAULT_DETECTION_RUNTIME_CONFIG };
  }
}

export function saveDetectionConfig(config: DetectionRuntimeConfig): void {
  try {
    localStorage.setItem(DETECTION_CONFIG_STORAGE_KEY, JSON.stringify(config));
  } catch {
    /* ignore quota */
  }
}

export type AugmentDetectPick = Pick<
  DetectionRuntimeConfig,
  'detectMaxBoxes' | 'detectMinScore' | 'augmentMergeLayerIou'
>;
