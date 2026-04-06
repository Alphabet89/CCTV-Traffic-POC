import React, { useState, useEffect, useRef } from 'react';
import { 
  Camera, 
  Upload, 
  Activity, 
  History, 
  Settings, 
  AlertCircle, 
  CheckCircle2, 
  Play, 
  Pause, 
  RefreshCw,
  User,
  Car,
  Download,
  X,
} from 'lucide-react';
import { 
  LineChart, 
  Line, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer,
  AreaChart,
  Area
} from 'recharts';
import { motion, AnimatePresence } from 'motion/react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { refineDetectedObjects, bboxIou } from './detectionRefine';
import { detectWithAugmentedPasses } from './detectAugment';
import {
  loadDetectionConfig,
  saveDetectionConfig,
  DEFAULT_DETECTION_RUNTIME_CONFIG,
  type DetectionRuntimeConfig,
} from './detectionTuning';
import {
  drawHumanVehicleBoxesLetterboxed,
  drawHumanVehicleBoxesVideoPixels,
} from './videoOverlayDraw';

// --- Types ---
interface CameraConfig {
  id: number;
  url: string;
  name: string;
  isActive: boolean;
  status?: 'active' | 'inactive';
}

interface DetectionResult {
  humanCount: number;
  vehicleCount: number;
  timestamp: string;
  cameraName?: string;
  /** Camera capture vs manual file analysis — controls where counts are shown in the UI */
  source?: 'camera' | 'manual-video';
}

interface CameraLatestCounts {
  currentHumans: number;
  totalHumans: number;
  currentVehicles: number;
  totalVehicles: number;
  timestamp: string;
}

interface HistoryItem {
  timestamp: string;
  humanCount: number;
  vehicleCount: number;
}

// --- App Component ---
export default function App() {
  const [activeTab, setActiveTab] = useState<'dashboard' | 'cameras'>('dashboard');
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [cameras, setCameras] = useState<CameraConfig[]>([]);
  const [latestCounts, setLatestCounts] = useState<Record<number, CameraLatestCounts>>({});
  const [isCheckingStatus, setIsCheckingStatus] = useState(false);
  const [selectedLiveCameraId, setSelectedLiveCameraId] = useState<number | null>(null);
  const [lastDetection, setLastDetection] = useState<DetectionResult | null>(null);
  const [isCapturing, setIsCapturing] = useState(false);
  const [isProcessingVideo, setIsProcessingVideo] = useState(false);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [model, setModel] = useState<cocoSsd.ObjectDetection | null>(null);
  const [status, setStatus] = useState<'idle' | 'loading' | 'error' | 'success'>('idle');
  const [error, setError] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [isTestingERP, setIsTestingERP] = useState(false);
  const [realtimeCount, setRealtimeCount] = useState(0);
  const [videoValidateMode, setVideoValidateMode] = useState(false);
  const [videoAnalysisSpeed, setVideoAnalysisSpeed] = useState<1 | 1.5 | 2>(1);
  const [showManualVideoOverlay, setShowManualVideoOverlay] = useState(true);
  const [isExportingOverlayVideo, setIsExportingOverlayVideo] = useState(false);
  const [exportOverlayProgress, setExportOverlayProgress] = useState(0);
  const [detectionConfig, setDetectionConfig] = useState<DetectionRuntimeConfig>(
    () => loadDetectionConfig()
  );
  const [showDetectionTuning, setShowDetectionTuning] = useState(false);
  const [loadedModelBase, setLoadedModelBase] = useState<string | null>(null);
  const detectionConfigRef = useRef(detectionConfig);

  const videoRef = useRef<HTMLVideoElement>(null);
  const uploadVideoCanvasRef = useRef<HTMLCanvasElement>(null);
  const liveImageRef = useRef<HTMLImageElement>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const detectionLoopRef = useRef<number | null>(null);
  type TrackedEntity = {
    id: number;
    x: number;
    y: number;
    lastBbox: [number, number, number, number];
    lastSeen: number;
    framesCount: number;
    isCounted: boolean;
  };
  const trackedPeopleRef = useRef<TrackedEntity[]>([]);
  const trackedVehiclesRef = useRef<TrackedEntity[]>([]);
  const nextPersonIdRef = useRef(1);
  const nextVehicleIdRef = useRef(1);

  useEffect(() => {
    detectionConfigRef.current = detectionConfig;
  }, [detectionConfig]);

  useEffect(() => {
    saveDetectionConfig(detectionConfig);
  }, [detectionConfig]);

  // Load COCO-SSD Model on mount
  useEffect(() => {
    async function initModel() {
      try {
        setStatus('loading');
        await tf.ready();
        const base = 'mobilenet_v2' as const;
        const loadedModel = await cocoSsd.load({ base });
        setLoadedModelBase(base);
        setModel(loadedModel);
        setStatus('success');
      } catch (err) {
        console.error("Failed to load model:", err);
        setStatus('error');
        setError("Failed to load detection model. Please check your internet connection.");
      }
    }
    initModel();
    fetchHistory();
    fetchCameras();
    fetchLatestCounts();
  }, []);

  // Real-time detection loop for live stream
  useEffect(() => {
    if (activeTab === 'dashboard' && selectedLiveCameraId && model) {
      // Reset tracking when camera changes
      trackedPeopleRef.current = [];
      trackedVehiclesRef.current = [];
      nextPersonIdRef.current = 1;
      nextVehicleIdRef.current = 1;
      
      startLiveDetection();
    } else {
      stopLiveDetection();
    }
    return () => stopLiveDetection();
  }, [activeTab, selectedLiveCameraId, model]);

  const startLiveDetection = () => {
    if (detectionLoopRef.current) return;
    
    const runDetection = async () => {
      if (!model || !liveImageRef.current || !liveCanvasRef.current || !selectedLiveCameraId) {
        detectionLoopRef.current = requestAnimationFrame(runDetection);
        return;
      }

      const img = liveImageRef.current;
      const canvas = liveCanvasRef.current;
      
      if (img.complete && img.naturalWidth > 0) {
        canvas.width = img.clientWidth;
        canvas.height = img.clientHeight;
        const ctx = canvas.getContext('2d');
        
        if (ctx) {
          try {
            const cfg = detectionConfigRef.current;
            const raw = await detectWithAugmentedPasses(model, img, cfg);
            const { humans, vehicles } = refineDetectedObjects(
              raw,
              img.naturalWidth,
              img.naturalHeight,
              cfg
            );
            
            setRealtimeCount(humans.length);

            const lt = detectionConfigRef.current.liveTracking;
            const smallerDim = Math.min(img.naturalWidth, img.naturalHeight) || 1;
            const HUMAN_DIST_CAP = Math.max(
              lt.humanDistMinPx,
              smallerDim * lt.humanDistFrac
            );
            const VEHICLE_DIST_CAP = Math.max(
              lt.vehicleDistMinPx,
              smallerDim * lt.vehicleDistFrac
            );
            const IOU_MATCH_MIN = lt.iouMatchMin;
            const MAX_MISSING_TIME = lt.maxMissingMs;
            const CONFIRMATION_FRAMES = lt.confirmationFrames;
            const now = Date.now();

            const getCentroid = (bbox: [number, number, number, number]) => ({
              x: bbox[0] + bbox[2] / 2,
              y: bbox[1] + bbox[3] / 2,
            });

            type DetFrame = {
              centroid: { x: number; y: number };
              bbox: [number, number, number, number];
              score: number;
            };

            /** High-confidence detections claim tracks first → fewer duplicate tracks / double counts. */
            const matchTracksDetFirst = (
              tracks: TrackedEntity[],
              dets: DetFrame[],
              distCap: number,
              kind: 'human' | 'vehicle'
            ) => {
              const arr = kind === 'human' ? trackedPeopleRef : trackedVehiclesRef;
              const nextId = kind === 'human' ? nextPersonIdRef : nextVehicleIdRef;
              const usedDet = new Set<number>();
              const matchedTrackIdx = new Set<number>();

              const detOrder = dets
                .map((d, j) => ({ j, s: d.score }))
                .sort((a, b) => b.s - a.s)
                .map((x) => x.j);

              for (const j of detOrder) {
                if (usedDet.has(j)) continue;
                const d = dets[j];
                let bestTi = -1;
                let bestMetric = -1;

                tracks.forEach((t, ti) => {
                  if (matchedTrackIdx.has(ti)) return;
                  const iouVal = bboxIou(t.lastBbox, d.bbox);
                  const dist = Math.hypot(
                    t.x - d.centroid.x,
                    t.y - d.centroid.y
                  );
                  let metric = -1;
                  if (iouVal >= IOU_MATCH_MIN) {
                    metric = 1 + iouVal;
                  } else if (dist < distCap) {
                    metric = (1 - dist / distCap) * 0.55;
                  }
                  if (metric > bestMetric) {
                    bestMetric = metric;
                    bestTi = ti;
                  }
                });

                if (bestTi !== -1 && bestMetric > 0) {
                  matchedTrackIdx.add(bestTi);
                  usedDet.add(j);
                  const t = tracks[bestTi];
                  t.x = d.centroid.x;
                  t.y = d.centroid.y;
                  t.lastBbox = d.bbox;
                  t.lastSeen = now;
                  t.framesCount++;
                  if (!t.isCounted && t.framesCount >= CONFIRMATION_FRAMES) {
                    t.isCounted = true;
                    fetch(`/api/cameras/${selectedLiveCameraId}/increment`, {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({ type: kind }),
                    }).then(() => fetchLatestCounts());
                  }
                }
              }

              dets.forEach((d, j) => {
                if (usedDet.has(j)) return;
                arr.current.push({
                  id: nextId.current++,
                  x: d.centroid.x,
                  y: d.centroid.y,
                  lastBbox: d.bbox,
                  lastSeen: now,
                  framesCount: 1,
                  isCounted: false,
                });
              });
            };

            const humanFrames: DetFrame[] = humans.map((h) => {
              const bb = h.bbox as [number, number, number, number];
              return {
                bbox: bb,
                centroid: getCentroid(bb),
                score: h.score,
              };
            });
            const vehicleFrames: DetFrame[] = vehicles.map((v) => {
              const bb = v.bbox as [number, number, number, number];
              return {
                bbox: bb,
                centroid: getCentroid(bb),
                score: v.score,
              };
            });

            matchTracksDetFirst(
              trackedPeopleRef.current,
              humanFrames,
              HUMAN_DIST_CAP,
              'human'
            );
            matchTracksDetFirst(
              trackedVehiclesRef.current,
              vehicleFrames,
              VEHICLE_DIST_CAP,
              'vehicle'
            );

            trackedPeopleRef.current = trackedPeopleRef.current.filter(
              (p) => now - p.lastSeen < MAX_MISSING_TIME
            );
            trackedVehiclesRef.current = trackedVehiclesRef.current.filter(
              (v) => now - v.lastSeen < MAX_MISSING_TIME
            );

            // Update current counts on server
            fetch(`/api/cameras/${selectedLiveCameraId}/current`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ currentHumans: humans.length, currentVehicles: vehicles.length })
            });

            // --- Drawing ---
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.strokeStyle = '#00FF00';
            ctx.lineWidth = 2;
            ctx.font = 'bold 12px sans-serif';
            ctx.fillStyle = '#00FF00';
            
            // Draw tracked humans with IDs
            const scaleX = canvas.width / img.naturalWidth;
            const scaleY = canvas.height / img.naturalHeight;

            const drawBox = (
              bbox: [number, number, number, number],
              stroke: string,
              fill: string,
              label: string
            ) => {
              const [x, y, width, height] = bbox;
              const scaledX = x * scaleX;
              const scaledY = y * scaleY;
              const scaledW = width * scaleX;
              const scaledH = height * scaleY;
              ctx.strokeStyle = stroke;
              ctx.fillStyle = fill;
              ctx.strokeRect(scaledX, scaledY, scaledW, scaledH);
              ctx.fillText(label, scaledX, scaledY > 15 ? scaledY - 5 : 15);
            };

            humans.forEach((h) => {
              const bb = h.bbox as [number, number, number, number];
              let best: TrackedEntity | null = null;
              let bestI = 0;
              trackedPeopleRef.current.forEach((p) => {
                const i = bboxIou(bb, p.lastBbox);
                if (i > bestI) {
                  bestI = i;
                  best = p;
                }
              });
              const person = bestI >= 0.06 ? best : null;
              const label = person?.isCounted
                ? `ID: ${person.id}`
                : 'Confirming...';
              drawBox(bb, '#00FF00', '#00FF00', label);
            });

            vehicles.forEach((v) => {
              const bb = v.bbox as [number, number, number, number];
              let best: TrackedEntity | null = null;
              let bestI = 0;
              trackedVehiclesRef.current.forEach((t) => {
                const i = bboxIou(bb, t.lastBbox);
                if (i > bestI) {
                  bestI = i;
                  best = t;
                }
              });
              const veh = bestI >= 0.06 ? best : null;
              const label = veh?.isCounted ? `V:${veh.id}` : 'V:…';
              drawBox(bb, '#3b82f6', '#3b82f6', label);
            });
          } catch (err) {
            console.error("Detection error:", err);
          }
        }
      }
      detectionLoopRef.current = requestAnimationFrame(runDetection);
    };
    detectionLoopRef.current = requestAnimationFrame(runDetection);
  };

  const stopLiveDetection = () => {
    if (detectionLoopRef.current) {
      cancelAnimationFrame(detectionLoopRef.current);
      detectionLoopRef.current = null;
    }
    setRealtimeCount(0);
  };

  const fetchLatestCounts = async () => {
    try {
      const res = await fetch('/api/cameras/counts');
      const data = await res.json();
      setLatestCounts(data);
    } catch (err) {
      console.error("Failed to fetch latest counts:", err);
    }
  };

  const fetchCameras = async () => {
    try {
      const res = await fetch('/api/cameras');
      const data = await res.json();
      setCameras(data);
      // Set default selected camera if none selected
      if (data.length > 0 && !selectedLiveCameraId) {
        const firstActive = data.find((c: CameraConfig) => c.isActive);
        if (firstActive) setSelectedLiveCameraId(firstActive.id);
      }
    } catch (err) {
      console.error("Failed to fetch cameras:", err);
    }
  };

  const checkCameraStatus = async () => {
    setIsCheckingStatus(true);
    try {
      const res = await fetch('/api/cameras/status');
      const data = await res.json();
      setCameras(data);
    } catch (err) {
      console.error("Failed to check camera status:", err);
    } finally {
      setIsCheckingStatus(false);
    }
  };

  const saveCameras = async () => {
    setStatus('loading');
    try {
      const res = await fetch('/api/cameras', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ updatedCameras: cameras })
      });
      if (!res.ok) throw new Error("Failed to save cameras");
      setSuccessMessage("Camera configurations saved successfully");
      setTimeout(() => setSuccessMessage(null), 3000);
      checkCameraStatus();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setStatus('success');
    }
  };

  const handleCameraChange = (id: number, field: keyof CameraConfig, value: any) => {
    setCameras(prev => prev.map(c => c.id === id ? { ...c, [field]: value } : c));
  };

  const fetchHistory = async () => {
    try {
      const res = await fetch('/api/history');
      const data = await res.json();
      setHistory(data);
    } catch (err) {
      console.error("Failed to fetch history:", err);
    }
  };

  const handleCapture = async () => {
    setIsCapturing(true);
    setError(null);
    try {
      const res = await fetch('/api/trigger', { 
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cameraId: selectedLiveCameraId })
      });
      if (!res.ok) throw new Error("Failed to capture from HikVision");
      const data = await res.json();
      setLastDetection({ ...data, source: 'camera' });
      fetchHistory();
      fetchLatestCounts();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setIsCapturing(false);
    }
  };

  const handleVideoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      if (!file.type.startsWith('video/')) {
        setError("Please select a valid video file.");
        return;
      }
      const url = URL.createObjectURL(file);
      setVideoUrl(url);
      setLastDetection(null);
      setError(null);
    }
  };

  useEffect(() => {
    const v = videoRef.current;
    if (!v || isProcessingVideo || isExportingOverlayVideo) return;
    v.playbackRate = videoAnalysisSpeed;
  }, [videoAnalysisSpeed, videoUrl, isProcessingVideo, isExportingOverlayVideo]);

  const manualOverlayLastRunRef = useRef(0);

  useEffect(() => {
    const canvas = uploadVideoCanvasRef.current;
    const clearCanvas = () => {
      if (!canvas) return;
      const cx = canvas.getContext('2d');
      if (cx && canvas.width > 0) cx.clearRect(0, 0, canvas.width, canvas.height);
    };

    if (
      !showManualVideoOverlay ||
      !videoUrl ||
      !model ||
      status !== 'success' ||
      isExportingOverlayVideo ||
      isProcessingVideo
    ) {
      clearCanvas();
      return;
    }

    let cancelled = false;
    const video = videoRef.current;
    if (!video) return;

    const runOverlay = async () => {
      if (cancelled || isProcessingVideo) return;
      const v = videoRef.current;
      const c = uploadVideoCanvasRef.current;
      if (!v || !c || v.readyState < 2) return;
      const now = Date.now();
      if (now - manualOverlayLastRunRef.current < 300) return;
      manualOverlayLastRunRef.current = now;
      try {
        const cfg = detectionConfigRef.current;
        const raw = await detectWithAugmentedPasses(model, v, cfg);
        const { forOverlay } = refineDetectedObjects(
          raw,
          v.videoWidth,
          v.videoHeight,
          cfg
        );
        if (!cancelled && uploadVideoCanvasRef.current) {
          drawHumanVehicleBoxesLetterboxed(
            uploadVideoCanvasRef.current,
            v,
            forOverlay
          );
        }
      } catch {
        /* ignore frame drop */
      }
    };

    const onTime = () => {
      void runOverlay();
    };

    video.addEventListener('timeupdate', onTime);
    video.addEventListener('seeked', onTime);
    video.addEventListener('play', onTime);
    video.addEventListener('loadeddata', onTime);
    void runOverlay();

    return () => {
      cancelled = true;
      video.removeEventListener('timeupdate', onTime);
      video.removeEventListener('seeked', onTime);
      video.removeEventListener('play', onTime);
      video.removeEventListener('loadeddata', onTime);
      clearCanvas();
    };
  }, [
    showManualVideoOverlay,
    videoUrl,
    model,
    status,
    isProcessingVideo,
    isExportingOverlayVideo,
  ]);

  const saveManualVideoWithOverlay = async () => {
    if (!model || !videoRef.current || !videoUrl) return;
    const video = videoRef.current;
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (w < 8 || h < 8) {
      setError(
        'Video size not ready. Play the file once so metadata loads, then try Save again.'
      );
      return;
    }

    const duration = video.duration;
    if (!Number.isFinite(duration) || duration <= 0) {
      setError('Video duration not available yet.');
      return;
    }

    setIsExportingOverlayVideo(true);
    setExportOverlayProgress(0);
    setError(null);

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      setIsExportingOverlayVideo(false);
      return;
    }

    const fps = 12;
    const step = 1 / fps;
    const mimeTypes = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
    ];
    const mimeType =
      mimeTypes.find((m) => MediaRecorder.isTypeSupported(m)) || '';

    const stream = canvas.captureStream(fps);
    let recorder: MediaRecorder;
    try {
      recorder = mimeType
        ? new MediaRecorder(stream, {
            mimeType,
            videoBitsPerSecond: 2_500_000,
          })
        : new MediaRecorder(stream);
    } catch {
      setError('Video recording is not supported in this browser.');
      setIsExportingOverlayVideo(false);
      return;
    }

    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data);
    };
    const stopped = new Promise<void>((resolve) => {
      recorder.onstop = () => resolve();
    });

    recorder.start(250);

    const wasMuted = video.muted;
    const prevTime = video.currentTime;
    const wasPaused = video.paused;
    video.muted = true;
    video.pause();

    try {
      for (let t = 0; t < duration; t += step) {
        video.currentTime = Math.min(t, duration - 0.001);
        await new Promise<void>((r) => {
          const onSeeked = () => {
            video.removeEventListener('seeked', onSeeked);
            r();
          };
          video.addEventListener('seeked', onSeeked);
        });

        const cfg = detectionConfigRef.current;
        const raw = await detectWithAugmentedPasses(model, video, cfg);
        const { forOverlay } = refineDetectedObjects(raw, w, h, cfg);
        ctx.drawImage(video, 0, 0, w, h);
        drawHumanVehicleBoxesVideoPixels(ctx, w, h, forOverlay);

        setExportOverlayProgress(Math.min(100, Math.round((t / duration) * 100)));
        await new Promise((r) => setTimeout(r, Math.ceil(1000 / fps)));
      }
    } catch (e) {
      console.error(e);
      setError('Failed while encoding overlay video.');
    } finally {
      recorder.stop();
      await stopped;
      video.currentTime = prevTime;
      video.muted = wasMuted;
      if (!wasPaused) {
        void video.play().catch(() => {});
      }
    }

    const blob = new Blob(chunks, {
      type: recorder.mimeType || mimeType || 'video/webm',
    });
    if (blob.size < 256) {
      setError('Export produced an empty file. Try another browser or shorter video.');
      setIsExportingOverlayVideo(false);
      setExportOverlayProgress(0);
      return;
    }

    const blobUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = blobUrl;
    a.download = `traffic-overlay-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.webm`;
    a.click();
    URL.revokeObjectURL(blobUrl);

    setIsExportingOverlayVideo(false);
    setExportOverlayProgress(100);
    setSuccessMessage('Saved overlay video (WebM download).');
    setTimeout(() => setSuccessMessage(null), 5000);
  };

  const processVideo = async () => {
    if (!model || !videoRef.current) return;

    const video = videoRef.current;
    const canvas = uploadVideoCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx && canvas.width > 0) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    setIsProcessingVideo(true);
    setProgress(0);
    const duration = video.duration;
    if (!Number.isFinite(duration) || duration <= 0) {
      setError('Video duration is not available yet. Try again in a moment.');
      setIsProcessingVideo(false);
      return;
    }

    const nowIso = () => new Date().toISOString();
    const scanStartedAt = nowIso();
    setLastDetection({
      humanCount: 0,
      vehicleCount: 0,
      timestamp: scanStartedAt,
      source: 'manual-video',
    });

    let maxHumans = 0;
    let maxVehicles = 0;

    const step = 0.2;
    const frameDelayMs =
      videoValidateMode ? Math.round((step * 1000) / videoAnalysisSpeed) : 0;

    for (let t = 0; t < duration; t += step) {
      video.currentTime = t;
      await new Promise<void>((r) => {
        const onSeeked = () => {
          video.removeEventListener('seeked', onSeeked);
          r();
        };
        video.addEventListener('seeked', onSeeked);
      });

      const cfg = detectionConfigRef.current;
      const raw = await detectWithAugmentedPasses(model, video, cfg);
      const fw = video.videoWidth;
      const fh = video.videoHeight;
      const { humans: humObjs, vehicles: vehObjs, forOverlay } =
        refineDetectedObjects(raw, fw, fh, cfg);
      const humans = humObjs.length;
      const vehicles = vehObjs.length;

      maxHumans = Math.max(maxHumans, humans);
      maxVehicles = Math.max(maxVehicles, vehicles);

      setLastDetection({
        humanCount: maxHumans,
        vehicleCount: maxVehicles,
        timestamp: scanStartedAt,
        source: 'manual-video',
      });

      if (videoValidateMode && canvas) {
        drawHumanVehicleBoxesLetterboxed(canvas, video, forOverlay);
      }

      setProgress(Math.min(100, Math.round((t / duration) * 100)));

      if (frameDelayMs > 0) {
        await new Promise((r) => setTimeout(r, frameDelayMs));
      }
    }

    setLastDetection({
      humanCount: maxHumans,
      vehicleCount: maxVehicles,
      timestamp: nowIso(),
      source: 'manual-video',
    });
    setIsProcessingVideo(false);
    setProgress(100);
  };

  const clearManualVideoResult = () => {
    if (lastDetection?.source !== 'manual-video') return;
    setLastDetection(null);
    const canvas = uploadVideoCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx && canvas.width > 0) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  };

  const testERPNext = async () => {
    setIsTestingERP(true);
    setError(null);
    setSuccessMessage(null);
    try {
      const res = await fetch('/api/test-erpnext', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to test ERPNext");
      setSuccessMessage(data.message);
      setTimeout(() => setSuccessMessage(null), 5000);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setIsTestingERP(false);
    }
  };

  const useTestStream = () => {
    handleCameraChange(1, 'url', 'rtsp://rtspstream:9800f135935e612999086439e64e9e03@zephyr.rtsp.stream/movie');
    handleCameraChange(1, 'isActive', true);
    setSuccessMessage("Test stream loaded! Click 'Apply Changes' then go to Dashboard.");
  };

  const manualVideoStats = lastDetection?.source === 'manual-video' ? lastDetection : null;
  const countRows = Object.values(latestCounts) as CameraLatestCounts[];
  const cumulativeHumans = countRows.reduce((acc, curr) => acc + curr.totalHumans, 0);
  const cumulativeVehicles = countRows.reduce((acc, curr) => acc + curr.totalVehicles, 0);
  const statHumans = manualVideoStats ? manualVideoStats.humanCount : cumulativeHumans;
  const statVehicles = manualVideoStats ? manualVideoStats.vehicleCount : cumulativeVehicles;
  const showLivePanelDetection =
    lastDetection != null && lastDetection.source !== 'manual-video';

  return (
    <div className="min-h-screen bg-[#F5F5F0] text-[#141414] font-sans selection:bg-[#5A5A40] selection:text-white">
      {/* Header */}
      <header className="border-b border-[#141414]/10 bg-white/80 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-8">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-[#5A5A40] rounded-xl flex items-center justify-center text-white">
                <Camera size={20} />
              </div>
              <div>
                <h1 className="text-lg font-semibold tracking-tight">HikVision Analytics</h1>
                <p className="text-xs text-[#141414]/50 font-medium uppercase tracking-wider">Multi-Camera System</p>
              </div>
            </div>
            
            <nav className="hidden md:flex items-center gap-1 bg-[#141414]/5 p-1 rounded-xl">
              <button 
                onClick={() => setActiveTab('dashboard')}
                className={`px-4 py-1.5 rounded-lg text-xs font-bold uppercase tracking-widest transition-all ${activeTab === 'dashboard' ? 'bg-white text-[#141414] shadow-sm' : 'text-[#141414]/40 hover:text-[#141414]'}`}
              >
                Dashboard
              </button>
              <button 
                onClick={() => setActiveTab('cameras')}
                className={`px-4 py-1.5 rounded-lg text-xs font-bold uppercase tracking-widest transition-all ${activeTab === 'cameras' ? 'bg-white text-[#141414] shadow-sm' : 'text-[#141414]/40 hover:text-[#141414]'}`}
              >
                Cameras
              </button>
            </nav>
          </div>
          <div className="flex items-center gap-3 sm:gap-4 shrink-0">
            <button
              type="button"
              onClick={() => {
                if (status === 'success') setShowDetectionTuning(true);
              }}
              disabled={status !== 'success'}
              title={
                status === 'success'
                  ? 'Object detection model & tunable parameters'
                  : 'Available after the model loads'
              }
              className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold transition-opacity ${
                status === 'success'
                  ? 'bg-green-100 text-green-700 hover:opacity-90 cursor-pointer'
                  : 'bg-amber-100 text-amber-700 cursor-not-allowed opacity-90'
              }`}
            >
              {status === 'success' ? <CheckCircle2 size={14} /> : <RefreshCw size={14} className="animate-spin" />}
              {status === 'success' ? 'System Ready' : 'Loading Model...'}
            </button>
            <img
              src="/intas-logo.png"
              alt="INTAS"
              className="h-8 sm:h-9 md:h-10 w-auto max-w-[min(280px,42vw)] object-contain object-right"
            />
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-10">
        <AnimatePresence mode="wait">
          {activeTab === 'dashboard' ? (
            <motion.div 
              key="dashboard"
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: 20 }}
              className="grid grid-cols-1 lg:grid-cols-12 gap-8"
            >
              {/* Left Column: Controls & Live */}
              <div className="lg:col-span-5 space-y-8">
                
                {/* Live Camera Card */}
                <section className="bg-white rounded-3xl border border-[#141414]/10 overflow-hidden shadow-sm">
                  <div className="p-6 border-b border-[#141414]/5 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Activity size={18} className="text-[#5A5A40]" />
                      <h2 className="font-semibold">Live Stream & Analytics</h2>
                    </div>
                    <div className="flex gap-2">
                      <div className="flex items-center gap-2 px-3 py-1 bg-green-50 text-green-700 rounded-lg border border-green-100">
                        <User size={14} />
                        <span className="text-xs font-bold">Live: {realtimeCount}</span>
                      </div>
                      <button 
                        onClick={fetchCameras}
                        className="p-2 bg-[#141414]/5 text-[#141414]/40 rounded-xl hover:text-[#141414] transition-all"
                        title="Refresh Cameras"
                      >
                        <RefreshCw size={16} />
                      </button>
                      <select 
                        className="bg-[#141414]/5 border-none rounded-xl text-xs font-bold px-3 py-2 outline-none min-w-[160px] cursor-pointer hover:bg-[#141414]/10 transition-all"
                        value={selectedLiveCameraId || ""}
                        onChange={(e) => setSelectedLiveCameraId(e.target.value ? parseInt(e.target.value) : null)}
                      >
                        <option value="">No Camera Selected</option>
                        {cameras.map(c => (
                          <option key={c.id} value={c.id} disabled={!c.isActive}>
                            {c.name} {!c.isActive ? '(Inactive)' : ''}
                          </option>
                        ))}
                      </select>
                      <button 
                        onClick={handleCapture}
                        disabled={isCapturing || status !== 'success'}
                        className="px-4 py-2 bg-[#5A5A40] text-white rounded-xl text-sm font-medium hover:bg-[#4A4A30] disabled:opacity-50 transition-all flex items-center gap-2"
                      >
                        {isCapturing ? <RefreshCw size={16} className="animate-spin" /> : <Camera size={16} />}
                        Capture
                      </button>
                    </div>
                  </div>
                  <div className="aspect-video bg-[#141414]/5 flex items-center justify-center relative group">
                    {selectedLiveCameraId ? (
                      <div className="absolute inset-0 bg-black">
                        <img 
                          ref={liveImageRef}
                          src={`/api/cameras/${selectedLiveCameraId}/stream`} 
                          alt="Live Stream" 
                          className="w-full h-full object-contain"
                          crossOrigin="anonymous"
                          onError={(e) => {
                            (e.target as HTMLImageElement).style.display = 'none';
                            setError(`Failed to load live stream for Camera ${selectedLiveCameraId}. Ensure MJPEG is enabled.`);
                          }}
                        />
                        <canvas 
                          ref={liveCanvasRef}
                          className="absolute inset-0 w-full h-full pointer-events-none"
                        />
                        <div className="absolute top-4 left-4 flex items-center gap-2">
                          <div className="w-2 h-2 bg-red-500 rounded-full animate-pulse" />
                          <span className="text-[10px] font-bold text-white uppercase tracking-widest bg-black/40 px-2 py-1 rounded backdrop-blur-sm">
                            Live: {cameras.find(c => c.id === selectedLiveCameraId)?.name}
                          </span>
                        </div>
                        {showLivePanelDetection && lastDetection && (
                          <div className="absolute bottom-4 right-4 bg-black/60 backdrop-blur-md text-white px-4 py-2 rounded-xl border border-white/10 flex gap-4">
                            <div className="flex flex-col">
                              <span className="text-[8px] uppercase font-bold opacity-60">Humans</span>
                              <span className="text-sm font-bold">{lastDetection.humanCount}</span>
                            </div>
                            <div className="flex flex-col">
                              <span className="text-[8px] uppercase font-bold opacity-60">Vehicles</span>
                              <span className="text-sm font-bold">{lastDetection.vehicleCount}</span>
                            </div>
                          </div>
                        )}
                      </div>
                    ) : showLivePanelDetection && lastDetection ? (
                      <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/40 text-white p-8 text-center backdrop-blur-sm">
                        <div className="mb-2">
                          <span className="text-[10px] font-bold uppercase tracking-[0.2em] bg-[#5A5A40] px-2 py-1 rounded">
                            {lastDetection.cameraName || 'Detection Result'}
                          </span>
                        </div>
                        <div className="flex gap-8 mb-4">
                          <div className="flex flex-col items-center">
                            <span className="text-4xl font-bold">{lastDetection.humanCount}</span>
                            <span className="text-xs uppercase font-bold tracking-widest opacity-70">Humans</span>
                          </div>
                          <div className="flex flex-col items-center">
                            <span className="text-4xl font-bold">{lastDetection.vehicleCount}</span>
                            <span className="text-xs uppercase font-bold tracking-widest opacity-70">Vehicles</span>
                          </div>
                        </div>
                        <p className="text-xs opacity-60">Last captured: {new Date(lastDetection.timestamp).toLocaleTimeString()}</p>
                      </div>
                    ) : (
                      <div className="text-center p-8">
                        <Camera size={48} className="mx-auto mb-4 text-[#141414]/20" />
                        <p className="text-sm text-[#141414]/40 font-medium">Select a camera to view live stream or capture analysis</p>
                      </div>
                    )}
                  </div>
                </section>

                {/* Manual Video Upload Card */}
                <section className="bg-white rounded-3xl border border-[#141414]/10 overflow-hidden shadow-sm">
                  <div className="p-6 border-b border-[#141414]/5 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Upload size={18} className="text-[#5A5A40]" />
                      <h2 className="font-semibold">Manual Video Analysis</h2>
                    </div>
                    <button 
                      onClick={() => fileInputRef.current?.click()}
                      className="px-4 py-2 border border-[#141414]/10 rounded-xl text-sm font-medium hover:bg-[#141414]/5 transition-all flex items-center gap-2"
                    >
                      <Play size={16} />
                      Select Video
                    </button>
                    <input 
                      type="file" 
                      ref={fileInputRef} 
                      onChange={handleVideoUpload} 
                      accept="video/*" 
                      className="hidden" 
                    />
                  </div>
                  <div className="p-6">
                    {videoUrl ? (
                      <div className="space-y-4">
                        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                          <label className="flex items-center gap-2.5 cursor-pointer text-sm font-medium text-[#141414]/85 select-none">
                            <input
                              type="checkbox"
                              checked={showManualVideoOverlay}
                              onChange={(e) => setShowManualVideoOverlay(e.target.checked)}
                              disabled={isProcessingVideo || isExportingOverlayVideo}
                              className="size-4 rounded border-[#141414]/25 text-[#5A5A40] focus:ring-[#5A5A40]/30"
                            />
                            Overlay Human &amp; Vehicle on video
                          </label>
                          <label className="flex items-center gap-2.5 cursor-pointer text-sm font-medium text-[#141414]/85 select-none">
                            <input
                              type="checkbox"
                              checked={videoValidateMode}
                              onChange={(e) => setVideoValidateMode(e.target.checked)}
                              disabled={isProcessingVideo || isExportingOverlayVideo}
                              className="size-4 rounded border-[#141414]/25 text-[#5A5A40] focus:ring-[#5A5A40]/30"
                            />
                            Validate before start analysis
                          </label>
                          <div className="flex items-center gap-2 flex-wrap">
                            <span className="text-[10px] font-bold uppercase tracking-widest text-[#141414]/40">Video speed</span>
                            <div className="flex rounded-xl bg-[#141414]/5 p-0.5">
                              {([1, 1.5, 2] as const).map((sp) => (
                                <button
                                  key={sp}
                                  type="button"
                                  disabled={isProcessingVideo || isExportingOverlayVideo}
                                  onClick={() => setVideoAnalysisSpeed(sp)}
                                  className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all ${
                                    videoAnalysisSpeed === sp
                                      ? 'bg-white text-[#141414] shadow-sm'
                                      : 'text-[#141414]/45 hover:text-[#141414] disabled:opacity-40'
                                  }`}
                                >
                                  {sp}x
                                </button>
                              ))}
                            </div>
                          </div>
                        </div>
                        <p className="text-xs text-[#141414]/45 -mt-2">
                          {showManualVideoOverlay
                            ? 'Green = Human, blue = Vehicle on the preview. Save video exports a WebM with the same overlays (may take a while).'
                            : 'Enable overlay to see Human / Vehicle boxes on the preview.'}{' '}
                          {videoValidateMode
                            ? 'Validate mode also refreshes boxes on each analysis step.'
                            : ''}
                        </p>
                        <div className="aspect-video bg-black rounded-2xl overflow-hidden relative">
                          <video 
                            ref={videoRef} 
                            src={videoUrl} 
                            className="w-full h-full object-contain"
                            controls
                          />
                          <canvas
                            ref={uploadVideoCanvasRef}
                            className="absolute inset-0 w-full h-full pointer-events-none"
                            aria-hidden
                          />
                          {isExportingOverlayVideo && (
                            <div className="absolute inset-0 bg-black/70 backdrop-blur-sm flex flex-col items-center justify-center text-white p-6 z-10">
                              <Download size={28} className="mb-3 opacity-90" />
                              <p className="text-sm font-semibold mb-2 text-center">
                                Saving video with overlay…
                              </p>
                              <p className="text-[10px] opacity-70 mb-3 text-center max-w-xs">
                                Runs detection on each frame. Long videos take longer.
                              </p>
                              <div className="w-full max-w-xs h-1.5 bg-white/20 rounded-full overflow-hidden">
                                <motion.div
                                  className="h-full bg-[#5A5A40]"
                                  initial={{ width: 0 }}
                                  animate={{ width: `${exportOverlayProgress}%` }}
                                />
                              </div>
                              <span className="text-[10px] mt-2 font-bold uppercase tracking-widest">
                                {exportOverlayProgress}%
                              </span>
                            </div>
                          )}
                          {isProcessingVideo && videoValidateMode && (
                            <div className="absolute bottom-0 left-0 right-0 bg-black/75 backdrop-blur-sm px-4 py-2.5 flex items-center gap-3 border-t border-white/10">
                              <RefreshCw size={16} className="animate-spin text-white shrink-0" />
                              <div className="flex-1 min-w-0 h-1.5 bg-white/15 rounded-full overflow-hidden">
                                <motion.div
                                  className="h-full bg-[#5A5A40]"
                                  initial={{ width: 0 }}
                                  animate={{ width: `${progress}%` }}
                                />
                              </div>
                              <span className="text-[10px] font-bold text-white uppercase tracking-wider tabular-nums shrink-0">
                                {progress}%
                              </span>
                            </div>
                          )}
                          {isProcessingVideo && !videoValidateMode && (
                            <div className="absolute inset-0 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center text-white p-6">
                              <RefreshCw size={32} className="animate-spin mb-4" />
                              <p className="text-sm font-semibold mb-2">Analyzing Video Frames...</p>
                              <div className="w-full max-w-xs h-1.5 bg-white/20 rounded-full overflow-hidden">
                                <motion.div 
                                  className="h-full bg-[#5A5A40]" 
                                  initial={{ width: 0 }}
                                  animate={{ width: `${progress}%` }}
                                />
                              </div>
                              <p className="text-[10px] mt-2 opacity-60 uppercase tracking-widest font-bold">{progress}% Complete</p>
                            </div>
                          )}
                        </div>
                        <div className="flex flex-col sm:flex-row gap-2 flex-wrap">
                          <button
                            type="button"
                            onClick={clearManualVideoResult}
                            disabled={
                              isProcessingVideo ||
                              isExportingOverlayVideo ||
                              lastDetection?.source !== 'manual-video'
                            }
                            className="sm:w-40 py-3 border border-[#141414]/15 rounded-xl text-sm font-semibold text-[#141414]/70 hover:bg-[#141414]/5 hover:text-[#141414] disabled:opacity-40 disabled:pointer-events-none transition-all"
                          >
                            Clear Result
                          </button>
                          <button
                            type="button"
                            onClick={saveManualVideoWithOverlay}
                            disabled={
                              isProcessingVideo ||
                              isExportingOverlayVideo ||
                              status !== 'success'
                            }
                            className="sm:w-48 py-3 border border-[#5A5A40] rounded-xl text-sm font-semibold text-[#5A5A40] hover:bg-[#5A5A40]/10 disabled:opacity-40 disabled:pointer-events-none transition-all flex items-center justify-center gap-2"
                          >
                            {isExportingOverlayVideo ? (
                              <RefreshCw size={16} className="animate-spin" />
                            ) : (
                              <Download size={16} />
                            )}
                            Save video
                          </button>
                          <button
                            type="button"
                            onClick={processVideo}
                            disabled={
                              isProcessingVideo ||
                              isExportingOverlayVideo ||
                              status !== 'success'
                            }
                            className="flex-1 min-w-[160px] py-3 bg-[#141414] text-white rounded-xl font-semibold hover:bg-[#2A2A2A] disabled:opacity-50 transition-all flex items-center justify-center gap-2"
                          >
                            {isProcessingVideo ? 'Processing...' : 'Start Analysis'}
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="border-2 border-dashed border-[#141414]/10 rounded-2xl p-10 text-center">
                        <Upload size={32} className="mx-auto mb-4 text-[#141414]/20" />
                        <p className="text-sm text-[#141414]/40 font-medium">Upload a video file for local object detection</p>
                      </div>
                    )}
                  </div>
                </section>
              </div>

              {/* Right Column: Dashboard & History */}
              <div className="lg:col-span-7 space-y-8">
                
                {/* Stats Overview */}
                <div className="grid grid-cols-2 gap-4">
                  <div className="bg-[#5A5A40] text-white p-6 rounded-3xl shadow-sm">
                    <div className="flex items-center gap-2 mb-4 opacity-70">
                      <User size={16} />
                      <span className="text-xs font-bold uppercase tracking-widest">
                        {manualVideoStats ? 'Humans (manual video)' : 'Total Humans (Cumulative)'}
                      </span>
                    </div>
                    <div className="text-4xl font-bold mb-1">
                      {statHumans}
                    </div>
                    <p className="text-xs opacity-60">
                      {manualVideoStats
                        ? `Peak count in video · ${new Date(manualVideoStats.timestamp).toLocaleString()}`
                        : 'Total unique people detected'}
                    </p>
                  </div>
                  <div className="bg-white border border-[#141414]/10 p-6 rounded-3xl shadow-sm">
                    <div className="flex items-center gap-2 mb-4 text-[#141414]/40">
                      <Car size={16} />
                      <span className="text-xs font-bold uppercase tracking-widest">
                        {manualVideoStats ? 'Vehicles (manual video)' : 'Total Vehicles (Cumulative)'}
                      </span>
                    </div>
                    <div className="text-4xl font-bold mb-1">
                      {statVehicles}
                    </div>
                    <p className="text-xs text-[#141414]/40">
                      {manualVideoStats
                        ? 'Peak count in analyzed file'
                        : 'Total unique vehicles detected'}
                    </p>
                  </div>
                </div>

                {/* Channel Breakdown */}
                <section className="bg-white rounded-3xl border border-[#141414]/10 p-8 shadow-sm">
                  <div className="flex items-center justify-between mb-6">
                    <div className="flex items-center gap-2">
                      <Activity size={18} className="text-[#5A5A40]" />
                      <h2 className="font-semibold">NVR Channel Breakdown (Cumulative)</h2>
                    </div>
                    <button 
                      onClick={fetchLatestCounts}
                      className="p-2 bg-[#141414]/5 text-[#141414]/40 rounded-xl hover:text-[#141414] transition-all"
                    >
                      <RefreshCw size={14} />
                    </button>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                    {cameras.filter(c => c.isActive).map(camera => {
                      const count = latestCounts[camera.id] || { currentHumans: 0, totalHumans: 0, currentVehicles: 0, totalVehicles: 0 };
                      return (
                        <div key={camera.id} className="p-4 rounded-2xl border border-[#141414]/5 bg-[#F5F5F0]/30 hover:bg-[#F5F5F0]/50 transition-all">
                          <div className="flex items-center justify-between mb-3">
                            <span className="text-[10px] font-bold uppercase tracking-widest opacity-40 truncate max-w-[100px]">{camera.name}</span>
                            <div className="flex items-center gap-1">
                              <span className="text-[8px] font-bold text-green-600">Live: {count.currentHumans}</span>
                              <div className="w-1.5 h-1.5 rounded-full bg-green-500" />
                            </div>
                          </div>
                          <div className="flex justify-between items-end">
                            <div className="flex flex-col">
                              <span className="text-lg font-bold">{count.totalHumans}</span>
                              <span className="text-[8px] uppercase font-bold opacity-40">Total Humans</span>
                            </div>
                            <div className="flex flex-col items-end">
                              <span className="text-lg font-bold opacity-60">{count.totalVehicles}</span>
                              <span className="text-[8px] uppercase font-bold opacity-40">Total Vehicles</span>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </section>

                {/* History Chart */}
                <section className="bg-white rounded-3xl border border-[#141414]/10 p-8 shadow-sm">
                  <div className="flex items-center justify-between mb-8">
                    <div className="flex items-center gap-2">
                      <History size={18} className="text-[#5A5A40]" />
                      <h2 className="font-semibold">Detection History</h2>
                    </div>
                    <div className="flex gap-4">
                      <div className="flex items-center gap-1.5">
                        <div className="w-2 h-2 rounded-full bg-[#5A5A40]" />
                        <span className="text-[10px] font-bold uppercase tracking-tighter opacity-50">Humans</span>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <div className="w-2 h-2 rounded-full bg-[#141414]/20" />
                        <span className="text-[10px] font-bold uppercase tracking-tighter opacity-50">Vehicles</span>
                      </div>
                    </div>
                  </div>
                  <div className="h-[300px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={history}>
                        <defs>
                          <linearGradient id="colorHuman" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#5A5A40" stopOpacity={0.3}/>
                            <stop offset="95%" stopColor="#5A5A40" stopOpacity={0}/>
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#141414" strokeOpacity={0.05} />
                        <XAxis 
                          dataKey="timestamp" 
                          tickFormatter={(t) => new Date(t).getHours() + ':00'} 
                          axisLine={false}
                          tickLine={false}
                          tick={{ fontSize: 10, fill: '#141414', opacity: 0.4 }}
                        />
                        <YAxis 
                          axisLine={false}
                          tickLine={false}
                          tick={{ fontSize: 10, fill: '#141414', opacity: 0.4 }}
                        />
                        <Tooltip 
                          contentStyle={{ backgroundColor: '#fff', borderRadius: '12px', border: '1px solid rgba(20,20,20,0.1)', boxShadow: '0 4px 12px rgba(0,0,0,0.05)' }}
                          labelStyle={{ fontSize: '12px', fontWeight: 'bold', marginBottom: '4px' }}
                        />
                        <Area type="monotone" dataKey="humanCount" stroke="#5A5A40" strokeWidth={2} fillOpacity={1} fill="url(#colorHuman)" />
                        <Area type="monotone" dataKey="vehicleCount" stroke="#141414" strokeWidth={2} strokeOpacity={0.2} fill="transparent" />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </section>

                {/* Setup Instructions */}
                <section className="bg-[#141414] text-white rounded-3xl p-8 shadow-sm">
                  <div className="flex items-center justify-between mb-6">
                    <div className="flex items-center gap-2">
                      <Settings size={18} className="text-[#5A5A40]" />
                      <h2 className="font-semibold">System Configuration</h2>
                    </div>
                    <button 
                      onClick={testERPNext}
                      disabled={isTestingERP}
                      className="px-4 py-2 bg-[#5A5A40] text-white rounded-xl text-xs font-bold uppercase tracking-widest hover:bg-[#4A4A30] disabled:opacity-50 transition-all flex items-center gap-2"
                    >
                      {isTestingERP ? <RefreshCw size={14} className="animate-spin" /> : <Activity size={14} />}
                      Test ERPNext Sync
                    </button>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                    <div className="space-y-4">
                      <h3 className="text-xs font-bold uppercase tracking-widest opacity-50">Camera Setup</h3>
                      <ul className="space-y-2 text-sm opacity-80">
                        <li className="flex gap-2">
                          <span className="text-[#5A5A40] font-bold">01</span>
                          Enter the HikVision IP address of your camera.
                        </li>
                        <li className="flex gap-2">
                          <span className="text-[#5A5A40] font-bold">02</span>
                          The system will automatically use the RTSP path.
                        </li>
                        <li className="flex gap-2">
                          <span className="text-[#5A5A40] font-bold">03</span>
                          Ensure the camera is accessible from this server.
                        </li>
                      </ul>
                    </div>
                    <div className="space-y-4">
                      <h3 className="text-xs font-bold uppercase tracking-widest opacity-50">ERPNext Sync</h3>
                      <ul className="space-y-2 text-sm opacity-80">
                        <li className="flex gap-2">
                          <span className="text-[#5A5A40] font-bold">01</span>
                          Create 'HumanCountLog' DocType in ERPNext.
                        </li>
                        <li className="flex gap-2">
                          <span className="text-[#5A5A40] font-bold">02</span>
                          Add fields: 'count' (Int) and 'timestamp' (Datetime).
                        </li>
                        <li className="flex gap-2">
                          <span className="text-[#5A5A40] font-bold">03</span>
                          Configure API Key and Secret in .env.
                        </li>
                      </ul>
                    </div>
                  </div>
                </section>
              </div>
            </motion.div>
          ) : (
            <motion.div 
              key="cameras"
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -20 }}
              className="space-y-8"
            >
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-2xl font-bold tracking-tight">Camera Management</h2>
                  <p className="text-sm text-[#141414]/50">Configure and monitor up to 12 HikVision camera streams</p>
                </div>
                <div className="flex gap-3">
                  <button 
                    onClick={useTestStream}
                    className="px-6 py-2.5 border border-[#5A5A40] text-[#5A5A40] rounded-2xl text-xs font-bold uppercase tracking-widest hover:bg-[#5A5A40]/5 transition-all flex items-center gap-2"
                  >
                    <Play size={14} />
                    Try Test Stream
                  </button>
                  <button 
                    onClick={checkCameraStatus}
                    disabled={isCheckingStatus}
                    className="px-6 py-2.5 border border-[#141414]/10 rounded-2xl text-xs font-bold uppercase tracking-widest hover:bg-[#141414]/5 transition-all flex items-center gap-2"
                  >
                    {isCheckingStatus ? <RefreshCw size={14} className="animate-spin" /> : <Activity size={14} />}
                    Check Status
                  </button>
                  <button 
                    onClick={saveCameras}
                    className="px-6 py-2.5 bg-[#5A5A40] text-white rounded-2xl text-xs font-bold uppercase tracking-widest hover:bg-[#4A4A30] transition-all flex items-center gap-2 shadow-lg shadow-[#5A5A40]/20"
                  >
                    <CheckCircle2 size={14} />
                    Apply Changes
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {cameras.map((camera) => (
                  <div key={camera.id} className="bg-white rounded-3xl border border-[#141414]/10 p-6 shadow-sm hover:shadow-md transition-all group">
                    <div className="flex items-center justify-between mb-4">
                      <div className="flex items-center gap-3">
                        <div className="w-8 h-8 bg-[#141414]/5 rounded-lg flex items-center justify-center text-[#141414]/40 group-hover:bg-[#5A5A40] group-hover:text-white transition-all">
                          <Camera size={16} />
                        </div>
                        <input 
                          type="text" 
                          value={camera.name}
                          onChange={(e) => handleCameraChange(camera.id, 'name', e.target.value)}
                          className="font-bold text-sm bg-transparent border-none outline-none focus:ring-0 p-0 w-32"
                        />
                      </div>
                      <div className="flex items-center gap-4">
                        <div className={`flex items-center gap-1.5 px-2 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider ${
                          camera.status === 'active' ? 'bg-green-100 text-green-700' : 
                          camera.status === 'unreachable' ? 'bg-amber-100 text-amber-700' :
                          'bg-red-100 text-red-700'
                        }`}>
                          <div className={`w-1.5 h-1.5 rounded-full ${
                            camera.status === 'active' ? 'bg-green-500' : 
                            camera.status === 'unreachable' ? 'bg-amber-500' :
                            'bg-red-500'
                          }`} />
                          {camera.status === 'unreachable' ? 'Unreachable (Private IP)' : (camera.status || 'Unknown')}
                        </div>
                        {camera.isActive && (
                          <button 
                            onClick={() => {
                              setSelectedLiveCameraId(camera.id);
                              setActiveTab('dashboard');
                            }}
                            className="p-2 bg-[#5A5A40] text-white rounded-lg hover:bg-[#4A4A30] transition-all"
                            title="View Live"
                          >
                            <Play size={12} fill="currentColor" />
                          </button>
                        )}
                        <label className="relative inline-flex items-center cursor-pointer">
                          <input 
                            type="checkbox" 
                            checked={camera.isActive} 
                            onChange={(e) => handleCameraChange(camera.id, 'isActive', e.target.checked)}
                            className="sr-only peer" 
                          />
                          <div className="w-9 h-5 bg-[#141414]/10 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-[#5A5A40]"></div>
                        </label>
                      </div>
                    </div>
                    <div className="space-y-2">
                      <label className="text-[10px] font-bold uppercase tracking-widest opacity-40">HikVision IP</label>
                      <div className="relative">
                        <input 
                          type="text" 
                          placeholder="e.g. 192.168.1.70"
                          value={camera.url}
                          onChange={(e) => handleCameraChange(camera.id, 'url', e.target.value)}
                          className="w-full bg-[#141414]/5 border-none rounded-xl px-4 py-2.5 text-sm focus:ring-2 focus:ring-[#5A5A40]/20 transition-all"
                        />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {/* Success Toast */}
      <AnimatePresence>
        {successMessage && (
          <motion.div 
            initial={{ opacity: 0, y: 50 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 50 }}
            className="fixed bottom-8 left-1/2 -translate-x-1/2 bg-green-50 border border-green-200 text-green-700 px-6 py-4 rounded-2xl shadow-xl flex items-center gap-3 z-[100]"
          >
            <CheckCircle2 size={20} />
            <div className="flex flex-col">
              <span className="text-sm font-bold">Success</span>
              <span className="text-xs opacity-80">{successMessage}</span>
            </div>
            <button onClick={() => setSuccessMessage(null)} className="ml-4 text-xs font-bold uppercase tracking-widest hover:opacity-70">Dismiss</button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Error Toast */}
      <AnimatePresence>
        {error && (
          <motion.div 
            initial={{ opacity: 0, y: 50 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 50 }}
            className="fixed bottom-8 left-1/2 -translate-x-1/2 bg-red-50 border border-red-200 text-red-700 px-6 py-4 rounded-2xl shadow-xl flex items-center gap-3 z-[100]"
          >
            <AlertCircle size={20} />
            <div className="flex flex-col">
              <span className="text-sm font-bold">System Error</span>
              <span className="text-xs opacity-80">{error}</span>
            </div>
            <button onClick={() => setError(null)} className="ml-4 text-xs font-bold uppercase tracking-widest hover:opacity-70">Dismiss</button>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {showDetectionTuning && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-[200] flex items-center justify-center p-4 bg-black/45 backdrop-blur-sm"
            onClick={() => setShowDetectionTuning(false)}
          >
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 12 }}
              className="bg-white rounded-2xl shadow-2xl border border-[#141414]/10 max-w-3xl w-full max-h-[88vh] overflow-hidden flex flex-col"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between px-5 py-4 border-b border-[#141414]/10 shrink-0">
                <div className="flex items-center gap-2">
                  <Settings size={18} className="text-[#5A5A40]" />
                  <h2 className="text-base font-semibold tracking-tight">
                    Detection model & parameters
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => setShowDetectionTuning(false)}
                  className="p-2 rounded-xl hover:bg-[#141414]/5 text-[#141414]/50"
                  aria-label="Close"
                >
                  <X size={18} />
                </button>
              </div>
              <div className="overflow-y-auto px-5 py-4 space-y-6 text-sm">
                <section className="space-y-2">
                  <h3 className="text-[10px] font-bold uppercase tracking-widest text-[#141414]/45">
                    Model
                  </h3>
                  <p className="text-[#141414]/85">
                    <span className="font-semibold text-[#141414]">TensorFlow.js</span>{' '}
                    <span className="text-[#141414]/60">COCO-SSD</span> with backbone{' '}
                    <code className="text-xs bg-[#141414]/5 px-1.5 py-0.5 rounded">
                      {loadedModelBase ?? '—'}
                    </code>
                  </p>
                  <p className="text-xs text-[#141414]/50">
                    Backbone is fixed at load time. All values below apply immediately and are saved in this browser (localStorage).
                  </p>
                </section>

                <section className="space-y-3">
                  <h3 className="text-[10px] font-bold uppercase tracking-widest text-[#141414]/45">
                    Detection input & multi-pass merge
                  </h3>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Max boxes</span>
                      <input
                        type="number"
                        min={10}
                        max={200}
                        step={1}
                        value={detectionConfig.detectMaxBoxes}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            detectMaxBoxes: Math.min(
                              200,
                              Math.max(10, Number(e.target.value) || 10)
                            ),
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Min score (model)</span>
                      <input
                        type="number"
                        min={0.02}
                        max={0.6}
                        step={0.005}
                        value={detectionConfig.detectMinScore}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            detectMinScore: Math.min(
                              0.6,
                              Math.max(0.02, Number(e.target.value) || 0.02)
                            ),
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Augment merge IoU</span>
                      <input
                        type="number"
                        min={0.15}
                        max={0.65}
                        step={0.01}
                        value={detectionConfig.augmentMergeLayerIou}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            augmentMergeLayerIou: Math.min(
                              0.65,
                              Math.max(0.15, Number(e.target.value) || 0.15)
                            ),
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                      <span className="text-[10px] text-[#141414]/45">Lower merges more duplicates across the 3 passes</span>
                    </label>
                  </div>
                </section>

                <section className="space-y-3">
                  <h3 className="text-[10px] font-bold uppercase tracking-widest text-[#141414]/45">
                    Person — box size bands (fraction of frame area)
                  </h3>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                    {(
                      [
                        ['personSmallBoxFrac', 'Small / far cutoff'],
                        ['personMediumBoxFrac', 'Medium band cutoff'],
                        ['minPersonAreaFrac', 'Min area'],
                        ['maxPersonAreaFrac', 'Max area'],
                      ] as const
                    ).map(([key, lab]) => (
                      <label key={key} className="flex flex-col gap-1 text-xs">
                        <span className="font-medium">{lab}</span>
                        <input
                          type="number"
                          min={0.00001}
                          max={0.5}
                          step={0.0001}
                          value={detectionConfig[key]}
                          onChange={(e) =>
                            setDetectionConfig((c) => ({
                              ...c,
                              [key]: Number(e.target.value) || 0,
                            }))
                          }
                          className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                        />
                      </label>
                    ))}
                  </div>
                  <h4 className="text-xs font-semibold text-[#141414]/70">Scores by band</h4>
                  <div className="grid grid-cols-3 gap-3">
                    {(
                      [
                        ['personScoreSmall', 'Small box'],
                        ['personScoreMedium', 'Medium box'],
                        ['personScoreLarge', 'Large box'],
                      ] as const
                    ).map(([key, lab]) => (
                      <label key={key} className="flex flex-col gap-1 text-xs">
                        <span className="font-medium">{lab}</span>
                        <input
                          type="number"
                          min={0.05}
                          max={0.95}
                          step={0.01}
                          value={detectionConfig[key]}
                          onChange={(e) =>
                            setDetectionConfig((c) => ({
                              ...c,
                              [key]: Math.min(
                                0.95,
                                Math.max(0.05, Number(e.target.value) || 0.05)
                              ),
                            }))
                          }
                          className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                        />
                      </label>
                    ))}
                  </div>
                </section>

                <section className="space-y-3">
                  <h3 className="text-[10px] font-bold uppercase tracking-widest text-[#141414]/45">
                    Vehicle — bands & scores
                  </h3>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {(
                      [
                        ['vehicleSmallBoxFrac', 'Small cutoff'],
                        ['vehicleMediumBoxFrac', 'Medium cutoff'],
                        ['minVehicleAreaFrac', 'Min area'],
                        ['maxVehicleAreaFrac', 'Max area'],
                      ] as const
                    ).map(([key, lab]) => (
                      <label key={key} className="flex flex-col gap-1 text-xs">
                        <span className="font-medium">{lab}</span>
                        <input
                          type="number"
                          min={0.00001}
                          max={1}
                          step={0.0001}
                          value={detectionConfig[key]}
                          onChange={(e) =>
                            setDetectionConfig((c) => ({
                              ...c,
                              [key]: Number(e.target.value) || 0,
                            }))
                          }
                          className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                        />
                      </label>
                    ))}
                  </div>
                  <div className="grid grid-cols-3 gap-3">
                    {(
                      [
                        ['vehicleScoreSmall', 'Small'],
                        ['vehicleScoreMedium', 'Medium'],
                        ['vehicleScoreLarge', 'Large'],
                      ] as const
                    ).map(([key, lab]) => (
                      <label key={key} className="flex flex-col gap-1 text-xs">
                        <span className="font-medium">{lab}</span>
                        <input
                          type="number"
                          min={0.05}
                          max={0.95}
                          step={0.01}
                          value={detectionConfig[key]}
                          onChange={(e) =>
                            setDetectionConfig((c) => ({
                              ...c,
                              [key]: Math.min(
                                0.95,
                                Math.max(0.05, Number(e.target.value) || 0.05)
                              ),
                            }))
                          }
                          className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                        />
                      </label>
                    ))}
                  </div>
                </section>

                <section className="space-y-3">
                  <h3 className="text-[10px] font-bold uppercase tracking-widest text-[#141414]/45">
                    NMS & screen overlap
                  </h3>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Person NMS IoU</span>
                      <input
                        type="number"
                        min={0.2}
                        max={0.85}
                        step={0.02}
                        value={detectionConfig.personNmsIou}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            personNmsIou: Math.min(
                              0.85,
                              Math.max(0.2, Number(e.target.value) || 0.2)
                            ),
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Vehicle NMS IoU</span>
                      <input
                        type="number"
                        min={0.2}
                        max={0.85}
                        step={0.02}
                        value={detectionConfig.vehicleNmsIou}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            vehicleNmsIou: Math.min(
                              0.85,
                              Math.max(0.2, Number(e.target.value) || 0.2)
                            ),
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Screen overlap IoU</span>
                      <input
                        type="number"
                        min={0.05}
                        max={0.5}
                        step={0.01}
                        value={detectionConfig.personScreenOverlapIou}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            personScreenOverlapIou: Math.min(
                              0.5,
                              Math.max(0.05, Number(e.target.value) || 0.05)
                            ),
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                      <span className="text-[10px] text-[#141414]/45">Drop person if overlaps tv/laptop/phone…</span>
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Fallback NMS IoU</span>
                      <input
                        type="number"
                        min={0.2}
                        max={0.8}
                        step={0.02}
                        value={detectionConfig.fallbackNmsIou}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            fallbackNmsIou: Math.min(
                              0.8,
                              Math.max(0.2, Number(e.target.value) || 0.2)
                            ),
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                  </div>
                  <div className="grid grid-cols-2 gap-3">
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Fallback person min score</span>
                      <input
                        type="number"
                        min={0.1}
                        max={0.6}
                        step={0.01}
                        value={detectionConfig.fallbackPersonMinScore}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            fallbackPersonMinScore: Number(e.target.value) || 0.1,
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Fallback vehicle min score</span>
                      <input
                        type="number"
                        min={0.1}
                        max={0.6}
                        step={0.01}
                        value={detectionConfig.fallbackVehicleMinScore}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            fallbackVehicleMinScore: Number(e.target.value) || 0.1,
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                  </div>
                </section>

                <section className="space-y-3">
                  <h3 className="text-[10px] font-bold uppercase tracking-widest text-[#141414]/45">
                    Live stream — tracking & counting
                  </h3>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Confirmation frames</span>
                      <input
                        type="number"
                        min={1}
                        max={15}
                        step={1}
                        value={detectionConfig.liveTracking.confirmationFrames}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            liveTracking: {
                              ...c.liveTracking,
                              confirmationFrames: Math.min(
                                15,
                                Math.max(1, Number(e.target.value) || 1)
                              ),
                            },
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">IoU match min</span>
                      <input
                        type="number"
                        min={0.02}
                        max={0.45}
                        step={0.01}
                        value={detectionConfig.liveTracking.iouMatchMin}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            liveTracking: {
                              ...c.liveTracking,
                              iouMatchMin: Math.min(
                                0.45,
                                Math.max(0.02, Number(e.target.value) || 0.02)
                              ),
                            },
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Max missing (ms)</span>
                      <input
                        type="number"
                        min={1000}
                        max={20000}
                        step={100}
                        value={detectionConfig.liveTracking.maxMissingMs}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            liveTracking: {
                              ...c.liveTracking,
                              maxMissingMs: Math.min(
                                20000,
                                Math.max(1000, Number(e.target.value) || 1000)
                              ),
                            },
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Human dist min (px)</span>
                      <input
                        type="number"
                        min={80}
                        max={800}
                        step={10}
                        value={detectionConfig.liveTracking.humanDistMinPx}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            liveTracking: {
                              ...c.liveTracking,
                              humanDistMinPx: Math.min(
                                800,
                                Math.max(80, Number(e.target.value) || 80)
                              ),
                            },
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Human dist × shorter side</span>
                      <input
                        type="number"
                        min={0.08}
                        max={0.55}
                        step={0.01}
                        value={detectionConfig.liveTracking.humanDistFrac}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            liveTracking: {
                              ...c.liveTracking,
                              humanDistFrac: Math.min(
                                0.55,
                                Math.max(0.08, Number(e.target.value) || 0.08)
                              ),
                            },
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium">Vehicle dist min (px)</span>
                      <input
                        type="number"
                        min={100}
                        max={1000}
                        step={10}
                        value={detectionConfig.liveTracking.vehicleDistMinPx}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            liveTracking: {
                              ...c.liveTracking,
                              vehicleDistMinPx: Math.min(
                                1000,
                                Math.max(100, Number(e.target.value) || 100)
                              ),
                            },
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs sm:col-span-2">
                      <span className="font-medium">Vehicle dist × shorter side</span>
                      <input
                        type="number"
                        min={0.1}
                        max={0.6}
                        step={0.01}
                        value={detectionConfig.liveTracking.vehicleDistFrac}
                        onChange={(e) =>
                          setDetectionConfig((c) => ({
                            ...c,
                            liveTracking: {
                              ...c.liveTracking,
                              vehicleDistFrac: Math.min(
                                0.6,
                                Math.max(0.1, Number(e.target.value) || 0.1)
                              ),
                            },
                          }))
                        }
                        className="border border-[#141414]/15 rounded-lg px-2 py-1.5"
                      />
                    </label>
                  </div>
                </section>

                <div className="flex flex-wrap gap-2 pt-2 border-t border-[#141414]/10">
                  <button
                    type="button"
                    onClick={() =>
                      setDetectionConfig({ ...DEFAULT_DETECTION_RUNTIME_CONFIG })
                    }
                    className="px-4 py-2 rounded-xl text-xs font-bold uppercase tracking-widest border border-[#141414]/15 hover:bg-[#141414]/5"
                  >
                    Reset all to defaults
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowDetectionTuning(false)}
                    className="px-4 py-2 rounded-xl text-xs font-bold uppercase tracking-widest bg-[#5A5A40] text-white hover:bg-[#4A4A30]"
                  >
                    Done
                  </button>
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
