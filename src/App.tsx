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
  Car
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
  const [latestCounts, setLatestCounts] = useState<Record<number, { 
    currentHumans: number; 
    totalHumans: number; 
    currentVehicles: number; 
    totalVehicles: number; 
    timestamp: string 
  }>>({});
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

  const videoRef = useRef<HTMLVideoElement>(null);
  const liveImageRef = useRef<HTMLImageElement>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const detectionLoopRef = useRef<number | null>(null);
  const trackedPeopleRef = useRef<Array<{ id: number, x: number, y: number, lastSeen: number, framesCount: number, isCounted: boolean }>>([]);
  const trackedVehiclesRef = useRef<Array<{ id: number, x: number, y: number, lastSeen: number, framesCount: number, isCounted: boolean }>>([]);
  const nextPersonIdRef = useRef(1);
  const nextVehicleIdRef = useRef(1);

  // Load COCO-SSD Model on mount
  useEffect(() => {
    async function initModel() {
      try {
        setStatus('loading');
        await tf.ready();
        // Use 'mobilenet_v2' for better accuracy than the default 'lite_mobilenet_v2'
        const loadedModel = await cocoSsd.load({ base: 'mobilenet_v2' });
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
            const predictions = await model.detect(img, 20, 0.5);
            const humans = predictions.filter(p => p.class === 'person');
            const vehicles = predictions.filter(p => ['car', 'truck', 'bus', 'motorcycle'].includes(p.class));
            
            setRealtimeCount(humans.length);
            
            // --- Centroid Tracking Logic ---
            const DISTANCE_THRESHOLD = 150;
            const MAX_MISSING_TIME = 3000;
            const CONFIRMATION_FRAMES = 5; // Must be seen for 5 frames to count
            const now = Date.now();

            // Helper to get centroid
            const getCentroid = (bbox: [number, number, number, number]) => ({
              x: bbox[0] + bbox[2] / 2,
              y: bbox[1] + bbox[3] / 2
            });

            // Track Humans
            const currentHumanCentroids = humans.map(h => ({
              centroid: getCentroid(h.bbox as [number, number, number, number]),
              bbox: h.bbox
            }));
            const matchedHumanIndices = new Set<number>();
            
            trackedPeopleRef.current.forEach(person => {
              let minDist = Infinity;
              let matchIdx = -1;
              
              currentHumanCentroids.forEach((item, idx) => {
                if (matchedHumanIndices.has(idx)) return;
                const dist = Math.sqrt(Math.pow(person.x - item.centroid.x, 2) + Math.pow(person.y - item.centroid.y, 2));
                if (dist < minDist && dist < DISTANCE_THRESHOLD) {
                  minDist = dist;
                  matchIdx = idx;
                }
              });

              if (matchIdx !== -1) {
                person.x = currentHumanCentroids[matchIdx].centroid.x;
                person.y = currentHumanCentroids[matchIdx].centroid.y;
                person.lastSeen = now;
                person.framesCount++;
                matchedHumanIndices.add(matchIdx);

                // Only count if confirmed
                if (!person.isCounted && person.framesCount >= CONFIRMATION_FRAMES) {
                  person.isCounted = true;
                  fetch(`/api/cameras/${selectedLiveCameraId}/increment`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ type: 'human' })
                  }).then(() => fetchLatestCounts());
                }
              }
            });

            // New Humans (Unconfirmed)
            currentHumanCentroids.forEach((item, idx) => {
              if (!matchedHumanIndices.has(idx)) {
                trackedPeopleRef.current.push({
                  id: nextPersonIdRef.current++,
                  x: item.centroid.x,
                  y: item.centroid.y,
                  lastSeen: now,
                  framesCount: 1,
                  isCounted: false
                });
              }
            });

            // Clean up missing humans
            trackedPeopleRef.current = trackedPeopleRef.current.filter(p => (now - p.lastSeen) < MAX_MISSING_TIME);

            // Track Vehicles (Similar logic)
            const currentVehicleCentroids = vehicles.map(v => ({
              centroid: getCentroid(v.bbox as [number, number, number, number]),
              bbox: v.bbox
            }));
            const matchedVehicleIndices = new Set<number>();
            
            trackedVehiclesRef.current.forEach(vehicle => {
              let minDist = Infinity;
              let matchIdx = -1;
              currentVehicleCentroids.forEach((item, idx) => {
                if (matchedVehicleIndices.has(idx)) return;
                const dist = Math.sqrt(Math.pow(vehicle.x - item.centroid.x, 2) + Math.pow(vehicle.y - item.centroid.y, 2));
                if (dist < minDist && dist < DISTANCE_THRESHOLD) {
                  minDist = dist;
                  matchIdx = idx;
                }
              });
              if (matchIdx !== -1) {
                vehicle.x = currentVehicleCentroids[matchIdx].centroid.x;
                vehicle.y = currentVehicleCentroids[matchIdx].centroid.y;
                vehicle.lastSeen = now;
                vehicle.framesCount++;
                matchedVehicleIndices.add(matchIdx);

                if (!vehicle.isCounted && vehicle.framesCount >= CONFIRMATION_FRAMES) {
                  vehicle.isCounted = true;
                  fetch(`/api/cameras/${selectedLiveCameraId}/increment`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ type: 'vehicle' })
                  }).then(() => fetchLatestCounts());
                }
              }
            });

            currentVehicleCentroids.forEach((item, idx) => {
              if (!matchedVehicleIndices.has(idx)) {
                trackedVehiclesRef.current.push({ 
                  id: nextVehicleIdRef.current++, 
                  x: item.centroid.x, 
                  y: item.centroid.y, 
                  lastSeen: now,
                  framesCount: 1,
                  isCounted: false
                });
              }
            });
            trackedVehiclesRef.current = trackedVehiclesRef.current.filter(v => (now - v.lastSeen) < MAX_MISSING_TIME);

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

            humans.forEach(h => {
              const centroid = getCentroid(h.bbox as [number, number, number, number]);
              const person = trackedPeopleRef.current.find(p => 
                Math.abs(p.x - centroid.x) < 5 && Math.abs(p.y - centroid.y) < 5
              );
              
              const [x, y, width, height] = h.bbox;
              const scaledX = x * scaleX;
              const scaledY = y * scaleY;
              const scaledW = width * scaleX;
              const scaledH = height * scaleY;
              
              ctx.strokeRect(scaledX, scaledY, scaledW, scaledH);
              const label = person?.isCounted ? `ID: ${person.id}` : `Confirming...`;
              ctx.fillText(label, scaledX, scaledY > 15 ? scaledY - 5 : 15);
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
      setLastDetection(data);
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

  const processVideo = async () => {
    if (!model || !videoRef.current) return;
    
    setIsProcessingVideo(true);
    setProgress(0);
    const video = videoRef.current;
    const duration = video.duration;
    let maxHumans = 0;
    let maxVehicles = 0;

    // Increase sampling frequency to 0.2s (5 frames per second) for maximum accuracy
    const step = 0.2;
    for (let t = 0; t < duration; t += step) {
      video.currentTime = t;
      await new Promise(r => {
        const onSeeked = () => {
          video.removeEventListener('seeked', onSeeked);
          r(null);
        };
        video.addEventListener('seeked', onSeeked);
      });

      // Aggressively lower minScore to 0.20 and increase maxNumBoxes to 150 for dense crowds
      const predictions = await model.detect(video, 150, 0.20);
      const humans = predictions.filter(p => p.class === 'person').length;
      const vehicles = predictions.filter(p => ['car', 'truck', 'bus', 'motorcycle'].includes(p.class)).length;

      maxHumans = Math.max(maxHumans, humans);
      maxVehicles = Math.max(maxVehicles, vehicles);
      setProgress(Math.round((t / duration) * 100));
    }

    setLastDetection({
      humanCount: maxHumans,
      vehicleCount: maxVehicles,
      timestamp: new Date().toISOString()
    });
    setIsProcessingVideo(false);
    setProgress(100);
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
          <div className="flex items-center gap-4">
            <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold ${status === 'success' ? 'bg-green-100 text-green-700' : 'bg-amber-100 text-amber-700'}`}>
              {status === 'success' ? <CheckCircle2 size={14} /> : <RefreshCw size={14} className="animate-spin" />}
              {status === 'success' ? 'System Ready' : 'Loading Model...'}
            </div>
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
                        {lastDetection && (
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
                    ) : lastDetection ? (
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
                        <div className="aspect-video bg-black rounded-2xl overflow-hidden relative">
                          <video 
                            ref={videoRef} 
                            src={videoUrl} 
                            className="w-full h-full object-contain"
                            controls
                          />
                          {isProcessingVideo && (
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
                        <button 
                          onClick={processVideo}
                          disabled={isProcessingVideo || status !== 'success'}
                          className="w-full py-3 bg-[#141414] text-white rounded-xl font-semibold hover:bg-[#2A2A2A] disabled:opacity-50 transition-all flex items-center justify-center gap-2"
                        >
                          {isProcessingVideo ? 'Processing...' : 'Start Analysis'}
                        </button>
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
                      <span className="text-xs font-bold uppercase tracking-widest">Total Humans (Cumulative)</span>
                    </div>
                    <div className="text-4xl font-bold mb-1">
                      {Object.values(latestCounts).reduce((acc, curr) => acc + curr.totalHumans, 0)}
                    </div>
                    <p className="text-xs opacity-60">Total unique people detected</p>
                  </div>
                  <div className="bg-white border border-[#141414]/10 p-6 rounded-3xl shadow-sm">
                    <div className="flex items-center gap-2 mb-4 text-[#141414]/40">
                      <Car size={16} />
                      <span className="text-xs font-bold uppercase tracking-widest">Total Vehicles (Cumulative)</span>
                    </div>
                    <div className="text-4xl font-bold mb-1">
                      {Object.values(latestCounts).reduce((acc, curr) => acc + curr.totalVehicles, 0)}
                    </div>
                    <p className="text-xs text-[#141414]/40">Total unique vehicles detected</p>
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
    </div>
  );
}
