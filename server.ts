import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import fs from "fs";
import axios from "axios";
import cors from "cors";
import dotenv from "dotenv";
import ffmpeg from "fluent-ffmpeg";
import { Readable } from "stream";

dotenv.config();

const app = express();
const PORT = 3000;

function configureFfmpeg() {
  const envPath = process.env.FFMPEG_PATH?.trim();
  if (envPath && fs.existsSync(envPath)) {
    ffmpeg.setFfmpegPath(envPath);
    console.log(`FFmpeg path set from FFMPEG_PATH: ${envPath}`);
    return;
  }

  if (process.platform === "win32") {
    try {
      const localAppData = process.env.LOCALAPPDATA;
      if (!localAppData) return;

      const wingetPkgRoot = path.join(
        localAppData,
        "Microsoft",
        "WinGet",
        "Packages",
        "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe",
      );

      if (!fs.existsSync(wingetPkgRoot)) return;

      const candidates = fs
        .readdirSync(wingetPkgRoot, { withFileTypes: true })
        .filter((d) => d.isDirectory() && d.name.startsWith("ffmpeg-"))
        .map((d) => path.join(wingetPkgRoot, d.name, "bin", "ffmpeg.exe"))
        .filter((p) => fs.existsSync(p));

      if (candidates.length > 0) {
        // Use the last candidate (usually newest version folder name)
        const chosen = candidates.sort().at(-1)!;
        ffmpeg.setFfmpegPath(chosen);
        console.log(`FFmpeg path auto-detected (WinGet): ${chosen}`);
      }
    } catch (err) {
      console.warn("Failed to auto-detect FFmpeg path:", err);
    }
  }
}

configureFfmpeg();

app.use(cors());
app.use(express.json({ limit: '50mb' }));

// Store counts and camera configs in memory
let countsHistory: { timestamp: string; humanCount: number; vehicleCount: number }[] = [];
let latestCounts: Record<number, { 
  currentHumans: number; 
  totalHumans: number; 
  currentVehicles: number; 
  totalVehicles: number; 
  timestamp: string 
}> = {};

interface CameraConfig {
  id: number;
  url: string;
  name: string;
  isActive: boolean;
}

let cameras: CameraConfig[] = Array.from({ length: 12 }, (_, i) => ({
  id: i + 1,
  url: "",
  name: `NVR Channel ${i + 1}`,
  isActive: false
}));

// Helper to ensure URL is a full RTSP URL
function getFullRtspUrl(input: string): string {
  if (!input) return "";
  // If it's already a full URL, return it
  if (input.includes("://")) return input;
  
  // Otherwise, assume it's a local IP and construct a standard HikVision RTSP URL
  // Credentials must come from environment variables to avoid committing secrets.
  const username = (process.env.RTSP_USERNAME || "").trim();
  const password = (process.env.RTSP_PASSWORD || "").trim();
  const channel = (process.env.RTSP_CHANNEL || "101").trim();

  if (!username) throw new Error("RTSP_USERNAME is required to build RTSP URL");
  if (!password) throw new Error("RTSP_PASSWORD is required to build RTSP URL");

  return `rtsp://${encodeURIComponent(username)}:${encodeURIComponent(password)}@${input}:554/Streaming/Channels/${channel}`;
}

// Helper to capture frame from RTSP
async function captureFrame(cameraUrl: string): Promise<Buffer> {
  const fullUrl = getFullRtspUrl(cameraUrl);
  if (!fullUrl) throw new Error("Camera URL/IP is required");

  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    ffmpeg(fullUrl)
      .inputOptions([
        '-rtsp_transport', 'tcp', // Use TCP for RTSP to avoid packet loss
        '-timeout', '10000000',   // 10 second timeout (in microseconds)
        '-rtsp_flags', 'prefer_tcp'
      ])
      .outputOptions([
        '-frames:v', '1',         // Capture 1 frame
        '-f', 'image2',           // Output format as image
        '-vcodec', 'mjpeg',       // Use mjpeg codec
        '-update', '1'            // Required for image2 pipe
      ])
      .on('start', (commandLine) => {
        console.log('Spawned FFmpeg with command: ' + commandLine);
      })
      .on('error', (err) => {
        let message = err.message;
        const isPrivate = /(192\.168\.|10\.|172\.(1[6-9]|2[0-9]|3[0-1])\.|localhost|127\.0\.0\.1)/.test(fullUrl);
        
        if ((message.includes('Connection timed out') || message.includes('ETIMEDOUT')) && isPrivate) {
          message = "🚨 Network Error: You are using a Private Local IP (192.168.x.x). Cloud servers cannot reach your home network directly. Please use Port Forwarding, DDNS, or a Tunnel like ngrok to expose your camera to the internet.";
        }
        
        console.error(`FFmpeg capture error for ${cameraUrl}:`, message);
        reject(new Error(message));
      })
      .pipe()
      .on('data', (chunk) => chunks.push(chunk))
      .on('end', () => {
        if (chunks.length === 0) {
          reject(new Error("No data received from FFmpeg capture"));
        } else {
          resolve(Buffer.concat(chunks));
        }
      });
  });
}

// Helper to detect objects using local model
async function detectObjectsLocal(imageBuffer: Buffer) {
  // Server-side object detection was never initialized (no model loading occurs in this server),
  // and `@tensorflow/tfjs-node` causes install failures on some Node versions (e.g. Node 24 on Windows).
  // For now, keep the API shape stable and return zeros; the UI performs detection client-side.
  void imageBuffer;
  return { humanCount: 0, vehicleCount: 0 };
}

// Helper to report to ERPNext
async function reportToERPNext(humanCount: number) {
  let erpUrl = process.env.ERP_NEXT_URL;
  const apiKey = process.env.ERP_NEXT_API_KEY?.trim();
  const apiSecret = process.env.ERP_NEXT_API_SECRET?.trim();

  if (!erpUrl || !apiKey || !apiSecret) {
    throw new Error("ERPNext credentials (URL, API Key, or Secret) are missing in environment variables.");
  }

  // Debug logging (safe)
  console.log(`Attempting ERPNext report. URL: ${erpUrl}, Key starts with: ${apiKey.substring(0, 4)}...`);

  // Ensure URL doesn't end with a slash to avoid double slashes
  if (erpUrl.endsWith('/')) {
    erpUrl = erpUrl.slice(0, -1);
  }

  try {
    // ERPNext expects YYYY-MM-DD HH:mm:ss for Datetime fields
    const now = new Date();
    const formattedDate = now.toISOString().replace('T', ' ').split('.')[0];

    const response = await axios.post(`${erpUrl}/api/resource/HumanCountLog`, {
      data: {
        count: humanCount,
        timestamp: formattedDate
      }
    }, {
      headers: {
        'Authorization': `token ${apiKey}:${apiSecret}`,
        'Content-Type': 'application/json',
        'Accept': 'application/json'
      }
    });
    console.log(`Reported ${humanCount} humans to ERPNext. Status: ${response.status}`);
    return response.data;
  } catch (error: any) {
    const errorMsg = error.response?.data?.message || error.response?.data?._server_messages || JSON.stringify(error.response?.data) || error.message;
    console.error("ERPNext reporting error:", errorMsg);
    
    if (error.response?.status === 401 || error.response?.status === 403) {
      throw new Error(`ERPNext Authentication Failed: Please check your API Key and Secret in ERPNext. (Status: ${error.response.status})`);
    }
    
    throw new Error(`ERPNext Error: ${errorMsg}`);
  }
}

// Hourly Job
async function runHourlyJob() {
  console.log("Running hourly local detection job for all active cameras...");
  let totalHumans = 0;
  let totalVehicles = 0;

  for (const camera of cameras) {
    if (!camera.isActive || !camera.url) continue;

    try {
      const frameBuffer = await captureFrame(camera.url);
      const { humanCount, vehicleCount } = await detectObjectsLocal(frameBuffer);
      
      const timestamp = new Date().toISOString();
      
      // Initialize if not exists
      if (!latestCounts[camera.id]) {
        latestCounts[camera.id] = { currentHumans: 0, totalHumans: 0, currentVehicles: 0, totalVehicles: 0, timestamp };
      }

      const prev = latestCounts[camera.id];
      // For hourly job, we just update current and add to total if it's higher (simple heuristic)
      // but the real cumulative logic will happen via the /api/cameras/:id/increment endpoint
      latestCounts[camera.id] = {
        currentHumans: humanCount,
        totalHumans: Math.max(prev.totalHumans, prev.totalHumans + humanCount), // This is just a fallback
        currentVehicles: vehicleCount,
        totalVehicles: Math.max(prev.totalVehicles, prev.totalVehicles + vehicleCount),
        timestamp
      };
      
      totalHumans += humanCount;
      totalVehicles += vehicleCount;
      console.log(`Camera ${camera.id} (${camera.name}): Detected ${humanCount} humans, ${vehicleCount} vehicles.`);
    } catch (error: any) {
      console.error(`Hourly job failed for camera ${camera.id}:`, error.message);
    }
  }

  if (totalHumans > 0 || totalVehicles > 0) {
    countsHistory.push({
      timestamp: new Date().toISOString(),
      humanCount: totalHumans,
      vehicleCount: totalVehicles
    });

    if (countsHistory.length > 24) countsHistory.shift();
    await reportToERPNext(totalHumans);
  }
}

setInterval(runHourlyJob, 3600000);

// API Routes
app.get("/api/history", (req, res) => {
  res.json(countsHistory);
});

app.get("/api/cameras/counts", (req, res) => {
  res.json(latestCounts);
});

app.post("/api/cameras/:id/increment", (req, res) => {
  const cameraId = parseInt(req.params.id);
  const { type } = req.body; // 'human' or 'vehicle'
  
  if (!latestCounts[cameraId]) {
    latestCounts[cameraId] = { currentHumans: 0, totalHumans: 0, currentVehicles: 0, totalVehicles: 0, timestamp: new Date().toISOString() };
  }
  
  if (type === 'human') {
    latestCounts[cameraId].totalHumans += 1;
  } else if (type === 'vehicle') {
    latestCounts[cameraId].totalVehicles += 1;
  }
  
  latestCounts[cameraId].timestamp = new Date().toISOString();
  res.json(latestCounts[cameraId]);
});

app.post("/api/cameras/:id/current", (req, res) => {
  const cameraId = parseInt(req.params.id);
  const { currentHumans, currentVehicles } = req.body;
  
  if (!latestCounts[cameraId]) {
    latestCounts[cameraId] = { currentHumans: 0, totalHumans: 0, currentVehicles: 0, totalVehicles: 0, timestamp: new Date().toISOString() };
  }
  
  latestCounts[cameraId].currentHumans = currentHumans;
  latestCounts[cameraId].currentVehicles = currentVehicles;
  latestCounts[cameraId].timestamp = new Date().toISOString();
  res.json(latestCounts[cameraId]);
});

app.get("/api/cameras", (req, res) => {
  res.json(cameras);
});

app.post("/api/cameras", (req, res) => {
  const { updatedCameras } = req.body;
  if (Array.isArray(updatedCameras)) {
    cameras = updatedCameras;
    res.json({ success: true, cameras });
  } else {
    res.status(400).json({ error: "Invalid camera data" });
  }
});

app.get("/api/cameras/status", async (req, res) => {
  const statusResults = await Promise.all(cameras.map(async (camera) => {
    if (!camera.url) return { ...camera, status: 'inactive' };
    
    // Check if it's a private IP
    const fullUrl = getFullRtspUrl(camera.url);
    const isPrivate = /(192\.168\.|10\.|172\.(1[6-9]|2[0-9]|3[0-1])\.|localhost|127\.0\.0\.1)/.test(fullUrl);

    try {
      // For status check, we just try to get a frame with a shorter timeout
      await captureFrame(camera.url);
      return { ...camera, status: 'active' };
    } catch (err) {
      return { ...camera, status: isPrivate ? 'unreachable' : 'inactive' };
    }
  }));
  res.json(statusResults);
});

app.get("/api/cameras/:id/stream", async (req, res) => {
  const cameraId = parseInt(req.params.id);
  const camera = cameras.find(c => c.id === cameraId);
  
  if (!camera || !camera.url) {
    return res.status(404).send("Camera not found or URL not configured.");
  }

  console.log(`Starting RTSP to MJPEG proxy for Camera ${cameraId} at ${camera.url}`);

  const fullUrl = getFullRtspUrl(camera.url);

  // Set headers for MJPEG stream
  res.setHeader('Content-Type', 'multipart/x-mixed-replace; boundary=ffmpeg');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('Pragma', 'no-cache');

  const ffmpegProcess = ffmpeg(fullUrl)
    .inputOptions([
      '-rtsp_transport', 'tcp',
      '-timeout', '10000000',  // 10 second timeout (in microseconds)
      '-rtsp_flags', 'prefer_tcp'
    ])
    .outputOptions([
      '-map', '0:v:0',
      '-an',
      '-f', 'mpjpeg',
      '-vcodec', 'mjpeg',
      '-q:v', '5', // Quality (1-31, lower is better)
      '-r', '5'    // Frame rate
    ])
    .on('start', (commandLine) => {
      console.log('Spawned FFmpeg stream with command: ' + commandLine);
    })
    .on('error', (err) => {
      let message = err.message;
      const isPrivate = /(192\.168\.|10\.|172\.(1[6-9]|2[0-9]|3[0-1])\.|localhost|127\.0\.0\.1)/.test(fullUrl);
      
      if (message.includes('exited with code 1') && isPrivate) {
        message = "🚨 Stream Error: Private IP detected. Cloud servers cannot access local IPs (192.168.x.x). Use Port Forwarding or a Tunnel (ngrok) to make your camera accessible from the internet.";
      }

      console.error(`FFmpeg stream error for Camera ${cameraId}:`, message);
      if (!res.headersSent) {
        res.status(500).send(message);
      }
      res.end();
    });

  ffmpegProcess.pipe(res, { end: true });

  req.on('close', () => {
    console.log(`Stream proxy for Camera ${cameraId} closed by client.`);
    ffmpegProcess.kill('SIGKILL');
  });
});

app.post("/api/trigger", async (req, res) => {
  const { cameraId } = req.body;
  const camera = cameras.find(c => c.id === cameraId) || cameras.find(c => c.isActive && c.url);

  if (!camera || !camera.url) {
    return res.status(400).json({ error: "No active camera found to trigger." });
  }

  try {
    const frameBuffer = await captureFrame(camera.url);
    const result = await detectObjectsLocal(frameBuffer);
    const timestamp = new Date().toISOString();
    
    // Update latest counts (legacy trigger still updates current)
    if (!latestCounts[camera.id]) {
      latestCounts[camera.id] = { currentHumans: 0, totalHumans: 0, currentVehicles: 0, totalVehicles: 0, timestamp };
    }
    latestCounts[camera.id].currentHumans = result.humanCount;
    latestCounts[camera.id].currentVehicles = result.vehicleCount;
    latestCounts[camera.id].timestamp = timestamp;
    
    res.json({ ...result, timestamp, cameraName: camera.name });
  } catch (error: any) {
    res.status(500).json({ error: error.message });
  }
});

app.post("/api/test-erpnext", async (req, res) => {
  try {
    const testCount = Math.floor(Math.random() * 100);
    await reportToERPNext(testCount);
    res.json({ success: true, message: `Test data (${testCount}) sent to ERPNext` });
  } catch (error: any) {
    res.status(500).json({ error: error.message });
  }
});

// Vite middleware for development
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
