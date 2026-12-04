import { execFile } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const FFMPEG_CANDIDATES = ['/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', 'ffmpeg'];
const FFPROBE_CANDIDATES = ['/opt/homebrew/bin/ffprobe', '/usr/local/bin/ffprobe', 'ffprobe'];

let cachedBins = undefined;

async function resolveMediaBins() {
  if (cachedBins !== undefined) return cachedBins;
  let ffmpegBin = null;
  let ffprobeBin = null;

  for (const cand of FFMPEG_CANDIDATES) {
    try {
      await execFileAsync(cand, ['-version']);
      ffmpegBin = cand;
      break;
    } catch {
      // Try next
    }
  }
  for (const cand of FFPROBE_CANDIDATES) {
    try {
      await execFileAsync(cand, ['-version']);
      ffprobeBin = cand;
      break;
    } catch {
      // Try next
    }
  }
  cachedBins = { ffmpegBin, ffprobeBin };
  return cachedBins;
}

function parseFrameRate(rateStr) {
  if (!rateStr || typeof rateStr !== 'string') return null;
  const parts = rateStr.split('/');
  if (parts.length === 2) {
    const num = Number(parts[0]);
    const den = Number(parts[1]);
    if (num > 0 && den > 0) return num / den;
  }
  const direct = Number(rateStr);
  return direct > 0 ? direct : null;
}

export async function probeVideoFpsBuffer(videoBytes) {
  const { ffprobeBin } = await resolveMediaBins();
  if (!ffprobeBin) return null;

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'burn-probe-'));
  const inPath = path.join(tmpDir, 'input.vid');
  try {
    await fs.writeFile(inPath, videoBytes);
    const { stdout } = await execFileAsync(ffprobeBin, [
      '-v', 'quiet',
      '-select_streams', 'v:0',
      '-show_entries', 'stream=avg_frame_rate,r_frame_rate',
      '-of', 'json',
      inPath,
    ]);
    const info = JSON.parse(stdout);
    const stream = info?.streams?.[0];
    const fps = parseFrameRate(stream?.avg_frame_rate) || parseFrameRate(stream?.r_frame_rate);
    return fps && fps >= 1 && fps <= 120 ? fps : null;
  } catch {
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Converts videos that Chromium/WebKit cannot natively decode (e.g. ProRes .mov,
 * 10-bit HEVC, yuv444p H.264, MKV/AVI) into a near-lossless, fast-seeking H.264 MP4.
 */
export async function normalizeVideoBufferForBrowser(videoBytes) {
  const { ffmpegBin } = await resolveMediaBins();
  if (!ffmpegBin) return null;

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'burn-norm-'));
  const inPath = path.join(tmpDir, 'input.vid');
  const outPath = path.join(tmpDir, 'normalized.mp4');

  try {
    await fs.writeFile(inPath, videoBytes);
    await execFileAsync(
      ffmpegBin,
      [
        '-y',
        '-i', inPath,
        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '8',
        '-preset', 'ultrafast',
        '-g', '12',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-movflags', '+faststart',
        outPath,
      ],
      { maxBuffer: 32 * 1024 * 1024 }
    );
    return await fs.readFile(outPath);
  } catch {
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

export async function remuxOriginalAudioBuffers(cleanedMp4Bytes, origVideoBytes) {
  const { ffmpegBin, ffprobeBin } = await resolveMediaBins();
  if (!ffmpegBin || !ffprobeBin) return null;

  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'burn-remux-'));
  const cleanPath = path.join(tmpDir, 'clean.mp4');
  const origPath = path.join(tmpDir, 'orig.vid');
  const outPath = path.join(tmpDir, 'out.mp4');

  try {
    await Promise.all([
      fs.writeFile(cleanPath, cleanedMp4Bytes),
      fs.writeFile(origPath, origVideoBytes),
    ]);

    const { stdout } = await execFileAsync(ffprobeBin, [
      '-v', 'quiet',
      '-select_streams', 'a:0',
      '-show_entries', 'stream=codec_name',
      '-of', 'json',
      origPath,
    ]);
    const audioInfo = JSON.parse(stdout);
    const audioCodec = audioInfo?.streams?.[0]?.codec_name;
    if (!audioCodec) return null; // Source had no audio track

    const canCopyAudio = audioCodec === 'aac' || audioCodec === 'mp3';
    const audioArgs = canCopyAudio ? ['-c:a', 'copy'] : ['-c:a', 'aac', '-b:a', '192k'];

    await execFileAsync(ffmpegBin, [
      '-y',
      '-i', cleanPath,
      '-i', origPath,
      '-map', '0:v:0',
      '-map', '1:a:0',
      '-c:v', 'copy',
      ...audioArgs,
      '-shortest',
      '-movflags', '+faststart',
      outPath,
    ]);

    return await fs.readFile(outPath);
  } catch {
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}
