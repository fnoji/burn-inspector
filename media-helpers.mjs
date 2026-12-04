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

const COLOR_NAME_TO_CICP = {
  bt709: 1,
  fcc: 4,
  bt470bg: 5,
  smpte170m: 6,
  linear: 8,
  'iec61966-2-1': 13,
  smpte2084: 16,
  'arib-std-b67': 18,
};

function escapeLavfiPath(filePath) {
  return filePath.replace(/\\/g, '/').replace(/:/g, '\\:').replace(/'/g, "\\'");
}

/**
 * 輝度統計（signalstats）で先頭フレームの YMIN/YMAX を計測し、フルレンジ映像かを推定する。
 */
async function probeFrameLumaExtrema(videoPath, ffprobeBin) {
  try {
    const lavfiInput = `movie='${escapeLavfiPath(videoPath)}',signalstats`;
    const { stdout } = await execFileAsync(ffprobeBin, [
      '-v', 'quiet',
      '-f', 'lavfi',
      '-i', lavfiInput,
      '-show_entries', 'frame_tags=lavfi.signalstats.YMIN,lavfi.signalstats.YMAX',
      '-read_intervals', '%+#1',
      '-of', 'json',
    ]);
    const info = JSON.parse(stdout);
    const tags = info?.frames?.[0]?.tags;
    const ymin = Number(tags?.['lavfi.signalstats.YMIN']);
    const ymax = Number(tags?.['lavfi.signalstats.YMAX']);
    if (Number.isFinite(ymin) && Number.isFinite(ymax)) {
      return { ymin, ymax };
    }
  } catch {
    // 統計取得失敗時はフォールバック判定に任せる
  }
  return null;
}

function normalizeColorTagName(rawName) {
  if (!rawName || rawName === 'unknown' || rawName === 'reserved') return null;
  return COLOR_NAME_TO_CICP[rawName] ? rawName : null;
}

/**
 * 出力MP4の映像ストリームからカラーメタデータと実レンジを解決する。
 */
async function resolveCleanVideoColorParams(cleanPath, origPath, ffprobeBin) {
  const probeStream = async (filePath) => {
    try {
      const { stdout } = await execFileAsync(ffprobeBin, [
        '-v', 'quiet',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,color_range,color_space,color_transfer,color_primaries',
        '-of', 'json',
        filePath,
      ]);
      return JSON.parse(stdout)?.streams?.[0] ?? null;
    } catch {
      return null;
    }
  };

  const cleanStream = await probeStream(cleanPath);
  if (!cleanStream) return null;

  const origStream = await probeStream(origPath);

  let isFullRange;
  if (cleanStream.color_range === 'pc') {
    isFullRange = true;
  } else if (cleanStream.color_range === 'tv') {
    isFullRange = false;
  } else {
    // color_range が unknown の場合、実ピクセル値（0–255 vs 16–235）から判定する
    const extrema = await probeFrameLumaExtrema(cleanPath, ffprobeBin);
    if (extrema && (extrema.ymin <= 4 || extrema.ymax >= 251)) {
      isFullRange = true;
    } else {
      isFullRange = origStream?.color_range === 'pc';
    }
  }

  const primariesName = normalizeColorTagName(cleanStream.color_primaries) ?? 'bt709';
  const transferName = normalizeColorTagName(cleanStream.color_transfer) ?? 'bt709';
  const matrixName = normalizeColorTagName(cleanStream.color_space) ?? 'bt709';

  const hasUntaggedField =
    !cleanStream.color_range ||
    cleanStream.color_range === 'unknown' ||
    !cleanStream.color_space ||
    cleanStream.color_space === 'unknown' ||
    !cleanStream.color_transfer ||
    cleanStream.color_transfer === 'unknown' ||
    !cleanStream.color_primaries ||
    cleanStream.color_primaries === 'unknown';

  return {
    codecName: cleanStream.codec_name,
    isFullRange,
    needsColorTag: hasUntaggedField,
    ffmpegNames: {
      primaries: primariesName,
      transfer: transferName,
      matrix: matrixName,
    },
    cicp: {
      primaries: COLOR_NAME_TO_CICP[primariesName] ?? 1,
      transfer: COLOR_NAME_TO_CICP[transferName] ?? 1,
      matrix: COLOR_NAME_TO_CICP[matrixName] ?? 1,
    },
  };
}

/**
 * H.264 出力へ SPS VUI および MP4 コンテナのカラー情報を無劣化で付与し、
 * 元動画に音声トラックがある場合は同時にリマックスする。
 */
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

    const [{ stdout }, colorInfo] = await Promise.all([
      execFileAsync(ffprobeBin, [
        '-v', 'quiet',
        '-select_streams', 'a:0',
        '-show_entries', 'stream=codec_name',
        '-of', 'json',
        origPath,
      ]),
      resolveCleanVideoColorParams(cleanPath, origPath, ffprobeBin),
    ]);

    const audioInfo = JSON.parse(stdout);
    const audioCodec = audioInfo?.streams?.[0]?.codec_name;
    const isH264 = colorInfo?.codecName === 'h264';
    // カラー情報欠落（unknown）またはフルレンジ出力のみ SPS VUI 焼き込みを行い、既存の正常な TV レンジ出力には触れない
    const shouldStampColor = isH264 && Boolean(colorInfo?.needsColorTag || colorInfo?.isFullRange);

    if (!audioCodec && !shouldStampColor) {
      return null;
    }

    const videoColorArgs = shouldStampColor
      ? [
          '-bsf:v',
          `h264_metadata=video_full_range_flag=${colorInfo.isFullRange ? 1 : 0}:colour_primaries=${colorInfo.cicp.primaries}:transfer_characteristics=${colorInfo.cicp.transfer}:matrix_coefficients=${colorInfo.cicp.matrix}`,
          '-color_range',
          colorInfo.isFullRange ? 'pc' : 'tv',
          '-colorspace',
          colorInfo.ffmpegNames.matrix,
          '-color_trc',
          colorInfo.ffmpegNames.transfer,
          '-color_primaries',
          colorInfo.ffmpegNames.primaries,
        ]
      : [];

    if (!audioCodec) {
      await execFileAsync(ffmpegBin, [
        '-y',
        '-i', cleanPath,
        '-map', '0:v:0',
        '-c:v', 'copy',
        ...videoColorArgs,
        '-movflags', '+faststart',
        outPath,
      ]);
      return await fs.readFile(outPath);
    }

    const canCopyAudio = audioCodec === 'aac' || audioCodec === 'mp3';
    const audioArgs = canCopyAudio ? ['-c:a', 'copy'] : ['-c:a', 'aac', '-b:a', '192k'];

    try {
      await execFileAsync(ffmpegBin, [
        '-y',
        '-i', cleanPath,
        '-i', origPath,
        '-map', '0:v:0',
        '-map', '1:a:0',
        '-c:v', 'copy',
        ...videoColorArgs,
        ...audioArgs,
        '-shortest',
        '-movflags', '+faststart',
        outPath,
      ]);
    } catch {
      if (videoColorArgs.length === 0) throw new Error('Audio remux failed');
      // h264_metadata が一部ストリームで失敗した場合は従来の音声リマックスへフォールバック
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
    }

    return await fs.readFile(outPath);
  } catch {
    return null;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}
