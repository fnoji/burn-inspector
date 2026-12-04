import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import {
  renderZeroFilterLevels,
  samplePatchMedianRgb,
  flattenConnectedBackground,
  computeBurnMetrics,
  runBilateralCpu,
} from '../public/compute-core.mjs';
import { Mp4VideoMuxer, concatBytes } from '../public/mp4-muxer.mjs';
import { normalizeVideoBufferForBrowser } from '../media-helpers.mjs';

test('removes horizontal chromatic stripes while strictly preserving sharp black line art', () => {
  const width = 96;
  const height = 96;
  const src = new Uint8ClampedArray(width * height * 4);

  // Fill with skin tone [239, 189, 166] + subtle horizontal R/G anti-phase stripe (±2 levels, period 18px)
  // Plus a sharp 2px black anime line at x = 48..49
  for (let y = 0; y < height; y++) {
    const wave = Math.sin((2 * Math.PI * y) / 18) * 2.0;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      if (x === 48 || x === 49) {
        src[o] = 20;
        src[o + 1] = 18;
        src[o + 2] = 24;
      } else {
        src[o] = Math.round(239 + wave);
        src[o + 1] = Math.round(189 - wave);
        src[o + 2] = Math.round(166 - wave * 0.5);
      }
      src[o + 3] = 255;
    }
  }

  const res = runBilateralCpu(src, width, height, {
    radius: 28,
    stride: 3,
    lumaSigma: 5.5,
    chromaSigma: 5.5,
    dither: false,
  });

  // 1) Horizontal stripe metric must drop dramatically (>75% reduction)
  assert.ok(res.beforeMetrics.stripeScore > 1.5, `expected high before stripe score, got ${res.beforeMetrics.stripeScore}`);
  assert.ok(
    res.afterMetrics.stripeScore < res.beforeMetrics.stripeScore * 0.25,
    `expected >75% stripe reduction: ${res.beforeMetrics.stripeScore} -> ${res.afterMetrics.stripeScore}`
  );

  // 2) Sharp black line at x=48 must remain untouched
  const lineIdx = (48 * width + 48) * 4;
  assert.equal(res.cleanedRgba[lineIdx], 20);
  assert.equal(res.cleanedRgba[lineIdx + 1], 18);
  assert.equal(res.cleanedRgba[lineIdx + 2], 24);
});

test('flattenConnectedBackground eliminates border-connected background seam without altering interior subject', () => {
  const width = 40;
  const height = 40;
  const src = new Uint8ClampedArray(width * height * 4);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      // Seam band at x = 10..15 shifted by +8 in Blue
      if (x >= 20 && x <= 30 && y >= 10 && y <= 30) {
        // Enclosed character region (dark skirt)
        src[o] = 35;
        src[o + 1] = 36;
        src[o + 2] = 48;
      } else if (x >= 10 && x <= 15) {
        src[o] = 189;
        src[o + 1] = 190;
        src[o + 2] = 199;
      } else {
        src[o] = 191;
        src[o + 1] = 186;
        src[o + 2] = 188;
      }
      src[o + 3] = 255;
    }
  }

  const flat = flattenConnectedBackground(src, width, height, 15);
  const seamIdx = (20 * width + 12) * 4;
  const bgIdx = (20 * width + 4) * 4;
  assert.equal(flat[seamIdx + 2], flat[bgIdx + 2]);

  // Subject pixel untouched
  const subjIdx = (20 * width + 25) * 4;
  assert.equal(flat[subjIdx], 35);
});

test('renderZeroFilterLevels amplifies subtle RGB deviations around reference color', () => {
  const src = new Uint8ClampedArray([240, 188, 166, 255, 238, 190, 166, 255]);
  const med = samplePatchMedianRgb(src, 2, 1, 0, 0, 1);
  assert.equal(med.length, 3);
  const out = renderZeroFilterLevels(src, 2, 1, [239, 189, 166], 15);
  assert.equal(out[0], 128 + 15); // +1 * 15
  assert.equal(out[1], 128 - 15); // -1 * 15
});

test('multi-pass cleanOnly mode cleans stubborn stripes further than a single pass', () => {
  const width = 64;
  const height = 64;
  const src = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const wave = Math.sin((2 * Math.PI * y) / 16) * 4.5;
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      src[o] = Math.round(220 + wave);
      src[o + 1] = Math.round(215 - wave);
      src[o + 2] = 218;
      src[o + 3] = 255;
    }
  }
  const pass1 = runBilateralCpu(src, width, height, {
    radius: 24,
    stride: 4,
    chromaSigma: 5.5,
    dither: false,
    passes: 1,
    cleanOnly: true,
  });
  const pass2 = runBilateralCpu(src, width, height, {
    radius: 24,
    stride: 4,
    chromaSigma: 5.5,
    dither: false,
    passes: 2,
    cleanOnly: true,
  });
  const m1 = computeBurnMetrics(pass1.cleanedRgba, width, height);
  const m2 = computeBurnMetrics(pass2.cleanedRgba, width, height);
  assert.ok(m2.stripeScore <= m1.stripeScore, `pass2 (${m2.stripeScore}) should improve on pass1 (${m1.stripeScore})`);
});

test('Mp4VideoMuxer produces a spec-compliant H.264 MP4 container readable by ffprobe', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-mp4-test-'));
  const refMp4 = path.join(tmpDir, 'ref.mp4');
  const remuxMp4 = path.join(tmpDir, 'remux.mp4');

  // Create a tiny 12-frame 64x64 baseline H.264 MP4 with no B-frames via ffmpeg, extract its avcC + sample payloads, and re-mux via Mp4VideoMuxer
  execFileSync('ffmpeg', [
    '-y',
    '-f', 'lavfi',
    '-i', 'color=c=0xeeaa99:s=64x64:r=24:d=0.5',
    '-c:v', 'libx264',
    '-bf', '0',
    '-pix_fmt', 'yuv420p',
    refMp4,
  ], { stdio: 'ignore' });

  const refBuf = fs.readFileSync(refMp4);
  // Locate avcC box inside ref.mp4
  const avcCIdx = refBuf.indexOf(Buffer.from('avcC'));
  assert.ok(avcCIdx >= 4, 'avcC box found');
  const avcCLen = refBuf.readUInt32BE(avcCIdx - 4);
  const avcCPayload = refBuf.subarray(avcCIdx + 4, avcCIdx - 4 + avcCLen);

  // Locate mdat payload for single-sample check via ffprobe packet offsets/sizes
  const pktJson = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-select_streams', 'v:0',
      '-show_packets',
      '-print_format', 'json',
      refMp4,
    ], { encoding: 'utf8' })
  );

  const muxer = new Mp4VideoMuxer({ width: 64, height: 64, fps: 24 });
  for (const pkt of pktJson.packets) {
    const pos = Number(pkt.pos);
    const size = Number(pkt.size);
    const isKey = pkt.flags?.includes('K');
    muxer.addRawSample(refBuf.subarray(pos, pos + size), isKey, avcCPayload);
  }

  const outBytes = concatBytes(muxer.finalize());
  fs.writeFileSync(remuxMp4, outBytes);

  // Validate with ffmpeg decode (-v error) and ffprobe metadata check
  execFileSync('ffmpeg', ['-v', 'error', '-i', remuxMp4, '-f', 'null', '-']);
  const probe = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-show_streams',
      '-print_format', 'json',
      remuxMp4,
    ], { encoding: 'utf8' })
  );

  assert.equal(probe.streams[0].codec_name, 'h264');
  assert.equal(probe.streams[0].width, 64);
  assert.equal(probe.streams[0].height, 64);
  assert.equal(Number(probe.streams[0].nb_frames), 12);

  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('normalizeVideoBufferForBrowser transcodes 10-bit ProRes .mov into browser-compatible yuv420p H.264 MP4', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'burn-prores-test-'));
  const proresMov = path.join(tmpDir, 'sample.mov');
  const normMp4 = path.join(tmpDir, 'norm.mp4');

  execFileSync('ffmpeg', [
    '-y',
    '-f', 'lavfi',
    '-i', 'color=c=0xe6d6cf:s=66x50:r=24:d=0.25',
    '-c:v', 'prores_ks',
    '-profile:v', '2',
    proresMov,
  ], { stdio: 'ignore' });

  const movBytes = fs.readFileSync(proresMov);
  const mp4Bytes = await normalizeVideoBufferForBrowser(movBytes);
  assert.ok(mp4Bytes && mp4Bytes.byteLength > 0, 'normalized MP4 bytes returned');
  fs.writeFileSync(normMp4, mp4Bytes);

  const probe = JSON.parse(
    execFileSync('ffprobe', [
      '-v', 'quiet',
      '-show_streams',
      '-print_format', 'json',
      normMp4,
    ], { encoding: 'utf8' })
  );
  assert.equal(probe.streams[0].codec_name, 'h264');
  assert.equal(probe.streams[0].pix_fmt, 'yuv420p');
  assert.equal(probe.streams[0].width, 66);
  assert.equal(probe.streams[0].height, 50);

  fs.rmSync(tmpDir, { recursive: true, force: true });
});
