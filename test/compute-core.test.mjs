import test from 'node:test';
import assert from 'node:assert/strict';
import {
  renderZeroFilterLevels,
  samplePatchMedianRgb,
  flattenConnectedBackground,
  runBilateralCpu,
} from '../public/compute-core.mjs';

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
