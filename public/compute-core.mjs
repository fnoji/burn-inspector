/**
 * Pure CPU reference & utility functions for chromatic stripe / AI burn inspection and removal.
 * Shared between Web Worker CPU fallback and Node.js unit tests.
 */

export function renderZeroFilterLevels(srcRgba, width, height, refRgb, gain = 15) {
  const pixelCount = width * height;
  const out = new Uint8ClampedArray(pixelCount * 4);
  const r0 = refRgb[0];
  const g0 = refRgb[1];
  const b0 = refRgb[2];

  for (let i = 0; i < pixelCount; i++) {
    const o = i * 4;
    out[o] = (srcRgba[o] - r0) * gain + 128;
    out[o + 1] = (srcRgba[o + 1] - g0) * gain + 128;
    out[o + 2] = (srcRgba[o + 2] - b0) * gain + 128;
    out[o + 3] = srcRgba[o + 3];
  }
  return out;
}

export function renderSineBandingCheck(srcRgba, width, height, period = 10) {
  const pixelCount = width * height;
  const out = new Uint8ClampedArray(pixelCount * 4);
  const freq = (2 * Math.PI) / Math.max(2, period);

  for (let i = 0; i < pixelCount; i++) {
    const o = i * 4;
    const lum = 0.299 * srcRgba[o] + 0.587 * srcRgba[o + 1] + 0.114 * srcRgba[o + 2];
    const v = (Math.sin(lum * freq) * 0.5 + 0.5) * 255;
    out[o] = v;
    out[o + 1] = v;
    out[o + 2] = v;
    out[o + 3] = srcRgba[o + 3];
  }
  return out;
}

export function samplePatchMedianRgb(srcRgba, width, height, cx, cy, halfBox = 12) {
  const x1 = Math.max(0, Math.round(cx) - halfBox);
  const y1 = Math.max(0, Math.round(cy) - halfBox);
  const x2 = Math.min(width - 1, Math.round(cx) + halfBox);
  const y2 = Math.min(height - 1, Math.round(cy) + halfBox);

  const rs = [];
  const gs = [];
  const bs = [];
  const cIdx = (Math.min(height - 1, Math.max(0, Math.round(cy))) * width +
    Math.min(width - 1, Math.max(0, Math.round(cx)))) * 4;
  const cr = srcRgba[cIdx];
  const cg = srcRgba[cIdx + 1];
  const cb = srcRgba[cIdx + 2];

  for (let y = y1; y <= y2; y++) {
    for (let x = x1; x <= x2; x++) {
      const o = (y * width + x) * 4;
      const dr = Math.abs(srcRgba[o] - cr);
      const dg = Math.abs(srcRgba[o + 1] - cg);
      const db = Math.abs(srcRgba[o + 2] - cb);
      if (dr < 18 && dg < 18 && db < 18) {
        rs.push(srcRgba[o]);
        gs.push(srcRgba[o + 1]);
        bs.push(srcRgba[o + 2]);
      }
    }
  }
  if (rs.length === 0) return [cr, cg, cb];
  rs.sort((a, b) => a - b);
  gs.sort((a, b) => a - b);
  bs.sort((a, b) => a - b);
  const mid = rs.length >> 1;
  return [rs[mid], gs[mid], bs[mid]];
}

/**
 * Flood-fills border-connected flat background pixels within tolerance of corner median color,
 * removing rectangular patch-stitching tonal steps (like the vertical seam in Sakura).
 */
export function flattenConnectedBackground(rgba, width, height, tolerance = 16) {
  const out = new Uint8ClampedArray(rgba);
  const corners = [
    samplePatchMedianRgb(rgba, width, height, 8, 8, 6),
    samplePatchMedianRgb(rgba, width, height, width - 9, 8, 6),
    samplePatchMedianRgb(rgba, width, height, width - 9, height - 9, 6),
  ];
  const rs = corners.map((c) => c[0]).sort((a, b) => a - b);
  const gs = corners.map((c) => c[1]).sort((a, b) => a - b);
  const bs = corners.map((c) => c[2]).sort((a, b) => a - b);
  const bgR = rs[1];
  const bgG = gs[1];
  const bgB = bs[1];

  const pixelCount = width * height;
  const visited = new Uint8Array(pixelCount);
  const queue = new Int32Array(pixelCount);
  let head = 0;
  let tail = 0;

  const tryPush = (idx) => {
    if (visited[idx]) return;
    const o = idx * 4;
    const dr = Math.abs(rgba[o] - bgR);
    const dg = Math.abs(rgba[o + 1] - bgG);
    const db = Math.abs(rgba[o + 2] - bgB);
    if (dr <= tolerance && dg <= tolerance && db <= tolerance) {
      visited[idx] = 1;
      queue[tail++] = idx;
    }
  };

  for (let x = 0; x < width; x++) {
    tryPush(x);
    tryPush((height - 1) * width + x);
  }
  for (let y = 0; y < height; y++) {
    tryPush(y * width);
    tryPush(y * width + (width - 1));
  }

  while (head < tail) {
    const idx = queue[head++];
    const x = idx % width;
    const y = (idx / width) | 0;
    if (x > 0) tryPush(idx - 1);
    if (x + 1 < width) tryPush(idx + 1);
    if (y > 0) tryPush(idx - width);
    if (y + 1 < height) tryPush(idx + width);
  }

  // Feather 1px next to non-background edges to preserve smooth anti-aliasing on hair/clothes
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (!visited[idx]) continue;
      let neighborNonBg = false;
      if (x > 0 && !visited[idx - 1]) neighborNonBg = true;
      else if (x + 1 < width && !visited[idx + 1]) neighborNonBg = true;
      else if (y > 0 && !visited[idx - width]) neighborNonBg = true;
      else if (y + 1 < height && !visited[idx + width]) neighborNonBg = true;

      if (!neighborNonBg) {
        const o = idx * 4;
        out[o] = bgR;
        out[o + 1] = bgG;
        out[o + 2] = bgB;
      }
    }
  }
  return out;
}

/**
 * Deterministic PRNG for reproducible sub-LSB triangular dithering.
 */
function hash01(x, y, c) {
  let h = (x * 374761393 + y * 668265263 + c * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/**
 * Computes flat-area chromatic noise and horizontal stripe oscillation metrics.
 */
export function computeBurnMetrics(rgba, width, height) {
  let localChromaStdSum = 0;
  let horizStripeEnergy = 0;
  let validPatchCount = 0;

  // Measure local within-tile chroma std and vertical row-mean oscillation inside flat 24x24 tiles
  const tile = 24;
  for (let ty = 0; ty + tile < height; ty += tile) {
    for (let tx = 0; tx + tile < width; tx += tile) {
      let minY = 255;
      let maxY = 0;
      let rgSum = 0, rgSum2 = 0;
      let bgSum = 0, bgSum2 = 0;
      const rowRg = new Float32Array(tile);

      for (let dy = 0; dy < tile; dy++) {
        let rRow = 0;
        for (let dx = 0; dx < tile; dx++) {
          const o = ((ty + dy) * width + (tx + dx)) * 4;
          const lum = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
          if (lum < minY) minY = lum;
          if (lum > maxY) maxY = lum;
          const rg = rgba[o] - rgba[o + 1];
          const bg = rgba[o + 2] - rgba[o + 1];
          rgSum += rg;
          rgSum2 += rg * rg;
          bgSum += bg;
          bgSum2 += bg * bg;
          rRow += rg;
        }
        rowRg[dy] = rRow / tile;
      }

      if (maxY - minY < 9) {
        const n = tile * tile;
        const varRg = Math.max(0, rgSum2 / n - (rgSum / n) ** 2);
        const varBg = Math.max(0, bgSum2 / n - (bgSum / n) ** 2);
        localChromaStdSum += Math.sqrt(varRg + varBg);

        let osc = 0;
        for (let dy = 0; dy < tile - 8; dy++) {
          const d = rowRg[dy + 8] - rowRg[dy];
          osc += d * d;
        }
        horizStripeEnergy += Math.sqrt(osc / (tile - 8));
        validPatchCount++;
      }
    }
  }

  const chromaStd = validPatchCount > 0 ? localChromaStdSum / validPatchCount : 0;
  const stripeScore = validPatchCount > 0 ? horizStripeEnergy / validPatchCount : 0;
  return {
    chromaStd: Number(chromaStd.toFixed(3)),
    stripeScore: Number(stripeScore.toFixed(3)),
  };
}

/**
 * Full CPU implementation of the isotropic strict edge-preserving bilateral analyzer & cleanser.
 * Matches the WebGPU compute shader math closely.
 */
export function runBilateralCpu(srcRgba, width, height, options = {}) {
  const {
    radius = 32,
    stride = 4,
    lumaSigma = 5.5,
    chromaSigma = 5.5,
    lumaBoost = 14.0,
    chromaBoost = 24.0,
    dither = true,
    flattenBg = false,
    bgTolerance = 16,
    passes = 1,
    cleanOnly = false,
  } = options;

  const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));
  const runSinglePass = (inRgba, applyDither, buildMaps) => {
    const pixelCount = width * height;
    const Y = new Float32Array(pixelCount);
    const Cb = new Float32Array(pixelCount);
    const Cr = new Float32Array(pixelCount);

    for (let i = 0; i < pixelCount; i++) {
      const o = i * 4;
      const r = inRgba[o];
      const g = inRgba[o + 1];
      const b = inRgba[o + 2];
      Y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      Cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0;
      Cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0;
    }

    let sY = null;
    let sCb = null;
    let sCr = null;
    if (buildMaps) {
      sY = new Float32Array(pixelCount);
      sCb = new Float32Array(pixelCount);
      sCr = new Float32Array(pixelCount);
      for (let y = 0; y < height; y++) {
        const ym = Math.max(0, y - 1);
        const yp = Math.min(height - 1, y + 1);
        for (let x = 0; x < width; x++) {
          const xm = Math.max(0, x - 1);
          const xp = Math.min(width - 1, x + 1);
          const i00 = ym * width + xm, i01 = ym * width + x, i02 = ym * width + xp;
          const i10 = y * width + xm,  i11 = y * width + x,  i12 = y * width + xp;
          const i20 = yp * width + xm, i21 = yp * width + x, i22 = yp * width + xp;
          sY[i11] = (Y[i00] + 2*Y[i01] + Y[i02] + 2*Y[i10] + 4*Y[i11] + 2*Y[i12] + Y[i20] + 2*Y[i21] + Y[i22]) * 0.0625;
          sCb[i11] = (Cb[i00] + 2*Cb[i01] + Cb[i02] + 2*Cb[i10] + 4*Cb[i11] + 2*Cb[i12] + Cb[i20] + 2*Cb[i21] + Cb[i22]) * 0.0625;
          sCr[i11] = (Cr[i00] + 2*Cr[i01] + Cr[i02] + 2*Cr[i10] + 4*Cr[i11] + 2*Cr[i12] + Cr[i20] + 2*Cr[i21] + Cr[i22]) * 0.0625;
        }
      }
    }

    const inv2L2 = 1.0 / (2.0 * lumaSigma * lumaSigma);
    const inv2C2 = 1.0 / (2.0 * chromaSigma * chromaSigma);
    const spatialSigma = radius * 0.7;
    const inv2S2 = 1.0 / (2.0 * spatialSigma * spatialSigma);

    const offsets = [];
    for (let d = -radius; d <= radius; d += stride) offsets.push(d);
    const nOff = offsets.length;
    const spatialWeights = new Float32Array(nOff * nOff);
    for (let iy = 0; iy < nOff; iy++) {
      for (let ix = 0; ix < nOff; ix++) {
        const dy = offsets[iy];
        const dx = offsets[ix];
        spatialWeights[iy * nOff + ix] = Math.exp(-(dx * dx + dy * dy) * inv2S2);
      }
    }

    const cleaned = new Uint8ClampedArray(pixelCount * 4);
    const naturalBoost = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;
    const isolatedMap = buildMaps ? new Uint8ClampedArray(pixelCount * 4) : null;

    for (let y = 0; y < height; y++) {
      const ym1 = Math.max(0, y - 1);
      const yp1 = Math.min(height - 1, y + 1);
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const cY = Y[idx];
        const cCb = Cb[idx];
        const cCr = Cr[idx];

        let yMin = 255.0;
        let yMax = 0.0;
        const xm1 = Math.max(0, x - 1);
        const xp1 = Math.min(width - 1, x + 1);
        for (let yy = ym1; yy <= yp1; yy++) {
          const rowOff = yy * width;
          for (let xx = xm1; xx <= xp1; xx++) {
            const v = Y[rowOff + xx];
            if (v < yMin) yMin = v;
            if (v > yMax) yMax = v;
          }
        }
        const edgeProtect = Math.min(1.0, Math.max(0.0, (yMax - yMin - 8.0) / 10.0));

        let accY = 0.0;
        let accCb = 0.0;
        let accCr = 0.0;
        let wSum = 0.0;

        for (let iy = 0; iy < nOff; iy++) {
          let ny = y + offsets[iy];
          if (ny < 0) ny = -ny;
          else if (ny >= height) ny = 2 * height - 2 - ny;
          ny = Math.max(0, Math.min(height - 1, ny));
          const rowBase = ny * width;

          for (let ix = 0; ix < nOff; ix++) {
            let nx = x + offsets[ix];
            if (nx < 0) nx = -nx;
            else if (nx >= width) nx = 2 * width - 2 - nx;
            nx = Math.max(0, Math.min(width - 1, nx));

            const nIdx = rowBase + nx;
            const dY = Y[nIdx] - cY;
            const dCb = Cb[nIdx] - cCb;
            const dCr = Cr[nIdx] - cCr;
            const exponent = -(dY * dY) * inv2L2 - (dCb * dCb + dCr * dCr) * inv2C2;
            if (exponent > -14.0) {
              const w = spatialWeights[iy * nOff + ix] * Math.exp(exponent);
              accY += Y[nIdx] * w;
              accCb += Cb[nIdx] * w;
              accCr += Cr[nIdx] * w;
              wSum += w;
            }
          }
        }

        const invW = wSum > 1e-8 ? 1.0 / wSum : 1.0;
        const baseY = wSum > 1e-8 ? accY * invW : cY;
        const baseCb = wSum > 1e-8 ? accCb * invW : cCb;
        const baseCr = wSum > 1e-8 ? accCr * invW : cCr;

        const finY = baseY * (1.0 - edgeProtect) + cY * edgeProtect;
        const finCb = baseCb * (1.0 - edgeProtect) + cCb * edgeProtect;
        const finCr = baseCr * (1.0 - edgeProtect) + cCr * edgeProtect;

        let cleanR = finY + 1.402 * (finCr - 128.0);
        let cleanG = finY - 0.344136 * (finCb - 128.0) - 0.714136 * (finCr - 128.0);
        let cleanB = finY + 1.772 * (finCb - 128.0);

        if (applyDither && edgeProtect < 0.5) {
          cleanR += (hash01(x, y, 0) - hash01(x, y, 3)) * 0.45;
          cleanG += (hash01(x, y, 1) - hash01(x, y, 4)) * 0.45;
          cleanB += (hash01(x, y, 2) - hash01(x, y, 5)) * 0.45;
        }

        const o = idx * 4;
        const alpha = inRgba[o + 3];
        cleaned[o] = Math.round(cleanR);
        cleaned[o + 1] = Math.round(cleanG);
        cleaned[o + 2] = Math.round(cleanB);
        cleaned[o + 3] = alpha;

        if (buildMaps) {
          const resY = sY[idx] - baseY;
          const resCb = sCb[idx] - baseCb;
          const resCr = sCr[idx] - baseCr;

          const bstY = baseY + resY * lumaBoost;
          const bstCb = baseCb + resCb * chromaBoost;
          const bstCr = baseCr + resCr * chromaBoost;
          naturalBoost[o] = bstY + 1.402 * (bstCr - 128.0);
          naturalBoost[o + 1] = bstY - 0.344136 * (bstCb - 128.0) - 0.714136 * (bstCr - 128.0);
          naturalBoost[o + 2] = bstY + 1.772 * (bstCb - 128.0);
          naturalBoost[o + 3] = alpha;

          const ctxY = 128.0 + (cY - 128.0) * 0.18 + resY * (lumaBoost * 1.15);
          const mapCb = 128.0 + resCb * (chromaBoost * 1.15);
          const mapCr = 128.0 + resCr * (chromaBoost * 1.15);
          isolatedMap[o] = ctxY + 1.402 * (mapCr - 128.0);
          isolatedMap[o + 1] = ctxY - 0.344136 * (mapCb - 128.0) - 0.714136 * (mapCr - 128.0);
          isolatedMap[o + 2] = ctxY + 1.772 * (mapCb - 128.0);
          isolatedMap[o + 3] = alpha;
        }
      }
    }

    return { cleaned, naturalBoost, isolatedMap };
  };

  const first = runSinglePass(srcRgba, dither && totalPasses === 1, !cleanOnly);
  let cleanedRgba = first.cleaned;
  for (let p = 2; p <= totalPasses; p++) {
    cleanedRgba = runSinglePass(cleanedRgba, dither && p === totalPasses, false).cleaned;
  }

  if (flattenBg) {
    cleanedRgba = flattenConnectedBackground(cleanedRgba, width, height, bgTolerance);
  }

  if (cleanOnly) {
    return { cleanedRgba };
  }

  return {
    cleanedRgba,
    naturalBoostRgba: first.naturalBoost,
    isolatedMapRgba: first.isolatedMap,
    beforeMetrics: computeBurnMetrics(srcRgba, width, height),
    afterMetrics: computeBurnMetrics(cleanedRgba, width, height),
  };
}
