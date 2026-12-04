import {
  runBilateralCpu,
  flattenConnectedBackground,
  computeBurnMetrics,
} from './compute-core.mjs';

const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_BINDING_BYTES = 128 * 1024 * 1024;

let gpu = undefined; // undefined until first run, null when fallen back to CPU
let queue = Promise.resolve();

self.addEventListener('message', ({ data }) => {
  const { jobId, rgbaBuffer, width, height, options } = data;
  queue = queue
    .then(() => processJob(jobId, new Uint8ClampedArray(rgbaBuffer), width, height, options))
    .catch((err) => {
      self.postMessage({ jobId, error: err?.message || String(err) });
    });
});

async function createGpuDevice({ largeBuffers = false, neededBytes = 0 } = {}) {
  if (!('gpu' in navigator)) return null;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;

    const requiredLimits = {};
    if (largeBuffers) {
      requiredLimits.maxBufferSize = Math.min(neededBytes, adapter.limits.maxBufferSize);
      requiredLimits.maxStorageBufferBindingSize = Math.min(
        neededBytes,
        adapter.limits.maxStorageBufferBindingSize
      );
    }
    const device = await adapter.requestDevice({
      requiredFeatures: [],
      requiredLimits,
    });
    return device;
  } catch {
    return null;
  }
}

const SHADER_CODE = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  count: u32,
  radius: i32,
  stride: i32,
  dither: u32,
  inv2L2: f32,
  inv2C2: f32,
  inv2S2: f32,
  lumaBoost: f32,
  chromaBoost: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> srcPacked: array<u32>;
@group(0) @binding(2) var<storage, read_write> cleanPacked: array<u32>;
@group(0) @binding(3) var<storage, read_write> boostPacked: array<u32>;
@group(0) @binding(4) var<storage, read_write> mapPacked: array<u32>;

fn unpackRgb(p: u32) -> vec3f {
  return vec3f(
    f32(p & 0xffu),
    f32((p >> 8u) & 0xffu),
    f32((p >> 16u) & 0xffu)
  );
}

fn packRgba(rgb: vec3f, a: u32) -> u32 {
  let c = vec3u(clamp(round(rgb), vec3f(0.0), vec3f(255.0)));
  return c.x | (c.y << 8u) | (c.z << 16u) | (a << 24u);
}

fn rgbToYCbCr(rgb: vec3f) -> vec3f {
  let y  =  0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
  let cb = -0.168736 * rgb.x - 0.331264 * rgb.y + 0.5 * rgb.z + 128.0;
  let cr =  0.5 * rgb.x - 0.418688 * rgb.y - 0.081312 * rgb.z + 128.0;
  return vec3f(y, cb, cr);
}

fn yCbCrToRgb(ycc: vec3f) -> vec3f {
  let cb = ycc.y - 128.0;
  let cr = ycc.z - 128.0;
  return vec3f(
    ycc.x + 1.402 * cr,
    ycc.x - 0.344136 * cb - 0.714136 * cr,
    ycc.x + 1.772 * cb
  );
}

fn reflectCoord(c: i32, limit: i32) -> u32 {
  var v = c;
  if (v < 0) { v = -v; }
  else if (v >= limit) { v = 2 * limit - 2 - v; }
  return u32(clamp(v, 0, limit - 1));
}

fn hash01(x: u32, y: u32, ch: u32) -> f32 {
  var h = x * 374761393u + y * 668265263u + ch * 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return f32(h) / 4294967296.0;
}

fn sampleSmooth3x3(cx: i32, cy: i32, w: i32, h: i32) -> vec3f {
  var sum = vec3f(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    let yy = u32(clamp(cy + dy, 0, h - 1));
    let wy = select(1.0, 2.0, dy == 0);
    for (var dx = -1; dx <= 1; dx++) {
      let xx = u32(clamp(cx + dx, 0, w - 1));
      let wx = select(1.0, 2.0, dx == 0);
      sum += rgbToYCbCr(unpackRgb(srcPacked[yy * u32(w) + xx])) * (wx * wy);
    }
  }
  return sum * 0.0625;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  let idx = id.x + id.y * groups.x * ${WORKGROUP_SIZE}u;
  if (idx >= params.count) { return; }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(idx % params.width);
  let y = i32(idx / params.width);

  let rawPacked = srcPacked[idx];
  let alpha = (rawPacked >> 24u) & 0xffu;
  let cYcc = rgbToYCbCr(unpackRgb(rawPacked));

  var yMin = 255.0;
  var yMax = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    let yy = u32(clamp(y + dy, 0, h - 1));
    for (var dx = -1; dx <= 1; dx++) {
      let xx = u32(clamp(x + dx, 0, w - 1));
      let lum = rgbToYCbCr(unpackRgb(srcPacked[yy * params.width + xx])).x;
      yMin = min(yMin, lum);
      yMax = max(yMax, lum);
    }
  }
  let edgeProtect = clamp((yMax - yMin - 8.0) / 10.0, 0.0, 1.0);

  var acc = vec3f(0.0);
  var wSum = 0.0;
  let rad = params.radius;
  let st = max(1, params.stride);

  for (var dy = -rad; dy <= rad; dy += st) {
    let ny = reflectCoord(y + dy, h);
    let rowBase = ny * params.width;
    for (var dx = -rad; dx <= rad; dx += st) {
      let nx = reflectCoord(x + dx, w);
      let nYcc = rgbToYCbCr(unpackRgb(srcPacked[rowBase + nx]));
      let dY = nYcc.x - cYcc.x;
      let dCb = nYcc.y - cYcc.y;
      let dCr = nYcc.z - cYcc.z;
      let expo = -(dY * dY) * params.inv2L2 - (dCb * dCb + dCr * dCr) * params.inv2C2;
      if (expo > -14.0) {
        let sw = exp(-f32(dx * dx + dy * dy) * params.inv2S2);
        let wt = sw * exp(expo);
        acc += nYcc * wt;
        wSum += wt;
      }
    }
  }

  let baseYcc = select(cYcc, acc / max(wSum, 1e-8), wSum > 1e-8);
  let finYcc = mix(baseYcc, cYcc, edgeProtect);
  var cleanRgb = yCbCrToRgb(finYcc);

  if (params.dither == 1u && edgeProtect < 0.5) {
    let ux = u32(x);
    let uy = u32(y);
    cleanRgb.x += (hash01(ux, uy, 0u) - hash01(ux, uy, 3u)) * 0.45;
    cleanRgb.y += (hash01(ux, uy, 1u) - hash01(ux, uy, 4u)) * 0.45;
    cleanRgb.z += (hash01(ux, uy, 2u) - hash01(ux, uy, 5u)) * 0.45;
  }
  cleanPacked[idx] = packRgba(cleanRgb, alpha);

  let sYcc = sampleSmooth3x3(x, y, w, h);
  let res = sYcc - baseYcc;

  let bstYcc = vec3f(
    baseYcc.x + res.x * params.lumaBoost,
    baseYcc.y + res.y * params.chromaBoost,
    baseYcc.z + res.z * params.chromaBoost
  );
  boostPacked[idx] = packRgba(yCbCrToRgb(bstYcc), alpha);

  let mapYcc = vec3f(
    128.0 + (cYcc.x - 128.0) * 0.18 + res.x * (params.lumaBoost * 1.15),
    128.0 + res.y * (params.chromaBoost * 1.15),
    128.0 + res.z * (params.chromaBoost * 1.15)
  );
  mapPacked[idx] = packRgba(yCbCrToRgb(mapYcc), alpha);
}
`;

async function setUpGpu(pixelCount) {
  const bytes = pixelCount * 4;
  const device = await createGpuDevice({
    largeBuffers: bytes > DEFAULT_MAX_BINDING_BYTES,
    neededBytes: bytes,
  });
  if (!device) return null;

  let fallbackActive = false;
  const useFallback = () => {
    if (fallbackActive) return null;
    fallbackActive = true;
    try {
      device.destroy();
    } catch {
      // Ignore destroy errors
    }
    if (gpu?.device === device) gpu = null;
    return null;
  };

  device.addEventListener('uncapturederror', () => {
    if (gpu?.device === device) useFallback();
  });
  device.lost.then((info) => {
    if (info.reason !== 'destroyed' && gpu?.device === device) useFallback();
  });

  let pipeline;
  try {
    const module = device.createShaderModule({ code: SHADER_CODE });
    pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  } catch {
    return useFallback();
  }

  const state = {
    device,
    pipeline,
    count: 0,
    buffers: null,
    bindGroup: null,
    useFallback,
    async allocate(newCount) {
      const bSize = newCount * 4;
      const maxBytes = Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      );
      if (bSize > maxBytes) return false;

      if (state.buffers) {
        Object.values(state.buffers).forEach((b) => b.destroy());
        state.buffers = null;
      }

      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');

      const paramsBuf = device.createBuffer({
        size: 48,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const srcBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const cleanBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const boostBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const mapBuf = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const stageClean = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageBoost = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const stageMap = device.createBuffer({
        size: bSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: srcBuf } },
          { binding: 2, resource: { buffer: cleanBuf } },
          { binding: 3, resource: { buffer: boostBuf } },
          { binding: 4, resource: { buffer: mapBuf } },
        ],
      });

      const valErr = await device.popErrorScope();
      const oomErr = await device.popErrorScope();
      if (valErr || oomErr) {
        [paramsBuf, srcBuf, cleanBuf, boostBuf, mapBuf, stageClean, stageBoost, stageMap].forEach(
          (b) => b.destroy()
        );
        return false;
      }

      state.count = newCount;
      state.buffers = {
        paramsBuf,
        srcBuf,
        cleanBuf,
        boostBuf,
        mapBuf,
        stageClean,
        stageBoost,
        stageMap,
      };
      state.bindGroup = bindGroup;
      return true;
    },
    workgroupCounts(count) {
      const groups = Math.ceil(count / WORKGROUP_SIZE);
      const groupsX = Math.min(groups, device.limits.maxComputeWorkgroupsPerDimension);
      return [groupsX, Math.ceil(groups / groupsX)];
    },
    async run(srcRgba, width, height, options) {
      const {
        radius = 32,
        stride = 4,
        lumaSigma = 5.5,
        chromaSigma = 5.5,
        lumaBoost = 14.0,
        chromaBoost = 24.0,
        dither = true,
        passes = 1,
        cleanOnly = false,
      } = options;

      const totalPasses = Math.max(1, Math.min(3, Math.round(passes)));
      const count = width * height;
      const bSize = count * 4;
      const spatialSigma = radius * 0.7;

      const paramBufData = new ArrayBuffer(48);
      const u32 = new Uint32Array(paramBufData);
      const i32 = new Int32Array(paramBufData);
      const f32 = new Float32Array(paramBufData);
      u32[0] = width;
      u32[1] = height;
      u32[2] = count;
      i32[3] = radius;
      i32[4] = stride;
      u32[5] = dither ? 1 : 0;
      f32[6] = 1.0 / (2.0 * lumaSigma * lumaSigma);
      f32[7] = 1.0 / (2.0 * chromaSigma * chromaSigma);
      f32[8] = 1.0 / (2.0 * spatialSigma * spatialSigma);
      f32[9] = lumaBoost;
      f32[10] = chromaBoost;
      f32[11] = 0.0;

      const { paramsBuf, srcBuf, cleanBuf, boostBuf, mapBuf, stageClean, stageBoost, stageMap } =
        state.buffers;

      device.queue.writeBuffer(paramsBuf, 0, paramBufData);
      device.queue.writeBuffer(
        srcBuf,
        0,
        new Uint32Array(srcRgba.buffer, srcRgba.byteOffset, count)
      );

      const wgCounts = state.workgroupCounts(count);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder();

      // Pass 1 (also captures original-source boost & map views)
      {
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, state.bindGroup);
        pass.dispatchWorkgroups(...wgCounts);
        pass.end();
      }

      if (!cleanOnly) {
        encoder.copyBufferToBuffer(boostBuf, 0, stageBoost, 0, bSize);
        encoder.copyBufferToBuffer(mapBuf, 0, stageMap, 0, bSize);
      }

      // Optional iterative passes directly in GPU VRAM (zero CPU round-trip)
      for (let p = 2; p <= totalPasses; p++) {
        encoder.copyBufferToBuffer(cleanBuf, 0, srcBuf, 0, bSize);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, state.bindGroup);
        pass.dispatchWorkgroups(...wgCounts);
        pass.end();
      }

      encoder.copyBufferToBuffer(cleanBuf, 0, stageClean, 0, bSize);
      device.queue.submit([encoder.finish()]);

      const submitErr = await device.popErrorScope();
      if (submitErr) throw new Error('WebGPU validation failed');

      if (cleanOnly) {
        await stageClean.mapAsync(GPUMapMode.READ);
        const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
        stageClean.unmap();
        return { cleanedRgba };
      }

      await Promise.all([
        stageClean.mapAsync(GPUMapMode.READ),
        stageBoost.mapAsync(GPUMapMode.READ),
        stageMap.mapAsync(GPUMapMode.READ),
      ]);

      const cleanedRgba = new Uint8ClampedArray(stageClean.getMappedRange().slice(0));
      const naturalBoostRgba = new Uint8ClampedArray(stageBoost.getMappedRange().slice(0));
      const isolatedMapRgba = new Uint8ClampedArray(stageMap.getMappedRange().slice(0));
      stageClean.unmap();
      stageBoost.unmap();
      stageMap.unmap();

      return { cleanedRgba, naturalBoostRgba, isolatedMapRgba };
    },
  };

  if (!(await state.allocate(pixelCount))) {
    return useFallback();
  }
  return state;
}

async function processJob(jobId, srcRgba, width, height, options = {}) {
  const t0 = performance.now();
  const pixelCount = width * height;
  const cleanOnly = Boolean(options.cleanOnly);

  if (gpu === undefined) {
    gpu = await setUpGpu(pixelCount);
  } else if (gpu && gpu.count !== pixelCount) {
    const ok = await gpu.allocate(pixelCount);
    if (!ok) {
      gpu.useFallback();
      gpu = null;
    }
  }

  let out = null;
  let backend = 'CPU Worker';

  if (gpu) {
    try {
      const gpuRes = await gpu.run(srcRgba, width, height, options);
      let cleanedRgba = gpuRes.cleanedRgba;
      if (options.flattenBg) {
        cleanedRgba = flattenConnectedBackground(
          cleanedRgba,
          width,
          height,
          options.bgTolerance ?? 16
        );
      }
      if (cleanOnly) {
        out = { cleanedRgba };
      } else {
        out = {
          cleanedRgba,
          naturalBoostRgba: gpuRes.naturalBoostRgba,
          isolatedMapRgba: gpuRes.isolatedMapRgba,
          beforeMetrics: computeBurnMetrics(srcRgba, width, height),
          afterMetrics: computeBurnMetrics(cleanedRgba, width, height),
        };
      }
      backend = 'WebGPU Compute';
    } catch {
      gpu?.useFallback();
      gpu = null;
    }
  }

  if (!out) {
    out = runBilateralCpu(srcRgba, width, height, options);
    backend = 'CPU Worker';
  }

  const elapsedMs = Math.round(performance.now() - t0);
  if (cleanOnly) {
    self.postMessage(
      {
        jobId,
        backend,
        elapsedMs,
        cleanedBuffer: out.cleanedRgba.buffer,
      },
      [out.cleanedRgba.buffer]
    );
    return;
  }

  self.postMessage(
    {
      jobId,
      backend,
      elapsedMs,
      cleanedBuffer: out.cleanedRgba.buffer,
      naturalBoostBuffer: out.naturalBoostRgba.buffer,
      isolatedMapBuffer: out.isolatedMapRgba.buffer,
      beforeMetrics: out.beforeMetrics,
      afterMetrics: out.afterMetrics,
    },
    [
      out.cleanedRgba.buffer,
      out.naturalBoostRgba.buffer,
      out.isolatedMapRgba.buffer,
    ]
  );
}
