import * as THREE from 'three';
import { clamp, createRng, fbm2D, hash2, lerp } from './math';

export interface ProceduralTextureSet {
  spruceBarkMap: THREE.CanvasTexture;
  spruceBarkNormal: THREE.CanvasTexture;
  spruceBarkRough: THREE.CanvasTexture;
  pineBarkMap: THREE.CanvasTexture;
  pineBarkNormal: THREE.CanvasTexture;
  birchBarkMap: THREE.CanvasTexture;
  birchBarkNormal: THREE.CanvasTexture;
  oakBarkMap: THREE.CanvasTexture;
  oakBarkNormal: THREE.CanvasTexture;
  snowNormal: THREE.CanvasTexture;
  snowRough: THREE.CanvasTexture;
  worldNoiseTex: THREE.CanvasTexture;
  soilLitterMap: THREE.CanvasTexture;
  soilLitterNormal: THREE.CanvasTexture;
  rockMap: THREE.CanvasTexture;
  rockNormal: THREE.CanvasTexture;
  rockRough: THREE.CanvasTexture;
  iceMap: THREE.CanvasTexture;
  iceNormal: THREE.CanvasTexture;
  iceRough: THREE.CanvasTexture;
  needleFrondMap: THREE.CanvasTexture;
  needleFrondAlpha: THREE.CanvasTexture;
  snowflakeSprite: THREE.CanvasTexture;
  glintSprite: THREE.CanvasTexture;
  haloSprite: THREE.CanvasTexture;
  wispSprite: THREE.CanvasTexture;
  dispose: () => void;
}

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

function smooth(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Fast tileable multi-frequency noise helper wrapped seamlessly over [0,1)^2.
 */
function tileableHeight(u: number, v: number, sx: number, sy: number, seed: number): number {
  const a = u * Math.PI * 2;
  const b = v * Math.PI * 2;
  const nx = Math.cos(a) * sx + seed;
  const ny = Math.sin(a) * sx + seed * 0.7;
  const nz = Math.cos(b) * sy + seed * 1.3;
  const nw = Math.sin(b) * sy - seed * 0.5;
  return (
    fbm2D(nx + nz * 0.65, ny + nw * 0.65, 3) +
    fbm2D(nx * 2.2 - nw, ny * 2.2 + nz, 2) * 0.42
  ) / 1.42;
}

function heightToNormalCanvas(
  heights: Float32Array,
  size: number,
  strength: number,
): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const mask = size - 1;

  for (let y = 0; y < size; y++) {
    const yU = ((y - 1) & mask) * size;
    const yD = ((y + 1) & mask) * size;
    const yC = y * size;
    for (let x = 0; x < size; x++) {
      const xL = (x - 1) & mask;
      const xR = (x + 1) & mask;
      const dx = (heights[yC + xR] - heights[yC + xL]) * strength;
      const dy = (heights[yD + x] - heights[yU + x]) * strength;
      const invLen = 1 / Math.sqrt(dx * dx + dy * dy + 1);
      const idx = (yC + x) * 4;
      d[idx] = Math.round((-dx * invLen * 0.5 + 0.5) * 255);
      d[idx + 1] = Math.round((-dy * invLen * 0.5 + 0.5) * 255);
      d[idx + 2] = Math.round((invLen * 0.5 + 0.5) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function heightToGrayCanvas(
  heights: Float32Array,
  size: number,
  minVal: number,
  maxVal: number,
): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;
  for (let i = 0; i < size * size; i++) {
    const v = Math.round(clamp(lerp(minVal, maxVal, heights[i]), 0, 1) * 255);
    d[i * 4] = v;
    d[i * 4 + 1] = v;
    d[i * 4 + 2] = v;
    d[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function finishTexture(
  canvas: HTMLCanvasElement,
  isColor: boolean,
  maxAniso: number,
  repeat = true,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * High-resolution 1024×1024 deeply furrowed bark generator with realistic scale
 * plates, AO-darkened fissures, subtle moss/lichen pockets, and rich warm tones.
 */
function generateBarkSet(
  size: number,
  seed: number,
  ridgeFreq: number,
  darkRGB: [number, number, number],
  midRGB: [number, number, number],
  accentRGB: [number, number, number],
  lichenAmount: number,
): { color: HTMLCanvasElement; normal: HTMLCanvasElement; rough: HTMLCanvasElement } {
  const heights = new Float32Array(size * size);
  const [canvas, ctx] = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;

  // Sample coarse grid (256x256) smoothly interpolated or fast pixel synthesis with crisp grain
  for (let y = 0; y < size; y++) {
    const v = y / size;
    const wy = Math.cos(v * Math.PI * 2);
    const wz = Math.sin(v * Math.PI * 2);
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const wx = Math.cos(u * Math.PI * 2);
      const ww = Math.sin(u * Math.PI * 2);

      // Vertical bark ridges twisted slightly by noise
      const twist = fbm2D(wx * 2.2 + seed, ww * 2.2 + wy * 0.8 + seed, 2);
      const ridgeWave = Math.sin((u * ridgeFreq * 3.0 + twist * 2.15) * Math.PI * 2);
      const crack = Math.pow(clamp(1 - Math.abs(ridgeWave), 0, 1), 2.8);
      const plates = fbm2D(wx * ridgeFreq * 0.7 + wy * 1.9 + seed, ww * ridgeFreq * 0.7 + wz * 1.9, 3);
      const fine = hash2(x, y) * 0.1 + fbm2D(u * 28 + seed, v * 14 - seed, 1) * 0.14;
      const h = clamp(plates * 0.56 + fine + 0.18 - crack * 0.5, 0, 1);
      heights[y * size + x] = h;

      // Rich AO darkening inside deepest cracks
      const ao = smooth(0.05, 0.52, h);
      let r = lerp(darkRGB[0], midRGB[0], smooth(0.16, 0.68, h));
      let g = lerp(darkRGB[1], midRGB[1], smooth(0.16, 0.68, h));
      let b = lerp(darkRGB[2], midRGB[2], smooth(0.16, 0.68, h));

      const hi = smooth(0.66, 0.94, h);
      r = lerp(r, accentRGB[0], hi * 0.72) * (0.72 + ao * 0.34);
      g = lerp(g, accentRGB[1], hi * 0.72) * (0.72 + ao * 0.34);
      b = lerp(b, accentRGB[2], hi * 0.72) * (0.72 + ao * 0.34);

      if (lichenAmount > 0 && h > 0.38) {
        const lich = fbm2D(wx * 4.5 + wy * 3.2 + seed + 31, ww * 4.5 + wz * 3.2, 2);
        if (lich > 0.7 - lichenAmount * 0.1) {
          const lm = smooth(0.7 - lichenAmount * 0.1, 0.84, lich) * lichenAmount;
          r = lerp(r, 118, lm);
          g = lerp(g, 142, lm);
          b = lerp(b, 108, lm);
        }
      }

      const idx = (y * size + x) * 4;
      d[idx] = Math.round(clamp(r, 0, 255));
      d[idx + 1] = Math.round(clamp(g, 0, 255));
      d[idx + 2] = Math.round(clamp(b, 0, 255));
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    color: canvas,
    normal: heightToNormalCanvas(heights, size, 10.5),
    rough: heightToGrayCanvas(heights, size, 0.98, 0.7),
  };
}

/**
 * 1024×1024 ultra-detailed papery silver birch bark with curling warm-amber
 * inner bark layers, fine horizontal lenticels, dark diamond fissures, and
 * natural subtle moss/frost aging.
 */
function generateBirchBark(size: number): { color: HTMLCanvasElement; normal: HTMLCanvasElement } {
  const [canvas, ctx] = makeCanvas(size, size);
  const heights = new Float32Array(size * size);
  const rng = createRng(9123);

  ctx.fillStyle = '#ddd6ca';
  ctx.fillRect(0, 0, size, size);

  // Broad subtle papery tone bands
  for (let i = 0; i < 65; i++) {
    const y = rng() * size;
    const h = 10 + rng() * 44;
    const warm = rng();
    ctx.fillStyle =
      warm > 0.65
        ? `rgba(228, 218, 202, ${0.22 + rng() * 0.2})`
        : `rgba(196, 192, 186, ${0.18 + rng() * 0.2})`;
    ctx.fillRect(0, y, size, h);
  }

  // Fine peeling horizontal papery curls exposing amber inner bark underneath
  for (let i = 0; i < 42; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const w = 48 + rng() * 140;
    const h = 4 + rng() * 10;
    ctx.fillStyle = `rgba(164, 118, 80, ${0.22 + rng() * 0.3})`;
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = `rgba(242, 237, 228, ${0.55 + rng() * 0.3})`;
    ctx.fillRect(x + 2, y + h, w * 0.85, 2 + rng() * 3);
  }

  // Crisp delicate horizontal lenticel dashes (multi-scale, super realistic)
  for (let i = 0; i < 680; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const w = 10 + Math.pow(rng(), 1.6) * 110;
    const h = 1.2 + Math.pow(rng(), 2.0) * 6.5;
    const dark = 24 + Math.floor(rng() * 44);
    ctx.fillStyle = `rgba(${dark + 12}, ${dark + 7}, ${dark}, ${0.58 + rng() * 0.38})`;
    ctx.beginPath();
    ctx.ellipse(x, y, w * 0.5, h * 0.5, (rng() - 0.5) * 0.04, 0, Math.PI * 2);
    ctx.fill();
    if (x + w * 0.5 > size) {
      ctx.beginPath();
      ctx.ellipse(x - size, y, w * 0.5, h * 0.5, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    if (x - w * 0.5 < 0) {
      ctx.beginPath();
      ctx.ellipse(x + size, y, w * 0.5, h * 0.5, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Sculptural dark diamond knots & vertical branch scar cracks
  for (let i = 0; i < 42; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const rx = 16 + rng() * 38;
    const ry = 8 + rng() * 20;
    ctx.fillStyle = 'rgba(34, 28, 24, 0.9)';
    ctx.beginPath();
    ctx.moveTo(x - rx, y);
    ctx.quadraticCurveTo(x, y - ry * 0.85, x + rx, y);
    ctx.quadraticCurveTo(x, y + ry * 1.15, x - rx, y);
    ctx.fill();
    ctx.strokeStyle = 'rgba(132, 92, 58, 0.52)';
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }

  // Very subtle crisp dust grain across papery bark
  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const g = (hash2(x * 3, y * 3) - 0.5) * 14;
      d[idx] = clamp(d[idx] + g, 0, 255);
      d[idx + 1] = clamp(d[idx + 1] + g, 0, 255);
      d[idx + 2] = clamp(d[idx + 2] + g, 0, 255);
      const lum = (d[idx] * 0.3 + d[idx + 1] * 0.59 + d[idx + 2] * 0.11) / 255;
      heights[y * size + x] = lum * 0.84 + hash2(x, y) * 0.16;
    }
  }
  ctx.putImageData(img, 0, 0);

  return {
    color: canvas,
    normal: heightToNormalCanvas(heights, size, 8.2),
  };
}

/**
 * 1024×1024 wind-sculpted snow sastrugi normal + dual roughness maps.
 */
function generateSnowMaps(size: number): { normal: HTMLCanvasElement; rough: HTMLCanvasElement } {
  const heights = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const sastrugi = tileableHeight(u, v, 2.0, 5.2, 2.7);
      const micro = tileableHeight(u, v, 8.5, 8.5, 11.1);
      const crystal = hash2(x * 5, y * 5) * 0.16;
      heights[y * size + x] = clamp(sastrugi * 0.58 + micro * 0.26 + crystal, 0, 1);
    }
  }
  return {
    normal: heightToNormalCanvas(heights, size, 4.4),
    rough: heightToGrayCanvas(heights, size, 0.52, 0.92),
  };
}

/**
 * Cached seamless world-noise lookup texture (R = macro FBM, G = drift ridge,
 * B = fine breakup, A = high sparkle seed) replacing expensive per-pixel GLSL
 * 4-octave FBM loops for massive GPU FPS speedup!
 */
function generateWorldNoiseTex(size: number): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const macro = tileableHeight(u, v, 1.8, 1.8, 3.1);
      const drift = tileableHeight(u, v, 3.2, 5.8, 9.7);
      const fine = tileableHeight(u, v, 9.5, 9.5, 19.3);
      const spark = hash2(x * 7 + 13, y * 7 + 31);
      const idx = (y * size + x) * 4;
      d[idx] = Math.round(clamp(macro, 0, 1) * 255);
      d[idx + 1] = Math.round(clamp(drift, 0, 1) * 255);
      d[idx + 2] = Math.round(clamp(fine, 0, 1) * 255);
      d[idx + 3] = Math.round(clamp(spark, 0, 1) * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * 1024×1024 rich forest soil, frozen pine needles, tiny twigs, and curled
 * copper/amber autumn leaves.
 */
function generateSoilLitterSet(size: number): { color: HTMLCanvasElement; normal: HTMLCanvasElement } {
  const [canvas, ctx] = makeCanvas(size, size);
  const heights = new Float32Array(size * size);
  const rng = createRng(4051);

  ctx.fillStyle = '#281e15';
  ctx.fillRect(0, 0, size, size);

  for (let i = 0; i < 420; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const r = 16 + rng() * 58;
    const shade = rng();
    ctx.fillStyle =
      shade > 0.65
        ? 'rgba(72, 46, 26, 0.36)'
        : shade > 0.3
          ? 'rgba(26, 18, 12, 0.48)'
          : 'rgba(52, 64, 30, 0.3)';
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Dense layered fallen pine needles
  for (let i = 0; i < 6800; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const ang = rng() * Math.PI * 2;
    const len = 10 + rng() * 24;
    const warm = Math.floor(rng() * 68);
    ctx.strokeStyle = `rgba(${72 + warm}, ${44 + Math.floor(warm * 0.56)}, ${22 + Math.floor(warm * 0.25)}, 0.78)`;
    ctx.lineWidth = 1.4 + rng() * 1.1;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
    ctx.stroke();
  }

  // Rich curled leaves with central vein detail
  for (let i = 0; i < 520; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const ang = rng() * Math.PI * 2;
    const rx = 7 + rng() * 14;
    const ry = 4 + rng() * 8;
    const tone = rng();
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(ang);
    ctx.fillStyle =
      tone > 0.72 ? '#9c5223' : tone > 0.44 ? '#6e3618' : tone > 0.18 ? '#b3712e' : '#4a2915';
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(32, 18, 10, 0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-rx * 0.85, 0);
    ctx.lineTo(rx * 0.85, 0);
    ctx.stroke();
    ctx.restore();
  }

  const pixels = ctx.getImageData(0, 0, size, size).data;
  for (let i = 0; i < size * size; i++) {
    const lum = (pixels[i * 4] * 0.3 + pixels[i * 4 + 1] * 0.59 + pixels[i * 4 + 2] * 0.11) / 255;
    heights[i] = lum * 0.78 + hash2(i % size, Math.floor(i / size)) * 0.22;
  }

  return {
    color: canvas,
    normal: heightToNormalCanvas(heights, size, 8.0),
  };
}

/**
 * 1024×1024 stratified granite/slate boulder PBR textures with quartz flecks,
 * sharp fracture crevices, and sheltered green-gray lichen/moss.
 */
function generateRockSet(size: number): { color: HTMLCanvasElement; normal: HTMLCanvasElement; rough: HTMLCanvasElement } {
  const heights = new Float32Array(size * size);
  const [canvas, ctx] = makeCanvas(size, size);
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const wy = Math.cos(v * Math.PI * 2);
    const wz = Math.sin(v * Math.PI * 2);
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const wx = Math.cos(u * Math.PI * 2);
      const ww = Math.sin(u * Math.PI * 2);

      const strata = fbm2D(wx * 2.8 + wy * 0.9 + 3.2, ww * 2.8 + wz * 2.5, 3);
      const grain = fbm2D(u * 18 + 11, v * 18 - 7, 2);
      const crackWave = Math.sin((strata * 5.2 + u * 3.0) * Math.PI);
      const cracks = Math.pow(clamp(1 - Math.abs(crackWave), 0, 1), 4.5);
      const speck = (hash2(x * 3, y * 3) - 0.5) * 0.1;
      const h = clamp(strata * 0.56 + grain * 0.36 + speck - cracks * 0.42, 0, 1);
      heights[y * size + x] = h;

      let r = lerp(46, 126, h);
      let g = lerp(52, 130, h);
      let b = lerp(60, 136, h);

      // Pale quartz mineral flecks
      if (hash2(x + 99, y + 17) > 0.985) {
        r = lerp(r, 200, 0.5);
        g = lerp(g, 204, 0.5);
        b = lerp(b, 208, 0.5);
      }

      // Moss & sage lichen patches
      const moss = fbm2D(wx * 3.6 + wy * 2.2 + 88, ww * 3.6 + wz * 2.2, 2);
      if (moss > 0.62) {
        const m = smooth(0.62, 0.8, moss) * 0.72;
        r = lerp(r, 62, m);
        g = lerp(g, 92, m);
        b = lerp(b, 46, m);
      }

      const idx = (y * size + x) * 4;
      d[idx] = Math.round(clamp(r, 0, 255));
      d[idx + 1] = Math.round(clamp(g, 0, 255));
      d[idx + 2] = Math.round(clamp(b, 0, 255));
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return {
    color: canvas,
    normal: heightToNormalCanvas(heights, size, 12.0),
    rough: heightToGrayCanvas(heights, size, 0.95, 0.6),
  };
}

/**
 * 1024×1024 deep glacial frozen creek ice with multi-layer fracture cracks,
 * trapped milky air bubble columns, and dual gloss/frost roughness map.
 */
function generateIceSet(size: number): {
  color: HTMLCanvasElement;
  normal: HTMLCanvasElement;
  rough: HTMLCanvasElement;
} {
  const [canvas, ctx] = makeCanvas(size, size);
  const heights = new Float32Array(size * size);
  const rng = createRng(7711);

  // Deep cold teal-slate translucent depth gradient
  const grad = ctx.createLinearGradient(0, 0, size, size);
  grad.addColorStop(0, '#36546e');
  grad.addColorStop(0.5, '#4c6f8c');
  grad.addColorStop(1, '#314c65');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  // Sub-surface milky trapped frost plumes
  for (let i = 0; i < 140; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const r = 18 + rng() * 90;
    const rg = ctx.createRadialGradient(x, y, 0, x, y, r);
    rg.addColorStop(0, 'rgba(205, 226, 244, 0.25)');
    rg.addColorStop(1, 'rgba(205, 226, 244, 0)');
    ctx.fillStyle = rg;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Trapped frozen air bubble clusters
  for (let i = 0; i < 520; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const r = 1.5 + rng() * 5.2;
    ctx.fillStyle = `rgba(225, 240, 255, ${0.22 + rng() * 0.42})`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Crisp realistic spider-web pressure cracks
  for (let i = 0; i < 85; i++) {
    let x = rng() * size;
    let y = rng() * size;
    let ang = rng() * Math.PI * 2;
    const isMain = rng() > 0.6;
    ctx.strokeStyle = `rgba(232, 244, 255, ${isMain ? 0.65 : 0.3})`;
    ctx.lineWidth = isMain ? 1.8 + rng() * 1.6 : 0.9 + rng() * 0.8;
    ctx.beginPath();
    ctx.moveTo(x, y);
    const steps = isMain ? 8 : 5;
    for (let s = 0; s < steps; s++) {
      ang += (rng() - 0.5) * 0.78;
      x += Math.cos(ang) * (18 + rng() * 44);
      y += Math.sin(ang) * (18 + rng() * 44);
      ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  const pixels = ctx.getImageData(0, 0, size, size).data;
  for (let i = 0; i < size * size; i++) {
    const lum = (pixels[i * 4] + pixels[i * 4 + 1] + pixels[i * 4 + 2]) / (3 * 255);
    heights[i] = lum * 0.52 + tileableHeight((i % size) / size, Math.floor(i / size) / size, 3.5, 3.5, 15) * 0.48;
  }

  return {
    color: canvas,
    normal: heightToNormalCanvas(heights, size, 3.4),
    rough: heightToGrayCanvas(heights, size, 0.08, 0.55),
  };
}

/**
 * 1024×1024 lush feathery Norway spruce / pine needle frond texture + razor-crisp
 * alpha mask with deep occluded inner shoots and sparkling hoarfrost tips.
 */
function generateNeedleFrondTextures(size: number): { color: HTMLCanvasElement; alpha: HTMLCanvasElement } {
  const [colorCanvas, cCtx] = makeCanvas(size, size);
  const [alphaCanvas, aCtx] = makeCanvas(size, size);
  const rng = createRng(3319);

  cCtx.fillStyle = '#182c1f';
  cCtx.fillRect(0, 0, size, size);
  aCtx.fillStyle = '#000000';
  aCtx.fillRect(0, 0, size, size);

  const drawSprig = (
    sx: number,
    sy: number,
    angle: number,
    len: number,
    width: number,
    depth: number,
  ) => {
    const ex = sx + Math.cos(angle) * len;
    const ey = sy + Math.sin(angle) * len;

    // Woody twig spine
    cCtx.strokeStyle = '#38271b';
    cCtx.lineWidth = Math.max(2, width * 0.46);
    cCtx.beginPath();
    cCtx.moveTo(sx, sy);
    cCtx.lineTo(ex, ey);
    cCtx.stroke();

    aCtx.strokeStyle = '#ffffff';
    aCtx.lineWidth = Math.max(2, width * 0.5);
    aCtx.beginPath();
    aCtx.moveTo(sx, sy);
    aCtx.lineTo(ex, ey);
    aCtx.stroke();

    // High-density individual needles with realistic inner occlusion + frosted tips
    const steps = Math.floor(len * 0.72);
    for (let i = 0; i < steps; i++) {
      const t = i / Math.max(1, steps - 1);
      const px = lerp(sx, ex, t);
      const py = lerp(sy, ey, t);
      const taper = 1 - t * 0.52;
      const nLen = (20 + rng() * 24) * taper;

      for (const side of [-1, 1]) {
        const na = angle + side * (0.45 + rng() * 0.45);
        const nx = px + Math.cos(na) * nLen;
        const ny = py + Math.sin(na) * nLen;

        const rBase = Math.floor(lerp(16, 40, t) + rng() * 14);
        const gBase = Math.floor(lerp(34, 88, t) + rng() * 22);
        const bBase = Math.floor(lerp(22, 48, t) + rng() * 14);
        cCtx.strokeStyle = `rgb(${rBase}, ${gBase}, ${bBase})`;
        cCtx.lineWidth = 2.6 + rng() * 1.8;
        cCtx.beginPath();
        cCtx.moveTo(px, py);
        cCtx.lineTo(nx, ny);
        cCtx.stroke();

        // Delicate crystalline hoarfrost dusted onto needle tips
        if (rng() > 0.62) {
          cCtx.strokeStyle = 'rgba(216, 230, 244, 0.68)';
          cCtx.lineWidth = 1.6;
          cCtx.beginPath();
          cCtx.moveTo(lerp(px, nx, 0.58), lerp(py, ny, 0.58));
          cCtx.lineTo(nx, ny);
          cCtx.stroke();
        }

        aCtx.strokeStyle = '#ffffff';
        aCtx.lineWidth = 3.2 + rng() * 2.0;
        aCtx.beginPath();
        aCtx.moveTo(px, py);
        aCtx.lineTo(nx, ny);
        aCtx.stroke();
      }
    }

    if (depth > 0) {
      const children = depth === 2 ? 7 : 5;
      for (let i = 0; i < children; i++) {
        const t = 0.14 + (i / (children - 1)) * 0.74;
        const px = lerp(sx, ex, t);
        const py = lerp(sy, ey, t);
        const side = i % 2 === 0 ? -1 : 1;
        drawSprig(
          px,
          py,
          angle + side * (0.45 + rng() * 0.25),
          len * lerp(0.56, 0.34, t),
          width * 0.55,
          depth - 1,
        );
      }
    }
  };

  for (let i = 0; i < 6; i++) {
    const startX = lerp(size * 0.14, size * 0.86, i / 5);
    const angle = Math.PI * 0.5 + (i / 5 - 0.5) * 0.44;
    drawSprig(startX, 18, angle, size * (0.68 + rng() * 0.2), 12, 2);
  }
  drawSprig(size * 0.5, 10, Math.PI * 0.5, size * 0.9, 15, 2);

  return { color: colorCanvas, alpha: alphaCanvas };
}

function generateSnowflakeSprite(size: number): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size, size);
  const c = size * 0.5;
  ctx.clearRect(0, 0, size, size);

  const rg = ctx.createRadialGradient(c, c, 0, c, c, c);
  rg.addColorStop(0, 'rgba(255, 255, 255, 0.96)');
  rg.addColorStop(0.28, 'rgba(235, 244, 255, 0.7)');
  rg.addColorStop(0.65, 'rgba(215, 232, 250, 0.18)');
  rg.addColorStop(1, 'rgba(215, 232, 250, 0)');
  ctx.fillStyle = rg;
  ctx.fillRect(0, 0, size, size);

  ctx.save();
  ctx.translate(c, c);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.78)';
  ctx.lineWidth = Math.max(1.2, size * 0.032);
  ctx.lineCap = 'round';
  for (let i = 0; i < 6; i++) {
    ctx.rotate(Math.PI / 3);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(0, -size * 0.34);
    ctx.moveTo(0, -size * 0.2);
    ctx.lineTo(-size * 0.08, -size * 0.27);
    ctx.moveTo(0, -size * 0.2);
    ctx.lineTo(size * 0.08, -size * 0.27);
    ctx.stroke();
  }
  ctx.restore();
  return canvas;
}

function generateGlintSprite(size: number): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size, size);
  const c = size * 0.5;
  const rg = ctx.createRadialGradient(c, c, 0, c, c, c);
  rg.addColorStop(0, 'rgba(255, 248, 225, 1)');
  rg.addColorStop(0.22, 'rgba(255, 224, 170, 0.68)');
  rg.addColorStop(0.55, 'rgba(255, 210, 140, 0.14)');
  rg.addColorStop(1, 'rgba(255, 200, 120, 0)');
  ctx.fillStyle = rg;
  ctx.fillRect(0, 0, size, size);

  ctx.save();
  ctx.translate(c, c);
  ctx.fillStyle = 'rgba(255,255,255,0.88)';
  ctx.beginPath();
  ctx.ellipse(0, 0, c * 0.85, c * 0.055, 0, 0, Math.PI * 2);
  ctx.ellipse(0, 0, c * 0.055, c * 0.85, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  return canvas;
}

function generateHaloSprite(size: number): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size, size);
  const c = size * 0.5;
  const rg = ctx.createRadialGradient(c, c, 0, c, c, c);
  rg.addColorStop(0, 'rgba(255, 226, 168, 1)');
  rg.addColorStop(0.18, 'rgba(255, 182, 92, 0.66)');
  rg.addColorStop(0.45, 'rgba(255, 142, 54, 0.22)');
  rg.addColorStop(0.76, 'rgba(226, 114, 38, 0.05)');
  rg.addColorStop(1, 'rgba(198, 92, 28, 0)');
  ctx.fillStyle = rg;
  ctx.fillRect(0, 0, size, size);
  return canvas;
}

function generateWispSprite(size: number): HTMLCanvasElement {
  const [canvas, ctx] = makeCanvas(size, size);
  const c = size * 0.5;
  const rg = ctx.createRadialGradient(c, c, 0, c, c, c);
  rg.addColorStop(0, 'rgba(228, 238, 248, 0.5)');
  rg.addColorStop(0.45, 'rgba(206, 224, 242, 0.22)');
  rg.addColorStop(0.8, 'rgba(188, 210, 234, 0.05)');
  rg.addColorStop(1, 'rgba(188, 210, 234, 0)');
  ctx.fillStyle = rg;
  ctx.fillRect(0, 0, size, size);
  return canvas;
}

export function createProceduralTextures(
  renderer: THREE.WebGLRenderer,
): ProceduralTextureSet {
  const maxAniso = renderer.capabilities.getMaxAnisotropy();

  // Upgraded 2× texture resolution (1024×1024) on hero materials, crisp fast 256px lookup noise
  const spruce = generateBarkSet(512, 1.3, 4.8, [42, 29, 22], [86, 60, 44], [126, 88, 62], 0.34);
  const pine = generateBarkSet(512, 5.7, 3.6, [48, 30, 21], [132, 70, 40], [174, 102, 58], 0.22);
  const birch = generateBirchBark(1024);
  const oak = generateBarkSet(512, 9.2, 6.2, [30, 25, 22], [62, 53, 44], [92, 80, 66], 0.45);
  const snow = generateSnowMaps(512);
  const worldNoise = generateWorldNoiseTex(256);
  const soil = generateSoilLitterSet(512);
  const rock = generateRockSet(512);
  const ice = generateIceSet(512);
  const frond = generateNeedleFrondTextures(1024);

  const spruceBarkMap = finishTexture(spruce.color, true, maxAniso);
  const spruceBarkNormal = finishTexture(spruce.normal, false, maxAniso);
  const spruceBarkRough = finishTexture(spruce.rough, false, maxAniso);

  const pineBarkMap = finishTexture(pine.color, true, maxAniso);
  const pineBarkNormal = finishTexture(pine.normal, false, maxAniso);

  const birchBarkMap = finishTexture(birch.color, true, maxAniso);
  const birchBarkNormal = finishTexture(birch.normal, false, maxAniso);

  const oakBarkMap = finishTexture(oak.color, true, maxAniso);
  const oakBarkNormal = finishTexture(oak.normal, false, maxAniso);

  const snowNormal = finishTexture(snow.normal, false, maxAniso);
  const snowRough = finishTexture(snow.rough, false, maxAniso);
  const worldNoiseTex = finishTexture(worldNoise, false, 1);

  const soilLitterMap = finishTexture(soil.color, true, maxAniso);
  const soilLitterNormal = finishTexture(soil.normal, false, maxAniso);

  const rockMap = finishTexture(rock.color, true, maxAniso);
  const rockNormal = finishTexture(rock.normal, false, maxAniso);
  const rockRough = finishTexture(rock.rough, false, maxAniso);

  const iceMap = finishTexture(ice.color, true, maxAniso);
  const iceNormal = finishTexture(ice.normal, false, maxAniso);
  const iceRough = finishTexture(ice.rough, false, maxAniso);

  const needleFrondMap = finishTexture(frond.color, true, maxAniso, false);
  const needleFrondAlpha = finishTexture(frond.alpha, false, maxAniso, false);

  const snowflakeSprite = finishTexture(generateSnowflakeSprite(128), true, 1, false);
  const glintSprite = finishTexture(generateGlintSprite(128), true, 1, false);
  const haloSprite = finishTexture(generateHaloSprite(128), true, 1, false);
  const wispSprite = finishTexture(generateWispSprite(128), true, 1, false);

  const all = [
    spruceBarkMap, spruceBarkNormal, spruceBarkRough,
    pineBarkMap, pineBarkNormal,
    birchBarkMap, birchBarkNormal,
    oakBarkMap, oakBarkNormal,
    snowNormal, snowRough, worldNoiseTex,
    soilLitterMap, soilLitterNormal,
    rockMap, rockNormal, rockRough,
    iceMap, iceNormal, iceRough,
    needleFrondMap, needleFrondAlpha,
    snowflakeSprite, glintSprite, haloSprite, wispSprite,
  ];

  return {
    spruceBarkMap, spruceBarkNormal, spruceBarkRough,
    pineBarkMap, pineBarkNormal,
    birchBarkMap, birchBarkNormal,
    oakBarkMap, oakBarkNormal,
    snowNormal, snowRough, worldNoiseTex,
    soilLitterMap, soilLitterNormal,
    rockMap, rockNormal, rockRough,
    iceMap, iceNormal, iceRough,
    needleFrondMap, needleFrondAlpha,
    snowflakeSprite, glintSprite, haloSprite, wispSprite,
    dispose: () => {
      for (const t of all) t.dispose();
    },
  };
}
