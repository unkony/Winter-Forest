import * as THREE from 'three';
import { clamp, fbm2D, ridged2D, smoothstep } from './math';

export const TERRAIN_SIZE = 440;
export const FOREST_INNER_RADIUS = 72;
export const FOREST_EDGE_RADIUS = 104;
export const FOREST_OUTER_RADIUS = 205;

export const CREEK_ICE_LEVEL = -0.58;

/**
 * Winding shallow creek running diagonally through the forest valley so the
 * hero camera view gazes down a snow-banked gully lit by golden shafts.
 */
export function getCreekCenterX(z: number): number {
  return (
    Math.sin(z * 0.027 + 0.55) * 14.5 +
    Math.sin(z * 0.068 - 0.9) * 5.2 +
    Math.cos(z * 0.013) * 7.5 -
    4.0
  );
}

export function getCreekHalfWidth(z: number): number {
  const n = fbm2D(z * 0.04 + 17.3, 4.1, 2);
  return 2.4 + n * 2.1 + Math.sin(z * 0.09) * 0.5;
}

export function getCreekDistance(x: number, z: number): number {
  const cx = getCreekCenterX(z);
  const hw = getCreekHalfWidth(z);
  return Math.abs(x - cx) - hw;
}

/**
 * Subtle sunlit clearing corridor slicing from near camera position toward the
 * low golden sun so volumetric sun shafts and distant layered trunks breathe.
 */
export function getClearingFactor(x: number, z: number): number {
  // Primary meadow clearing right around the hero sightline
  const dx = x - 1.5;
  const dz = z - 6.0;
  const distHero = Math.hypot(dx * 0.85, dz * 0.72);
  const heroClear = 1 - smoothstep(4.5, 16.5, distHero);

  // Narrow diagonal sun corridor leading toward (-x, -z)
  const dirX = -0.62;
  const dirZ = -0.78;
  const along = x * dirX + z * dirZ;
  const perp = Math.abs(x * -dirZ + z * dirX);
  const corridorMask =
    smoothstep(-8, 10, along) * (1 - smoothstep(48, 86, along));
  const corridor =
    corridorMask * (1 - smoothstep(2.8, 9.8, perp + Math.sin(along * 0.09) * 1.4));

  // Secondary pocket clearing near forest edge for lantern glade
  const distGlade = Math.hypot(x - 24, z + 38);
  const glade = (1 - smoothstep(4, 15, distGlade)) * 0.7;

  return clamp(Math.max(heroClear, corridor * 0.92, glade), 0, 1);
}

/**
 * Exact continuous heightfield for terrain, creek carving, wind-sculpted
 * snowdrifts, and elevated misty outer mountain ridges.
 */
export function getTerrainHeight(x: number, z: number): number {
  // Broad rolling forest hills
  const macro = (fbm2D(x * 0.0095 + 11.2, z * 0.0095 - 5.4, 4) - 0.45) * 13.5;
  const mid = (fbm2D(x * 0.032 - 3.7, z * 0.032 + 9.1, 3) - 0.5) * 2.8;

  // Wind-carved snowdrifts elongated roughly perpendicular to NW wind
  const driftCoordX = x * 0.075 + z * 0.042;
  const driftCoordZ = -x * 0.035 + z * 0.095;
  const driftWave = fbm2D(driftCoordX + 20.1, driftCoordZ - 8.3, 3);
  const drifts = (driftWave - 0.5) * 0.85 + Math.sin(driftCoordX * 2.2) * 0.14;

  // Micro hummocks so snow feels soft and pillowy up close
  const micro = (fbm2D(x * 0.18 + 3.1, z * 0.18 - 14.7, 2) - 0.5) * 0.24;

  let h = macro + mid + drifts + micro;

  // Outer valley basin rising naturally into dense misty forested ridges
  const r = Math.hypot(x, z);
  const basinRise = smoothstep(52, 195, r);
  const ridgeDetail = ridged2D(x * 0.011 + 4.4, z * 0.011 - 2.1, 3);
  h += basinRise * basinRise * (24 + ridgeDetail * 26);

  // Carve winding shallow creek ravine cleanly through the inner valley
  const cx = getCreekCenterX(z);
  const hw = getCreekHalfWidth(z);
  const distFromCenter = Math.abs(x - cx);
  const creekZone = 1 - smoothstep(hw * 0.55, hw + 9.5, distFromCenter);
  const creekFadeOut = 1 - smoothstep(78, 128, Math.abs(z));
  const bedMask = (1 - smoothstep(hw * 0.4, hw + 2.2, distFromCenter)) * creekFadeOut;
  const valleyDip = creekZone * creekFadeOut;

  // Gently lower surrounding banks toward creek level
  h = THREE.MathUtils.lerp(h, Math.min(h, 0.35 + mid * 0.35), valleyDip * 0.72);
  // Carve actual ice-covered channel below CREEK_ICE_LEVEL
  if (bedMask > 0.001) {
    const bedDepth = CREEK_ICE_LEVEL - 0.52 + micro * 0.25;
    h = THREE.MathUtils.lerp(h, bedDepth, bedMask);
  }

  return h;
}

export function getTerrainNormal(
  x: number,
  z: number,
  target = new THREE.Vector3(),
): THREE.Vector3 {
  const e = 0.35;
  const hL = getTerrainHeight(x - e, z);
  const hR = getTerrainHeight(x + e, z);
  const hD = getTerrainHeight(x, z - e);
  const hU = getTerrainHeight(x, z + e);
  target.set(hL - hR, 2 * e, hD - hU).normalize();
  return target;
}

export interface BiomeWeights {
  spruce: number;
  pine: number;
  birch: number;
  oak: number;
  shrubs: number;
}

export function getBiomeWeights(x: number, z: number): BiomeWeights {
  const n1 = fbm2D(x * 0.022 + 5.1, z * 0.022 + 12.8, 3);
  const n2 = fbm2D(x * 0.028 - 9.4, z * 0.028 - 3.2, 3);
  const creekProx = 1 - smoothstep(1.0, 12.0, Math.abs(getCreekDistance(x, z)));

  const birch = clamp((n1 - 0.35) * 1.9 + creekProx * 0.65, 0, 1);
  const pine = clamp((n2 - 0.42) * 1.85, 0, 1);
  const oak = clamp((1 - n1) * (n2 - 0.3) * 2.2, 0, 1);
  const spruce = clamp(0.65 + (0.55 - n1) * 0.9 + (0.55 - n2) * 0.5, 0.25, 1);
  const shrubs = clamp(0.45 + creekProx * 0.45 + n2 * 0.35, 0.2, 1);

  return { spruce, pine, birch, oak, shrubs };
}

/**
 * Spatial occlusion and ground-cover field stamped as trees, boulders, logs,
 * and thickets are placed. Controls dark pine-needle/soil hollows and soft
 * baked contact shadows directly under every large structure in the snow.
 */
export class GroundOcclusionField {
  readonly size: number;
  readonly resolution: number;
  readonly data: Float32Array; // R = ambient occlusion [0..1], G = exposed soil/needle mask [0..1]

  constructor(size = TERRAIN_SIZE, resolution = 256) {
    this.size = size;
    this.resolution = resolution;
    this.data = new Float32Array(resolution * resolution * 2);
  }

  stamp(
    wx: number,
    wz: number,
    radius: number,
    aoStrength: number,
    soilStrength: number,
  ): void {
    const half = this.size * 0.5;
    const inv = this.resolution / this.size;
    const cx = (wx + half) * inv;
    const cz = (wz + half) * inv;
    const pr = Math.ceil(radius * inv);

    const x0 = Math.max(0, Math.floor(cx - pr));
    const x1 = Math.min(this.resolution - 1, Math.ceil(cx + pr));
    const z0 = Math.max(0, Math.floor(cz - pr));
    const z1 = Math.min(this.resolution - 1, Math.ceil(cz + pr));
    const r2 = radius * radius;

    for (let iz = z0; iz <= z1; iz++) {
      const wzSample = (iz / this.resolution) * this.size - half;
      const dz = wzSample - wz;
      for (let ix = x0; ix <= x1; ix++) {
        const wxSample = (ix / this.resolution) * this.size - half;
        const dx = wxSample - wx;
        const d2 = dx * dx + dz * dz;
        if (d2 >= r2) continue;
        const falloff = 1 - Math.sqrt(d2) / radius;
        const s = falloff * falloff * (3 - 2 * falloff);
        const idx = (iz * this.resolution + ix) * 2;
        this.data[idx] = Math.min(1, Math.max(this.data[idx], s * aoStrength));
        this.data[idx + 1] = Math.min(
          1,
          Math.max(this.data[idx + 1], s * soilStrength),
        );
      }
    }
  }

  sample(wx: number, wz: number): [number, number] {
    const half = this.size * 0.5;
    const u = clamp((wx + half) / this.size, 0, 0.9999);
    const v = clamp((wz + half) / this.size, 0, 0.9999);
    const ix = Math.floor(u * this.resolution);
    const iz = Math.floor(v * this.resolution);
    const idx = (iz * this.resolution + ix) * 2;
    return [this.data[idx], this.data[idx + 1]];
  }

  toDataTexture(): THREE.DataTexture {
    const texData = new Uint8Array(this.resolution * this.resolution * 4);
    for (let i = 0; i < this.resolution * this.resolution; i++) {
      texData[i * 4] = Math.round(clamp(this.data[i * 2], 0, 1) * 255);
      texData[i * 4 + 1] = Math.round(clamp(this.data[i * 2 + 1], 0, 1) * 255);
      texData[i * 4 + 2] = 0;
      texData[i * 4 + 3] = 255;
    }
    const tex = new THREE.DataTexture(
      texData,
      this.resolution,
      this.resolution,
      THREE.RGBAFormat,
    );
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.flipY = false;
    tex.needsUpdate = true;
    return tex;
  }
}

/**
 * Generates high-detail displaced terrain geometry with denser vertex resolution
 * in the hero basin and smooth expansion into distant forested mountain ridges.
 */
export function buildTerrainGeometry(
  occlusion: GroundOcclusionField,
): THREE.BufferGeometry {
  const segs = 236;
  const geo = new THREE.PlaneGeometry(TERRAIN_SIZE, TERRAIN_SIZE, segs, segs);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position as THREE.BufferAttribute;
  const count = pos.count;
  const colors = new Float32Array(count * 3);
  const aoAttr = new Float32Array(count * 2); // x: AO, y: soil/needle mask

  for (let i = 0; i < count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const y = getTerrainHeight(x, z);
    pos.setY(i, y);

    const [ao, soil] = occlusion.sample(x, z);
    aoAttr[i * 2] = ao;
    aoAttr[i * 2 + 1] = soil;

    // Subtle vertex color base variation (shader blends detailed textures on top)
    const driftTint = fbm2D(x * 0.04 + 2.3, z * 0.04 - 7.1, 2);
    const baseR = THREE.MathUtils.lerp(0.93, 1.0, driftTint);
    const baseG = THREE.MathUtils.lerp(0.95, 1.0, driftTint);
    const baseB = THREE.MathUtils.lerp(0.99, 1.0, driftTint);
    const shade = 1 - ao * 0.34;
    colors[i * 3] = baseR * shade;
    colors[i * 3 + 1] = baseG * shade;
    colors[i * 3 + 2] = Math.min(1, baseB * (shade + ao * 0.04));
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setAttribute('aGroundData', new THREE.BufferAttribute(aoAttr, 2));
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Generates the winding frozen creek ice ribbon nestled slightly above the
 * carved creek bed and following the valley contour cleanly.
 */
export function buildCreekIceGeometry(): THREE.BufferGeometry {
  const lengthSegs = 148;
  const widthSegs = 14;
  const zMin = -76;
  const zMax = 76;

  const positions: number[] = [];
  const uvs: number[] = [];
  const depths: number[] = [];
  const indices: number[] = [];

  for (let iz = 0; iz <= lengthSegs; iz++) {
    const t = iz / lengthSegs;
    const z = THREE.MathUtils.lerp(zMin, zMax, t);
    const cx = getCreekCenterX(z);
    // Hug the actual carved bed tightly and taper cleanly at ends so zero sheet slices through snow hills
    const endTaper = smoothstep(0, 0.12, t) * (1 - smoothstep(0.88, 1.0, t));
    const hw = (getCreekHalfWidth(z) + 0.65) * endTaper;

    for (let ix = 0; ix <= widthSegs; ix++) {
      const s = ix / widthSegs;
      const x = cx + (s * 2 - 1) * hw;
      const terrY = getTerrainHeight(x, z);
      const y = CREEK_ICE_LEVEL + (fbm2D(x * 0.35, z * 0.35, 2) - 0.5) * 0.015;
      positions.push(x, y, z);
      uvs.push(s, t * 20);
      depths.push(Math.max(0, y - terrY));
    }
  }

  const row = widthSegs + 1;
  for (let iz = 0; iz < lengthSegs; iz++) {
    for (let ix = 0; ix < widthSegs; ix++) {
      const a = iz * row + ix;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aIceDepth', new THREE.Float32BufferAttribute(depths, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  return geo;
}
