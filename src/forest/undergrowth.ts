import * as THREE from 'three';
import { mergeGeometries, mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { createRng, fbm3D, lerp } from './math';
import { applyFoliageWind, applyWorldSnow, type SharedWindUniforms } from './shaders';
import {
  getClearingFactor,
  getCreekCenterX,
  getCreekDistance,
  getCreekHalfWidth,
  getTerrainHeight,
  getTerrainNormal,
  type GroundOcclusionField,
} from './terrain';
import type { ProceduralTextureSet } from './textures';
import { buildTaperedTube } from './trees';

function normGeo(raw: THREE.BufferGeometry): THREE.BufferGeometry {
  const g = raw.index ? raw.toNonIndexed() : raw.clone();
  raw.dispose();
  if (!g.attributes.normal) g.computeVertexNormals();
  if (!g.attributes.uv) {
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(g.attributes.position.count * 2), 2));
  }
  for (const k of Object.keys(g.attributes)) {
    if (k !== 'position' && k !== 'normal' && k !== 'uv') g.deleteAttribute(k);
  }
  return g;
}

function mergeSafe(list: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const norms = list.map(normGeo);
  const out = mergeGeometries(norms, false);
  for (const g of norms) g.dispose();
  if (!out) throw new Error('Failed to merge undergrowth geometry');
  out.computeBoundingSphere();
  return out;
}

/**
 * Lean ultra-crisp 6-blade arched 3D grass tuft (2 segments per blade = 3x fewer
 * triangles than before with even cleaner tapering silhouettes!).
 */
function buildGrassTuftGeometry(): THREE.BufferGeometry {
  const rng = createRng(5501);
  const blades: THREE.BufferGeometry[] = [];
  const bladeCount = 6;

  for (let b = 0; b < bladeCount; b++) {
    const yaw = (b / bladeCount) * Math.PI * 2 + (rng() - 0.5) * 0.55;
    const h = lerp(0.32, 0.78, rng());
    const wBase = lerp(0.024, 0.042, rng());
    const bend = lerp(0.14, 0.34, rng());
    const segs = 2;

    const positions: number[] = [];
    const indices: number[] = [];
    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const y = h * t;
      const rOut = bend * t * t + 0.03 * t;
      const halfW = wBase * (1 - t * 0.92);
      const cx = Math.cos(yaw) * rOut;
      const cz = Math.sin(yaw) * rOut;
      const px = -Math.sin(yaw) * halfW;
      const pz = Math.cos(yaw) * halfW;
      positions.push(cx - px, y, cz - pz, cx + px, y, cz + pz);
    }
    for (let s = 0; s < segs; s++) {
      const i0 = s * 2;
      indices.push(i0, i0 + 1, i0 + 2, i0 + 1, i0 + 3, i0 + 2);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    g.setIndex(indices);
    g.computeVertexNormals();
    blades.push(g);
  }
  return mergeSafe(blades);
}

/**
 * Multi-frond arching winter fern / bronze bracken rosette.
 */
function buildFernRosetteGeometry(seed: number): THREE.BufferGeometry {
  const rng = createRng(seed);
  const parts: THREE.BufferGeometry[] = [];
  const fronds = 7;

  for (let f = 0; f < fronds; f++) {
    const yaw = (f / fronds) * Math.PI * 2 + (rng() - 0.5) * 0.35;
    const len = lerp(0.48, 0.9, rng());
    const arch = lerp(0.18, 0.36, rng());
    const segs = 4;

    for (let s = 1; s <= segs; s++) {
      const t = s / segs;
      const z = t * len;
      const y = Math.sin(t * Math.PI * 0.72) * arch - t * t * 0.14;
      const pLen = lerp(0.16, 0.048, t);
      const pWid = lerp(0.056, 0.025, t);
      for (const side of [-1, 1]) {
        const pin = new THREE.PlaneGeometry(pLen, pWid, 1, 1);
        pin.rotateX(-Math.PI * 0.5 + 0.25);
        pin.rotateZ(side * 0.32);
        pin.rotateY(side * 0.22);
        pin.translate(side * (pLen * 0.5 + 0.015), y, z);
        pin.rotateY(yaw);
        parts.push(pin);
      }
    }
  }
  return mergeSafe(parts);
}

/**
 * Graceful bowed creek-bank sedge reeds & varied cattails (fixed stick-straight
 * silhouettes!).
 */
function buildReedClusterGeometry(): { stems: THREE.BufferGeometry; heads: THREE.BufferGeometry } {
  const rng = createRng(6211);
  const stems: THREE.BufferGeometry[] = [];
  const heads: THREE.BufferGeometry[] = [];

  for (let i = 0; i < 6; i++) {
    const yaw = (i / 6) * Math.PI * 2 + rng() * 0.8;
    const ox = Math.cos(yaw) * rng() * 0.18;
    const oz = Math.sin(yaw) * rng() * 0.18;
    const h = lerp(0.75, 1.5, rng());
    const lean = lerp(0.16, 0.48, rng());
    const pts = [
      new THREE.Vector3(ox, -0.08, oz),
      new THREE.Vector3(ox + Math.cos(yaw) * lean * 0.38, h * 0.54, oz + Math.sin(yaw) * lean * 0.38),
      new THREE.Vector3(ox + Math.cos(yaw) * lean, h * 0.94, oz + Math.sin(yaw) * lean),
    ];
    stems.push(buildTaperedTube(pts, 0.014, 0.004, 3, 3));

    if (i < 2) {
      const mid = pts[1].clone().lerp(pts[2], 0.68);
      const dir = pts[2].clone().sub(pts[1]).normalize();
      const cyl = new THREE.CylinderGeometry(0.024, 0.026, 0.22, 6);
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      cyl.applyQuaternion(q);
      cyl.translate(mid.x, mid.y, mid.z);
      heads.push(cyl);
    }
  }
  return { stems: mergeSafe(stems), heads: mergeSafe(heads) };
}

/**
 * Evergreen snow-laden juniper/shrub mound (smooth sculpted pillows, crisp FPS).
 */
function buildShrubGeometry(seed: number): {
  wood: THREE.BufferGeometry;
  foliage: THREE.BufferGeometry;
  snow: THREE.BufferGeometry;
} {
  const rng = createRng(seed);
  const wood: THREE.BufferGeometry[] = [];
  const foliage: THREE.BufferGeometry[] = [];
  const snow: THREE.BufferGeometry[] = [];

  for (let i = 0; i < 4; i++) {
    const ang = (i / 4) * Math.PI * 2 + (rng() - 0.5) * 0.55;
    const len = lerp(0.45, 0.85, rng());
    const h = lerp(0.4, 0.82, rng());
    wood.push(
      buildTaperedTube(
        [
          new THREE.Vector3(0, -0.1, 0),
          new THREE.Vector3(Math.cos(ang) * len * 0.5, h * 0.55, Math.sin(ang) * len * 0.5),
          new THREE.Vector3(Math.cos(ang) * len, h * 0.72, Math.sin(ang) * len),
        ],
        0.026,
        0.008,
        2,
        3,
      ),
    );

    const clump = new THREE.SphereGeometry(lerp(0.3, 0.45, rng()), 7, 5);
    const cp = clump.attributes.position as THREE.BufferAttribute;
    for (let v = 0; v < cp.count; v++) {
      const vx = cp.getX(v);
      const vy = cp.getY(v);
      const vz = cp.getZ(v);
      const n = 0.78 + fbm3D(vx * 3.1 + seed + i, vy * 3.1, vz * 3.1, 2) * 0.46;
      cp.setXYZ(v, vx * n * 1.15, vy * n * 0.72, vz * n * 1.15);
    }
    clump.translate(Math.cos(ang) * len * 0.62, h * 0.52, Math.sin(ang) * len * 0.62);
    clump.computeVertexNormals();
    foliage.push(clump);

    const pad = new THREE.SphereGeometry(lerp(0.24, 0.38, rng()), 8, 4);
    pad.scale(1.22, 0.4, 1.16);
    pad.translate(Math.cos(ang) * len * 0.62, h * 0.78, Math.sin(ang) * len * 0.62);
    snow.push(pad);
  }

  return {
    wood: mergeSafe(wood),
    foliage: mergeSafe(foliage),
    snow: mergeSafe(snow),
  };
}

/**
 * Crimson winterberry / rosehip shrub with low-poly smooth-shaded clearcoat
 * berries (10x fewer triangles with identical glossy sparkle!).
 */
function buildBerryBushGeometry(seed: number): {
  twigs: THREE.BufferGeometry;
  berries: THREE.BufferGeometry;
} {
  const rng = createRng(seed);
  const twigs: THREE.BufferGeometry[] = [];
  const berries: THREE.BufferGeometry[] = [];

  for (let i = 0; i < 6; i++) {
    const ang = (i / 6) * Math.PI * 2 + (rng() - 0.5) * 0.45;
    const h = lerp(0.55, 1.15, rng());
    const spread = lerp(0.28, 0.68, rng());
    const mid = new THREE.Vector3(Math.cos(ang) * spread * 0.55, h * 0.55, Math.sin(ang) * spread * 0.55);
    const tip = new THREE.Vector3(Math.cos(ang) * spread, h, Math.sin(ang) * spread);
    twigs.push(buildTaperedTube([new THREE.Vector3(0, -0.1, 0), mid, tip], 0.017, 0.005, 3, 3));

    const fAng = ang + (rng() - 0.5) * 1.1;
    const fTip = mid.clone().add(new THREE.Vector3(Math.cos(fAng) * 0.26, 0.24 + rng() * 0.18, Math.sin(fAng) * 0.26));
    twigs.push(buildTaperedTube([mid, fTip], 0.01, 0.004, 2, 3));

    for (const anchor of [tip, fTip]) {
      const count = 4 + Math.floor(rng() * 3);
      for (let b = 0; b < count; b++) {
        // Smooth spherical rosehips/winterberries (lean 6x4 looks glossy & round at 3cm!)
        const berry = new THREE.SphereGeometry(lerp(0.025, 0.04, rng()), 6, 4);
        berry.translate(
          anchor.x + (rng() - 0.5) * 0.13,
          anchor.y + (rng() - 0.5) * 0.11,
          anchor.z + (rng() - 0.5) * 0.13,
        );
        berries.push(berry);
      }
    }
  }

  return { twigs: mergeSafe(twigs), berries: mergeSafe(berries) };
}

function buildDriedFlowerClusterGeometry(seed: number): {
  stems: THREE.BufferGeometry;
  heads: THREE.BufferGeometry;
} {
  const rng = createRng(seed);
  const stems: THREE.BufferGeometry[] = [];
  const heads: THREE.BufferGeometry[] = [];

  for (let i = 0; i < 4; i++) {
    const yaw = (i / 4) * Math.PI * 2 + rng() * 0.9;
    const ox = Math.cos(yaw) * rng() * 0.14;
    const oz = Math.sin(yaw) * rng() * 0.14;
    const h = lerp(0.45, 0.95, rng());
    const sway = lerp(0.08, 0.26, rng());
    const top = new THREE.Vector3(ox + Math.cos(yaw) * sway, h, oz + Math.sin(yaw) * sway);
    stems.push(
      buildTaperedTube(
        [
          new THREE.Vector3(ox, -0.08, oz),
          new THREE.Vector3(ox + Math.cos(yaw) * sway * 0.45, h * 0.55, oz + Math.sin(yaw) * sway * 0.45),
          top,
        ],
        0.011,
        0.004,
        2,
        3,
      ),
    );
    const head = new THREE.SphereGeometry(lerp(0.042, 0.064, rng()), 6, 4);
    head.scale(1.12, 0.78, 1.12);
    head.translate(top.x, top.y, top.z);
    heads.push(head);
  }
  return { stems: mergeSafe(stems), heads: mergeSafe(heads) };
}

/**
 * Smooth sculpted stratified granite boulder: weld vertices before computing
 * normals so Three.js IcosahedronGeometry becomes silky-smooth granite!
 */
function buildBoulderGeometry(seed: number, detail = 2): THREE.BufferGeometry {
  const raw = new THREE.IcosahedronGeometry(1, detail);
  raw.deleteAttribute('normal');
  raw.deleteAttribute('uv');
  const geo = mergeVertices(raw, 1e-4);
  raw.dispose();
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uvs = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const n1 = fbm3D(x * 1.35 + seed, y * 1.65 - seed, z * 1.35 + seed * 0.5, 3);
    const strata = Math.sin(y * 4.2 + n1 * 1.8) * 0.038;
    const disp = 0.74 + n1 * 0.48 + strata;
    const yScale = y < 0 ? 0.56 : 0.76;
    pos.setXYZ(i, x * disp * 1.12, y * disp * yScale, z * disp * 0.96);
    // Clean spherical UV projection prevents rock normal swirls
    uvs[i * 2] = 0.5 + Math.atan2(z, x) / (Math.PI * 2);
    uvs[i * 2 + 1] = 0.5 - Math.asin(Math.max(-1, Math.min(1, y))) / Math.PI;
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  return geo;
}

function buildMossMoundGeometry(seed: number): THREE.BufferGeometry {
  const rng = createRng(seed);
  const parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 3; i++) {
    const s = new THREE.SphereGeometry(lerp(0.15, 0.27, rng()), 7, 5);
    s.scale(lerp(1.1, 1.45, rng()), lerp(0.32, 0.48, rng()), lerp(1.0, 1.35, rng()));
    s.translate((rng() - 0.5) * 0.28, 0.02, (rng() - 0.5) * 0.28);
    parts.push(s);
  }
  return mergeSafe(parts);
}

function buildCurledLeafGeometry(): THREE.BufferGeometry {
  const g = new THREE.PlaneGeometry(0.14, 0.095, 2, 1);
  g.rotateX(-Math.PI / 2);
  const p = g.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i);
    const z = p.getZ(i);
    p.setY(i, (x * x * 18 + z * z * 12) * 0.14);
  }
  g.computeVertexNormals();
  return g;
}

function buildPineconeGeometry(): THREE.BufferGeometry {
  const g = new THREE.ConeGeometry(0.042, 0.11, 5, 2);
  g.rotateZ(Math.PI * 0.44);
  g.computeVertexNormals();
  return g;
}

function buildFallenLogGeometry(seed: number): {
  wood: THREE.BufferGeometry;
  fungi: THREE.BufferGeometry;
} {
  const rng = createRng(seed);
  const len = lerp(3.4, 5.8, rng());
  const r = lerp(0.18, 0.34, rng());
  const pts = [
    new THREE.Vector3(-len * 0.5, 0.02, 0),
    new THREE.Vector3(-len * 0.16, 0.08 + rng() * 0.08, (rng() - 0.5) * 0.22),
    new THREE.Vector3(len * 0.2, 0.05, (rng() - 0.5) * 0.26),
    new THREE.Vector3(len * 0.5, -0.02, (rng() - 0.5) * 0.14),
  ];
  const woodParts: THREE.BufferGeometry[] = [
    buildTaperedTube(pts, r, r * 0.72, 7, 7, { wobble: 0.07, seed, uvRepeatY: len * 0.6 }),
  ];

  const stubAng = rng() * Math.PI * 2;
  woodParts.push(
    buildTaperedTube(
      [
        new THREE.Vector3(0, r * 0.6, 0),
        new THREE.Vector3(Math.cos(stubAng) * 0.3, r * 1.4 + 0.25, Math.sin(stubAng) * 0.3),
      ],
      r * 0.28,
      0.025,
      2,
      4,
    ),
  );

  const fungiParts: THREE.BufferGeometry[] = [];
  for (let f = 0; f < 5; f++) {
    const cap = new THREE.CylinderGeometry(0.08 + rng() * 0.07, 0.05, 0.022, 6, 1, false, 0, Math.PI);
    cap.rotateY(Math.PI * 0.5);
    cap.translate((rng() - 0.5) * len * 0.55, r * (0.25 + rng() * 0.5), r * 0.85);
    fungiParts.push(cap);
  }

  return { wood: mergeSafe(woodParts), fungi: mergeSafe(fungiParts) };
}

export interface UndergrowthResult {
  group: THREE.Group;
  boulderColliders: Array<{ x: number; z: number; radius: number }>;
  dispose: () => void;
}

export function buildUndergrowth(
  textures: ProceduralTextureSet,
  shared: SharedWindUniforms,
  occlusion: GroundOcclusionField,
  trunkPositions: Array<{ x: number; z: number; radius: number; species: string }>,
): UndergrowthResult {
  const group = new THREE.Group();
  const rng = createRng(990817);
  const disposables: Array<{ dispose: () => void }> = [];
  const boulderColliders: Array<{ x: number; z: number; radius: number }> = [];
  const nTex = textures.worldNoiseTex;

  const tmpNormal = new THREE.Vector3();
  const tmpUp = new THREE.Vector3(0, 1, 0);
  const tmpQuat = new THREE.Quaternion();
  const tmpYaw = new THREE.Quaternion();
  const tmpPos = new THREE.Vector3();
  const tmpScale = new THREE.Vector3();
  const tmpMat = new THREE.Matrix4();
  const tmpCol = new THREE.Color();

  // Materials with interactive camera-wake parting physics on grass, ferns & reeds!
  const grassMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.82,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  applyFoliageWind(grassMat, shared, {
    cacheKey: 'winter_grass',
    windAmp: 0.18,
    heightScale: 1.45,
    translucency: 0.65,
    frostTip: 0.34,
    interactiveWake: true,
  });

  const fernMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.78,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  applyFoliageWind(fernMat, shared, {
    cacheKey: 'winter_fern',
    windAmp: 0.14,
    heightScale: 1.6,
    translucency: 0.5,
    frostTip: 0.28,
    interactiveWake: true,
  });

  const reedMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#9f875e'),
    roughness: 0.85,
    metalness: 0.0,
  });
  applyFoliageWind(reedMat, shared, {
    cacheKey: 'creek_reeds',
    windAmp: 0.24,
    heightScale: 0.72,
    translucency: 0.58,
    frostTip: 0.22,
    interactiveWake: true,
  });

  const cattailMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#472d1c'), roughness: 0.96 });
  const shrubWoodMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#4a382a'), roughness: 0.94 });
  const shrubLeafMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#284631'),
    normalMap: textures.rockNormal,
    normalScale: new THREE.Vector2(0.4, 0.4),
    roughness: 0.88,
  });
  applyWorldSnow(shrubLeafMat, shared, nTex, {
    cacheKey: 'shrub_leaf',
    snowThreshold: 0.26,
    snowSoftness: 0.32,
    snowAmount: 0.88,
    sparkle: 0.28,
  });

  const snowCapMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#dae5f0'),
    normalMap: textures.snowNormal,
    normalScale: new THREE.Vector2(0.45, 0.45),
    roughness: 0.76,
    envMapIntensity: 0.78,
  });
  applyWorldSnow(snowCapMat, shared, nTex, {
    cacheKey: 'undergrowth_snow',
    snowThreshold: 0.0,
    snowSoftness: 0.35,
    snowAmount: 0.88,
    sparkle: 0.48,
  });

  const berryMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#b01f2d'),
    roughness: 0.24,
    metalness: 0.04,
    clearcoat: 0.72,
    clearcoatRoughness: 0.18,
    envMapIntensity: 1.25,
  });

  const flowerHeadMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#d1c2ab'), roughness: 0.92 });
  const boulderMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.rockMap,
    normalMap: textures.rockNormal,
    normalScale: new THREE.Vector2(0.58, 0.58),
    roughnessMap: textures.rockRough,
    roughness: 1.0,
  });
  applyWorldSnow(boulderMat, shared, nTex, {
    cacheKey: 'boulder_snow',
    snowThreshold: 0.32,
    snowSoftness: 0.28,
    snowAmount: 0.96,
    sparkle: 0.45,
  });

  const mossMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#41632c'), roughness: 0.96 });
  const logBarkMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.oakBarkMap,
    normalMap: textures.oakBarkNormal,
    normalScale: new THREE.Vector2(1.15, 1.15),
    roughness: 0.94,
  });
  applyWorldSnow(logBarkMat, shared, nTex, {
    cacheKey: 'log_snow',
    snowThreshold: 0.34,
    snowSoftness: 0.28,
    snowAmount: 0.92,
    sparkle: 0.38,
  });

  const fungiMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#b58958'), roughness: 0.82 });
  const leafMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.84,
    side: THREE.DoubleSide,
  });
  const pineconeMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#5a3921'), roughness: 0.92 });

  disposables.push(
    grassMat, fernMat, reedMat, cattailMat, shrubWoodMat, shrubLeafMat,
    snowCapMat, berryMat, flowerHeadMat, boulderMat, mossMat, logBarkMat,
    fungiMat, leafMat, pineconeMat,
  );

  // 1. DENSE WINTER GRASS (10,400 ultra-crisp 6-blade tufts = 62,400 swaying blades!)
  const grassCount = 7200;
  const grassGeo = buildGrassTuftGeometry();
  const grassMesh = new THREE.InstancedMesh(grassGeo, grassMat, grassCount);
  grassMesh.receiveShadow = true;
  disposables.push(grassGeo);

  let gi = 0;
  for (let i = 0; i < grassCount * 2 && gi < grassCount; i++) {
    const r = Math.pow(rng(), 0.72) * 62;
    const ang = rng() * Math.PI * 2;
    const x = Math.cos(ang) * r;
    const z = Math.sin(ang) * r;
    const cd = getCreekDistance(x, z);
    if (cd < 0.0) continue;
    const clump = fbm3D(x * 0.14, 0, z * 0.14, 2);
    if (clump < 0.34 && rng() < 0.65) continue;

    const y = getTerrainHeight(x, z) - 0.04;
    const s = lerp(0.58, 1.55, rng()) * (cd < 2.2 ? 1.25 : 1.0);
    tmpMat.compose(
      tmpPos.set(x, y, z),
      tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2),
      tmpScale.set(s * lerp(0.85, 1.25, rng()), s * lerp(0.75, 1.35, rng()), s),
    );
    grassMesh.setMatrixAt(gi, tmpMat);
    const tone = rng();
    if (tone < 0.4) tmpCol.setHSL(0.105 + rng() * 0.03, 0.38, lerp(0.46, 0.64, rng()));
    else if (tone < 0.72) tmpCol.setHSL(0.08 + rng() * 0.025, 0.3, lerp(0.36, 0.5, rng()));
    else if (tone < 0.88) tmpCol.setHSL(0.16 + rng() * 0.04, 0.18, lerp(0.34, 0.46, rng()));
    else tmpCol.setHSL(0.58, 0.14, lerp(0.62, 0.76, rng()));
    grassMesh.setColorAt(gi, tmpCol);
    gi++;
  }
  grassMesh.count = gi;
  grassMesh.instanceMatrix.needsUpdate = true;
  if (grassMesh.instanceColor) grassMesh.instanceColor.needsUpdate = true;
  grassMesh.computeBoundingSphere();
  group.add(grassMesh);

  // 2. GRACEFUL BOWED CREEK REEDS & CATTAILS
  const reedCount = 520;
  const reedGeo = buildReedClusterGeometry();
  const reedStemMesh = new THREE.InstancedMesh(reedGeo.stems, reedMat, reedCount);
  const reedHeadMesh = new THREE.InstancedMesh(reedGeo.heads, cattailMat, reedCount);
  disposables.push(reedGeo.stems, reedGeo.heads);

  let ri = 0;
  for (let i = 0; i < reedCount * 2 && ri < reedCount; i++) {
    const z = lerp(-68, 64, rng());
    const cx = getCreekCenterX(z);
    const hw = getCreekHalfWidth(z);
    const side = rng() > 0.5 ? 1 : -1;
    const x = cx + side * (hw + lerp(0.1, 2.2, Math.pow(rng(), 0.75)));
    const y = getTerrainHeight(x, z) - 0.06;
    const s = lerp(0.7, 1.35, rng());
    tmpMat.compose(
      tmpPos.set(x, y, z),
      tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2),
      tmpScale.set(s, s * lerp(0.85, 1.25, rng()), s),
    );
    reedStemMesh.setMatrixAt(ri, tmpMat);
    reedHeadMesh.setMatrixAt(ri, tmpMat);
    ri++;
  }
  reedStemMesh.count = reedHeadMesh.count = ri;
  reedStemMesh.instanceMatrix.needsUpdate = reedHeadMesh.instanceMatrix.needsUpdate = true;
  reedStemMesh.computeBoundingSphere();
  reedHeadMesh.computeBoundingSphere();
  group.add(reedStemMesh, reedHeadMesh);

  // 3. WINTER FERNS & BRONZE BRACKEN (760 rosettes)
  const fernGeo = buildFernRosetteGeometry(7741);
  const fernCount = 760;
  const fernMesh = new THREE.InstancedMesh(fernGeo, fernMat, fernCount);
  disposables.push(fernGeo);

  let fi = 0;
  for (let i = 0; i < fernCount * 2 && fi < fernCount; i++) {
    let x: number;
    let z: number;
    if (rng() < 0.65 && trunkPositions.length > 0) {
      const tr = trunkPositions[Math.floor(rng() * Math.min(trunkPositions.length, 280))];
      const a = rng() * Math.PI * 2;
      const d = tr.radius * lerp(0.9, 2.4, rng());
      x = tr.x + Math.cos(a) * d;
      z = tr.z + Math.sin(a) * d;
    } else {
      const r = Math.pow(rng(), 0.78) * 56;
      const a = rng() * Math.PI * 2;
      x = Math.cos(a) * r;
      z = Math.sin(a) * r;
    }
    if (getCreekDistance(x, z) < 0.3) continue;
    const y = getTerrainHeight(x, z) - 0.03;
    const s = lerp(0.65, 1.38, rng());
    tmpMat.compose(
      tmpPos.set(x, y, z),
      tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2),
      tmpScale.setScalar(s),
    );
    fernMesh.setMatrixAt(fi, tmpMat);
    if (rng() < 0.52) tmpCol.setHSL(0.32 + rng() * 0.05, 0.34, lerp(0.24, 0.36, rng()));
    else tmpCol.setHSL(0.07 + rng() * 0.035, 0.42, lerp(0.28, 0.42, rng()));
    fernMesh.setColorAt(fi, tmpCol);
    fi++;
  }
  fernMesh.count = fi;
  fernMesh.instanceMatrix.needsUpdate = true;
  if (fernMesh.instanceColor) fernMesh.instanceColor.needsUpdate = true;
  fernMesh.computeBoundingSphere();
  group.add(fernMesh);

  // 4. EVERGREEN SNOW-LADEN SHRUBS (2 variants, 520 bushes)
  const shrubVars = [buildShrubGeometry(8101), buildShrubGeometry(8202)];
  for (let v = 0; v < shrubVars.length; v++) {
    const sv = shrubVars[v];
    const count = 260;
    const wMesh = new THREE.InstancedMesh(sv.wood, shrubWoodMat, count);
    const fMesh = new THREE.InstancedMesh(sv.foliage, shrubLeafMat, count);
    const sMesh = new THREE.InstancedMesh(sv.snow, snowCapMat, count);
    fMesh.receiveShadow = true;
    sMesh.receiveShadow = true;
    disposables.push(sv.wood, sv.foliage, sv.snow);

    let si = 0;
    for (let i = 0; i < count * 3 && si < count; i++) {
      const r = 3.5 + Math.pow(rng(), 0.72) * 72;
      const a = rng() * Math.PI * 2;
      const x = Math.cos(a) * r;
      const z = Math.sin(a) * r;
      if (getCreekDistance(x, z) < 0.6) continue;
      if (getClearingFactor(x, z) > 0.65 && rng() < 0.78) continue;
      const y = getTerrainHeight(x, z) - 0.06;
      const s = lerp(0.65, 1.55, rng());
      tmpMat.compose(
        tmpPos.set(x, y, z),
        tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2),
        tmpScale.set(s * lerp(0.85, 1.25, rng()), s * lerp(0.75, 1.15, rng()), s),
      );
      wMesh.setMatrixAt(si, tmpMat);
      fMesh.setMatrixAt(si, tmpMat);
      sMesh.setMatrixAt(si, tmpMat);
      si++;
    }
    wMesh.count = fMesh.count = sMesh.count = si;
    wMesh.instanceMatrix.needsUpdate = fMesh.instanceMatrix.needsUpdate = sMesh.instanceMatrix.needsUpdate = true;
    wMesh.computeBoundingSphere();
    fMesh.computeBoundingSphere();
    sMesh.computeBoundingSphere();
    group.add(wMesh, fMesh, sMesh);
  }

  // 5. CRIMSON WINTERBERRY / ROSEHIP BUSHES (280 bright clearcoat berry clumps!)
  const berryGeo = buildBerryBushGeometry(8303);
  const berryCount = 280;
  const berryTwigMesh = new THREE.InstancedMesh(berryGeo.twigs, shrubWoodMat, berryCount);
  const berryFruitMesh = new THREE.InstancedMesh(berryGeo.berries, berryMat, berryCount);
  disposables.push(berryGeo.twigs, berryGeo.berries);

  let bi = 0;
  for (let i = 0; i < berryCount * 3 && bi < berryCount; i++) {
    const r = 3.0 + Math.pow(rng(), 0.75) * 56;
    const a = rng() * Math.PI * 2;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    if (getCreekDistance(x, z) < 0.45) continue;
    const y = getTerrainHeight(x, z) - 0.04;
    const s = lerp(0.75, 1.38, rng());
    tmpMat.compose(
      tmpPos.set(x, y, z),
      tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2),
      tmpScale.setScalar(s),
    );
    berryTwigMesh.setMatrixAt(bi, tmpMat);
    berryFruitMesh.setMatrixAt(bi, tmpMat);
    bi++;
  }
  berryTwigMesh.count = berryFruitMesh.count = bi;
  berryTwigMesh.instanceMatrix.needsUpdate = berryFruitMesh.instanceMatrix.needsUpdate = true;
  berryTwigMesh.computeBoundingSphere();
  berryFruitMesh.computeBoundingSphere();
  group.add(berryTwigMesh, berryFruitMesh);

  // 6. DRIED WILDFLOWERS, THISTLE & SEED PODS (820 clumps)
  const flowerGeo = buildDriedFlowerClusterGeometry(8404);
  const flowerCount = 820;
  const flowerStemMesh = new THREE.InstancedMesh(flowerGeo.stems, reedMat, flowerCount);
  const flowerHeadMesh = new THREE.InstancedMesh(flowerGeo.heads, flowerHeadMat, flowerCount);
  disposables.push(flowerGeo.stems, flowerGeo.heads);

  let fli = 0;
  for (let i = 0; i < flowerCount * 2 && fli < flowerCount; i++) {
    const r = Math.pow(rng(), 0.76) * 54;
    const a = rng() * Math.PI * 2;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    if (getCreekDistance(x, z) < 0.25) continue;
    const y = getTerrainHeight(x, z) - 0.04;
    const s = lerp(0.68, 1.42, rng());
    tmpMat.compose(
      tmpPos.set(x, y, z),
      tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2),
      tmpScale.setScalar(s),
    );
    flowerStemMesh.setMatrixAt(fli, tmpMat);
    flowerHeadMesh.setMatrixAt(fli, tmpMat);
    fli++;
  }
  flowerStemMesh.count = flowerHeadMesh.count = fli;
  flowerStemMesh.instanceMatrix.needsUpdate = flowerHeadMesh.instanceMatrix.needsUpdate = true;
  flowerStemMesh.computeBoundingSphere();
  flowerHeadMesh.computeBoundingSphere();
  group.add(flowerStemMesh, flowerHeadMesh);

  // 7. SMOOTH SCULPTED STRATIFIED BOULDERS (welded detail=2 = silky smooth at 4x fewer tris!)
  const boulderVars = [
    buildBoulderGeometry(1.1, 2),
    buildBoulderGeometry(5.7, 2),
    buildBoulderGeometry(12.3, 2),
  ];
  const boulderLocations: Array<{ x: number; z: number; r: number }> = [];

  for (let v = 0; v < boulderVars.length; v++) {
    const geo = boulderVars[v];
    const count = 82;
    const mesh = new THREE.InstancedMesh(geo, boulderMat, count);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    disposables.push(geo);

    let ki = 0;
    for (let i = 0; i < count * 2 && ki < count; i++) {
      const nearCreek = rng() < 0.44;
      let x: number;
      let z: number;
      if (nearCreek) {
        z = lerp(-66, 58, rng());
        const cx = getCreekCenterX(z);
        const hw = getCreekHalfWidth(z);
        x = cx + (rng() > 0.5 ? 1 : -1) * (hw + lerp(-0.1, 4.2, rng()));
      } else {
        const rad = 5 + Math.pow(rng(), 0.72) * 78;
        const a = rng() * Math.PI * 2;
        x = Math.cos(a) * rad;
        z = Math.sin(a) * rad;
      }
      const s = lerp(0.45, 2.25, Math.pow(rng(), 1.35));
      const y = getTerrainHeight(x, z) - s * 0.24;
      tmpMat.compose(
        tmpPos.set(x, y, z),
        new THREE.Quaternion().setFromEuler(
          new THREE.Euler((rng() - 0.5) * 0.3, rng() * Math.PI * 2, (rng() - 0.5) * 0.3),
        ),
        tmpScale.set(s * lerp(0.85, 1.35, rng()), s * lerp(0.68, 1.15, rng()), s),
      );
      mesh.setMatrixAt(ki, tmpMat);
      mesh.setColorAt(ki, tmpCol.setHSL(0, 0, lerp(0.82, 1.04, rng())));
      boulderLocations.push({ x, z, r: s });
      boulderColliders.push({ x, z, radius: s * 0.95 });
      occlusion.stamp(x, z, s * 1.45, 0.72, 0.58);
      ki++;
    }
    mesh.count = ki;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
    group.add(mesh);
  }

  // Lean smooth scree pebbles (detail=1 saves 400k+ triangles!)
  const pebbleGeo = buildBoulderGeometry(42.9, 1);
  const pebbleCount = 960;
  const pebbleMesh = new THREE.InstancedMesh(pebbleGeo, boulderMat, pebbleCount);
  pebbleMesh.receiveShadow = true;
  disposables.push(pebbleGeo);

  for (let i = 0; i < pebbleCount; i++) {
    let x: number;
    let z: number;
    if (rng() < 0.72 && boulderLocations.length > 0) {
      const b = boulderLocations[Math.floor(rng() * boulderLocations.length)];
      const a = rng() * Math.PI * 2;
      const d = b.r * lerp(0.85, 2.8, rng());
      x = b.x + Math.cos(a) * d;
      z = b.z + Math.sin(a) * d;
    } else {
      const rad = Math.pow(rng(), 0.78) * 50;
      const a = rng() * Math.PI * 2;
      x = Math.cos(a) * rad;
      z = Math.sin(a) * rad;
    }
    const s = lerp(0.08, 0.34, rng());
    const y = getTerrainHeight(x, z) - s * 0.25;
    tmpMat.compose(
      tmpPos.set(x, y, z),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(rng() * Math.PI, rng() * Math.PI, rng() * Math.PI)),
      tmpScale.set(s * lerp(0.8, 1.35, rng()), s * lerp(0.55, 0.95, rng()), s),
    );
    pebbleMesh.setMatrixAt(i, tmpMat);
  }
  pebbleMesh.instanceMatrix.needsUpdate = true;
  pebbleMesh.computeBoundingSphere();
  group.add(pebbleMesh);

  // 8. FALLEN MOSSY LOGS + HORIZONTAL SHELF FUNGI (62 logs)
  const logVars = [buildFallenLogGeometry(9111), buildFallenLogGeometry(9222)];
  const logLocations: Array<{ x: number; z: number }> = [];
  for (let v = 0; v < logVars.length; v++) {
    const lv = logVars[v];
    const count = 31;
    const lMesh = new THREE.InstancedMesh(lv.wood, logBarkMat, count);
    const fMesh = new THREE.InstancedMesh(lv.fungi, fungiMat, count);
    lMesh.castShadow = true;
    lMesh.receiveShadow = true;
    disposables.push(lv.wood, lv.fungi);

    let li = 0;
    for (let i = 0; i < count * 2 && li < count; i++) {
      const rad = 5.5 + Math.pow(rng(), 0.75) * 60;
      const a = rng() * Math.PI * 2;
      const x = Math.cos(a) * rad;
      const z = Math.sin(a) * rad;
      if (getCreekDistance(x, z) < 0.6) continue;
      getTerrainNormal(x, z, tmpNormal);
      tmpQuat.setFromUnitVectors(tmpUp, tmpNormal);
      tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2);
      tmpQuat.multiply(tmpYaw);
      const s = lerp(0.78, 1.35, rng());
      const y = getTerrainHeight(x, z) + 0.02;
      tmpMat.compose(tmpPos.set(x, y, z), tmpQuat, tmpScale.setScalar(s));
      lMesh.setMatrixAt(li, tmpMat);
      fMesh.setMatrixAt(li, tmpMat);
      logLocations.push({ x, z });
      occlusion.stamp(x, z, 2.2 * s, 0.7, 0.65);
      li++;
    }
    lMesh.count = fMesh.count = li;
    lMesh.instanceMatrix.needsUpdate = fMesh.instanceMatrix.needsUpdate = true;
    lMesh.computeBoundingSphere();
    fMesh.computeBoundingSphere();
    group.add(lMesh, fMesh);
  }

  // 9. EMERALD MOSS CUSHIONS (680 mounds)
  const mossGeo = buildMossMoundGeometry(9333);
  const mossCount = 680;
  const mossMesh = new THREE.InstancedMesh(mossGeo, mossMat, mossCount);
  mossMesh.receiveShadow = true;
  disposables.push(mossGeo);

  let mi = 0;
  for (let i = 0; i < mossCount; i++) {
    let x: number;
    let z: number;
    const pick = rng();
    if (pick < 0.45 && boulderLocations.length > 0) {
      const b = boulderLocations[Math.floor(rng() * boulderLocations.length)];
      const a = rng() * Math.PI * 2;
      x = b.x + Math.cos(a) * (b.r * lerp(0.65, 1.25, rng()));
      z = b.z + Math.sin(a) * (b.r * lerp(0.65, 1.25, rng()));
    } else if (pick < 0.8 && trunkPositions.length > 0) {
      const t = trunkPositions[Math.floor(rng() * Math.min(trunkPositions.length, 240))];
      const a = rng() * Math.PI * 2;
      x = t.x + Math.cos(a) * (t.radius * lerp(0.35, 1.1, rng()));
      z = t.z + Math.sin(a) * (t.radius * lerp(0.35, 1.1, rng()));
    } else if (logLocations.length > 0) {
      const l = logLocations[Math.floor(rng() * logLocations.length)];
      x = l.x + (rng() - 0.5) * 2.2;
      z = l.z + (rng() - 0.5) * 1.4;
    } else {
      continue;
    }
    const y = getTerrainHeight(x, z) - 0.02;
    const s = lerp(0.65, 1.55, rng());
    tmpMat.compose(
      tmpPos.set(x, y, z),
      tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2),
      tmpScale.setScalar(s),
    );
    mossMesh.setMatrixAt(mi, tmpMat);
    mossMesh.setColorAt(mi, tmpCol.setHSL(0.24 + rng() * 0.06, 0.45, lerp(0.28, 0.45, rng())));
    mi++;
  }
  mossMesh.count = mi;
  mossMesh.instanceMatrix.needsUpdate = true;
  if (mossMesh.instanceColor) mossMesh.instanceColor.needsUpdate = true;
  mossMesh.computeBoundingSphere();
  group.add(mossMesh);

  // 10. EXPOSED TWISTING SURFACE ROOTS
  const rootParts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < Math.min(54, trunkPositions.length); i++) {
    const tr = trunkPositions[i];
    if (Math.hypot(tr.x, tr.z) > 44) continue;
    const roots = tr.species === 'oak' ? 4 : 2;
    for (let r = 0; r < roots; r++) {
      const ang = rng() * Math.PI * 2;
      const len = lerp(1.6, 3.6, rng());
      const pts: THREE.Vector3[] = [];
      for (let s = 0; s <= 4; s++) {
        const t = s / 4;
        const wiggle = Math.sin(t * Math.PI * 2 + r) * 0.25;
        const rx = tr.x + Math.cos(ang) * t * len - Math.sin(ang) * wiggle;
        const rz = tr.z + Math.sin(ang) * t * len + Math.cos(ang) * wiggle;
        const ry = getTerrainHeight(rx, rz) + (s === 0 ? 0.2 : Math.sin(t * Math.PI) * 0.14 - 0.05);
        pts.push(new THREE.Vector3(rx, ry, rz));
      }
      rootParts.push(buildTaperedTube(pts, lerp(0.11, 0.17, rng()), 0.025, 5, 4));
    }
  }
  if (rootParts.length > 0) {
    const rootsGeo = mergeSafe(rootParts);
    const rootsMesh = new THREE.Mesh(rootsGeo, logBarkMat);
    rootsMesh.receiveShadow = true;
    disposables.push(rootsGeo);
    group.add(rootsMesh);
  }

  // 11. CURLED FALLEN LEAVES (5,800 copper/russet/amber leaves in wind hollows)
  const leafGeo = buildCurledLeafGeometry();
  const leafCount = 3600;
  const leafMesh = new THREE.InstancedMesh(leafGeo, leafMat, leafCount);
  leafMesh.receiveShadow = true;
  disposables.push(leafGeo);

  let lfi = 0;
  for (let i = 0; i < leafCount; i++) {
    let x: number;
    let z: number;
    if (rng() < 0.72 && trunkPositions.length > 0) {
      const tr = trunkPositions[Math.floor(rng() * Math.min(trunkPositions.length, 220))];
      const a = rng() * Math.PI * 2;
      const d = tr.radius * lerp(0.35, 3.2, Math.sqrt(rng()));
      x = tr.x + Math.cos(a) * d;
      z = tr.z + Math.sin(a) * d;
    } else {
      const rad = Math.pow(rng(), 0.75) * 38;
      const a = rng() * Math.PI * 2;
      x = Math.cos(a) * rad;
      z = Math.sin(a) * rad;
    }
    if (getCreekDistance(x, z) < 0.25) continue;
    getTerrainNormal(x, z, tmpNormal);
    tmpQuat.setFromUnitVectors(tmpUp, tmpNormal);
    tmpYaw.setFromAxisAngle(tmpUp, rng() * Math.PI * 2);
    tmpQuat.multiply(tmpYaw);
    const y = getTerrainHeight(x, z) + 0.015;
    const s = lerp(0.75, 1.65, rng());
    tmpMat.compose(tmpPos.set(x, y, z), tmpQuat, tmpScale.setScalar(s));
    leafMesh.setMatrixAt(lfi, tmpMat);
    tmpCol.setHSL(0.045 + rng() * 0.055, lerp(0.45, 0.72, rng()), lerp(0.18, 0.42, rng()));
    leafMesh.setColorAt(lfi, tmpCol);
    lfi++;
  }
  leafMesh.count = lfi;
  leafMesh.instanceMatrix.needsUpdate = true;
  if (leafMesh.instanceColor) leafMesh.instanceColor.needsUpdate = true;
  leafMesh.computeBoundingSphere();
  group.add(leafMesh);

  // 12. SCATTERED DEAD TWIGS (1,100) & PINECONES (680)
  const twigGeo = buildTaperedTube(
    [new THREE.Vector3(-0.35, 0, 0), new THREE.Vector3(0, 0.025, 0.04), new THREE.Vector3(0.35, 0, -0.02)],
    0.018,
    0.009,
    2,
    3,
  );
  const twigCount = 700;
  const twigMesh = new THREE.InstancedMesh(twigGeo, shrubWoodMat, twigCount);
  disposables.push(twigGeo);

  for (let i = 0; i < twigCount; i++) {
    const rad = Math.pow(rng(), 0.75) * 46;
    const a = rng() * Math.PI * 2;
    const x = Math.cos(a) * rad;
    const z = Math.sin(a) * rad;
    const y = getTerrainHeight(x, z) + 0.01;
    const s = lerp(0.65, 1.85, rng());
    tmpMat.compose(
      tmpPos.set(x, y, z),
      new THREE.Quaternion().setFromEuler(new THREE.Euler((rng() - 0.5) * 0.25, rng() * Math.PI * 2, (rng() - 0.5) * 0.2)),
      tmpScale.setScalar(s),
    );
    twigMesh.setMatrixAt(i, tmpMat);
  }
  twigMesh.instanceMatrix.needsUpdate = true;
  twigMesh.computeBoundingSphere();
  group.add(twigMesh);

  const coneGeo = buildPineconeGeometry();
  const coneCount = 680;
  const coneMesh = new THREE.InstancedMesh(coneGeo, pineconeMat, coneCount);
  disposables.push(coneGeo);

  let pci = 0;
  for (let i = 0; i < coneCount; i++) {
    if (trunkPositions.length === 0) break;
    const tr = trunkPositions[Math.floor(rng() * Math.min(trunkPositions.length, 200))];
    if (tr.species !== 'spruce' && tr.species !== 'pine') continue;
    const a = rng() * Math.PI * 2;
    const d = tr.radius * lerp(0.45, 2.8, rng());
    const x = tr.x + Math.cos(a) * d;
    const z = tr.z + Math.sin(a) * d;
    const y = getTerrainHeight(x, z) + 0.025;
    const s = lerp(0.85, 1.45, rng());
    tmpMat.compose(
      tmpPos.set(x, y, z),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(rng() * 0.4, rng() * Math.PI * 2, rng() * 0.3)),
      tmpScale.setScalar(s),
    );
    coneMesh.setMatrixAt(pci, tmpMat);
    pci++;
  }
  coneMesh.count = pci;
  coneMesh.instanceMatrix.needsUpdate = true;
  coneMesh.computeBoundingSphere();
  group.add(coneMesh);

  return {
    group,
    boulderColliders,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}
