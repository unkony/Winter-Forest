import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { createRng, lerp } from './math';
import { applyFoliageWind, applyWorldSnow, type SharedWindUniforms } from './shaders';
import {
  getBiomeWeights,
  getClearingFactor,
  getCreekDistance,
  getTerrainHeight,
  type GroundOcclusionField,
} from './terrain';
import type { ProceduralTextureSet } from './textures';

function normalizeGeo(raw: THREE.BufferGeometry): THREE.BufferGeometry {
  const geo = raw.index ? raw.toNonIndexed() : raw.clone();
  raw.dispose();
  if (!geo.attributes.normal) geo.computeVertexNormals();
  if (!geo.attributes.uv) {
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(geo.attributes.position.count * 2), 2));
  }
  for (const key of Object.keys(geo.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv') geo.deleteAttribute(key);
  }
  return geo;
}

function safeMerge(geos: THREE.BufferGeometry[]): THREE.BufferGeometry {
  if (geos.length === 0) return new THREE.BufferGeometry();
  const norm = geos.map(normalizeGeo);
  const merged = mergeGeometries(norm, false);
  for (const g of norm) g.dispose();
  if (!merged) throw new Error('Failed to merge procedural tree geometries');
  merged.computeBoundingSphere();
  return merged;
}

/**
 * Smoothly tapered curved tube following a CatmullRomCurve3 with root flare,
 * organic bark wobble, and clean cylindrical UVs.
 */
export function buildTaperedTube(
  points: THREE.Vector3[],
  rStart: number,
  rEnd: number,
  tubularSegs: number,
  radialSegs: number,
  options?: {
    flare?: number;
    uvRepeatY?: number;
    wobble?: number;
    seed?: number;
  },
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points);
  const frames = curve.computeFrenetFrames(tubularSegs, false);
  const flare = options?.flare ?? 0;
  const uvRepeatY = options?.uvRepeatY ?? 3.5;
  const wobble = options?.wobble ?? 0;
  const seed = options?.seed ?? 0;

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const pt = new THREE.Vector3();
  const n = new THREE.Vector3();

  for (let i = 0; i <= tubularSegs; i++) {
    const t = i / tubularSegs;
    curve.getPointAt(t, pt);
    const N = frames.normals[i];
    const B = frames.binormals[i];
    let baseR = lerp(rStart, rEnd, Math.pow(t, 0.85));
    if (flare > 0 && t < 0.22) {
      const f = 1 - t / 0.22;
      baseR *= 1 + flare * f * f;
    }

    for (let j = 0; j <= radialSegs; j++) {
      const s = j / radialSegs;
      const theta = s * Math.PI * 2;
      const cos = Math.cos(theta);
      const sin = Math.sin(theta);

      let r = baseR;
      if (flare > 0 && t < 0.25) {
        const f = 1 - t / 0.25;
        r *= 1 + Math.sin(theta * 5 + seed) * 0.22 * flare * f * f;
      }
      if (wobble > 0) {
        r *= 1 + Math.sin(theta * 3 + t * 9 + seed) * wobble;
      }

      n.set(cos * N.x + sin * B.x, cos * N.y + sin * B.y, cos * N.z + sin * B.z).normalize();
      positions.push(pt.x + n.x * r, pt.y + n.y * r, pt.z + n.z * r);
      normals.push(n.x, n.y, n.z);
      uvs.push(s, t * uvRepeatY);
    }
  }

  const row = radialSegs + 1;
  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * row + j;
      const b = a + row;
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Curved 3D drooping spruce/pine needle frond shell (lean segments, smooth
 * umbrella curve—catches golden rim light without flat billboard look!).
 */
function buildCurvedFrond(
  length: number,
  width: number,
  droop: number,
  arch: number,
  segL = 3,
  segW = 2,
): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let il = 0; il <= segL; il++) {
    const v = il / segL;
    const z = v * length;
    const yLen = -Math.sin(v * Math.PI * 0.65) * droop + Math.pow(v, 2.8) * droop * 0.28;
    const widthProfile = lerp(0.56, 1.0, Math.sin(v * Math.PI * 0.85)) * (1 - Math.pow(v, 3.2) * 0.32);

    for (let iw = 0; iw <= segW; iw++) {
      const u = iw / segW;
      const side = u * 2 - 1;
      const x = side * width * 0.5 * widthProfile;
      const yArch = (1 - side * side) * arch - side * side * arch * 0.42;
      positions.push(x, yLen + yArch, z);
      uvs.push(u, 1 - v);
    }
  }

  const row = segW + 1;
  for (let il = 0; il < segL; il++) {
    for (let iw = 0; iw < segW; iw++) {
      const a = il * row + iw;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Smooth sculpted bough snow cushion contoured softly to the drooping frond
 * spline—eliminates sharp blocky "triangle hats" while staying super fast!
 */
function buildBoughSnowPad(
  length: number,
  width: number,
  thickness: number,
  droop: number,
  seed: number,
): THREE.BufferGeometry {
  const segL = 3;
  const segW = 3;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let il = 0; il <= segL; il++) {
    const v = il / segL;
    const zNorm = v;
    const z = zNorm * length * 0.88 + length * 0.05;
    const endTaper = Math.sin(zNorm * Math.PI);
    const yDroop = -Math.sin(zNorm * Math.PI * 0.65) * droop * 0.92 + Math.pow(zNorm, 2.8) * droop * 0.24;

    for (let iw = 0; iw <= segW; iw++) {
      const u = iw / segW;
      const side = u * 2 - 1;
      const xW = width * 0.34 * lerp(0.35, 1.0, Math.pow(endTaper, 0.55));
      const x = side * xW;
      // Soft pillowed dome profile across width and length
      const puff = Math.max(0, 1 - side * side * 0.92) * Math.pow(endTaper, 0.62);
      const lump = Math.sin(zNorm * 5.2 + seed) * 0.14 * puff;
      const y = yDroop + thickness * (puff + lump) + 0.025;
      positions.push(x, y, z);
      uvs.push(u, v);
    }
  }

  const row = segW + 1;
  for (let il = 0; il < segL; il++) {
    for (let iw = 0; iw < segW; iw++) {
      const a = il * row + iw;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

interface TreeVariantGeos {
  bark: THREE.BufferGeometry;
  foliage?: THREE.BufferGeometry;
  snow?: THREE.BufferGeometry;
}

function buildNorwaySpruceVariant(seed: number, height: number, isSapling = false): TreeVariantGeos {
  const rng = createRng(seed);
  const barkParts: THREE.BufferGeometry[] = [];
  const foliageParts: THREE.BufferGeometry[] = [];
  const snowParts: THREE.BufferGeometry[] = [];

  const baseR = isSapling ? height * 0.032 : height * 0.025 + rng() * 0.05;
  const leanX = (rng() - 0.5) * (isSapling ? 0.22 : 0.65);
  const leanZ = (rng() - 0.5) * (isSapling ? 0.22 : 0.65);

  const trunkPts = [
    new THREE.Vector3(0, -0.45, 0),
    new THREE.Vector3(leanX * 0.2, height * 0.25, leanZ * 0.2),
    new THREE.Vector3(leanX * 0.72 + (rng() - 0.5) * 0.2, height * 0.56, leanZ * 0.65 + (rng() - 0.5) * 0.2),
    new THREE.Vector3(leanX * 0.95, height * 0.84, leanZ * 0.9),
    new THREE.Vector3(leanX * 1.05, height, leanZ),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPts);
  barkParts.push(
    buildTaperedTube(trunkPts, baseR, isSapling ? 0.015 : 0.025, isSapling ? 5 : 8, isSapling ? 5 : 7, {
      flare: isSapling ? 0.35 : 0.82,
      uvRepeatY: Math.max(2, height * 0.42),
      wobble: 0.04,
      seed,
    }),
  );

  if (!isSapling) {
    const numRoots = 4 + Math.floor(rng() * 2);
    for (let r = 0; r < numRoots; r++) {
      const ang = (r / numRoots) * Math.PI * 2 + (rng() - 0.5) * 0.45;
      const rLen = 0.85 + rng() * 0.75;
      barkParts.push(
        buildTaperedTube(
          [
            new THREE.Vector3(Math.cos(ang) * baseR * 0.45, 0.55 + rng() * 0.25, Math.sin(ang) * baseR * 0.45),
            new THREE.Vector3(Math.cos(ang) * rLen * 0.55, 0.08, Math.sin(ang) * rLen * 0.55),
            new THREE.Vector3(Math.cos(ang) * rLen, -0.35, Math.sin(ang) * rLen),
          ],
          baseR * 0.36,
          baseR * 0.08,
          3,
          4,
        ),
      );
    }
  }

  const crownStart = isSapling ? 0.14 : 0.19 + rng() * 0.05;
  if (!isSapling) {
    for (let d = 0; d < 5; d++) {
      const t = lerp(0.08, crownStart + 0.03, rng());
      const origin = trunkCurve.getPointAt(t);
      const ang = rng() * Math.PI * 2;
      const len = 0.65 + rng() * 0.85;
      barkParts.push(
        buildTaperedTube(
          [
            origin.clone(),
            origin.clone().add(new THREE.Vector3(Math.cos(ang) * len * 0.5, -0.25, Math.sin(ang) * len * 0.5)),
            origin.clone().add(new THREE.Vector3(Math.cos(ang) * len, -0.45 + rng() * 0.2, Math.sin(ang) * len)),
          ],
          0.042,
          0.012,
          2,
          3,
        ),
      );
    }
  }

  const tiers = isSapling ? 6 : 10;
  const maxRadius = isSapling ? height * 0.44 : height * (0.25 + rng() * 0.035);

  for (let tier = 0; tier < tiers; tier++) {
    const tt = tier / (tiers - 1);
    const hT = lerp(crownStart, 0.96, tt);
    const origin = trunkCurve.getPointAt(hT);
    const radius = maxRadius * Math.pow(1 - tt * 0.88, 0.82) * (0.86 + rng() * 0.3);
    const branches = isSapling
      ? Math.max(3, Math.round(lerp(4, 3, tt)))
      : Math.max(4, Math.round(lerp(6, 4, tt)));
    const phase = tier * 0.83 + rng() * Math.PI * 2;

    for (let b = 0; b < branches; b++) {
      const ang = phase + (b / branches) * Math.PI * 2 + (rng() - 0.5) * 0.38;
      const bLen = radius * (0.8 + rng() * 0.38);
      const droop = bLen * lerp(0.56, 0.26, tt) * (0.88 + rng() * 0.25);

      if (!isSapling && tt < 0.65) {
        const dx = Math.sin(ang);
        const dz = Math.cos(ang);
        barkParts.push(
          buildTaperedTube(
            [
              origin.clone(),
              origin.clone().add(new THREE.Vector3(dx * bLen * 0.45, -droop * 0.48, dz * bLen * 0.45)),
              origin.clone().add(new THREE.Vector3(dx * bLen * 0.88, -droop * 0.72, dz * bLen * 0.88)),
            ],
            lerp(0.06, 0.025, tt),
            0.012,
            2,
            3,
          ),
        );
      }

      const bWidth = bLen * lerp(0.92, 1.05, tt);
      const frond = buildCurvedFrond(bLen, bWidth, droop, bLen * 0.16, tt > 0.52 ? 2 : 3, 2);
      const mat = new THREE.Matrix4().compose(
        origin,
        new THREE.Quaternion().setFromEuler(new THREE.Euler(0, ang, (rng() - 0.5) * 0.14)),
        new THREE.Vector3(1, 1, 1),
      );
      frond.applyMatrix4(mat);
      foliageParts.push(frond);

      if (rng() > 0.12) {
        const snowThick = lerp(isSapling ? 0.09 : 0.19, isSapling ? 0.05 : 0.11, tt);
        const pad = buildBoughSnowPad(bLen * 0.94, bWidth * 0.82, snowThick, droop, seed + tier * 7 + b * 13);
        pad.applyMatrix4(mat);
        snowParts.push(pad);
      }
    }
  }

  // Crown spire tuft
  const peak = trunkCurve.getPointAt(0.97);
  for (let s = 0; s < 3; s++) {
    const ang = (s / 3) * Math.PI * 2 + rng() * 0.4;
    const tuft = buildCurvedFrond(0.95, 0.58, 0.35, 0.12, 2, 2);
    tuft.applyMatrix4(
      new THREE.Matrix4().compose(
        peak.clone().add(new THREE.Vector3(0, 0.12, 0)),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.3, ang, 0)),
        new THREE.Vector3(1, 1, 1),
      ),
    );
    foliageParts.push(tuft);
  }

  return {
    bark: safeMerge(barkParts),
    foliage: safeMerge(foliageParts),
    snow: safeMerge(snowParts),
  };
}

function buildScotsPineVariant(seed: number, height: number): TreeVariantGeos {
  const rng = createRng(seed);
  const barkParts: THREE.BufferGeometry[] = [];
  const foliageParts: THREE.BufferGeometry[] = [];
  const snowParts: THREE.BufferGeometry[] = [];

  const baseR = height * 0.024 + rng() * 0.04;
  const bendX = (rng() - 0.5) * 1.6;
  const bendZ = (rng() - 0.5) * 1.4;

  const trunkPts = [
    new THREE.Vector3(0, -0.5, 0),
    new THREE.Vector3(bendX * 0.25, height * 0.28, bendZ * 0.2),
    new THREE.Vector3(bendX * 0.75 + (rng() - 0.5) * 0.55, height * 0.58, bendZ * 0.7 + (rng() - 0.5) * 0.5),
    new THREE.Vector3(bendX * 0.9, height * 0.82, bendZ * 0.85),
    new THREE.Vector3(bendX * 0.65, height * 0.96, bendZ * 0.75),
  ];
  const trunkCurve = new THREE.CatmullRomCurve3(trunkPts);
  barkParts.push(
    buildTaperedTube(trunkPts, baseR, 0.055, 9, 7, {
      flare: 0.75,
      uvRepeatY: height * 0.36,
      wobble: 0.05,
      seed,
    }),
  );

  for (let r = 0; r < 4; r++) {
    const ang = (r / 4) * Math.PI * 2 + (rng() - 0.5) * 0.4;
    const len = 1.0 + rng() * 0.7;
    barkParts.push(
      buildTaperedTube(
        [
          new THREE.Vector3(Math.cos(ang) * baseR * 0.5, 0.48, Math.sin(ang) * baseR * 0.5),
          new THREE.Vector3(Math.cos(ang) * len * 0.55, 0.06, Math.sin(ang) * len * 0.55),
          new THREE.Vector3(Math.cos(ang) * len, -0.35, Math.sin(ang) * len),
        ],
        baseR * 0.36,
        0.05,
        3,
        4,
      ),
    );
  }

  const limbs = 8 + Math.floor(rng() * 3);
  for (let i = 0; i < limbs; i++) {
    const tt = lerp(0.56, 0.95, i / (limbs - 1));
    const origin = trunkCurve.getPointAt(tt);
    const ang = i * 2.15 + rng() * 0.65;
    const len = lerp(3.8, 1.5, (tt - 0.56) / 0.4) * (0.8 + rng() * 0.4);
    const dx = Math.sin(ang);
    const dz = Math.cos(ang);

    const mid = origin.clone().add(new THREE.Vector3(dx * len * 0.55, 0.25 + (rng() - 0.3) * 0.45, dz * len * 0.55));
    const tip = origin.clone().add(new THREE.Vector3(dx * len, 0.45 + rng() * 0.6, dz * len));
    barkParts.push(buildTaperedTube([origin, mid, tip], lerp(0.13, 0.055, (tt - 0.56) / 0.4), 0.025, 3, 4));

    for (let c = 0; c < 3; c++) {
      const cp = new THREE.Vector3().lerpVectors(mid, tip, c / 2);
      const cAng = ang + (c - 1) * 0.58 + (rng() - 0.5) * 0.28;
      const fLen = 1.65 + rng() * 1.1;
      const fWid = 1.45 + rng() * 0.9;
      const frond = buildCurvedFrond(fLen, fWid, 0.32, 0.28, 3, 2);
      const mat = new THREE.Matrix4().compose(
        cp,
        new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.08, cAng, (rng() - 0.5) * 0.14)),
        new THREE.Vector3(1, 1, 1),
      );
      frond.applyMatrix4(mat);
      foliageParts.push(frond);

      const pad = buildBoughSnowPad(fLen * 0.88, fWid * 0.82, 0.16 + rng() * 0.08, 0.28, seed + i * 11 + c * 5);
      pad.applyMatrix4(mat);
      snowParts.push(pad);
    }
  }

  return {
    bark: safeMerge(barkParts),
    foliage: safeMerge(foliageParts),
    snow: safeMerge(snowParts),
  };
}

function appendRecursiveBranch(
  parts: THREE.BufferGeometry[],
  rng: () => number,
  start: THREE.Vector3,
  dir: THREE.Vector3,
  length: number,
  radius: number,
  depth: number,
  spread: number,
  droopBias: number,
): void {
  const mid = start
    .clone()
    .addScaledVector(dir, length * 0.52)
    .add(new THREE.Vector3((rng() - 0.5) * length * 0.16, droopBias * length * 0.08, (rng() - 0.5) * length * 0.16));
  const end = start
    .clone()
    .addScaledVector(dir, length)
    .add(new THREE.Vector3((rng() - 0.5) * length * 0.22, droopBias * length * 0.18, (rng() - 0.5) * length * 0.22));

  const segs = depth >= 2 ? 3 : 2;
  const rSegs = depth >= 3 ? 5 : depth >= 2 ? 4 : 3;
  parts.push(buildTaperedTube([start, mid, end], radius, radius * 0.56, segs, rSegs, { uvRepeatY: 2.0 }));

  if (depth <= 0) return;

  const kids = depth >= 2 ? 2 + (rng() > 0.55 ? 1 : 0) : 2;
  for (let i = 0; i < kids; i++) {
    const yaw = (i / kids) * Math.PI * 2 + (rng() - 0.5) * 1.1;
    const tilt = spread * (0.65 + rng() * 0.55);
    const ortho = new THREE.Vector3(Math.cos(yaw), 0, Math.sin(yaw));
    const newDir = dir
      .clone()
      .multiplyScalar(Math.cos(tilt))
      .addScaledVector(ortho, Math.sin(tilt))
      .add(new THREE.Vector3(0, depth === 1 ? -0.18 + droopBias * 0.45 : 0.18, 0))
      .normalize();

    const anchor = i === 0 && kids > 1 ? end : mid.clone().lerp(end, 0.55 + rng() * 0.45);
    appendRecursiveBranch(
      parts,
      rng,
      anchor,
      newDir,
      length * (0.64 + rng() * 0.16),
      radius * 0.54,
      depth - 1,
      spread * 1.1,
      droopBias,
    );
  }
}

function buildBirchVariant(seed: number, stems: number): TreeVariantGeos {
  const rng = createRng(seed);
  const barkParts: THREE.BufferGeometry[] = [];

  for (let s = 0; s < stems; s++) {
    const height = lerp(9.5, 14.5, rng());
    const baseR = lerp(0.11, 0.17, rng());
    const stemAngle = (s / stems) * Math.PI * 2 + rng() * 0.5;
    const spreadOut = stems > 1 ? 0.25 + rng() * 0.2 : 0;
    const swayX = Math.cos(stemAngle) * (spreadOut * 3.8 + (rng() - 0.5) * 0.9);
    const swayZ = Math.sin(stemAngle) * (spreadOut * 3.8 + (rng() - 0.5) * 0.9);

    const pts = [
      new THREE.Vector3(Math.cos(stemAngle) * spreadOut * 0.5, -0.35, Math.sin(stemAngle) * spreadOut * 0.5),
      new THREE.Vector3(swayX * 0.28, height * 0.3, swayZ * 0.28),
      new THREE.Vector3(swayX * 0.72 + (rng() - 0.5) * 0.35, height * 0.65, swayZ * 0.72 + (rng() - 0.5) * 0.35),
      new THREE.Vector3(swayX * 1.05, height, swayZ * 1.05),
    ];
    const curve = new THREE.CatmullRomCurve3(pts);
    barkParts.push(
      buildTaperedTube(pts, baseR, 0.025, 8, 6, {
        flare: 0.42,
        uvRepeatY: height * 0.45,
        wobble: 0.02,
        seed: seed + s * 17,
      }),
    );

    const numLimbs = 5 + Math.floor(rng() * 2);
    for (let b = 0; b < numLimbs; b++) {
      const t = lerp(0.38, 0.92, b / (numLimbs - 1));
      const start = curve.getPointAt(t);
      const ang = b * 2.3 + rng() * 0.9 + s;
      const dir = new THREE.Vector3(Math.sin(ang) * 0.72, 0.68 + rng() * 0.25, Math.cos(ang) * 0.72).normalize();
      appendRecursiveBranch(
        barkParts,
        rng,
        start,
        dir,
        lerp(2.7, 1.35, (t - 0.38) / 0.55) * (0.85 + rng() * 0.3),
        lerp(0.055, 0.022, (t - 0.38) / 0.55),
        2,
        0.58,
        -0.42,
      );
    }
  }

  return { bark: safeMerge(barkParts) };
}

function buildAncientOakVariant(seed: number): TreeVariantGeos {
  const rng = createRng(seed);
  const barkParts: THREE.BufferGeometry[] = [];

  const trunkH = 3.2 + rng() * 1.4;
  const baseR = 0.52 + rng() * 0.16;
  const trunkPts = [
    new THREE.Vector3(0, -0.55, 0),
    new THREE.Vector3((rng() - 0.5) * 0.35, trunkH * 0.45, (rng() - 0.5) * 0.35),
    new THREE.Vector3((rng() - 0.5) * 0.55, trunkH, (rng() - 0.5) * 0.55),
  ];
  const trunkTop = trunkPts[trunkPts.length - 1];
  barkParts.push(
    buildTaperedTube(trunkPts, baseR, baseR * 0.64, 6, 8, {
      flare: 0.95,
      uvRepeatY: 2.2,
      wobble: 0.08,
      seed,
    }),
  );

  for (let r = 0; r < 5; r++) {
    const ang = (r / 5) * Math.PI * 2 + (rng() - 0.5) * 0.4;
    const len = 1.4 + rng() * 1.0;
    barkParts.push(
      buildTaperedTube(
        [
          new THREE.Vector3(Math.cos(ang) * baseR * 0.45, 0.68, Math.sin(ang) * baseR * 0.45),
          new THREE.Vector3(Math.cos(ang) * len * 0.55, 0.15, Math.sin(ang) * len * 0.55),
          new THREE.Vector3(Math.cos(ang) * len, -0.35, Math.sin(ang) * len),
        ],
        baseR * 0.36,
        0.07,
        3,
        5,
      ),
    );
  }

  const limbs = 5;
  for (let i = 0; i < limbs; i++) {
    const ang = (i / limbs) * Math.PI * 2 + (rng() - 0.5) * 0.45;
    const elev = 0.52 + rng() * 0.38;
    const dir = new THREE.Vector3(Math.sin(ang), elev, Math.cos(ang)).normalize();
      appendRecursiveBranch(
        barkParts,
        rng,
        trunkTop.clone().add(new THREE.Vector3(0, -0.35, 0)),
        dir,
        3.4 + rng() * 1.1,
        baseR * 0.36,
        3,
        0.54,
        -0.06,
      );
  }

  return { bark: safeMerge(barkParts) };
}

function buildDeadSnagVariant(seed: number): TreeVariantGeos {
  const rng = createRng(seed);
  const barkParts: THREE.BufferGeometry[] = [];
  const snowParts: THREE.BufferGeometry[] = [];
  const h = 4.2 + rng() * 3.8;
  const r = 0.22 + rng() * 0.12;
  const pts = [
    new THREE.Vector3(0, -0.4, 0),
    new THREE.Vector3((rng() - 0.5) * 0.4, h * 0.5, (rng() - 0.5) * 0.4),
    new THREE.Vector3((rng() - 0.5) * 0.6, h, (rng() - 0.5) * 0.6),
  ];
  const top = pts[2];
  barkParts.push(buildTaperedTube(pts, r, r * 0.56, 6, 6, { flare: 0.65, wobble: 0.09, seed }));

  for (let b = 0; b < 3; b++) {
    const ang = rng() * Math.PI * 2;
    const y = h * lerp(0.42, 0.85, rng());
    const len = 0.7 + rng() * 0.8;
    barkParts.push(
      buildTaperedTube(
        [
          new THREE.Vector3(0, y, 0),
          new THREE.Vector3(Math.cos(ang) * len, y + 0.3 + rng() * 0.4, Math.sin(ang) * len),
        ],
        r * 0.36,
        0.04,
        2,
        4,
      ),
    );
  }

  const cap = new THREE.SphereGeometry(r * 0.82, 8, 5);
  cap.scale(1.1, 0.55, 1.05);
  cap.translate(top.x, top.y + r * 0.16, top.z);
  snowParts.push(cap);

  return { bark: safeMerge(barkParts), snow: safeMerge(snowParts) };
}

/**
 * COMPLETELY REBUILT Distant Ridge Conifer: uses organic feathery layered 3D
 * bough whorls instead of smooth stacked cones—eliminates the blocky cone-tree
 * silhouette along the horizon and blends seamlessly into misty mountain ridges!
 */
function buildDistantConiferVariant(seed: number): TreeVariantGeos {
  const rng = createRng(seed);
  const barkParts: THREE.BufferGeometry[] = [];
  const foliageParts: THREE.BufferGeometry[] = [];
  const snowParts: THREE.BufferGeometry[] = [];
  const height = 11.5 + rng() * 4.5;

  barkParts.push(
    buildTaperedTube(
      [new THREE.Vector3(0, -0.5, 0), new THREE.Vector3((rng() - 0.5) * 0.3, height * 0.92, (rng() - 0.5) * 0.3)],
      0.24,
      0.04,
      3,
      4,
    ),
  );

  const tiers = 9;
  for (let i = 0; i < tiers; i++) {
    const t = i / (tiers - 1);
    const y = lerp(height * 0.12, height * 0.94, t);
    const radius = lerp(3.25, 0.68, t) * (0.86 + rng() * 0.26);
    const branches = Math.max(4, Math.round(lerp(5, 3, t)));
    const phase = i * 0.92 + rng() * Math.PI * 2;

    for (let b = 0; b < branches; b++) {
      const ang = phase + (b / branches) * Math.PI * 2 + (rng() - 0.5) * 0.35;
      const bLen = radius * (0.84 + rng() * 0.3);
      const droop = bLen * lerp(0.62, 0.34, t);
      const frond = buildCurvedFrond(bLen, bLen * 1.32, droop, bLen * 0.18, 2, 1);
      const mat = new THREE.Matrix4().compose(
        new THREE.Vector3(0, y, 0),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(0, ang, (rng() - 0.5) * 0.12)),
        new THREE.Vector3(1, 1, 1),
      );
      frond.applyMatrix4(mat);
      foliageParts.push(frond);

      if (rng() > 0.42) {
        const pad = buildBoughSnowPad(bLen * 0.85, bLen * 0.82, lerp(0.16, 0.08, t), droop, seed + i * 5 + b);
        pad.applyMatrix4(mat);
        snowParts.push(pad);
      }
    }
  }

  // Lush crown spire tuft so horizon silhouettes never end in bare stick tips
  for (let s = 0; s < 3; s++) {
    const ang = (s / 3) * Math.PI * 2 + rng() * 0.4;
    const tuft = buildCurvedFrond(1.45, 0.95, 0.42, 0.16, 2, 1);
    tuft.applyMatrix4(
      new THREE.Matrix4().compose(
        new THREE.Vector3(0, height * 0.92, 0),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.35, ang, 0)),
        new THREE.Vector3(1, 1, 1),
      ),
    );
    foliageParts.push(tuft);
  }

  return {
    bark: safeMerge(barkParts),
    foliage: safeMerge(foliageParts),
    snow: safeMerge(snowParts),
  };
}

export interface ForestTreesResult {
  group: THREE.Group;
  trunkPositions: Array<{ x: number; z: number; radius: number; species: string }>;
  dispose: () => void;
}

export function buildForestTrees(
  textures: ProceduralTextureSet,
  shared: SharedWindUniforms,
  occlusion: GroundOcclusionField,
): ForestTreesResult {
  const group = new THREE.Group();
  const rng = createRng(202612);
  const disposables: Array<{ dispose: () => void }> = [];
  const trunkPositions: Array<{ x: number; z: number; radius: number; species: string }> = [];

  const nTex = textures.worldNoiseTex;

  const spruceBarkMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.spruceBarkMap,
    normalMap: textures.spruceBarkNormal,
    normalScale: new THREE.Vector2(1.15, 1.15),
    roughnessMap: textures.spruceBarkRough,
    roughness: 1.0,
    metalness: 0.0,
  });
  applyWorldSnow(spruceBarkMat, shared, nTex, {
    cacheKey: 'spruce_bark',
    snowThreshold: 0.42,
    snowSoftness: 0.3,
    snowAmount: 0.9,
    sparkle: 0.22,
    windAmp: 0.09,
    windHeightScale: 0.075,
  });

  const pineBarkMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.pineBarkMap,
    normalMap: textures.pineBarkNormal,
    normalScale: new THREE.Vector2(1.05, 1.05),
    roughness: 0.88,
    metalness: 0.0,
  });
  applyWorldSnow(pineBarkMat, shared, nTex, {
    cacheKey: 'pine_bark',
    snowThreshold: 0.38,
    snowSoftness: 0.28,
    snowAmount: 0.92,
    sparkle: 0.24,
    windAmp: 0.11,
    windHeightScale: 0.07,
  });

  const birchBarkMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.birchBarkMap,
    normalMap: textures.birchBarkNormal,
    normalScale: new THREE.Vector2(0.92, 0.92),
    roughness: 0.84,
    metalness: 0.0,
  });
  applyWorldSnow(birchBarkMat, shared, nTex, {
    cacheKey: 'birch_bark',
    snowThreshold: 0.44,
    snowSoftness: 0.26,
    snowAmount: 0.85,
    sparkle: 0.24,
    windAmp: 0.16,
    windHeightScale: 0.085,
  });

  const oakBarkMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.oakBarkMap,
    normalMap: textures.oakBarkNormal,
    normalScale: new THREE.Vector2(1.3, 1.3),
    roughness: 0.94,
    metalness: 0.0,
  });
  applyWorldSnow(oakBarkMat, shared, nTex, {
    cacheKey: 'oak_bark',
    snowThreshold: 0.36,
    snowSoftness: 0.28,
    snowAmount: 0.94,
    sparkle: 0.26,
    windAmp: 0.06,
    windHeightScale: 0.06,
  });

  const needleMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.needleFrondMap,
    alphaMap: textures.needleFrondAlpha,
    alphaTest: 0.4,
    side: THREE.DoubleSide,
    roughness: 0.85,
    metalness: 0.0,
    envMapIntensity: 0.6,
  });
  applyFoliageWind(needleMat, shared, {
    cacheKey: 'spruce_needles',
    windAmp: 0.12,
    heightScale: 0.085,
    translucency: 0.22,
    frostTip: 0.18,
  });

  const boughSnowMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#dae5f0'),
    normalMap: textures.snowNormal,
    normalScale: new THREE.Vector2(0.45, 0.45),
    roughness: 0.78,
    metalness: 0.0,
    envMapIntensity: 0.78,
  });
  applyWorldSnow(boughSnowMat, shared, nTex, {
    cacheKey: 'bough_snow',
    snowThreshold: 0.05,
    snowSoftness: 0.35,
    snowAmount: 0.92,
    sparkle: 0.45,
    windAmp: 0.12,
    windHeightScale: 0.085,
  });

  disposables.push(
    spruceBarkMat, pineBarkMat, birchBarkMat, oakBarkMat, needleMat, boughSnowMat,
  );

  // Build unique sculptural variants
  const spruceVariants = [
    buildNorwaySpruceVariant(101, 13.8),
    buildNorwaySpruceVariant(202, 15.6),
    buildNorwaySpruceVariant(303, 12.2),
  ];
  const saplingVariants = [
    buildNorwaySpruceVariant(404, 3.2, true),
    buildNorwaySpruceVariant(505, 4.4, true),
  ];
  const pineVariants = [
    buildScotsPineVariant(606, 15.5),
    buildScotsPineVariant(707, 17.2),
  ];
  const birchVariants = [
    buildBirchVariant(808, 1),
    buildBirchVariant(909, 2),
    buildBirchVariant(1010, 3),
  ];
  const oakVariants = [
    buildAncientOakVariant(1111),
    buildAncientOakVariant(1212),
  ];
  const snagVariants = [
    buildDeadSnagVariant(1313),
    buildDeadSnagVariant(1414),
  ];
  const distantVariants = [
    buildDistantConiferVariant(1515),
    buildDistantConiferVariant(1616),
  ];

  interface InstancePlacement {
    matrix: THREE.Matrix4;
    tint: THREE.Color;
  }

  const buckets = {
    spruce: spruceVariants.map(() => [] as InstancePlacement[]),
    sapling: saplingVariants.map(() => [] as InstancePlacement[]),
    pine: pineVariants.map(() => [] as InstancePlacement[]),
    birch: birchVariants.map(() => [] as InstancePlacement[]),
    oak: oakVariants.map(() => [] as InstancePlacement[]),
    snag: snagVariants.map(() => [] as InstancePlacement[]),
    distant: distantVariants.map(() => [] as InstancePlacement[]),
  };

  const canPlace = (x: number, z: number, minGap: number): boolean => {
    for (let i = 0; i < trunkPositions.length; i++) {
      const p = trunkPositions[i];
      const dx = p.x - x;
      const dz = p.z - z;
      const req = minGap + p.radius;
      if (dx * dx + dz * dz < req * req) return false;
    }
    return true;
  };

  const makeMatrix = (
    x: number,
    z: number,
    scaleXZ: number,
    scaleY: number,
    sink: number,
    maxTilt: number,
  ): THREE.Matrix4 => {
    const y = getTerrainHeight(x, z) - sink;
    const yaw = rng() * Math.PI * 2;
    const tiltX = (rng() - 0.5) * maxTilt;
    const tiltZ = (rng() - 0.5) * maxTilt;
    return new THREE.Matrix4().compose(
      new THREE.Vector3(x, y, z),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(tiltX, yaw, tiltZ)),
      new THREE.Vector3(scaleXZ, scaleY, scaleXZ),
    );
  };

  // Curated hero framing sentinels around clearing & creek bend
  const heroCurated: Array<{
    x: number;
    z: number;
    species: 'spruce' | 'pine' | 'birch' | 'oak' | 'snag';
    variant: number;
    scale: number;
  }> = [
    { x: -7.5, z: -1.5, species: 'spruce', variant: 1, scale: 1.08 },
    { x: 9.8, z: -3.2, species: 'spruce', variant: 0, scale: 1.02 },
    { x: -11.5, z: -11.0, species: 'pine', variant: 0, scale: 1.1 },
    { x: 6.8, z: -10.5, species: 'birch', variant: 2, scale: 1.05 },
    { x: -6.2, z: -15.5, species: 'oak', variant: 0, scale: 0.96 },
    { x: 11.8, z: -15.0, species: 'spruce', variant: 2, scale: 1.15 },
    { x: 14.2, z: 2.5, species: 'birch', variant: 1, scale: 1.02 },
    { x: -12.8, z: 6.5, species: 'oak', variant: 1, scale: 1.04 },
    { x: -16.5, z: -22.0, species: 'spruce', variant: 1, scale: 1.18 },
    { x: 2.8, z: -24.5, species: 'birch', variant: 0, scale: 0.95 },
    { x: 15.5, z: -25.0, species: 'pine', variant: 1, scale: 1.14 },
    { x: -5.8, z: -31.0, species: 'spruce', variant: 0, scale: 1.2 },
    { x: 9.6, z: -32.0, species: 'snag', variant: 0, scale: 1.0 },
  ];

  for (const h of heroCurated) {
    const mat = makeMatrix(h.x, h.z, h.scale, h.scale * (0.96 + rng() * 0.1), 0.12, 0.05);
    const tint = new THREE.Color().setHSL(0, 0, lerp(0.92, 1.04, rng()));
    buckets[h.species][h.variant].push({ matrix: mat, tint });
    const rad = h.species === 'oak' ? 2.4 : h.species === 'snag' ? 1.1 : 1.9;
    trunkPositions.push({ x: h.x, z: h.z, radius: rad, species: h.species });
    occlusion.stamp(h.x, h.z, rad * 2.2, 0.85, h.species === 'spruce' || h.species === 'pine' ? 0.82 : 0.42);
  }

  // Rich forest density inside 0..86m (leaner count with smart spacing = huge FPS gain!)
  const targetAttempts = 1280;
  for (let i = 0; i < targetAttempts; i++) {
    const r = Math.sqrt(rng()) * 86;
    const ang = rng() * Math.PI * 2;
    const x = Math.cos(ang) * r;
    const z = Math.sin(ang) * r;

    if (getCreekDistance(x, z) < 1.65) continue;
    const clear = getClearingFactor(x, z);
    if (clear > 0.35 && rng() < clear * 0.96) continue;

    const biome = getBiomeWeights(x, z);
    const total = biome.spruce + biome.pine + biome.birch + biome.oak;
    const pick = rng() * total;

    if (pick < biome.spruce) {
      if (!canPlace(x, z, 2.55)) continue;
      const v = Math.floor(rng() * spruceVariants.length);
      const s = lerp(0.76, 1.24, rng());
      buckets.spruce[v].push({
        matrix: makeMatrix(x, z, s, s * lerp(0.9, 1.18, rng()), 0.14, 0.065),
        tint: new THREE.Color().setHSL(0.35 + (rng() - 0.5) * 0.04, 0.08, lerp(0.84, 1.06, rng())),
      });
      trunkPositions.push({ x, z, radius: 1.55 * s, species: 'spruce' });
      occlusion.stamp(x, z, 3.6 * s, 0.82, 0.78);
    } else if (pick < biome.spruce + biome.pine) {
      if (!canPlace(x, z, 2.85)) continue;
      const v = Math.floor(rng() * pineVariants.length);
      const s = lerp(0.82, 1.22, rng());
      buckets.pine[v].push({
        matrix: makeMatrix(x, z, s, s * lerp(0.92, 1.15, rng()), 0.16, 0.08),
        tint: new THREE.Color().setHSL(0.08, 0.05, lerp(0.88, 1.06, rng())),
      });
      trunkPositions.push({ x, z, radius: 1.7 * s, species: 'pine' });
      occlusion.stamp(x, z, 3.4 * s, 0.76, 0.72);
    } else if (pick < biome.spruce + biome.pine + biome.birch) {
      if (!canPlace(x, z, 2.05)) continue;
      const v = Math.floor(rng() * birchVariants.length);
      const s = lerp(0.78, 1.2, rng());
      buckets.birch[v].push({
        matrix: makeMatrix(x, z, s, s * lerp(0.9, 1.15, rng()), 0.1, 0.09),
        tint: new THREE.Color().setHSL(0.1, 0.03, lerp(0.92, 1.04, rng())),
      });
      trunkPositions.push({ x, z, radius: 1.15 * s, species: 'birch' });
      occlusion.stamp(x, z, 2.3 * s, 0.56, 0.4);
    } else {
      if (!canPlace(x, z, 3.4)) continue;
      const v = Math.floor(rng() * oakVariants.length);
      const s = lerp(0.78, 1.18, rng());
      buckets.oak[v].push({
        matrix: makeMatrix(x, z, s, s * lerp(0.9, 1.1, rng()), 0.18, 0.05),
        tint: new THREE.Color().setHSL(0, 0, lerp(0.9, 1.04, rng())),
      });
      trunkPositions.push({ x, z, radius: 2.05 * s, species: 'oak' });
      occlusion.stamp(x, z, 3.9 * s, 0.75, 0.52);
    }
  }

  // Dense mid-story young saplings
  for (let i = 0; i < 340; i++) {
    const r = 4.5 + Math.sqrt(rng()) * 72;
    const ang = rng() * Math.PI * 2;
    const x = Math.cos(ang) * r;
    const z = Math.sin(ang) * r;
    if (getCreekDistance(x, z) < 1.2) continue;
    const clear = getClearingFactor(x, z);
    if (clear > 0.6 && rng() < 0.85) continue;
    if (!canPlace(x, z, 0.9)) continue;
    const v = Math.floor(rng() * saplingVariants.length);
    const s = lerp(0.62, 1.32, rng());
    buckets.sapling[v].push({
      matrix: makeMatrix(x, z, s, s * lerp(0.88, 1.15, rng()), 0.08, 0.1),
      tint: new THREE.Color().setHSL(0.36 + (rng() - 0.5) * 0.05, 0.08, lerp(0.84, 1.06, rng())),
    });
    occlusion.stamp(x, z, 1.45 * s, 0.55, 0.35);
  }

  // Broken standing dead snags
  for (let i = 0; i < 38; i++) {
    const r = 10 + Math.sqrt(rng()) * 68;
    const ang = rng() * Math.PI * 2;
    const x = Math.cos(ang) * r;
    const z = Math.sin(ang) * r;
    if (getCreekDistance(x, z) < 1.8 || getClearingFactor(x, z) > 0.45) continue;
    if (!canPlace(x, z, 1.5)) continue;
    const v = Math.floor(rng() * snagVariants.length);
    const s = lerp(0.78, 1.28, rng());
    buckets.snag[v].push({
      matrix: makeMatrix(x, z, s, s, 0.14, 0.14),
      tint: new THREE.Color().setHSL(0, 0, lerp(0.86, 1.02, rng())),
    });
    trunkPositions.push({ x, z, radius: 0.95, species: 'snag' });
    occlusion.stamp(x, z, 1.9, 0.6, 0.45);
  }

  // Rebuilt feathery distant horizon ridge conifers — STRICTLY EXCLUDING the creek bed!
  for (let i = 0; i < 620; i++) {
    const r = lerp(78, 206, Math.pow(rng(), 0.78));
    const ang = rng() * Math.PI * 2;
    const x = Math.cos(ang) * r;
    const z = Math.sin(ang) * r;
    // CRITICAL BUG FIX: prevent any distant tree from spawning in the frozen creek channel!
    if (Math.abs(z) < 86 && getCreekDistance(x, z) < 3.6) continue;
    const v = Math.floor(rng() * distantVariants.length);
    const s = lerp(0.92, 1.55, rng());
    buckets.distant[v].push({
      matrix: makeMatrix(x, z, s, s * lerp(0.9, 1.22, rng()), 0.35, 0.06),
      tint: new THREE.Color().setHSL(0.36 + (rng() - 0.5) * 0.05, 0.08, lerp(0.82, 1.08, rng())),
    });
  }

  const emitGroup = (
    variants: TreeVariantGeos[],
    lists: InstancePlacement[][],
    barkMat: THREE.Material,
    folMat: THREE.Material | null,
    snowMat: THREE.Material | null,
    castBarkShadow: boolean,
    castFolShadow: boolean,
  ) => {
    for (let v = 0; v < variants.length; v++) {
      const list = lists[v];
      if (list.length === 0) continue;
      const geoSet = variants[v];
      disposables.push(geoSet.bark);

      const barkMesh = new THREE.InstancedMesh(geoSet.bark, barkMat, list.length);
      barkMesh.castShadow = castBarkShadow;
      barkMesh.receiveShadow = true;

      let folMesh: THREE.InstancedMesh | null = null;
      if (geoSet.foliage && folMat) {
        disposables.push(geoSet.foliage);
        folMesh = new THREE.InstancedMesh(geoSet.foliage, folMat, list.length);
        // Disable expensive alpha-tested double-sided shadow pass for massive FPS boost
        folMesh.castShadow = castFolShadow;
        folMesh.receiveShadow = true;
      }

      let sMesh: THREE.InstancedMesh | null = null;
      if (geoSet.snow && snowMat) {
        disposables.push(geoSet.snow);
        sMesh = new THREE.InstancedMesh(geoSet.snow, snowMat, list.length);
        sMesh.castShadow = false;
        sMesh.receiveShadow = true;
      }

      for (let i = 0; i < list.length; i++) {
        const inst = list[i];
        barkMesh.setMatrixAt(i, inst.matrix);
        barkMesh.setColorAt(i, inst.tint);
        if (folMesh) {
          folMesh.setMatrixAt(i, inst.matrix);
          folMesh.setColorAt(i, inst.tint);
        }
        if (sMesh) sMesh.setMatrixAt(i, inst.matrix);
      }

      barkMesh.instanceMatrix.needsUpdate = true;
      if (barkMesh.instanceColor) barkMesh.instanceColor.needsUpdate = true;
      barkMesh.computeBoundingSphere();
      group.add(barkMesh);

      if (folMesh) {
        folMesh.instanceMatrix.needsUpdate = true;
        if (folMesh.instanceColor) folMesh.instanceColor.needsUpdate = true;
        folMesh.computeBoundingSphere();
        group.add(folMesh);
      }
      if (sMesh) {
        sMesh.instanceMatrix.needsUpdate = true;
        sMesh.computeBoundingSphere();
        group.add(sMesh);
      }
    }
  };

  // Trunks cast crisp shadows; feathery foliage shadows kept light for huge FPS win
  emitGroup(spruceVariants, buckets.spruce, spruceBarkMat, needleMat, boughSnowMat, true, false);
  emitGroup(saplingVariants, buckets.sapling, spruceBarkMat, needleMat, boughSnowMat, false, false);
  emitGroup(pineVariants, buckets.pine, pineBarkMat, needleMat, boughSnowMat, true, false);
  emitGroup(birchVariants, buckets.birch, birchBarkMat, null, null, true, false);
  emitGroup(oakVariants, buckets.oak, oakBarkMat, null, null, true, false);
  emitGroup(snagVariants, buckets.snag, oakBarkMat, null, boughSnowMat, true, false);
  emitGroup(distantVariants, buckets.distant, spruceBarkMat, needleMat, boughSnowMat, false, false);

  return {
    group,
    trunkPositions,
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}
