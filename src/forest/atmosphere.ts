import * as THREE from 'three';
import { createRng, lerp, PALETTE, SUN_DIRECTION } from './math';
import { sampleWindGust, type SharedWindUniforms } from './shaders';
import { getCreekDistance, getTerrainHeight } from './terrain';
import type { ProceduralTextureSet } from './textures';

export interface AtmosphereSystem {
  group: THREE.Group;
  update: (time: number, dt: number, cameraPos: THREE.Vector3) => void;
  dispose: () => void;
}

export interface TreeAnchor {
  x: number;
  z: number;
  radius: number;
  species: string;
}

/**
 * Physical Rayleigh/Mie-inspired late afternoon golden-hour sky dome paired
 * with a crisp solar disc and atmospheric scattering band aligned exactly to
 * SUN_DIRECTION.
 */
function buildSkyDome(): { mesh: THREE.Mesh; dispose: () => void } {
  const geo = new THREE.SphereGeometry(380, 36, 20);
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      uSunDir: { value: SUN_DIRECTION.clone() },
      uZenith: { value: PALETTE.skyZenith.clone() },
      uMid: { value: PALETTE.skyMid.clone() },
      uHorizonCool: { value: PALETTE.skyHorizonCool.clone() },
      uHorizonWarm: { value: PALETTE.skyHorizonWarm.clone() },
      uFogColor: { value: PALETTE.fogColor.clone() },
      uSunColor: { value: PALETTE.sunDiscColor.clone() },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunDir;
      uniform vec3 uZenith;
      uniform vec3 uMid;
      uniform vec3 uHorizonCool;
      uniform vec3 uHorizonWarm;
      uniform vec3 uFogColor;
      uniform vec3 uSunColor;
      varying vec3 vDir;

      void main() {
        vec3 d = normalize(vDir);
        float elev = clamp(d.y, 0.0, 1.0);
        vec3 sun = normalize(uSunDir);
        float sunDot = max(0.0, dot(d, sun));

        // Base sky vertical gradient: cool steel-blue mid fading into glacial zenith
        vec3 col = mix(uHorizonCool, uMid, smoothstep(0.0, 0.34, elev));
        col = mix(col, uZenith, smoothstep(0.28, 0.92, elev));

        // Warm late-afternoon peach/amber horizon scattering toward sun azimuth (NaN-safe)
        vec2 dHoriz = d.xz;
        vec2 sHoriz = sun.xz;
        vec2 dH = dHoriz / max(length(dHoriz), 1e-4);
        vec2 sH = sHoriz / max(length(sHoriz), 1e-4);
        float azimuthWarm = pow(max(1e-4, dot(dH, sH)), 2.2);
        float horizonBand = exp(-elev * 5.6);
        col = mix(col, uHorizonWarm, horizonBand * (0.28 + azimuthWarm * 0.68));

        // Subtle high frosty cirrus cloud wisps catching golden sunset underside
        float cloudUV = d.x / (elev + 0.22) * 1.4;
        float cloudUV2 = d.z / (elev + 0.22) * 1.4;
        float wisp = sin(cloudUV * 2.1 + sin(cloudUV2 * 1.7)) * cos(cloudUV2 * 2.4 - cloudUV * 0.8);
        wisp = smoothstep(0.32, 0.88, wisp * 0.5 + 0.5) * smoothstep(0.04, 0.35, elev) * (1.0 - smoothstep(0.55, 0.95, elev));
        vec3 cloudCol = mix(vec3(0.84, 0.88, 0.94), uSunColor * 1.08, azimuthWarm * 0.82);
        col = mix(col, cloudCol, wisp * 0.26);

        // Soft Mie golden glow around sun + restrained crisp solar disc
        float sDotSafe = max(1e-4, sunDot);
        float mie = pow(sDotSafe, 10.0) * 0.38 + pow(sDotSafe, 64.0) * 0.58;
        float disc = smoothstep(0.9986, 0.9994, sunDot) * 1.85;
        col += uSunColor * (mie + disc) * smoothstep(-0.04, 0.08, d.y);

        // Seamless mist blend directly along horizon matching scene.fog
        col = mix(uFogColor, col, smoothstep(-0.02, 0.14, d.y));
        gl_FragColor = vec4(clamp(col, 0.0, 3.5), 1.0);
      }
    `,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  return {
    mesh,
    dispose: () => {
      geo.dispose();
      mat.dispose();
    },
  };
}

/**
 * Generates an environment map baked directly from a matching golden-sun /
 * frosty-sky hemisphere dome so ice, berries, snow glints, and lanterns reflect
 * realistic outdoor lighting without relying on external HDR files.
 */
export function buildForestEnvironment(
  renderer: THREE.WebGLRenderer,
): THREE.Texture {
  const envScene = new THREE.Scene();
  const sky = buildSkyDome();
  envScene.add(sky.mesh);

  // Dark cool lower ground bounce plane so upward-angled reflections stay grounded
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(360, 24),
    new THREE.MeshBasicMaterial({ color: new THREE.Color('#3e546e') }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -20;
  envScene.add(ground);

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  // CRITICAL: Default far=100 clips our r=380 sky dome completely black! Pass far=600.
  const envTex = pmrem.fromScene(envScene, 0.04, 0.1, 600).texture;
  pmrem.dispose();
  sky.dispose();
  ground.geometry.dispose();
  (ground.material as THREE.Material).dispose();
  return envTex;
}

/**
 * Soft additive volumetric sun shafts (god rays) slicing diagonally through
 * the clearing canopy aligned precisely to SUN_DIRECTION.
 */
function buildVolumetricSunShafts(): {
  group: THREE.Group;
  material: THREE.ShaderMaterial;
  dispose: () => void;
} {
  const group = new THREE.Group();
  const rng = createRng(44109);

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    fog: false,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color('#ffcb7e') },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying float vFade;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vec3 n = normalize(mat3(modelMatrix) * normal);
        vec3 viewDiff = cameraPosition - wp.xyz;
        float vLen = max(length(viewDiff), 1e-4);
        vec3 viewDir = viewDiff / vLen;
        // Smoothly vanish when viewing shaft edge-on so zero flat-plane seams show
        float angleFade = pow(max(1e-4, abs(dot(n, viewDir))), 0.9);
        float nearFade = smoothstep(3.5, 14.5, vLen);
        vFade = angleFade * nearFade;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      varying vec2 vUv;
      varying float vFade;
      void main() {
        float across = sin(vUv.x * 3.14159265);
        across = pow(across, 2.25);
        float along = smoothstep(0.0, 0.25, vUv.y) * smoothstep(1.0, 0.12, vUv.y);
        float streak = 0.65 + 0.35 * sin(vUv.x * 16.0 + uTime * 0.28) * cos(vUv.y * 5.0 - uTime * 0.18);
        float alpha = across * along * streak * vFade * 0.12;
        gl_FragColor = vec4(uColor * alpha, alpha);
      }
    `,
  });

  const geo = new THREE.PlaneGeometry(1, 1);
  const shaftSpecs = [
    { x: -12, y: 12, z: -18, w: 9.5, h: 48 },
    { x: -4, y: 14, z: -26, w: 12.0, h: 52 },
    { x: -18, y: 13, z: -32, w: 10.5, h: 50 },
    { x: 4, y: 12, z: -20, w: 8.5, h: 44 },
    { x: -9, y: 15, z: -42, w: 14.0, h: 56 },
    { x: 9, y: 13, z: -38, w: 11.0, h: 48 },
    { x: -24, y: 14, z: -16, w: 9.0, h: 44 },
    { x: 0, y: 11, z: -10, w: 7.5, h: 38 },
  ];

  const sunTargetDir = SUN_DIRECTION.clone();
  for (const s of shaftSpecs) {
    for (let k = 0; k < 2; k++) {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(s.x, s.y, s.z);
      m.scale.set(s.w, s.h, 1);
      const qAlign = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), sunTargetDir);
      const qSpin = new THREE.Quaternion().setFromAxisAngle(sunTargetDir, k * Math.PI * 0.5 + rng() * 0.4);
      m.quaternion.copy(qSpin.multiply(qAlign));
      m.renderOrder = 6;
      group.add(m);
    }
  }

  return {
    group,
    material: mat,
    dispose: () => {
      geo.dispose();
      mat.dispose();
    },
  };
}

/**
 * 100% GPU-driven multi-layer snow physics engine (ZERO CPU per-frame loop):
 * 1. Falling tumbling snowflakes accelerated by travelling wind gust fronts.
 * 2. Sunlit diamond-dust glints twinkling across golden beams.
 * 3. Low skimming spindrift ground mist wisps moving with gusts.
 * 4. Branch snow-shedding powder bursts cascading off canopy boughs on gusts.
 */
function buildSnowParticles(
  textures: ProceduralTextureSet,
  shared: SharedWindUniforms,
  trunkPositions: TreeAnchor[],
): {
  group: THREE.Group;
  update: (time: number, cameraPos: THREE.Vector3) => void;
  dispose: () => void;
} {
  const group = new THREE.Group();
  const rng = createRng(51173);

  // Layer 1: GPU-animated falling snowflakes with gust front acceleration
  const flakeCount = 3200;
  const boxW = 54;
  const boxH = 26;
  const flakePos = new Float32Array(flakeCount * 3);
  const flakeVel = new Float32Array(flakeCount * 3);
  const flakePhase = new Float32Array(flakeCount);

  for (let i = 0; i < flakeCount; i++) {
    flakePos[i * 3] = (rng() - 0.5) * boxW;
    flakePos[i * 3 + 1] = rng() * boxH;
    flakePos[i * 3 + 2] = (rng() - 0.5) * boxW;
    flakeVel[i * 3] = lerp(-0.92, -0.34, rng());
    flakeVel[i * 3 + 1] = lerp(-1.42, -0.62, rng());
    flakeVel[i * 3 + 2] = lerp(-0.56, 0.24, rng());
    flakePhase[i] = rng() * Math.PI * 2;
  }

  const flakeGeo = new THREE.BufferGeometry();
  flakeGeo.setAttribute('position', new THREE.BufferAttribute(flakePos, 3));
  flakeGeo.setAttribute('aVel', new THREE.BufferAttribute(flakeVel, 3));
  flakeGeo.setAttribute('aPhase', new THREE.BufferAttribute(flakePhase, 1));

  const flakeMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uMap: { value: textures.snowflakeSprite },
      uTime: shared.uTime,
      uWindStrength: shared.uWindStrength,
      uWindDir: shared.uWindDir,
      uCamPos: shared.uCamPos,
      uCamVel: shared.uCamVel,
      uSunDir: shared.uSunDir,
      uBoxW: { value: boxW },
      uBoxH: { value: boxH },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aVel;
      attribute float aPhase;
      uniform float uTime;
      uniform float uWindStrength;
      uniform vec2 uWindDir;
      uniform vec3 uCamPos;
      uniform vec3 uCamVel;
      uniform vec3 uSunDir;
      uniform float uBoxW;
      uniform float uBoxH;
      varying float vAlpha;
      varying vec3 vTint;

      void main() {
        // Pure GPU advection + travelling wind gust wave + tumbling flutter
        float gustPhase = dot(position.xz, uWindDir) * 0.085 - uTime * 1.45;
        float gust = (sin(gustPhase) * 0.55 + 0.45) * uWindStrength;
        vec3 drift = aVel * uTime;
        drift.x += uWindDir.x * (uTime * 0.65 * uWindStrength + sin(gustPhase) * 1.85);
        drift.z += uWindDir.y * (uTime * 0.65 * uWindStrength + sin(gustPhase) * 1.85);

        vec3 p = position + drift;
        p.x += sin(uTime * 0.9 + aPhase) * (0.42 + gust * 0.25);
        p.z += cos(uTime * 0.72 + aPhase * 1.3) * (0.38 + gust * 0.22);

        // Seamless wrap box centered on camera
        p.x = mod(p.x - uCamPos.x + uBoxW * 0.5, uBoxW) - uBoxW * 0.5 + uCamPos.x;
        p.z = mod(p.z - uCamPos.z + uBoxW * 0.5, uBoxW) - uBoxW * 0.5 + uCamPos.z;
        p.y = mod(p.y - (uCamPos.y - 6.0), uBoxH) + (uCamPos.y - 6.0);

        // Soft camera air-wake deflection parting nearby flakes around the viewer
        vec3 rel = p - uCamPos;
        float rLen = length(rel);
        float speed = length(uCamVel);
        if (rLen < 3.6 && rLen > 0.05) {
          float push = (1.0 - rLen / 3.6) * (0.45 + min(speed, 12.0) * 0.09);
          p += normalize(rel) * push;
        }

        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        float dist = max(1.0, -mv.z);
        gl_PointSize = clamp((16.0 + sin(aPhase * 5.0) * 7.5) / dist * 4.2, 1.5, 20.0);

        vec3 vRayRaw = p - uCamPos;
        vec3 viewRay = vRayRaw / max(length(vRayRaw), 1e-4);
        vec3 sDir = uSunDir / max(length(uSunDir), 1e-4);
        float sunRim = pow(max(1e-4, dot(viewRay, sDir)), 3.5);
        vTint = mix(vec3(0.92, 0.95, 1.0), vec3(1.0, 0.89, 0.72), sunRim * 0.85);
        vAlpha = smoothstep(0.9, 3.2, dist) * (1.0 - smoothstep(18.0, 29.0, dist)) * (0.46 + 0.34 * fract(aPhase * 2.1));
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uMap;
      varying float vAlpha;
      varying vec3 vTint;
      void main() {
        vec4 tex = texture2D(uMap, gl_PointCoord);
        if (tex.a < 0.04) discard;
        gl_FragColor = vec4(vTint * tex.rgb, tex.a * vAlpha);
      }
    `,
  });

  const flakes = new THREE.Points(flakeGeo, flakeMat);
  flakes.frustumCulled = false;
  flakes.renderOrder = 8;
  group.add(flakes);

  // Layer 2: Sunlit diamond-dust glints floating gracefully near camera
  const dustCount = 480;
  const dustPos = new Float32Array(dustCount * 3);
  const dustPhase = new Float32Array(dustCount);
  for (let i = 0; i < dustCount; i++) {
    dustPos[i * 3] = (rng() - 0.5) * 34;
    dustPos[i * 3 + 1] = rng() * 14;
    dustPos[i * 3 + 2] = (rng() - 0.5) * 34;
    dustPhase[i] = rng() * 100;
  }
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  dustGeo.setAttribute('aPhase', new THREE.BufferAttribute(dustPhase, 1));
  const dustMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uMap: { value: textures.glintSprite },
      uTime: shared.uTime,
      uCamPos: shared.uCamPos,
    },
    vertexShader: /* glsl */ `
      attribute float aPhase;
      uniform float uTime;
      uniform vec3 uCamPos;
      varying float vSpark;
      void main() {
        vec3 p = position;
        p.x = mod(p.x + sin(uTime * 0.25 + aPhase) * 0.8 - uCamPos.x + 17.0, 34.0) - 17.0 + uCamPos.x;
        p.z = mod(p.z + cos(uTime * 0.22 + aPhase) * 0.8 - uCamPos.z + 17.0, 34.0) - 17.0 + uCamPos.z;
        p.y = mod(p.y + uTime * 0.08 - (uCamPos.y - 3.0), 14.0) + (uCamPos.y - 3.0);
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        float dist = max(1.0, -mv.z);
        float twinkle = pow(max(1e-4, sin(uTime * 3.1 + aPhase)), 8.0);
        gl_PointSize = clamp((38.0 * twinkle + 10.0) / dist, 0.0, 26.0);
        vSpark = twinkle * (1.0 - smoothstep(10.0, 22.0, dist)) * 0.88;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uMap;
      varying float vSpark;
      void main() {
        vec4 tex = texture2D(uMap, gl_PointCoord);
        if (tex.a < 0.05 || vSpark < 0.04) discard;
        gl_FragColor = vec4(vec3(1.0, 0.9, 0.7) * tex.rgb * vSpark, tex.a * vSpark);
      }
    `,
  });
  const dust = new THREE.Points(dustGeo, dustMat);
  dust.frustumCulled = false;
  dust.renderOrder = 9;
  group.add(dust);

  // Layer 3: Low drifting ground spindrift mist wisps — 100% GPU instanced shader
  const wispCount = 110;
  const basePlane = new THREE.PlaneGeometry(1, 1);
  basePlane.rotateX(-Math.PI * 0.5);
  const wispGeo = new THREE.InstancedBufferGeometry();
  wispGeo.index = basePlane.index;
  wispGeo.attributes.position = basePlane.attributes.position;
  wispGeo.attributes.uv = basePlane.attributes.uv;
  wispGeo.instanceCount = wispCount;

  const wispAnchor = new Float32Array(wispCount * 3);
  const wispParams = new Float32Array(wispCount * 3); // x: scale, y: speed, z: phase
  for (let i = 0; i < wispCount; i++) {
    const x = (rng() - 0.5) * 92;
    const z = (rng() - 0.5) * 92;
    const y = getTerrainHeight(x, z) + 0.55;
    wispAnchor[i * 3] = x;
    wispAnchor[i * 3 + 1] = y;
    wispAnchor[i * 3 + 2] = z;
    wispParams[i * 3] = lerp(6.5, 14.5, rng());
    wispParams[i * 3 + 1] = lerp(0.9, 2.35, rng());
    wispParams[i * 3 + 2] = rng() * Math.PI * 2;
  }
  wispGeo.setAttribute('aAnchor', new THREE.InstancedBufferAttribute(wispAnchor, 3));
  wispGeo.setAttribute('aParams', new THREE.InstancedBufferAttribute(wispParams, 3));

  const wispMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uMap: { value: textures.wispSprite },
      uTime: shared.uTime,
      uWindStrength: shared.uWindStrength,
      uWindDir: shared.uWindDir,
      uColor: { value: new THREE.Color('#dce7f3') },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aAnchor;
      attribute vec3 aParams;
      uniform float uTime;
      uniform float uWindStrength;
      uniform vec2 uWindDir;
      varying vec2 vUv;
      varying float vFade;

      void main() {
        vUv = uv;
        float size = aParams.x;
        float spd = aParams.y;
        float phase = aParams.z;

        // Drift smoothly across the valley in wind direction & wrap [-46, 46]
        float travel = spd * uTime * (0.75 + uWindStrength * 0.45);
        vec2 xz = aAnchor.xz + uWindDir * travel;
        xz = mod(xz + 46.0, 92.0) - 46.0;

        // Gentle vertical billow + subtle rotation around Y
        float ang = sin(uTime * 0.22 + phase) * 0.35;
        float c = cos(ang);
        float s = sin(ang);
        vec3 local = vec3(position.x * size * 1.48, 0.0, position.z * size * 0.62);
        vec3 rot = vec3(local.x * c - local.z * s, 0.0, local.x * s + local.z * c);

        vec3 wp = vec3(xz.x, aAnchor.y + sin(uTime * 0.42 + phase) * 0.22, xz.y) + rot;
        vec4 mv = modelViewMatrix * vec4(wp, 1.0);
        float edgeFade = 1.0 - smoothstep(32.0, 46.0, max(abs(xz.x), abs(xz.y)));
        float nearFade = smoothstep(2.5, 8.0, -mv.z);
        vFade = 0.16 * edgeFade * nearFade * (0.7 + 0.3 * sin(uTime * 0.8 + phase));
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uMap;
      uniform vec3 uColor;
      varying vec2 vUv;
      varying float vFade;
      void main() {
        vec4 t = texture2D(uMap, vUv);
        if (t.a * vFade < 0.008) discard;
        gl_FragColor = vec4(uColor * t.rgb, t.a * vFade);
      }
    `,
  });
  const wispMesh = new THREE.Mesh(wispGeo, wispMat);
  wispMesh.frustumCulled = false;
  wispMesh.renderOrder = 5;
  group.add(wispMesh);

  // Layer 4: NEW Physics — Canopy snow-shedding powder bursts triggered by gust fronts
  const shedCount = 720;
  const shedOrigin = new Float32Array(shedCount * 3);
  const shedSeed = new Float32Array(shedCount * 3); // x: cycleOffset, y: cycleDur, z: spreadSeed
  const nearTrees = trunkPositions.filter((t) => Math.hypot(t.x, t.z) < 58 && t.species !== 'snag');
  const pool = nearTrees.length > 0 ? nearTrees : [{ x: -6, z: -12, radius: 1.5, species: 'spruce' }];

  for (let i = 0; i < shedCount; i++) {
    // Cluster 18 flakes per tree bough burst so sheds look like real clumps breaking loose
    const clusterIdx = Math.floor(i / 18);
    const t = pool[(clusterIdx * 7) % pool.length];
    const clusterSeed = clusterIdx * 1.6180339;
    const boughAng = (clusterSeed * 6.2831) % (Math.PI * 2);
    const boughR = lerp(0.9, 2.4, ((clusterSeed * 3.17) % 1 + 1) % 1);
    const baseH = getTerrainHeight(t.x, t.z);
    const boughH = lerp(4.8, 12.6, ((clusterSeed * 5.23) % 1 + 1) % 1);

    shedOrigin[i * 3] = t.x + Math.cos(boughAng) * boughR + (rng() - 0.5) * 0.65;
    shedOrigin[i * 3 + 1] = baseH + boughH + (rng() - 0.5) * 0.45;
    shedOrigin[i * 3 + 2] = t.z + Math.sin(boughAng) * boughR + (rng() - 0.5) * 0.65;

    shedSeed[i * 3] = (clusterSeed * 4.31) % 1;
    shedSeed[i * 3 + 1] = lerp(6.5, 11.5, ((clusterSeed * 2.71) % 1 + 1) % 1);
    shedSeed[i * 3 + 2] = rng();
  }

  const shedGeo = new THREE.BufferGeometry();
  shedGeo.setAttribute('position', new THREE.BufferAttribute(shedOrigin, 3));
  shedGeo.setAttribute('aSeed', new THREE.BufferAttribute(shedSeed, 3));

  const shedMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uMap: { value: textures.snowflakeSprite },
      uTime: shared.uTime,
      uWindStrength: shared.uWindStrength,
      uWindDir: shared.uWindDir,
      uSunDir: shared.uSunDir,
      uCamPos: shared.uCamPos,
    },
    vertexShader: /* glsl */ `
      attribute vec3 aSeed;
      uniform float uTime;
      uniform float uWindStrength;
      uniform vec2 uWindDir;
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      varying float vAlpha;
      varying vec3 vTint;

      void main() {
        float period = aSeed.y;
        float tNorm = fract(uTime / period + aSeed.x);
        // Only fall actively during the first 48% of the burst window, wait quietly between gusts
        float age = tNorm * period;
        float isActive = step(tNorm, 0.48);
        float dropTime = clamp(age, 0.0, period * 0.48);

        // Realistic gravity + aerodynamic drag terminal velocity curve
        float fallDist = (1.0 - exp(-dropTime * 1.15)) * 2.8 + dropTime * 1.95;
        float swirlAng = dropTime * (1.8 + aSeed.z * 2.4) + aSeed.z * 6.28;
        float spread = dropTime * (0.28 + aSeed.z * 0.36);

        vec3 p = position;
        p.y -= fallDist * (0.8 + aSeed.z * 0.35);
        p.x += uWindDir.x * dropTime * (0.75 + uWindStrength * 0.85) + cos(swirlAng) * spread;
        p.z += uWindDir.y * dropTime * (0.75 + uWindStrength * 0.85) + sin(swirlAng) * spread;

        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        float dist = max(1.0, -mv.z);
        gl_PointSize = clamp((24.0 + aSeed.z * 14.0) / dist * 3.8, 0.0, 22.0) * isActive;

        float lifeFade = smoothstep(0.0, 0.05, tNorm) * (1.0 - smoothstep(0.28, 0.48, tNorm));
        float distFade = smoothstep(1.2, 3.5, dist) * (1.0 - smoothstep(28.0, 56.0, dist));
        vec3 vRayRaw = p - uCamPos;
        vec3 viewRay = vRayRaw / max(length(vRayRaw), 1e-4);
        vec3 sDir = uSunDir / max(length(uSunDir), 1e-4);
        float sunRim = pow(max(1e-4, dot(viewRay, sDir)), 3.0);
        vTint = mix(vec3(0.90, 0.94, 0.99), vec3(1.0, 0.9, 0.72), sunRim * 0.8);
        vAlpha = lifeFade * distFade * isActive * 0.56;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uMap;
      varying float vAlpha;
      varying vec3 vTint;
      void main() {
        if (vAlpha < 0.02) discard;
        vec4 tex = texture2D(uMap, gl_PointCoord);
        if (tex.a < 0.05) discard;
        gl_FragColor = vec4(vTint * tex.rgb, tex.a * vAlpha);
      }
    `,
  });
  const shedMesh = new THREE.Points(shedGeo, shedMat);
  shedMesh.frustumCulled = false;
  shedMesh.renderOrder = 7;
  group.add(shedMesh);

  return {
    group,
    update: (_time: number, _cameraPos: THREE.Vector3) => {
      // Everything updates on GPU via shared uniforms!
    },
    dispose: () => {
      basePlane.dispose();
      flakeGeo.dispose();
      flakeMat.dispose();
      dustGeo.dispose();
      dustMat.dispose();
      wispGeo.dispose();
      wispMat.dispose();
      shedGeo.dispose();
      shedMat.dispose();
    },
  };
}

interface LanternPendulum {
  pivot: THREE.Group;
  x: number;
  z: number;
  angleX: number;
  angleZ: number;
  velX: number;
  velZ: number;
  phase: number;
  sprite: THREE.Sprite;
  baseScale: number;
  light?: THREE.PointLight;
  baseInt?: number;
}

/**
 * Tiny scattered warm amber lanterns along the forest edge (~32m–106m) —
 * strictly excluded from the frozen creek channel and tree trunks, hung on
 * damped wind-driven pendulum pivots so gust fronts physically swing them.
 */
function buildDistantEdgeLanterns(
  textures: ProceduralTextureSet,
  trunkPositions: TreeAnchor[],
  shared: SharedWindUniforms,
): {
  group: THREE.Group;
  update: (time: number, dt: number) => void;
  dispose: () => void;
} {
  const group = new THREE.Group();
  const rng = createRng(88421);
  const disposables: Array<{ dispose: () => void }> = [];

  const postMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#3b3028'),
    roughness: 0.92,
    metalness: 0.04,
    map: textures.oakBarkMap,
    normalMap: textures.oakBarkNormal,
    normalScale: new THREE.Vector2(0.9, 0.9),
  });
  const ironMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#22262b'),
    roughness: 0.46,
    metalness: 0.78,
  });
  const capSnowMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#e8eff7'),
    roughness: 0.78,
  });
  const glassMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color('#ffc46e'),
    fog: false,
  });
  const haloMat = new THREE.SpriteMaterial({
    map: textures.haloSprite,
    color: new THREE.Color('#ffa842'),
    transparent: true,
    opacity: 0.74,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    fog: false,
  });

  disposables.push(postMat, ironMat, capSnowMat, glassMat, haloMat);

  const postGeo = new THREE.CylinderGeometry(0.058, 0.086, 2.55, 7);
  const armGeo = new THREE.BoxGeometry(0.58, 0.056, 0.056);
  const braceGeo = new THREE.BoxGeometry(0.36, 0.04, 0.04);
  const chainGeo = new THREE.CylinderGeometry(0.012, 0.012, 0.14, 5);
  const bodyGeo = new THREE.CylinderGeometry(0.115, 0.095, 0.28, 6);
  const capGeo = new THREE.ConeGeometry(0.185, 0.13, 6);
  const baseGeo = new THREE.CylinderGeometry(0.11, 0.09, 0.05, 6);
  const snowGeo = new THREE.SphereGeometry(0.15, 7, 5);
  snowGeo.scale(1.12, 0.42, 1.12);
  disposables.push(postGeo, armGeo, braceGeo, chainGeo, bodyGeo, capGeo, baseGeo, snowGeo);

  const targetCount = 34;
  const pendulums: LanternPendulum[] = [];
  const placed: Array<{ x: number; z: number }> = [];

  let attempts = 0;
  while (pendulums.length < targetCount && attempts < 600) {
    attempts++;
    const idx = pendulums.length;
    const arcCenter = -Math.PI * 0.56;
    const ang =
      idx < 16
        ? arcCenter + (rng() - 0.5) * 1.9
        : (idx / targetCount) * Math.PI * 2 + (rng() - 0.5) * 0.22;
    const dist = idx < 16 ? lerp(32, 82, rng()) : lerp(58, 106, rng());
    const x = Math.cos(ang) * dist;
    const z = Math.sin(ang) * dist;

    // STRICT FIX: Never place a lantern on or overhanging the frozen creek ice!
    if (Math.abs(z) < 105 && getCreekDistance(x, z) < 4.2) continue;

    // Keep clear of tree trunks and other lantern posts
    let blocked = false;
    for (let i = 0; i < trunkPositions.length; i++) {
      const tr = trunkPositions[i];
      if (Math.hypot(x - tr.x, z - tr.z) < Math.max(1.8, tr.radius + 0.85)) {
        blocked = true;
        break;
      }
    }
    if (blocked) continue;
    for (let i = 0; i < placed.length; i++) {
      if (Math.hypot(x - placed[i].x, z - placed[i].z) < 9.5) {
        blocked = true;
        break;
      }
    }
    if (blocked) continue;
    placed.push({ x, z });

    const y = getTerrainHeight(x, z) - 0.14; // firmly planted in deep snow
    const postGroup = new THREE.Group();
    postGroup.position.set(x, y, z);
    postGroup.rotation.y = ang + Math.PI * 0.5 + (rng() - 0.5) * 0.45;

    const post = new THREE.Mesh(postGeo, postMat);
    post.position.y = 1.2;
    postGroup.add(post);

    const arm = new THREE.Mesh(armGeo, postMat);
    arm.position.set(0.26, 2.28, 0);
    postGroup.add(arm);

    const brace = new THREE.Mesh(braceGeo, postMat);
    brace.position.set(0.14, 2.13, 0);
    brace.rotation.z = Math.PI * 0.25;
    postGroup.add(brace);

    // Damped pendulum pivot anchored right beneath the wooden cross-arm tip
    const pivot = new THREE.Group();
    pivot.position.set(0.49, 2.25, 0);
    postGroup.add(pivot);

    const chain = new THREE.Mesh(chainGeo, ironMat);
    chain.position.y = -0.07;
    pivot.add(chain);

    const cap = new THREE.Mesh(capGeo, ironMat);
    cap.position.y = -0.17;
    pivot.add(cap);

    const snow = new THREE.Mesh(snowGeo, capSnowMat);
    snow.position.y = -0.11;
    pivot.add(snow);

    const glass = new THREE.Mesh(bodyGeo, glassMat);
    glass.position.y = -0.35;
    pivot.add(glass);

    const lanternBase = new THREE.Mesh(baseGeo, ironMat);
    lanternBase.position.y = -0.5;
    pivot.add(lanternBase);

    const halo = new THREE.Sprite(haloMat);
    const hScale = lerp(2.2, 4.1, rng());
    halo.position.y = -0.35;
    halo.scale.setScalar(hScale);
    pivot.add(halo);

    let light: THREE.PointLight | undefined;
    if (idx < 6) {
      light = new THREE.PointLight('#ff9e38', 13, 21, 1.6);
      light.position.y = -0.35;
      pivot.add(light);
    }

    pendulums.push({
      pivot,
      x,
      z,
      angleX: (rng() - 0.5) * 0.08,
      angleZ: (rng() - 0.5) * 0.08,
      velX: 0,
      velZ: 0,
      phase: rng() * Math.PI * 2,
      sprite: halo,
      baseScale: hScale,
      light,
      baseInt: light ? 13 : undefined,
    });

    group.add(postGroup);
  }

  return {
    group,
    update: (time: number, dt: number) => {
      const safeDt = Math.min(dt, 0.05);
      const baseStrength = shared.uWindStrength.value;
      const windX = shared.uWindDir.value.x;
      const windZ = shared.uWindDir.value.y;
      // Spring-damper constants for heavy iron lantern on short chain
      const stiffness = 19.0;
      const damping = 2.6;

      for (let i = 0; i < pendulums.length; i++) {
        const p = pendulums[i];
        const gust = sampleWindGust(p.x, p.z, time, baseStrength);
        const micro = Math.sin(time * 2.9 + p.phase) * 0.06;

        // Apply local wind gust torque projected onto pendulum axes (clamped gently)
        const targetTorqueZ = (-windX * gust * 2.8 + micro * 1.4);
        const targetTorqueX = (windZ * gust * 2.8 + Math.cos(time * 2.3 + p.phase) * 0.08);

        if (safeDt > 0.0001) {
          const accX = -stiffness * p.angleX - damping * p.velX + targetTorqueX;
          const accZ = -stiffness * p.angleZ - damping * p.velZ + targetTorqueZ;
          p.velX += accX * safeDt;
          p.velZ += accZ * safeDt;
          p.angleX = Math.max(-0.32, Math.min(0.32, p.angleX + p.velX * safeDt));
          p.angleZ = Math.max(-0.32, Math.min(0.32, p.angleZ + p.velZ * safeDt));
        }

        p.pivot.rotation.x = p.angleX;
        p.pivot.rotation.z = p.angleZ;

        // Natural candle flame flicker intensified slightly by strong gusts
        const gustFlick = 1.0 + Math.max(0, gust - 0.8) * 0.09;
        const flick =
          0.9 +
          0.1 *
            Math.sin(time * 3.8 + p.phase) *
            Math.cos(time * 6.3 + p.phase * 0.7) *
            gustFlick;
        p.sprite.scale.setScalar(p.baseScale * flick);
        if (p.light && p.baseInt !== undefined) {
          p.light.intensity = p.baseInt * (0.86 + 0.14 * flick);
        }
      }
    },
    dispose: () => {
      for (const d of disposables) d.dispose();
    },
  };
}

export function createAtmosphereSystem(
  textures: ProceduralTextureSet,
  shared: SharedWindUniforms,
  trunkPositions: TreeAnchor[],
): AtmosphereSystem {
  const group = new THREE.Group();
  const sky = buildSkyDome();
  const shafts = buildVolumetricSunShafts();
  const snow = buildSnowParticles(textures, shared, trunkPositions);
  const lanterns = buildDistantEdgeLanterns(textures, trunkPositions, shared);

  group.add(sky.mesh, shafts.group, snow.group, lanterns.group);

  return {
    group,
    update: (time: number, dt: number, cameraPos: THREE.Vector3) => {
      sky.mesh.position.copy(cameraPos);
      shafts.material.uniforms.uTime.value = time;
      snow.update(time, cameraPos);
      lanterns.update(time, dt);
    },
    dispose: () => {
      sky.dispose();
      shafts.dispose();
      snow.dispose();
      lanterns.dispose();
    },
  };
}
