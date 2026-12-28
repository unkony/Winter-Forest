import * as THREE from 'three';
import { SUN_DIRECTION } from './math';
import type { ProceduralTextureSet } from './textures';

export interface SharedWindUniforms {
  uTime: { value: number };
  uWindStrength: { value: number };
  uWindDir: { value: THREE.Vector2 };
  uSunDir: { value: THREE.Vector3 };
  uCamPos: { value: THREE.Vector3 };
  uCamVel: { value: THREE.Vector3 };
}

export function createSharedWindUniforms(): SharedWindUniforms {
  return {
    uTime: { value: 0 },
    uWindStrength: { value: 1.0 },
    uWindDir: { value: new THREE.Vector2(-0.84, -0.54).normalize() },
    uSunDir: { value: SUN_DIRECTION.clone() },
    uCamPos: { value: new THREE.Vector3() },
    uCamVel: { value: new THREE.Vector3() },
  };
}

/**
 * Evaluates the exact same travelling 2D wind gust front on CPU (for lantern
 * pendulum physics & snow-shedding bursts) as the GLSL vertex shaders do on GPU!
 */
export function sampleWindGust(x: number, z: number, time: number, baseStrength: number): number {
  const proj = x * -0.84 + z * -0.54;
  const front1 = Math.sin(proj * 0.085 - time * 1.45) * 0.55 + 0.45;
  const front2 = Math.sin(proj * 0.21 - time * 2.65 + (x * 0.14 - z * 0.19)) * 0.35;
  const flutter = Math.sin(time * 4.1 + x * 0.7 + z * 0.5) * 0.15;
  return baseStrength * (0.45 + front1 * 0.85 + front2 + flutter);
}

/**
 * Fast texture-backed world snow accumulation shader (replaces expensive
 * per-pixel FBM loops with 1 cached noise texture fetch for high FPS!).
 */
export function applyWorldSnow(
  material: THREE.MeshStandardMaterial,
  shared: SharedWindUniforms,
  noiseTex: THREE.Texture,
  options: {
    cacheKey: string;
    snowThreshold?: number;
    snowSoftness?: number;
    snowAmount?: number;
    sparkle?: number;
    windAmp?: number;
    windHeightScale?: number;
  },
): void {
  const {
    cacheKey,
    snowThreshold = 0.36,
    snowSoftness = 0.28,
    snowAmount = 0.96,
    sparkle = 0.35,
    windAmp = 0.0,
    windHeightScale = 0.08,
  } = options;

  material.customProgramCacheKey = () => `wf_snow2_${cacheKey}`;

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = shared.uTime;
    shader.uniforms.uWindStrength = shared.uWindStrength;
    shader.uniforms.uWindDir = shared.uWindDir;
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uNoiseTex = { value: noiseTex };
    shader.uniforms.uSnowThreshold = { value: snowThreshold };
    shader.uniforms.uSnowSoftness = { value: snowSoftness };
    shader.uniforms.uSnowAmount = { value: snowAmount };
    shader.uniforms.uSparkle = { value: sparkle };
    shader.uniforms.uWindAmp = { value: windAmp };
    shader.uniforms.uWindHeightScale = { value: windHeightScale };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform float uWindStrength;
        uniform vec2 uWindDir;
        uniform float uWindAmp;
        uniform float uWindHeightScale;
        varying vec3 vWfWorldPos;
        varying vec3 vWfWorldNormal;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vec3 wfOrigin = vec3(0.0);
        #ifdef USE_INSTANCING
          wfOrigin = instanceMatrix[3].xyz;
        #endif
        if (uWindAmp > 0.0001) {
          float wfH = clamp(position.y * uWindHeightScale, 0.0, 1.45);
          float proj = dot(wfOrigin.xz + transformed.xz * 0.18, uWindDir);
          float gust = sin(proj * 0.085 - uTime * 1.45) * 0.58 + sin(proj * 0.21 - uTime * 2.65 + wfOrigin.x * 0.13) * 0.32;
          float flutter = sin(uTime * 4.4 + wfOrigin.x * 0.8 + position.y * 0.5) * 0.14;
          float sway = (0.3 + gust + flutter) * uWindAmp * uWindStrength * wfH * wfH;
          transformed.x += sway * uWindDir.x;
          transformed.z += sway * uWindDir.y;
        }`,
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vec4 wfWp = vec4(transformed, 1.0);
        vec3 wfWn = objectNormal;
        #ifdef USE_INSTANCING
          wfWp = instanceMatrix * wfWp;
          wfWn = mat3(instanceMatrix) * wfWn;
        #endif
        wfWp = modelMatrix * wfWp;
        vWfWorldPos = wfWp.xyz;
        vWfWorldNormal = normalize(mat3(modelMatrix) * wfWn);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform sampler2D uNoiseTex;
        uniform float uSnowThreshold;
        uniform float uSnowSoftness;
        uniform float uSnowAmount;
        uniform float uSparkle;
        varying vec3 vWfWorldPos;
        varying vec3 vWfWorldNormal;`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        vec4 wfN = texture2D(uNoiseTex, vWfWorldPos.xz * 0.12 + vec2(vWfWorldPos.y * 0.07, -vWfWorldPos.y * 0.05));
        float wfNoise = wfN.g * 0.65 + wfN.b * 0.35;
        float wfSnowMask = smoothstep(
          uSnowThreshold,
          uSnowThreshold + uSnowSoftness,
          vWfWorldNormal.y + (wfNoise - 0.5) * 0.36
        ) * uSnowAmount;
        vec3 wfSnowTint = mix(vec3(0.56, 0.67, 0.80), vec3(0.80, 0.83, 0.87), wfN.r);
        diffuseColor.rgb = mix(diffuseColor.rgb, wfSnowTint, wfSnowMask);
        roughnessFactor = mix(roughnessFactor, 0.82 - wfN.b * 0.18, wfSnowMask);`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        // Soften underlying rock/bark ridges beneath creamy snow blankets (NaN-safe)
        vec3 wfMixN = mix(normal, nonPerturbedNormal, wfSnowMask * 0.8);
        float wfMixLen = length(wfMixN);
        if (wfMixLen > 1e-4) normal = wfMixN / wfMixLen;`,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        if (uSparkle > 0.01 && wfSnowMask > 0.38) {
          float camD = length(cameraPosition - vWfWorldPos);
          if (camD < 48.0 && camD > 0.05) {
            vec3 wfVd = (cameraPosition - vWfWorldPos) / camD;
            vec3 wfHalfRaw = wfVd + uSunDir;
            float wfHLen = max(length(wfHalfRaw), 1e-4);
            vec3 wfH = wfHalfRaw / wfHLen;
            float wfNL = max(length(vWfWorldNormal), 1e-4);
            float wfGlint = texture2D(uNoiseTex, vWfWorldPos.xz * 2.7 + vWfWorldPos.y * 1.9).a;
            float wfSpec = pow(max(1e-4, dot(vWfWorldNormal / wfNL, wfH)), 38.0);
            float wfFade = 1.0 - smoothstep(10.0, 48.0, camD);
            float wfFlake = step(0.955, wfGlint) * wfSpec * 1.45 * wfFade * uSparkle * wfSnowMask;
            totalEmissiveRadiance += vec3(1.0, 0.9, 0.72) * clamp(wfFlake, 0.0, 2.0);
          }
        }`,
      );
  };
}

/**
 * Interactive wind + camera-wake physics shader for grass, ferns, and reeds:
 * travelling gusts ripple across meadows AND flying low physically parts
 * foliage outward away from the camera!
 */
export function applyFoliageWind(
  material: THREE.MeshStandardMaterial,
  shared: SharedWindUniforms,
  options: {
    cacheKey: string;
    windAmp: number;
    heightScale: number;
    translucency?: number;
    frostTip?: number;
    interactiveWake?: boolean;
  },
): void {
  const {
    cacheKey,
    windAmp,
    heightScale,
    translucency = 0.48,
    frostTip = 0.28,
    interactiveWake = false,
  } = options;

  material.customProgramCacheKey = () => `wf_fol2_${cacheKey}`;

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = shared.uTime;
    shader.uniforms.uWindStrength = shared.uWindStrength;
    shader.uniforms.uWindDir = shared.uWindDir;
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uCamPos = shared.uCamPos;
    shader.uniforms.uWindAmp = { value: windAmp };
    shader.uniforms.uHeightScale = { value: heightScale };
    shader.uniforms.uTranslucency = { value: translucency };
    shader.uniforms.uFrostTip = { value: frostTip };
    shader.uniforms.uWake = { value: interactiveWake ? 1.0 : 0.0 };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uTime;
        uniform float uWindStrength;
        uniform vec2 uWindDir;
        uniform vec3 uCamPos;
        uniform float uWindAmp;
        uniform float uHeightScale;
        uniform float uWake;
        varying vec3 vFolWorldPos;
        varying float vFolHeight;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vec3 folOrigin = vec3(0.0);
        #ifdef USE_INSTANCING
          folOrigin = instanceMatrix[3].xyz;
        #endif
        float fh = clamp(position.y * uHeightScale, 0.0, 1.3);
        vFolHeight = fh;
        float proj = dot(folOrigin.xz, uWindDir);
        float wave = sin(proj * 0.14 - uTime * 2.15) * 0.62 + sin(proj * 0.31 - uTime * 3.8 + position.x * 2.4) * 0.38;
        float bend = (0.28 + wave) * uWindAmp * uWindStrength * fh * fh;
        transformed.x += bend * uWindDir.x;
        transformed.z += bend * uWindDir.y;
        transformed.y -= abs(bend) * 0.16;

        // Physical camera-wake parting when flying low through grass/ferns/reeds
        if (uWake > 0.5) {
          vec4 wInst = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            wInst = instanceMatrix * wInst;
          #endif
          vec3 dCam = wInst.xyz - uCamPos;
          float hDist = length(dCam.xz);
          float vDist = abs(dCam.y);
          float push = (1.0 - smoothstep(0.15, 2.8, hDist)) * (1.0 - smoothstep(0.8, 3.0, vDist));
          if (push > 0.001 && hDist > 0.01) {
            vec2 outDir = normalize(dCam.xz);
            transformed.x += outDir.x * push * 0.55 * fh;
            transformed.z += outDir.y * push * 0.55 * fh;
            transformed.y -= push * 0.32 * fh;
          }
        }`,
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vec4 folWp = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          folWp = instanceMatrix * folWp;
        #endif
        folWp = modelMatrix * folWp;
        vFolWorldPos = folWp.xyz;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform float uTranslucency;
        uniform float uFrostTip;
        varying vec3 vFolWorldPos;
        varying float vFolHeight;`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float baseAO = mix(0.40, 1.08, smoothstep(0.0, 0.65, vFolHeight));
        diffuseColor.rgb *= baseAO;
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.80, 0.86, 0.93), smoothstep(0.75, 1.04, vFolHeight) * uFrostTip);`,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        vec3 fDiff = cameraPosition - vFolWorldPos;
        vec3 fvd = fDiff / max(length(fDiff), 1e-4);
        float back = pow(clamp(dot(-fvd, uSunDir), 1e-4, 1.0), 3.4);
        float distF = 1.0 - smoothstep(22.0, 72.0, length(fDiff));
        totalEmissiveRadiance += diffuseColor.rgb * vec3(0.78, 0.92, 0.52) * clamp(back * uTranslucency * 0.58 * smoothstep(0.22, 0.95, vFolHeight) * distF, 0.0, 1.5);`,
      );
  };
}

/**
 * High-speed texture-backed terrain snow shader (eliminates expensive per-pixel
 * FBM loops while boosting detail crispness & keeping rich blue shadow depth).
 */
export function createTerrainMaterial(
  textures: ProceduralTextureSet,
  shared: SharedWindUniforms,
): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.82,
    metalness: 0.0,
    normalMap: textures.snowNormal,
    normalScale: new THREE.Vector2(0.65, 0.65),
    roughnessMap: textures.snowRough,
    vertexColors: true,
    envMapIntensity: 0.76,
  });

  textures.snowNormal.repeat.set(42, 42);
  textures.snowRough.repeat.set(42, 42);

  mat.customProgramCacheKey = () => 'wf_terrain_snow_v2';

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSunDir = shared.uSunDir;
    shader.uniforms.uNoiseTex = { value: textures.worldNoiseTex };
    shader.uniforms.uSoilMap = { value: textures.soilLitterMap };
    shader.uniforms.uRockMap = { value: textures.rockMap };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec2 aGroundData;
        varying vec3 vTerrWorldPos;
        varying vec3 vTerrWorldNormal;
        varying vec2 vGroundData;`,
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vTerrWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        vTerrWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        vGroundData = aGroundData;`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform sampler2D uNoiseTex;
        uniform sampler2D uSoilMap;
        uniform sampler2D uRockMap;
        varying vec3 vTerrWorldPos;
        varying vec3 vTerrWorldNormal;
        varying vec2 vGroundData;`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        vec2 wpXZ = vTerrWorldPos.xz;
        vec4 nMacro = texture2D(uNoiseTex, wpXZ * 0.017);
        vec4 nDetail = texture2D(uNoiseTex, wpXZ * 0.088 + vec2(nMacro.r * 0.25, -nMacro.g * 0.18));
        float tDrift = nMacro.g * 0.52 + nDetail.g * 0.48;
        float tFine = nDetail.b;

        vec3 snowPowder = vec3(0.60, 0.70, 0.82);
        vec3 snowCrest = vec3(0.81, 0.84, 0.88);
        vec3 snowColor = mix(snowPowder, snowCrest, smoothstep(0.28, 0.78, tDrift));
        snowColor = mix(snowColor, vec3(0.46, 0.59, 0.76), smoothstep(0.0, 0.75, vGroundData.x) * 0.58);

        vec3 soilSample = texture2D(uSoilMap, wpXZ * 0.36).rgb;
        float soilBreak = smoothstep(0.42, 0.90, vGroundData.y + (tDrift - 0.5) * 0.46);
        float slopeMask = smoothstep(0.76, 0.46, vTerrWorldNormal.y + (tFine - 0.5) * 0.18);
        vec3 rockSample = texture2D(uRockMap, wpXZ * 0.24 + vTerrWorldPos.y * 0.18).rgb;

        vec3 finalAlb = mix(snowColor, soilSample * 1.15, soilBreak * 0.78);
        finalAlb = mix(finalAlb, rockSample * 0.94, slopeMask * 0.85);

        float contactAO = 1.0 - vGroundData.x * 0.44;
        diffuseColor.rgb = finalAlb * contactAO;

        float snowRoughVal = mix(0.88, 0.48, smoothstep(0.54, 0.88, tDrift));
        roughnessFactor = mix(snowRoughVal, 0.95, max(soilBreak * 0.78, slopeMask * 0.8));`,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        float distCam = length(cameraPosition - vTerrWorldPos);
        if (distCam < 56.0 && distCam > 0.05) {
          float snowVis = (1.0 - smoothstep(0.35, 0.8, vGroundData.y)) * (1.0 - smoothstep(0.74, 0.48, vTerrWorldNormal.y));
          vec3 vDir = (cameraPosition - vTerrWorldPos) / distCam;
          vec3 nDir = vTerrWorldNormal / max(length(vTerrWorldNormal), 1e-4);
          vec3 hRaw = vDir + uSunDir;
          vec3 hDir = hRaw / max(length(hRaw), 1e-4);
          float spec = pow(max(1e-4, dot(nDir, hDir)), 34.0);
          float c1 = texture2D(uNoiseTex, wpXZ * 2.2).a;
          float c2 = texture2D(uNoiseTex, wpXZ * 5.3 + vec2(0.37, 0.61)).a;
          float glint = (step(0.96, c1) * 1.4 + step(0.972, c2) * 1.1) * spec;
          float dFade = 1.0 - smoothstep(8.0, 56.0, distCam);
          totalEmissiveRadiance += vec3(1.0, 0.9, 0.72) * clamp(glint * snowVis * dFade * 0.95, 0.0, 2.0);
        }`,
      );
  };

  return mat;
}

/**
 * Glossy translucent-feeling frozen creek ice with depth-based snow-bank
 * feathering so zero jagged flat plane edges ever slice across snowdrifts!
 */
export function createIceMaterial(
  textures: ProceduralTextureSet,
): THREE.MeshStandardMaterial {
  textures.iceMap.repeat.set(1, 1);
  textures.iceNormal.repeat.set(1, 1);
  textures.iceRough.repeat.set(1, 1);

  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#aac8e0'),
    map: textures.iceMap,
    normalMap: textures.iceNormal,
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughnessMap: textures.iceRough,
    roughness: 1.0,
    metalness: 0.08,
    envMapIntensity: 1.55,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });

  mat.customProgramCacheKey = () => 'wf_creek_ice_v2';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uNoiseTex = { value: textures.worldNoiseTex };
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aIceDepth;
        varying vec2 vIceUv;
        varying vec3 vIceWorldPos;
        varying float vIceDepth;`,
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vIceUv = uv;
        vIceDepth = aIceDepth;
        vIceWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uNoiseTex;
        varying vec2 vIceUv;
        varying vec3 vIceWorldPos;
        varying float vIceDepth;`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        // Smooth frosted snow edge hugging real carved channel depth (zero harsh clipping!)
        float eNoise = texture2D(uNoiseTex, vIceWorldPos.xz * 0.14).g;
        float bankBlend = 1.0 - smoothstep(0.02, 0.42, vIceDepth + (eNoise - 0.5) * 0.22);
        diffuseColor.rgb = mix(diffuseColor.rgb * 0.68, vec3(0.68, 0.76, 0.85), bankBlend * 0.94);
        roughnessFactor = mix(roughnessFactor * 0.55 + 0.05, 0.9, bankBlend);`,
      );
  };

  return mat;
}
