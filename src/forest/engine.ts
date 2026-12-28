import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { buildForestEnvironment, createAtmosphereSystem } from './atmosphere';
import { createFreeFlyController, type CameraCollider } from './controls';
import { detectSoftwareWebGL, PALETTE, SUN_DIRECTION } from './math';
import { createIceMaterial, createSharedWindUniforms, createTerrainMaterial } from './shaders';
import {
  buildCreekIceGeometry,
  buildTerrainGeometry,
  getTerrainHeight,
  GroundOcclusionField,
} from './terrain';
import { createProceduralTextures } from './textures';
import { buildForestTrees } from './trees';
import { buildUndergrowth } from './undergrowth';

declare global {
  interface Window {
    __winterForest?: {
      setCamera: (pos: [number, number, number], target: [number, number, number]) => void;
      pause: () => void;
      resume: () => void;
      getStats: () => {
        calls: number;
        triangles: number;
        geometries: number;
        textures: number;
        isSoftwareGl: boolean;
      };
    };
  }
}

const VignetteDitherShader = {
  uniforms: {
    tDiffuse: { value: null },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    varying vec2 vUv;
    float hashD(vec2 p) {
      return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
    }
    void main() {
      vec4 c = texture2D(tDiffuse, vUv);
      vec3 rgb = c.rgb;
      if (!(rgb.r >= 0.0 && rgb.r < 100.0)) rgb.r = 0.0;
      if (!(rgb.g >= 0.0 && rgb.g < 100.0)) rgb.g = 0.0;
      if (!(rgb.b >= 0.0 && rgb.b < 100.0)) rgb.b = 0.0;
      vec2 d = vUv - 0.5;
      float vig = 1.0 - dot(d, d) * 0.42;
      rgb *= clamp(vig, 0.72, 1.0);
      // Tiny micro-dither kills 8-bit sky mist gradient banding cleanly
      float n = (hashD(gl_FragCoord.xy) - 0.5) * (1.2 / 255.0);
      rgb = clamp(rgb + n, 0.0, 1.0);
      gl_FragColor = vec4(rgb, 1.0);
    }
  `,
};

export interface WinterForestHandle {
  dispose: () => void;
}

export function mountWinterForest(container: HTMLElement): WinterForestHandle {
  const isSoftwareGl = detectSoftwareWebGL();
  const width = container.clientWidth || window.innerWidth;
  const height = container.clientHeight || window.innerHeight;

  const renderer = new THREE.WebGLRenderer({
    antialias: !isSoftwareGl,
    alpha: false,
    powerPreference: 'high-performance',
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.02;
  const pixelRatio = isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 1.5);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(width, height);
  renderer.shadowMap.enabled = !isSoftwareGl;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = PALETTE.fogColor.clone();
  // Horizon-matched cool frosty mist with realistic atmospheric density
  scene.fog = new THREE.FogExp2(PALETTE.fogColor.getHex(), 0.0108);

  // Near plane raised to 0.28 to eliminate dark jagged ground/geometry clipping
  const camera = new THREE.PerspectiveCamera(56, width / height, 0.28, 520);

  // Matched sky/ground IBL environment reflection (zero flat plastic highlights)
  const envTex = buildForestEnvironment(renderer);
  scene.environment = envTex;

  // Warm / cool late-afternoon golden-hour lighting rig
  const sunLight = new THREE.DirectionalLight(PALETTE.sunColor, 3.05);
  sunLight.position.copy(SUN_DIRECTION).multiplyScalar(95);
  sunLight.castShadow = !isSoftwareGl;
  const shadowSize = 2048;
  const shadowHalf = 46;
  sunLight.shadow.mapSize.set(shadowSize, shadowSize);
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 210;
  sunLight.shadow.camera.left = -shadowHalf;
  sunLight.shadow.camera.right = shadowHalf;
  sunLight.shadow.camera.top = shadowHalf;
  sunLight.shadow.camera.bottom = -shadowHalf;
  sunLight.shadow.bias = -0.00035;
  sunLight.shadow.normalBias = 0.032;
  sunLight.shadow.radius = 2.6;
  scene.add(sunLight);
  scene.add(sunLight.target);

  // Cool glacial sky / muted frozen ground hemisphere fill
  const hemiLight = new THREE.HemisphereLight(PALETTE.hemiSky, PALETTE.hemiGround, 1.05);
  scene.add(hemiLight);

  // Subtle cool-blue sky bounce fill opposite the golden sun so shadows glow rich slate blue
  const fillLight = new THREE.DirectionalLight(PALETTE.bounceFill, 0.58);
  fillLight.position.set(-SUN_DIRECTION.x * 40, 28, -SUN_DIRECTION.z * 40);
  scene.add(fillLight);

  // Procedural assets & shared wind/sun/wake uniform bus
  const sharedWind = createSharedWindUniforms();
  const textures = createProceduralTextures(renderer);
  const occlusion = new GroundOcclusionField();

  // Order matters: build trees & undergrowth first so every trunk, boulder, and
  // fallen log stamps its exact contact AO + exposed soil/needle mask before terrain build!
  const trees = buildForestTrees(textures, sharedWind, occlusion);
  scene.add(trees.group);

  const undergrowth = buildUndergrowth(textures, sharedWind, occlusion, trees.trunkPositions);
  scene.add(undergrowth.group);

  // Wire physical camera colliders (scaled trunk bark thickness + boulders)
  const colliders: CameraCollider[] = [];
  for (let i = 0; i < trees.trunkPositions.length; i++) {
    const t = trees.trunkPositions[i];
    colliders.push({
      x: t.x,
      z: t.z,
      radius: Math.min(0.75, Math.max(0.28, t.radius * 0.3)),
      maxHeight: 16,
    });
  }
  for (let i = 0; i < undergrowth.boulderColliders.length; i++) {
    const b = undergrowth.boulderColliders[i];
    colliders.push({
      x: b.x,
      z: b.z,
      radius: b.radius * 0.92,
      maxHeight: Math.max(1.2, b.radius * 1.4),
    });
  }

  const controls = createFreeFlyController(camera, renderer.domElement, colliders);

  // Frame opening hero vista sweeping cleanly along the winding frozen creek S-curve
  // straight toward golden sun shafts, birch/spruce/oak silhouettes, and edge lanterns
  const startX = 3.2;
  const startZ = 6.6;
  const startY = getTerrainHeight(startX, startZ) + 2.25;
  const lookX = -4.8;
  const lookZ = -22.5;
  const lookY = getTerrainHeight(lookX, lookZ) + 2.65;
  controls.setPose(
    new THREE.Vector3(startX, startY, startZ),
    new THREE.Vector3(lookX, lookY, lookZ),
  );
  sharedWind.uCamPos.value.copy(camera.position);

  const terrainGeo = buildTerrainGeometry(occlusion);
  const terrainMat = createTerrainMaterial(textures, sharedWind);
  const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
  terrainMesh.receiveShadow = true;
  scene.add(terrainMesh);

  const iceGeo = buildCreekIceGeometry();
  const iceMat = createIceMaterial(textures);
  const iceMesh = new THREE.Mesh(iceGeo, iceMat);
  iceMesh.receiveShadow = true;
  scene.add(iceMesh);

  const atmosphere = createAtmosphereSystem(textures, sharedWind, trees.trunkPositions);
  scene.add(atmosphere.group);

  // Restrained hardware-GPU post-processing (high threshold so snow never blooms white!)
  let composer: EffectComposer | null = null;
  let bloomPass: UnrealBloomPass | null = null;
  if (!isSoftwareGl) {
    try {
      const safeW = Math.max(1, Math.floor(width));
      const safeH = Math.max(1, Math.floor(height));
      composer = new EffectComposer(renderer);
      composer.setPixelRatio(pixelRatio);
      composer.setSize(safeW, safeH);
      composer.addPass(new RenderPass(scene, camera));
      bloomPass = new UnrealBloomPass(
        new THREE.Vector2(safeW, safeH),
        0.16, // very restrained halo strictly for sun disc & warm lanterns
        0.38,
        1.04, // high threshold keeps sunlit snow crisp & textured
      );
      composer.addPass(bloomPass);
      composer.addPass(new OutputPass());
      composer.addPass(new ShaderPass(VignetteDitherShader));
    } catch {
      composer?.dispose();
      composer = null;
      bloomPass = null;
    }
  }

  // Pre-warm shaders cleanly on GPU
  if (!isSoftwareGl) {
    renderer.compile(scene, camera);
  }

  // Dynamic texel-snapped shadow frustum follows camera so shadows stay sharp everywhere
  const _shadowCenter = new THREE.Vector3();
  const _sunOffset = SUN_DIRECTION.clone().multiplyScalar(92);
  const texelWorld = (shadowHalf * 2) / shadowSize;
  const updateShadowRig = () => {
    _shadowCenter.set(camera.position.x, 0, camera.position.z);
    _shadowCenter.x = Math.round(_shadowCenter.x / texelWorld) * texelWorld;
    _shadowCenter.z = Math.round(_shadowCenter.z / texelWorld) * texelWorld;
    sunLight.target.position.copy(_shadowCenter);
    sunLight.position.copy(_shadowCenter).add(_sunOffset);
  };
  updateShadowRig();

  // Resize listener
  const onResize = () => {
    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    if (composer) composer.setSize(Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)));
    if (bloomPass) {
      bloomPass.resolution.set(Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)));
    }
  };
  window.addEventListener('resize', onResize);

  // WebGL context loss safety
  let contextLost = false;
  const onContextLost = (e: Event) => {
    e.preventDefault();
    contextLost = true;
  };
  const onContextRestored = () => {
    contextLost = false;
  };
  renderer.domElement.addEventListener('webglcontextlost', onContextLost);
  renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

  // Render loop state
  let disposed = false;
  let paused = false;
  let frameId = 0;
  let lastNow = performance.now();
  let elapsed = 0;

  // Debug inspection handle for automated multi-angle visual reviews (zero UI impact)
  window.__winterForest = {
    setCamera: (pos, target) => {
      controls.setPose(new THREE.Vector3(...pos), new THREE.Vector3(...target));
      sharedWind.uCamPos.value.copy(camera.position);
      sharedWind.uCamVel.value.set(0, 0, 0);
      updateShadowRig();
      atmosphere.update(elapsed, 0, camera.position);
      if (composer) composer.render();
      else renderer.render(scene, camera);
    },
    pause: () => {
      paused = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
    },
    resume: () => {
      if (!paused || disposed) return;
      paused = false;
      lastNow = performance.now();
      tick();
    },
    getStats: () => ({
      calls: renderer.info.render.calls,
      triangles: renderer.info.render.triangles,
      geometries: renderer.info.memory.geometries,
      textures: renderer.info.memory.textures,
      isSoftwareGl,
    }),
  };

  function afterDraw(cb: () => void) {
    const gl = renderer.getContext() as WebGL2RenderingContext;
    const sync = gl.fenceSync ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
    if (!sync) {
      frameId = window.setTimeout(cb, 80);
      return;
    }
    gl.flush();
    const poll = () => {
      if (disposed || paused) {
        gl.deleteSync(sync);
        return;
      }
      const state = gl.getSyncParameter(sync, gl.SYNC_STATUS);
      if (state === gl.UNSIGNALED) {
        frameId = window.setTimeout(poll, 5);
      } else {
        gl.deleteSync(sync);
        frameId = window.setTimeout(cb, 80);
      }
    };
    frameId = window.setTimeout(poll, 5);
  }

  function tick() {
    if (disposed || paused) return;
    const now = performance.now();
    const dt = Math.min(0.08, Math.max(0.001, (now - lastNow) * 0.001));
    lastNow = now;
    elapsed += dt;

    const windStrength = 0.85 + Math.sin(elapsed * 0.23) * 0.25 + Math.cos(elapsed * 0.51) * 0.12;
    controls.update(dt, elapsed, windStrength);

    sharedWind.uTime.value = elapsed;
    sharedWind.uWindStrength.value = windStrength;
    sharedWind.uCamPos.value.copy(camera.position);
    controls.getVelocity(sharedWind.uCamVel.value);

    updateShadowRig();
    atmosphere.update(elapsed, dt, camera.position);

    if (!contextLost) {
      if (composer) composer.render();
      else renderer.render(scene, camera);
    }

    if (isSoftwareGl) afterDraw(tick);
    else frameId = requestAnimationFrame(tick);
  }

  tick();

  return {
    dispose: () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      window.removeEventListener('resize', onResize);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      delete window.__winterForest;
      controls.dispose();
      trees.dispose();
      undergrowth.dispose();
      atmosphere.dispose();
      terrainGeo.dispose();
      terrainMat.dispose();
      iceGeo.dispose();
      iceMat.dispose();
      envTex.dispose();
      textures.dispose();
      composer?.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement);
      }
    },
  };
}
