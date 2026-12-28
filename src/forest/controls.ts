import * as THREE from 'three';
import { clamp } from './math';
import { sampleWindGust } from './shaders';
import { getTerrainHeight } from './terrain';

export interface CameraCollider {
  x: number;
  z: number;
  radius: number;
  maxHeight?: number;
}

export interface FreeFlyController {
  update: (dt: number, time?: number, windStrength?: number) => void;
  setPose: (pos: THREE.Vector3, lookAt: THREE.Vector3) => void;
  getVelocity: (target: THREE.Vector3) => THREE.Vector3;
  dispose: () => void;
}

/**
 * Silky-smooth free-fly camera combining WASD/Arrow flight, Q/E vertical glide,
 * Shift sprint, scroll-wheel cruising speed, click-drag look, optional pointer-lock
 * mouse-look, aerodynamic banking roll, subtle gust buffeting, and soft cylindrical
 * trunk/boulder collision sliding (prevents near-plane black clipping artifacts).
 */
export function createFreeFlyController(
  camera: THREE.PerspectiveCamera,
  domElement: HTMLElement,
  colliders: CameraCollider[] = [],
): FreeFlyController {
  const keys = new Set<string>();
  const euler = new THREE.Euler(0, 0, 0, 'YXZ');
  const velocity = new THREE.Vector3();
  const desiredVel = new THREE.Vector3();
  const forward = new THREE.Vector3();
  const right = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);

  let targetYaw = 0;
  let targetPitch = 0;
  let currentYaw = 0;
  let currentPitch = 0;
  let prevYaw = 0;
  let currentRoll = 0;
  let moveSpeed = 7.5;

  let isDragging = false;
  let dragDistance = 0;
  let lastX = 0;
  let lastY = 0;

  const setPose = (pos: THREE.Vector3, lookAt: THREE.Vector3) => {
    camera.position.copy(pos);
    camera.lookAt(lookAt);
    euler.setFromQuaternion(camera.quaternion, 'YXZ');
    targetYaw = currentYaw = prevYaw = euler.y;
    targetPitch = currentPitch = clamp(euler.x, -1.48, 1.48);
    currentRoll = 0;
    velocity.set(0, 0, 0);
  };

  const getVelocity = (target: THREE.Vector3) => target.copy(velocity);

  const onKeyDown = (e: KeyboardEvent) => {
    keys.add(e.code);
  };

  const onKeyUp = (e: KeyboardEvent) => {
    keys.delete(e.code);
  };

  const onBlur = () => {
    keys.clear();
    isDragging = false;
  };

  const onPointerDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    isDragging = true;
    dragDistance = 0;
    lastX = e.clientX;
    lastY = e.clientY;
  };

  const onPointerMove = (e: PointerEvent) => {
    if (document.pointerLockElement === domElement) {
      targetYaw -= e.movementX * 0.0022;
      targetPitch = clamp(targetPitch - e.movementY * 0.0022, -1.48, 1.48);
      return;
    }
    if (!isDragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    dragDistance += Math.abs(dx) + Math.abs(dy);
    lastX = e.clientX;
    lastY = e.clientY;
    targetYaw -= dx * 0.0032;
    targetPitch = clamp(targetPitch - dy * 0.0032, -1.48, 1.48);
  };

  const onPointerUp = () => {
    if (isDragging && dragDistance < 5) {
      if (document.pointerLockElement === domElement) {
        document.exitPointerLock?.();
      } else {
        domElement.requestPointerLock?.();
      }
    }
    isDragging = false;
  };

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 0.86 : 1.16;
    moveSpeed = clamp(moveSpeed * factor, 1.6, 26.0);
  };

  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', onBlur);
  domElement.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  domElement.addEventListener('wheel', onWheel, { passive: false });

  const update = (dt: number, time = 0, windStrength = 0.85) => {
    const safeDt = Math.min(dt, 0.08);

    // Exponential rotation damping for silky camera feel
    const rotBlend = 1 - Math.exp(-14 * safeDt);
    currentYaw += (targetYaw - currentYaw) * rotBlend;
    currentPitch += (targetPitch - currentPitch) * rotBlend;
    const yawRate = safeDt > 0.0005 ? (currentYaw - prevYaw) / safeDt : 0;
    prevYaw = currentYaw;

    // Camera-relative horizontal basis + free vertical flight
    camera.rotation.order = 'YXZ';
    camera.rotation.set(currentPitch, currentYaw, 0);
    camera.getWorldDirection(forward);
    right.crossVectors(forward, up).normalize();

    desiredVel.set(0, 0, 0);
    if (keys.has('KeyW') || keys.has('ArrowUp')) desiredVel.add(forward);
    if (keys.has('KeyS') || keys.has('ArrowDown')) desiredVel.sub(forward);
    if (keys.has('KeyD') || keys.has('ArrowRight')) desiredVel.add(right);
    if (keys.has('KeyA') || keys.has('ArrowLeft')) desiredVel.sub(right);
    if (keys.has('KeyE') || keys.has('Space')) desiredVel.add(up);
    if (keys.has('KeyQ') || keys.has('ControlLeft') || keys.has('KeyC')) desiredVel.sub(up);

    const sprint = keys.has('ShiftLeft') || keys.has('ShiftRight') ? 2.5 : 1.0;
    if (desiredVel.lengthSq() > 0) {
      desiredVel.normalize().multiplyScalar(moveSpeed * sprint);
    }

    const posBlend = 1 - Math.exp(-6.5 * safeDt);
    velocity.lerp(desiredVel, posBlend);
    camera.position.addScaledVector(velocity, safeDt);

    // Subtle atmospheric wind-buffet micro-drift when cruising/hovering
    const gust = sampleWindGust(camera.position.x, camera.position.z, time, windStrength);
    const gustRoll = Math.sin(time * 0.85) * 0.003 * Math.max(0, gust - 0.5);
    const strafeVel = velocity.dot(right);
    const targetRoll = clamp(-strafeVel * 0.0065 + yawRate * 0.018 + gustRoll, -0.095, 0.095);
    const rollBlend = 1 - Math.exp(-7.5 * safeDt);
    currentRoll += (targetRoll - currentRoll) * rollBlend;
    camera.rotation.set(currentPitch, currentYaw, currentRoll);

    // Soft scenic perimeter keep-in
    const distFromCenter = Math.hypot(camera.position.x, camera.position.z);
    const maxDist = 112;
    if (distFromCenter > maxDist) {
      const s = maxDist / distFromCenter;
      camera.position.x *= s;
      camera.position.z *= s;
    }

    // Soft cylindrical collision sliding against tree trunks & boulders
    const camPad = 0.52;
    const cy = camera.position.y;
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      const dx = camera.position.x - c.x;
      const dz = camera.position.z - c.z;
      const minDist = c.radius + camPad;
      if (Math.abs(dx) > minDist || Math.abs(dz) > minDist) continue;
      const d2 = dx * dx + dz * dz;
      if (d2 >= minDist * minDist) continue;

      const baseY = getTerrainHeight(c.x, c.z);
      const topY = baseY + (c.maxHeight ?? 18);
      if (cy > topY) continue;

      const d = Math.sqrt(Math.max(1e-6, d2));
      const nx = d2 > 1e-6 ? dx / d : 1;
      const nz = d2 > 1e-6 ? dz / d : 0;
      const push = minDist - d;
      camera.position.x += nx * push;
      camera.position.z += nz * push;

      // Remove inward radial velocity component for smooth tangential slide
      const vn = velocity.x * nx + velocity.z * nz;
      if (vn < 0) {
        velocity.x -= vn * nx;
        velocity.z -= vn * nz;
      }
    }

    // Snow-floor cushion clearance (prevents near-plane black clipping polygons)
    const groundY = getTerrainHeight(camera.position.x, camera.position.z);
    const minY = groundY + 0.78;
    if (camera.position.y < minY) {
      camera.position.y = minY;
      if (velocity.y < 0) velocity.y = 0;
    }
    if (camera.position.y > 68) {
      camera.position.y = 68;
      if (velocity.y > 0) velocity.y = 0;
    }
  };

  return {
    update,
    setPose,
    getVelocity,
    dispose: () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
      domElement.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      domElement.removeEventListener('wheel', onWheel);
    },
  };
}
