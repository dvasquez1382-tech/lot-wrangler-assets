import { OrbitControls } from '@react-three/drei';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import type { MutableRefObject } from 'react';
import React, {
  Component,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import * as THREE from 'three';
import { GLTFLoader, type GLTF } from 'three-stdlib';
import { TestShoppingCart } from './components/TestShoppingCart';
import { getConfig, PIXELATION_PRESETS } from './constants';
import { type InputSnapshot, useInput } from './input';
import { createProceduralStudioEnvironment } from './materialEnhancer';
import {
  blendRigFromSnapshot,
  captureRigPoseSnapshot,
  computeCartPullTransform,
  createRigPoseSnapshot,
  getCartPullMetrics,
  inspectToyRig,
  resetRigToRestPose,
  solveRightArmCartPullIK,
  updateToyRigPose,
  type RigPoseSnapshot,
  type ToyRig,
} from './toyRigAnimator';
import type {
  CharacterAnimMode,
  GlbLoadDetails,
  GlbLoadErrorDetails,
  GlbLoadState,
  PixelationMode,
  PixelRenderInfo,
} from './types';
import { tempVec3, tempVec3B, usePageVisibility, type GameState } from './utils';

declare interface PlaygroundWindow extends Window {
  __PLAYGROUND_RENDER_ON_CAPTURE__?: boolean;
  __PLAYGROUND_WRAP_WEBGL_RENDERER__?: unknown;
}

const DEFAULT_CAMERA_TARGET: [number, number, number] = [0, 0.85, 0];
const KEY_LIGHT_POS: [number, number, number] = [4.5, 8.5, 5.5];
const FILL_LIGHT_POS: [number, number, number] = [-5.5, 4, 4];
const RIM_LIGHT_POS: [number, number, number] = [-2, 5.5, -6.5];
const GLB_MAGIC_ASCII = 'glTF';
const BODY_PREVIEW_BYTES = 240;
const MODE_TRANSITION_DURATION = 0.28;

// Pre-allocated scratch vectors for live cart-pull IK coupling (zero frame alloc)
const _cartOriginWorld = new THREE.Vector3();
const _handleGripWorld = new THREE.Vector3();

/** Reads the first 4 ASCII bytes of an ArrayBuffer for GLB magic verification. */
function readMagicHeader(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer, 0, Math.min(4, buffer.byteLength));
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    const code = bytes[i];
    out += code >= 32 && code <= 126 ? String.fromCharCode(code) : '.';
  }
  return out;
}

/** Decodes a short sanitized snippet of a non-GLB response body for diagnostics. */
function readBodyPreview(buffer: ArrayBuffer): string {
  try {
    const slice = buffer.slice(0, Math.min(BODY_PREVIEW_BYTES, buffer.byteLength));
    const text = new TextDecoder('utf-8', { fatal: false }).decode(slice);
    return text.replace(/\s+/g, ' ').trim();
  } catch {
    return '';
  }
}

const GLB_MAGIC_UINT32 = 0x46546c67; // "glTF" little-endian
const GLB_CHUNK_TYPE_JSON = 0x4e4f534a; // "JSON" little-endian

interface GlbValidationResult {
  valid: boolean;
  errorName?: string;
  errorMessage?: string;
  hint?: string;
}

/**
 * Validates raw fetched bytes before passing them to GLTFLoader.parse so empty,
 * truncated, HTML, LFS-pointer, or malformed JSON responses never trigger an
 * uncaught synchronous JSON.parse SyntaxError inside three-stdlib's GLTFLoader.
 */
function validateGlbBuffer(
  buffer: ArrayBuffer,
  contentType: string,
  magicHeader: string,
): GlbValidationResult {
  const byteLength = buffer.byteLength;
  if (byteLength === 0) {
    return {
      valid: false,
      errorName: 'EmptyResponseError',
      errorMessage: 'Received empty response body (0 bytes).',
      hint: 'The server returned no file data instead of a binary GLB asset (possibly blocked, intercepted, or empty file).',
    };
  }

  const isHtml = /text\/html/i.test(contentType) || magicHeader.startsWith('<');
  if (isHtml) {
    return {
      valid: false,
      errorName: 'InvalidContentTypeError',
      errorMessage: `Expected binary GLB file, received HTML (${contentType}).`,
      hint: 'The URL returned an HTML webpage instead of a binary GLB asset.',
    };
  }

  // Binary GLB header check
  if (byteLength >= 4) {
    const view = new DataView(buffer);
    const magic = view.getUint32(0, true);
    if (magic === GLB_MAGIC_UINT32) {
      if (byteLength < 20) {
        return {
          valid: false,
          errorName: 'TruncatedGLBError',
          errorMessage: `GLB header is truncated (${byteLength} bytes; minimum valid GLB is 20 bytes).`,
          hint: 'The binary GLB download ended prematurely before its JSON chunk header.',
        };
      }
      const version = view.getUint32(4, true);
      const declaredLength = view.getUint32(8, true);
      if (declaredLength > byteLength) {
        return {
          valid: false,
          errorName: 'TruncatedGLBError',
          errorMessage: `GLB download is incomplete: header declares ${declaredLength} bytes, received ${byteLength} bytes.`,
          hint: 'The network response was truncated before the full GLB file arrived.',
        };
      }
      if (version === 2) {
        const chunkLength = view.getUint32(12, true);
        const chunkType = view.getUint32(16, true);
        if (chunkType !== GLB_CHUNK_TYPE_JSON) {
          return {
            valid: false,
            errorName: 'InvalidGLBChunkError',
            errorMessage: `Expected first GLB chunk to be JSON (0x4E4F534A), received 0x${chunkType.toString(16).toUpperCase()}.`,
            hint: 'The binary GLB container does not start with a valid JSON metadata chunk.',
          };
        }
        if (chunkLength === 0 || 20 + chunkLength > byteLength) {
          return {
            valid: false,
            errorName: 'InvalidGLBChunkError',
            errorMessage:
              chunkLength === 0
                ? 'GLB JSON chunk is empty (0 bytes).'
                : `GLB JSON chunk length (${chunkLength} bytes) exceeds buffer size (${byteLength - 20} bytes available).`,
            hint: 'The GLB JSON metadata chunk is empty or truncated.',
          };
        }
        try {
          const jsonText = new TextDecoder('utf-8', { fatal: false }).decode(
            new Uint8Array(buffer, 20, chunkLength),
          );
          JSON.parse(jsonText);
        } catch (err: unknown) {
          const e = err instanceof Error ? err : new Error(String(err));
          return {
            valid: false,
            errorName: e.name || 'GLTFJsonParseError',
            errorMessage: `Invalid GLB JSON chunk: ${e.message}`,
            hint: 'The GLB binary header matched "glTF", but its embedded JSON chunk could not be parsed.',
          };
        }
      }
      return { valid: true };
    }
  }

  // Non-binary payload: only allow valid JSON glTF documents (reject LFS pointers, empty text, etc.)
  const text = new TextDecoder('utf-8', { fatal: false }).decode(buffer).trim();
  if (!text) {
    return {
      valid: false,
      errorName: 'EmptyResponseError',
      errorMessage: `Response contained only whitespace (${byteLength} bytes).`,
      hint: 'Expected a binary GLB file starting with magic header "glTF".',
    };
  }
  if (text.startsWith('version https://git-lfs.github.com')) {
    return {
      valid: false,
      errorName: 'GitLFSPointerError',
      errorMessage: 'URL returned a Git LFS pointer text file instead of the binary GLB.',
      hint: 'Fetch the actual binary file (e.g., via media.githubusercontent.com) or disable LFS for this GLB.',
    };
  }
  if (text.startsWith('{') || text.startsWith('[')) {
    try {
      JSON.parse(text);
      return { valid: true };
    } catch (err: unknown) {
      const e = err instanceof Error ? err : new Error(String(err));
      return {
        valid: false,
        errorName: e.name || 'SyntaxError',
        errorMessage: e.message,
        hint: 'Response looked like glTF JSON, but JSON parsing failed.',
      };
    }
  }

  return {
    valid: false,
    errorName: 'InvalidGLBHeaderError',
    errorMessage: `Expected binary GLB magic header "glTF", received "${magicHeader}".`,
    hint: 'The downloaded payload is not a valid binary GLB or JSON glTF asset.',
  };
}

/** Extracts just the filename from a URL string. */
function fileNameFromUrl(url: string): string {
  try {
    const clean = url.split('?')[0].split('#')[0];
    const parts = clean.split('/');
    return decodeURIComponent(parts[parts.length - 1] || url);
  } catch {
    return url;
  }
}

/** Disposes geometries, materials, and textures owned by a loaded GLTF scene. */
function disposeObjectTree(root: THREE.Object3D): void {
  const disposedMaterials = new Set<THREE.Material>();
  const disposedTextures = new Set<THREE.Texture>();

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    if (mesh.geometry) {
      mesh.geometry.dispose();
    }
    const materials = Array.isArray(mesh.material)
      ? mesh.material
      : mesh.material
        ? [mesh.material]
        : [];
    for (const mat of materials) {
      if (disposedMaterials.has(mat)) continue;
      disposedMaterials.add(mat);
      const matRecord = mat as unknown as Record<string, unknown>;
      for (const value of Object.values(matRecord)) {
        const maybeTex = value as Partial<THREE.Texture> | null;
        if (
          maybeTex &&
          maybeTex.isTexture === true &&
          typeof maybeTex.dispose === 'function' &&
          !disposedTextures.has(maybeTex as THREE.Texture)
        ) {
          disposedTextures.add(maybeTex as THREE.Texture);
          maybeTex.dispose();
        }
      }
      mat.dispose();
    }
  });
}

/**
 * Inspects geometry, material, texture, and shadow stats while strictly preserving
 * all original geometry, textures, colors, materials, skeleton, and skin weights.
 */
function inspectAndPrepareScene(
  root: THREE.Object3D,
  maxAnisotropy: number,
): {
  meshCount: number;
  skinnedMeshCount: number;
  triangleCount: number;
  vertexCount: number;
  materialCount: number;
  textureCount: number;
  size: [number, number, number];
  box: THREE.Box3;
} {
  let meshCount = 0;
  let skinnedMeshCount = 0;
  let triangleCount = 0;
  let vertexCount = 0;
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();

  const registerTexture = (tex: THREE.Texture | null | undefined) => {
    if (!tex || textures.has(tex)) return;
    textures.add(tex);
    // Keep original textures crisp at oblique angles without altering colors
    tex.anisotropy = Math.min(maxAnisotropy, 16);
  };

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    meshCount += 1;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
      skinnedMeshCount += 1;
      mesh.frustumCulled = false;
    }
    const geom = mesh.geometry;
    if (geom) {
      if (geom.attributes?.position) {
        vertexCount += geom.attributes.position.count;
      }
      if (geom.index) {
        triangleCount += Math.floor(geom.index.count / 3);
      } else if (geom.attributes?.position) {
        triangleCount += Math.floor(geom.attributes.position.count / 3);
      }
    }
    const matList = Array.isArray(mesh.material)
      ? mesh.material
      : mesh.material
        ? [mesh.material]
        : [];
    for (const mat of matList) {
      if (materials.has(mat)) continue;
      materials.add(mat);
      const std = mat as THREE.MeshStandardMaterial;
      registerTexture(std.map);
      registerTexture(std.normalMap);
      registerTexture(std.roughnessMap);
      registerTexture(std.metalnessMap);
      registerTexture(std.emissiveMap);
      registerTexture(std.aoMap);
    }
  });

  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const sizeVec = new THREE.Vector3();
  if (!box.isEmpty()) {
    box.getSize(sizeVec);
  }

  return {
    meshCount,
    skinnedMeshCount,
    triangleCount,
    vertexCount,
    materialCount: materials.size,
    textureCount: textures.size,
    size: [
      Number.isFinite(sizeVec.x) ? Number(sizeVec.x.toFixed(2)) : 0,
      Number.isFinite(sizeVec.y) ? Number(sizeVec.y.toFixed(2)) : 0,
      Number.isFinite(sizeVec.z) ? Number(sizeVec.z.toFixed(2)) : 0,
    ],
    box,
  };
}

/** Computes a balanced front-3/4 or cart-pull side-3/4 camera framing pose. */
function computeFramePose(
  box: THREE.Box3,
  fovDeg: number,
  aspect: number,
  padding: number,
  charForward?: THREE.Vector3,
  charLeft?: THREE.Vector3,
  mode?: CharacterAnimMode,
): { target: [number, number, number]; position: [number, number, number] } {
  if (box.isEmpty()) {
    return {
      target: DEFAULT_CAMERA_TARGET,
      position: [
        getConfig('cameraX'),
        getConfig('cameraY'),
        getConfig('cameraZ'),
      ],
    };
  }

  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);

  const groundOffsetY = Number.isFinite(box.min.y) ? -box.min.y : 0;
  let targetX = Number.isFinite(center.x) ? center.x : 0;
  let targetY = Math.max(0.2, center.y + groundOffsetY);
  let targetZ = Number.isFinite(center.z) ? center.z : 0;

  const fwd = charForward ?? new THREE.Vector3(0, 0, 1);
  const left = charLeft ?? new THREE.Vector3(1, 0, 0);
  const cartActive = mode === 'CART_PULL';

  if (cartActive) {
    const pullShift = Math.max(0.35, size.y * 0.25);
    targetX -= fwd.x * pullShift;
    targetZ -= fwd.z * pullShift;
    targetY = Math.max(0.28, targetY * 0.94);
  }

  const vFovRad = THREE.MathUtils.degToRad(fovDeg);
  const hFovRad = 2 * Math.atan(Math.tan(vFovRad / 2) * Math.max(0.45, aspect));
  const distV = (Math.max(size.y, 0.65) * 0.54) / Math.tan(vFovRad / 2);
  const distH = (Math.max(size.x, size.z, 0.55) * 0.54) / Math.tan(hFovRad / 2);
  const distance = Math.max(
    getConfig('minOrbitDistance') * 2.5,
    Math.max(distV, distH) * padding * (cartActive ? 1.30 : 1.0),
  );

  // Side-3/4 view on Jake's right side during CART PULL showcases handle grip clearly
  const dir = cartActive
    ? new THREE.Vector3()
        .addScaledVector(fwd, 0.26)
        .addScaledVector(left, -0.94)
        .setY(0.19)
        .normalize()
    : new THREE.Vector3()
        .addScaledVector(fwd, 0.88)
        .addScaledVector(left, -0.34)
        .setY(0.17)
        .normalize();

  return {
    target: [targetX, targetY, targetZ],
    position: [
      targetX + dir.x * distance,
      Math.max(0.45, targetY + dir.y * distance),
      targetZ + dir.z * distance,
    ],
  };
}

interface LoadedAsset {
  scene: THREE.Group;
  rig: ToyRig;
  yOffset: number;
  box: THREE.Box3;
}

interface StudioSceneProps {
  modelUrl: string;
  animMode: CharacterAnimMode;
  showSkeleton: boolean;
  reloadToken: number;
  resetCameraToken: number;
  paused: boolean;
  onLoadStateChange: (state: GlbLoadState) => void;
  inputRef: MutableRefObject<InputSnapshot>;
}

/**
 * Core studio scene:
 *  1. Fetches & parses CHAR_JAKE_TOY_RIGGED.glb directly via GLTFLoader
 *  2. Preserves original geometry, textures, materials, proportions, skeleton & weights
 *  3. Animates the existing skeleton across REST, IDLE, WALK, JOG & CART PULL
 *  4. Leaves the scene completely empty on network/CORS/HTTP/parse errors
 */
function StudioScene({
  modelUrl,
  animMode,
  showSkeleton,
  reloadToken,
  resetCameraToken,
  paused,
  onLoadStateChange,
}: StudioSceneProps) {
  const { camera, gl, scene, size } = useThree();
  const controlsRef = useRef<any>(null);
  const modelGroupRef = useRef<THREE.Group>(null);
  const cartGroupRef = useRef<THREE.Group>(null);
  const cartGripAnchorRef = useRef<THREE.Object3D | null>(null);
  const cartWheelRefs = useRef<Array<THREE.Object3D | null>>([
    null,
    null,
    null,
    null,
  ]);
  const [loadedAsset, setLoadedAsset] = useState<LoadedAsset | null>(null);
  const animTimeRef = useRef(0);
  const animModeRef = useRef<CharacterAnimMode>(animMode);
  const prevAnimModeRef = useRef<CharacterAnimMode>(animMode);
  const transitionSnapshotRef = useRef<RigPoseSnapshot | null>(null);
  const transitionElapsedRef = useRef(MODE_TRANSITION_DURATION);
  const currentRootYDeltaRef = useRef(0);
  const cartMetrics = useMemo(
    () => (loadedAsset ? getCartPullMetrics(loadedAsset.rig) : null),
    [loadedAsset],
  );
  const pendingPoseRef = useRef<{
    target: [number, number, number];
    position: [number, number, number];
  } | null>(null);
  const activePoseRef = useRef<{
    target: [number, number, number];
    position: [number, number, number];
  }>({
    target: DEFAULT_CAMERA_TARGET,
    position: [
      getConfig('cameraX'),
      getConfig('cameraY'),
      getConfig('cameraZ'),
    ],
  });
  const onLoadStateChangeRef = useRef(onLoadStateChange);
  onLoadStateChangeRef.current = onLoadStateChange;

  // Lightweight procedural softbox studio IBL (zero network dependency)
  useEffect(() => {
    const envTex = createProceduralStudioEnvironment(gl);
    if (envTex) {
      scene.environment = envTex;
    }
    return () => {
      if (envTex) {
        if (scene.environment === envTex) scene.environment = null;
        envTex.dispose();
      }
    };
  }, [gl, scene]);

  // Responsive FOV on narrow portrait screens
  useEffect(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) return;
    const baseFov = getConfig('fov');
    const aspect = size.width / Math.max(1, size.height);
    const nextFov =
      aspect < 1
        ? Math.min(82, baseFov / Math.pow(Math.max(aspect, 0.45), 0.45))
        : baseFov;
    if (Math.abs(camera.fov - nextFov) > 0.01) {
      camera.fov = nextFov;
      camera.updateProjectionMatrix();
    }
  }, [camera, size.width, size.height]);

  // Toggle SkeletonHelper visibility
  useEffect(() => {
    if (loadedAsset?.rig.skeletonHelper) {
      loadedAsset.rig.skeletonHelper.visible = showSkeleton;
    }
  }, [loadedAsset, showSkeleton]);

  const applyPose = useCallback(
    (pose: {
      target: [number, number, number];
      position: [number, number, number];
    }) => {
      activePoseRef.current = pose;
      camera.position.set(pose.position[0], pose.position[1], pose.position[2]);
      if (controlsRef.current) {
        controlsRef.current.target.set(
          pose.target[0],
          pose.target[1],
          pose.target[2],
        );
        controlsRef.current.update();
      } else {
        camera.lookAt(pose.target[0], pose.target[1], pose.target[2]);
      }
    },
    [camera],
  );

  // Sync temporary shopping cart behind Jake & solve right-arm IK grip
  const applyCartAndIK = useCallback((rig: ToyRig, elapsed: number) => {
    const { wheelAngle, handleBarAxis } = computeCartPullTransform(
      rig,
      elapsed,
      _cartOriginWorld,
      _handleGripWorld,
    );
    if (cartGroupRef.current) {
      cartGroupRef.current.position.copy(_cartOriginWorld);
      cartGroupRef.current.quaternion.copy(rig.basisQuat);
      cartGroupRef.current.updateMatrixWorld(true);
    }
    if (cartGripAnchorRef.current) {
      cartGripAnchorRef.current.getWorldPosition(_handleGripWorld);
    }
    for (let i = 0; i < cartWheelRefs.current.length; i++) {
      const w = cartWheelRefs.current[i];
      if (w) w.rotation.x = wheelAngle;
    }
    solveRightArmCartPullIK(rig, _handleGripWorld, handleBarAxis, elapsed);
  }, []);

  // Initialize transition snapshot buffer whenever asset loads
  useEffect(() => {
    if (!loadedAsset) {
      transitionSnapshotRef.current = null;
      transitionElapsedRef.current = MODE_TRANSITION_DURATION;
      currentRootYDeltaRef.current = 0;
      return;
    }
    transitionSnapshotRef.current = createRigPoseSnapshot(loadedAsset.rig);
    prevAnimModeRef.current = animModeRef.current;
    animTimeRef.current = 0;
    transitionElapsedRef.current = MODE_TRANSITION_DURATION;
    currentRootYDeltaRef.current = 0;
    resetRigToRestPose(loadedAsset.rig);
    if (animModeRef.current !== 'REST') {
      const yDelta = updateToyRigPose(loadedAsset.rig, animModeRef.current, 0);
      currentRootYDeltaRef.current = yDelta;
      if (modelGroupRef.current) {
        modelGroupRef.current.position.y = loadedAsset.yOffset + yDelta;
        modelGroupRef.current.updateMatrixWorld(true);
      }
      if (animModeRef.current === 'CART_PULL') {
        applyCartAndIK(loadedAsset.rig, 0);
      }
    } else if (modelGroupRef.current) {
      modelGroupRef.current.position.y = loadedAsset.yOffset;
    }
  }, [loadedAsset, applyCartAndIK]);

  // Smooth interruptible transition when switching between animation previews
  useEffect(() => {
    const prevMode = prevAnimModeRef.current;
    animModeRef.current = animMode;
    prevAnimModeRef.current = animMode;
    if (!loadedAsset || prevMode === animMode) return;

    if (transitionSnapshotRef.current) {
      captureRigPoseSnapshot(
        loadedAsset.rig,
        currentRootYDeltaRef.current,
        transitionSnapshotRef.current,
      );
      transitionElapsedRef.current = 0;
    }
    if (animMode !== 'REST') animTimeRef.current = 0;
    if (animMode === 'CART_PULL' && cartGroupRef.current) {
      const { wheelAngle } = computeCartPullTransform(
        loadedAsset.rig,
        0,
        _cartOriginWorld,
        _handleGripWorld,
      );
      cartGroupRef.current.position.copy(_cartOriginWorld);
      cartGroupRef.current.quaternion.copy(loadedAsset.rig.basisQuat);
      for (let i = 0; i < cartWheelRefs.current.length; i++) {
        const w = cartWheelRefs.current[i];
        if (w) w.rotation.x = wheelAngle;
      }
    }
  }, [animMode, loadedAsset]);

  // Runtime fetch & GLTFLoader.parse against exact external GLB URL
  useEffect(() => {
    let cancelled = false;
    let mountedScene: THREE.Group | null = null;
    const controller = new AbortController();
    const startTime = performance.now();

    setLoadedAsset(null);
    onLoadStateChangeRef.current({
      phase: 'loading',
      details: null,
      error: null,
      attempt: reloadToken,
    });

    const fail = (errorDetails: GlbLoadErrorDetails) => {
      if (cancelled) return;
      if (mountedScene) {
        disposeObjectTree(mountedScene);
        mountedScene = null;
      }
      setLoadedAsset(null);
      pendingPoseRef.current = {
        target: DEFAULT_CAMERA_TARGET,
        position: [
          getConfig('cameraX'),
          getConfig('cameraY'),
          getConfig('cameraZ'),
        ],
      };
      onLoadStateChangeRef.current({
        phase: 'error',
        details: null,
        error: errorDetails,
        attempt: reloadToken,
      });
    };

    (async () => {
      // Clear any matching CacheStorage entries non-blockingly before fetching
      if (typeof window !== 'undefined' && 'caches' in window) {
        window.caches
          .keys()
          .then((keys) =>
            Promise.all(
              keys.map((key) =>
                window.caches.open(key).then((cache) =>
                  cache.keys().then((requests) =>
                    Promise.all(
                      requests
                        .filter((req) => req.url.includes('CHAR_JAKE_TOY_RIGGED.glb'))
                        .map((req) => cache.delete(req)),
                    ),
                  ),
                ),
              ),
            ),
          )
          .catch(() => {});
      }

      const fetchUrl =
        reloadToken > 1
          ? `${modelUrl}${modelUrl.includes('?') ? '&' : '?'}_cb=${Date.now()}`
          : modelUrl;

      let response: Response;
      try {
        response = await fetch(fetchUrl, {
          method: 'GET',
          mode: 'cors',
          credentials: 'omit',
          cache: 'no-store',
          signal: controller.signal,
        });
      } catch (err: unknown) {
        if (cancelled || controller.signal.aborted) return;
        const errObj = err instanceof Error ? err : new Error(String(err));
        const isCorsLike =
          errObj.name === 'TypeError' &&
          /failed to fetch|load failed|networkerror/i.test(errObj.message);
        fail({
          url: fetchUrl,
          stage: 'network',
          errorName: errObj.name || 'NetworkError',
          errorMessage: errObj.message || String(err),
          hint: isCorsLike
            ? 'The browser blocked or could not complete this cross-origin request (missing CORS headers or network error).'
            : undefined,
        });
        return;
      }

      if (cancelled) return;
      const contentType = response.headers.get('content-type') || '(not provided)';
      const finalUrl = response.url || fetchUrl;

      if (!response.ok) {
        let bodyPreview = '';
        try {
          const errBuf = await response.arrayBuffer();
          bodyPreview = readBodyPreview(errBuf);
        } catch {
          bodyPreview = '';
        }
        fail({
          url: modelUrl,
          finalUrl,
          stage: 'http',
          errorName: `HTTP ${response.status}`,
          errorMessage: `${response.status} ${response.statusText || 'Request failed'}`,
          httpStatus: response.status,
          httpStatusText: response.statusText || '',
          contentType,
          bodyPreview: bodyPreview || undefined,
          hint: 'The server responded with a non-OK HTTP status instead of a downloadable GLB binary.',
        });
        return;
      }

      let arrayBuffer: ArrayBuffer;
      try {
        arrayBuffer = await response.arrayBuffer();
      } catch (err: unknown) {
        if (cancelled) return;
        const errObj = err instanceof Error ? err : new Error(String(err));
        fail({
          url: modelUrl,
          finalUrl,
          stage: 'network',
          errorName: errObj.name || 'ReadError',
          errorMessage: errObj.message || String(err),
          httpStatus: response.status,
          contentType,
        });
        return;
      }

      if (cancelled) return;

      const magicHeader = readMagicHeader(arrayBuffer);
      const isHtml =
        /text\/html/i.test(contentType) || magicHeader.startsWith('<');
      const bodyPreview =
        magicHeader !== GLB_MAGIC_ASCII ? readBodyPreview(arrayBuffer) : '';

      const validation = validateGlbBuffer(
        arrayBuffer,
        contentType,
        magicHeader,
      );
      if (!validation.valid) {
        fail({
          url: modelUrl,
          finalUrl,
          stage: 'parse',
          errorName: validation.errorName || 'GLTFParseError',
          errorMessage:
            validation.errorMessage || 'Invalid or empty GLB response.',
          httpStatus: response.status,
          httpStatusText: response.statusText || '',
          contentType,
          byteLength: arrayBuffer.byteLength,
          magicHeader: magicHeader || '(empty)',
          bodyPreview: bodyPreview || undefined,
          hint: validation.hint,
        });
        return;
      }

      const handleParseError = (err: unknown) => {
        if (cancelled) return;
        const errObj =
          err instanceof Error
            ? err
            : new Error(
                typeof err === 'string'
                  ? err
                  : JSON.stringify(err) || 'GLTFLoader failed to parse buffer',
              );
        fail({
          url: modelUrl,
          finalUrl,
          stage: 'parse',
          errorName: errObj.name || 'GLTFParseError',
          errorMessage: errObj.message || String(err),
          httpStatus: response.status,
          httpStatusText: response.statusText || '',
          contentType,
          byteLength: arrayBuffer.byteLength,
          magicHeader: magicHeader || '(empty)',
          bodyPreview: bodyPreview || undefined,
          hint: isHtml
            ? 'The URL returned HTML instead of a binary GLB file.'
            : magicHeader !== GLB_MAGIC_ASCII
              ? `Expected binary GLB magic header "glTF", received "${magicHeader}".`
              : 'The binary GLB header matched, but GLTFLoader encountered invalid GLTF data.',
        });
      };

      const loader = new GLTFLoader();
      try {
        loader.parse(
          arrayBuffer,
          '',
          (gltf: GLTF) => {
            if (cancelled) {
              disposeObjectTree(gltf.scene);
              return;
            }

            mountedScene = gltf.scene;
            const maxAniso = gl.capabilities?.getMaxAnisotropy?.() ?? 8;
            const stats = inspectAndPrepareScene(gltf.scene, maxAniso);
            const rig = inspectToyRig(gltf.scene, stats.box);
            const animationNames = gltf.animations.map(
              (clip, idx) => clip.name || `(unnamed_${idx})`,
            );

            if (rig.skeletonHelper) {
              rig.skeletonHelper.visible = showSkeleton;
            }

            const aspect = size.width / Math.max(1, size.height);
            const fov =
              camera instanceof THREE.PerspectiveCamera
                ? camera.fov
                : getConfig('fov');
            const pose = computeFramePose(
              stats.box,
              fov,
              aspect,
              getConfig('autoFramePadding'),
              rig.charForward,
              rig.charLeft,
              animModeRef.current,
            );

            pendingPoseRef.current = pose;
            animTimeRef.current = 0;
            setLoadedAsset({
              scene: gltf.scene,
              rig,
              yOffset: rig.restYOffset,
              box: stats.box,
            });

            const details: GlbLoadDetails = {
              url: modelUrl,
              finalUrl,
              fileName: fileNameFromUrl(modelUrl),
              httpStatus: response.status,
              contentType,
              byteLength: arrayBuffer.byteLength,
              triangleCount: stats.triangleCount,
              vertexCount: stats.vertexCount,
              meshCount: stats.meshCount,
              skinnedMeshCount: stats.skinnedMeshCount,
              materialCount: stats.materialCount,
              textureCount: stats.textureCount,
              boneCount: rig.totalBoneCount,
              mappedBoneCount: rig.mappedCount,
              fingerBoneCount: rig.fingerBoneCount,
              toeBoneCount: rig.toeBoneCount,
              rigDetected: rig.rigDetected,
              bindPoseLabel: rig.bindPoseLabel,
              mappedBoneNames: rig.mappedBoneNames,
              animationNames,
              boundsSize: stats.size,
              loadTimeMs: Math.round(performance.now() - startTime),
            };

            onLoadStateChangeRef.current({
              phase: 'success',
              details,
              error: null,
              attempt: reloadToken,
            });
          },
          handleParseError,
        );
      } catch (syncErr: unknown) {
        // GLTFLoader.parse can throw synchronously (e.g. JSON.parse) without invoking onError.
        handleParseError(syncErr);
      }
    })().catch((unexpectedErr: unknown) => {
      if (cancelled || controller.signal.aborted) return;
      const errObj =
        unexpectedErr instanceof Error
          ? unexpectedErr
          : new Error(String(unexpectedErr));
      fail({
        url: modelUrl,
        stage: 'parse',
        errorName: errObj.name || 'UnexpectedError',
        errorMessage: errObj.message || String(unexpectedErr),
      });
    });

    return () => {
      cancelled = true;
      controller.abort();
      if (mountedScene) {
        disposeObjectTree(mountedScene);
        mountedScene = null;
      }
    };
    // Intentionally excludes size/camera so window resize never re-fetches the GLB.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelUrl, reloadToken]);

  // Apply queued framing right after load
  useEffect(() => {
    if (pendingPoseRef.current) {
      applyPose(pendingPoseRef.current);
      pendingPoseRef.current = null;
    }
  }, [loadedAsset, applyPose]);

  // Explicit camera reset triggered by button or 'R'
  useEffect(() => {
    if (resetCameraToken === 0) return;
    if (loadedAsset) {
      const aspect = size.width / Math.max(1, size.height);
      const fov =
        camera instanceof THREE.PerspectiveCamera
          ? camera.fov
          : getConfig('fov');
      applyPose(
        computeFramePose(
          loadedAsset.box,
          fov,
          aspect,
          getConfig('autoFramePadding'),
          loadedAsset.rig.charForward,
          loadedAsset.rig.charLeft,
          animModeRef.current,
        ),
      );
    } else {
      applyPose({
        target: DEFAULT_CAMERA_TARGET,
        position: [
          getConfig('cameraX'),
          getConfig('cameraY'),
          getConfig('cameraZ'),
        ],
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetCameraToken]);

  // Smoothly frame right-side 3/4 view when entering/exiting CART PULL
  const prevCartRef = useRef(animMode === 'CART_PULL');
  useEffect(() => {
    const isCart = animMode === 'CART_PULL';
    const wasCart = prevCartRef.current;
    prevCartRef.current = isCart;
    if (!loadedAsset || isCart === wasCart) return;
    const aspect = size.width / Math.max(1, size.height);
    const fov =
      camera instanceof THREE.PerspectiveCamera ? camera.fov : getConfig('fov');
    applyPose(
      computeFramePose(
        loadedAsset.box,
        fov,
        aspect,
        getConfig('autoFramePadding'),
        loadedAsset.rig.charForward,
        loadedAsset.rig.charLeft,
        animMode,
      ),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [animMode, loadedAsset]);

  // Advance custom skeletal procedural animations & Cart Pull IK (zero allocations)
  useFrame((_, delta) => {
    if (paused) return;
    const dt = Math.min(delta, 0.05);

    if (loadedAsset) {
      const mode = animModeRef.current;
      const isBlending =
        transitionSnapshotRef.current !== null &&
        transitionElapsedRef.current < MODE_TRANSITION_DURATION;

      if (mode !== 'REST' || isBlending) {
        if (mode !== 'REST') animTimeRef.current += dt;
        const targetYDelta = updateToyRigPose(
          loadedAsset.rig,
          mode,
          animTimeRef.current,
        );

        if (modelGroupRef.current) {
          modelGroupRef.current.position.y = loadedAsset.yOffset + targetYDelta;
          modelGroupRef.current.updateMatrixWorld(true);
        }

        if (mode === 'CART_PULL') {
          applyCartAndIK(loadedAsset.rig, animTimeRef.current);
        }

        let finalYDelta = targetYDelta;
        if (isBlending && transitionSnapshotRef.current) {
          transitionElapsedRef.current = Math.min(
            MODE_TRANSITION_DURATION,
            transitionElapsedRef.current + dt,
          );
          const t = transitionElapsedRef.current / MODE_TRANSITION_DURATION;
          const eased = t * t * (3 - 2 * t);
          finalYDelta = blendRigFromSnapshot(
            loadedAsset.rig,
            transitionSnapshotRef.current,
            targetYDelta,
            eased,
          );
        }

        currentRootYDeltaRef.current = finalYDelta;
        if (modelGroupRef.current) {
          modelGroupRef.current.position.y = loadedAsset.yOffset + finalYDelta;
        }

        if (mode === 'CART_PULL' && isBlending) {
          const blendT = transitionElapsedRef.current / MODE_TRANSITION_DURATION;
          if (blendT >= 0.80 && modelGroupRef.current) {
            modelGroupRef.current.updateMatrixWorld(true);
            solveRightArmCartPullIK(
              loadedAsset.rig,
              _handleGripWorld,
              loadedAsset.rig.charLeft,
              animTimeRef.current,
            );
          }
        }
      }
    }

    if (controlsRef.current) {
      tempVec3.copy(controlsRef.current.target);
      if (tempVec3.y < 0) {
        controlsRef.current.target.set(tempVec3.x, 0, tempVec3.z);
      }
      tempVec3B.copy(camera.position);
      if (tempVec3B.y < 0.1) {
        camera.position.y = 0.1;
      }
    }
  });

  const groundSize = getConfig('studioGroundSize');
  const shadowExtent = getConfig('sunShadowExtent');
  const shadowMapSize = getConfig('sunShadowMapSize');
  const showGrid = getConfig('showGrid');

  return (
    <group>
      {/* Balanced Neutral Studio 3-Point Lighting Rig */}
      <ambientLight
        color={getConfig('ambientColor')}
        intensity={getConfig('ambientIntensity')}
      />
      <hemisphereLight
        color={getConfig('hemiSkyColor')}
        groundColor={getConfig('hemiGroundColor')}
        intensity={getConfig('hemiIntensity')}
      />
      <directionalLight
        position={KEY_LIGHT_POS}
        color={getConfig('sunColor')}
        intensity={getConfig('sunIntensity')}
        castShadow
        shadow-mapSize={[shadowMapSize, shadowMapSize]}
        shadow-camera-near={0.5}
        shadow-camera-far={35}
        shadow-camera-left={-shadowExtent}
        shadow-camera-right={shadowExtent}
        shadow-camera-top={shadowExtent}
        shadow-camera-bottom={-shadowExtent}
        shadow-bias={-0.0005}
        shadow-normalBias={0.02}
      />
      <directionalLight
        position={FILL_LIGHT_POS}
        color={getConfig('fillLightColor')}
        intensity={getConfig('fillLightIntensity')}
      />
      <directionalLight
        position={RIM_LIGHT_POS}
        color={getConfig('rimLightColor')}
        intensity={getConfig('rimLightIntensity')}
      />

      {/* Neutral studio ground plane (top surface at Y = 0, thickness 0.5) */}
      <mesh position={[0, -0.25, 0]} receiveShadow>
        <boxGeometry args={[groundSize, 0.5, groundSize]} />
        <meshStandardMaterial
          color={getConfig('studioGroundColor')}
          roughness={0.92}
          metalness={0.0}
        />
      </mesh>
      {showGrid && (
        <gridHelper
          args={[
            groundSize,
            groundSize,
            getConfig('studioGridCenterColor'),
            getConfig('studioGridColor'),
          ]}
          position={[0, 0.002, 0]}
        />
      )}

      <fog
        attach="fog"
        args={[getConfig('backgroundColor'), groundSize * 0.45, groundSize * 1.1]}
      />

      {/* Strict external GLB mount: renders ONLY CHAR_JAKE_TOY_RIGGED.glb */}
      {loadedAsset && (
        <group ref={modelGroupRef} position={[0, loadedAsset.yOffset, 0]}>
          <primitive object={loadedAsset.scene} />
          {loadedAsset.rig.skeletonHelper && (
            <primitive object={loadedAsset.rig.skeletonHelper} />
          )}
        </group>
      )}

      {/* Temporary visual-only shopping cart shown exclusively in CART PULL [5] */}
      {loadedAsset && cartMetrics && (
        <TestShoppingCart
          ref={cartGroupRef}
          visible={animMode === 'CART_PULL'}
          handleHeight={cartMetrics.handleHeight}
          width={cartMetrics.cartWidth}
          length={cartMetrics.cartLength}
          handleRadius={cartMetrics.handleRadius}
          gripLocalX={cartMetrics.gripLocalX}
          gripAnchorRef={cartGripAnchorRef}
          wheelRefs={cartWheelRefs}
        />
      )}

      <OrbitControls
        ref={controlsRef}
        makeDefault
        enabled={!paused}
        enableDamping
        dampingFactor={getConfig('orbitDampingFactor')}
        enableRotate
        enableZoom
        enablePan
        minDistance={getConfig('minOrbitDistance')}
        maxDistance={getConfig('maxOrbitDistance')}
        maxPolarAngle={Math.PI * 0.495}
        target={activePoseRef.current.target}
      />
    </group>
  );
}

/**
 * Synchronously probes whether the browser can allocate a WebGL2 context and
 * releases it cleanly so Canvas never hits an uncaught configure() rejection.
 */
function canCreateWebGLContext(): boolean {
  if (typeof document === 'undefined') return true;
  try {
    const probeCanvas = document.createElement('canvas');
    probeCanvas.width = 1;
    probeCanvas.height = 1;
    const gl = probeCanvas.getContext('webgl2');
    if (!gl) return false;
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    probeCanvas.width = 0;
    probeCanvas.height = 0;
    return true;
  } catch {
    return false;
  }
}

function WebGlUnavailableFallback() {
  return (
    <div
      role="alert"
      className="w-full h-full flex items-center justify-center bg-zinc-200 text-zinc-800 p-6 text-center text-sm font-medium">
      WebGL2 graphics are unavailable on this device or browser tab.
    </div>
  );
}

const WEBGL_CONTEXT_ERROR_RE = /webgl2? context/i;

interface CanvasErrorBoundaryProps {
  readonly children: React.ReactNode;
}

interface CanvasErrorBoundaryState {
  readonly error: Error | null;
}

class CanvasErrorBoundary extends Component {
  declare readonly props: CanvasErrorBoundaryProps;
  state: CanvasErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): CanvasErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error): void {
    if (WEBGL_CONTEXT_ERROR_RE.test(error?.message ?? '')) {
      console.error(error);
    }
  }

  render(): React.ReactNode {
    const { error } = this.state;
    if (error) {
      if (!WEBGL_CONTEXT_ERROR_RE.test(error.message ?? '')) {
        throw error;
      }
      return <WebGlUnavailableFallback />;
    }
    return this.props.children;
  }
}

/** Crisp nearest-neighbor reduced-resolution 3D pixel-art render pass. */
function PixelArtPass({
  pixelMode,
  onRenderInfoChange,
}: {
  readonly pixelMode: PixelationMode;
  readonly onRenderInfoChange?: (info: PixelRenderInfo) => void;
}): null {
  const { gl, scene, camera, size, viewport, invalidate } = useThree();
  const modeRef = useRef<PixelationMode>(pixelMode);
  modeRef.current = pixelMode;

  const pipeline = useMemo(() => {
    const webglCtx = gl.getContext();
    const supportsHalfFloat =
      gl.capabilities.isWebGL2 &&
      Boolean(
        webglCtx.getExtension('EXT_color_buffer_float') ||
          webglCtx.getExtension('EXT_color_buffer_half_float'),
      );

    const createTarget = (type: THREE.TextureDataType) => {
      const target = new THREE.WebGLRenderTarget(320, 180, {
        minFilter: THREE.NearestFilter,
        magFilter: THREE.NearestFilter,
        wrapS: THREE.ClampToEdgeWrapping,
        wrapT: THREE.ClampToEdgeWrapping,
        generateMipmaps: false,
        depthBuffer: true,
        stencilBuffer: false,
        type,
      });
      target.texture.colorSpace = THREE.LinearSRGBColorSpace;
      return target;
    };

    let rt = createTarget(
      supportsHalfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType,
    );

    if (supportsHalfFloat) {
      gl.setRenderTarget(rt);
      const status = webglCtx.checkFramebufferStatus(webglCtx.FRAMEBUFFER);
      gl.setRenderTarget(null);
      if (status !== webglCtx.FRAMEBUFFER_COMPLETE) {
        rt.dispose();
        rt = createTarget(THREE.UnsignedByteType);
      }
    }

    const blitScene = new THREE.Scene();
    const blitCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const blitGeo = new THREE.PlaneGeometry(2, 2);
    const blitMat = new THREE.MeshBasicMaterial({
      map: rt.texture,
      toneMapped: true,
      depthTest: false,
      depthWrite: false,
    });
    const blitMesh = new THREE.Mesh(blitGeo, blitMat);
    blitMesh.frustumCulled = false;
    blitScene.add(blitMesh);

    return { rt, blitScene, blitCamera, blitGeo, blitMat };
  }, [gl]);

  useEffect(() => {
    return () => {
      if (gl?.domElement) gl.domElement.style.imageRendering = 'auto';
      pipeline.rt.dispose();
      pipeline.blitGeo.dispose();
      pipeline.blitMat.dispose();
    };
  }, [gl, pipeline]);

  useEffect(() => {
    const scale = PIXELATION_PRESETS[pixelMode].scale;
    const dpr = Math.max(1, viewport.dpr || 1);

    if (scale <= 1) {
      if (gl?.domElement) gl.domElement.style.imageRendering = 'auto';
      onRenderInfoChange?.({
        mode: pixelMode,
        scale: 1,
        width: Math.max(1, Math.round(size.width * dpr)),
        height: Math.max(1, Math.round(size.height * dpr)),
      });
    } else {
      const rtW = Math.max(48, Math.round(size.width / scale));
      const rtH = Math.max(48, Math.round(size.height / scale));
      if (pipeline.rt.width !== rtW || pipeline.rt.height !== rtH) {
        pipeline.rt.setSize(rtW, rtH);
      }
      if (gl?.domElement) gl.domElement.style.imageRendering = 'pixelated';
      onRenderInfoChange?.({ mode: pixelMode, scale, width: rtW, height: rtH });
    }
    invalidate();
  }, [
    gl,
    invalidate,
    onRenderInfoChange,
    pipeline,
    pixelMode,
    size.height,
    size.width,
    viewport.dpr,
  ]);

  useFrame(() => {
    const scale = PIXELATION_PRESETS[modeRef.current].scale;
    if (scale <= 1) {
      gl.setRenderTarget(null);
      gl.render(scene, camera);
      return;
    }
    gl.setRenderTarget(pipeline.rt);
    gl.clear(true, true, true);
    gl.render(scene, camera);
    gl.setRenderTarget(null);
    gl.render(pipeline.blitScene, pipeline.blitCamera);
  }, 1);

  return null;
}

function CanvasSleepInvalidator({
  paused,
  visible,
}: {
  readonly paused: boolean;
  readonly visible: boolean;
}): null {
  const invalidate = useThree((state) => state.invalidate);
  const gl = useThree((state) => state.gl);
  const clock = useThree((state) => state.clock);
  const frameloop = useThree((state) => state.frameloop);
  const maxElapsedRef = useRef(0);
  const prevFrameloopRef = useRef(frameloop);

  useFrame((state, delta) => {
    const frameClock = state?.clock;
    if (typeof frameClock?.elapsedTime !== 'number') return;
    if (frameClock.elapsedTime < maxElapsedRef.current) {
      const safeDelta = Number.isFinite(delta)
        ? Math.min(Math.max(delta, 0), 0.1)
        : 0;
      frameClock.elapsedTime = maxElapsedRef.current + safeDelta;
    }
    maxElapsedRef.current = frameClock.elapsedTime;
  }, -100);

  useEffect(() => {
    if (
      typeof clock?.elapsedTime === 'number' &&
      clock.elapsedTime < maxElapsedRef.current
    ) {
      clock.elapsedTime = maxElapsedRef.current;
    }
    const prevFrameloop = prevFrameloopRef.current;
    prevFrameloopRef.current = frameloop;
    if (!visible || frameloop === 'never' || typeof invalidate !== 'function') {
      return;
    }
    if (paused || prevFrameloop !== 'always') invalidate();
    if (!paused) return;
    const canvas = gl?.domElement;
    if (
      typeof canvas?.addEventListener !== 'function' ||
      typeof canvas.removeEventListener !== 'function'
    ) {
      return;
    }
    const handleContextRestored = () => {
      invalidate();
    };
    canvas.addEventListener('webglcontextrestored', handleContextRestored);
    return () => {
      canvas.removeEventListener('webglcontextrestored', handleContextRestored);
    };
  }, [clock, frameloop, gl, invalidate, paused, visible]);

  return null;
}

export interface GameProps {
  gameState: GameState;
  setGameState: React.Dispatch<React.SetStateAction<GameState>>;
  exitChat: (payload: Record<string, unknown>) => Promise<void>;
  gameStateRef: React.MutableRefObject<GameState>;
  externalInputRef?: React.MutableRefObject<InputSnapshot>;
  isPaused: boolean;
  animMode: CharacterAnimMode;
  pixelMode: PixelationMode;
  showSkeleton: boolean;
  reloadToken: number;
  resetCameraToken: number;
  onLoadStateChange: (state: GlbLoadState) => void;
  onPixelRenderInfoChange?: (info: PixelRenderInfo) => void;
}

/**
 * Main 3D Studio Viewport rendering CHAR_JAKE_TOY_RIGGED.glb directly from GitHub.
 */
export function Game({
  externalInputRef,
  isPaused,
  animMode,
  pixelMode,
  showSkeleton,
  reloadToken,
  resetCameraToken,
  onLoadStateChange,
  onPixelRenderInfoChange,
}: GameProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useInput(containerRef, { enabled: true, externalInputRef });
  const [webGlAvailable, setWebGlAvailable] = useState(canCreateWebGLContext);
  const isPageVisible = usePageVisibility();

  const pgWindow =
    typeof window !== 'undefined' ? (window as PlaygroundWindow) : undefined;
  const isHeadlessRenderThrottled =
    pgWindow?.__PLAYGROUND_RENDER_ON_CAPTURE__ === true ||
    typeof pgWindow?.__PLAYGROUND_WRAP_WEBGL_RENDERER__ === 'function';

  const initialCamera = useMemo(
    () => ({
      fov: getConfig('fov'),
      near: 0.05,
      far: 200,
      position: [
        getConfig('cameraX'),
        getConfig('cameraY'),
        getConfig('cameraZ'),
      ] as [number, number, number],
    }),
    [],
  );

  const sceneConfig = useMemo(
    () => ({
      background: new THREE.Color(getConfig('backgroundColor')),
    }),
    [],
  );

  const createGlRenderer = useCallback(
    (defaultProps: Record<string, unknown>) => {
      try {
        const context =
          !defaultProps.context &&
          defaultProps.canvas instanceof HTMLCanvasElement
            ? (defaultProps.canvas.getContext('webgl2', {
                alpha: false,
                antialias: true,
                powerPreference: 'high-performance',
                preserveDrawingBuffer: false,
              }) ?? undefined)
            : undefined;
        const renderer = new THREE.WebGLRenderer({
          ...defaultProps,
          ...(context ? { context } : {}),
          alpha: false,
          antialias: true,
          powerPreference: 'high-performance',
          preserveDrawingBuffer: false,
        });
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = getConfig('toneMappingExposure');
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        return renderer;
      } catch (err) {
        console.error(err);
        setWebGlAvailable(false);
        return new Promise<never>(() => {});
      }
    },
    [],
  );

  return (
    <div ref={containerRef} className="w-full h-full canvas-wrapper">
      {webGlAvailable ? (
        <CanvasErrorBoundary>
          <Canvas
            className="w-full h-full block"
            frameloop={
              !isPageVisible
                ? 'never'
                : isPaused && !isHeadlessRenderThrottled
                  ? 'demand'
                  : 'always'
            }
            shadows
            dpr={[1, 1.5]}
            camera={initialCamera}
            gl={createGlRenderer}
            scene={sceneConfig}>
            <CanvasSleepInvalidator paused={isPaused} visible={isPageVisible} />
            <PixelArtPass
              pixelMode={pixelMode}
              onRenderInfoChange={onPixelRenderInfoChange}
            />
            <Suspense fallback={null}>
              <StudioScene
                modelUrl={getConfig('modelUrl')}
                animMode={animMode}
                showSkeleton={showSkeleton}
                reloadToken={reloadToken}
                resetCameraToken={resetCameraToken}
                paused={isPaused}
                onLoadStateChange={onLoadStateChange}
                inputRef={inputRef}
              />
            </Suspense>
          </Canvas>
        </CanvasErrorBoundary>
      ) : (
        <WebGlUnavailableFallback />
      )}
    </div>
  );
}
