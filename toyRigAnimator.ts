import * as THREE from 'three';
import type { CharacterAnimMode } from './types';

/** Canonical core humanoid bone keys supported across Mixamo, Blender, and custom toy rigs. */
export type CoreBoneKey =
  | 'Hips'
  | 'Spine'
  | 'Spine1'
  | 'Spine2'
  | 'Neck'
  | 'Head'
  | 'LeftShoulder'
  | 'RightShoulder'
  | 'LeftArm'
  | 'RightArm'
  | 'LeftForeArm'
  | 'RightForeArm'
  | 'LeftHand'
  | 'RightHand'
  | 'LeftUpLeg'
  | 'RightUpLeg'
  | 'LeftLeg'
  | 'RightLeg'
  | 'LeftFoot'
  | 'RightFoot'
  | 'LeftToeBase'
  | 'RightToeBase';

export type FingerName = 'thumb' | 'index' | 'middle' | 'ring' | 'pinky';
export type HandSide = 'Left' | 'Right';

export interface RigBoneRef {
  bone: THREE.Bone;
  restLocalPos: THREE.Vector3;
  restLocalQuat: THREE.Quaternion;
  restLocalScale: THREE.Vector3;
  restWorldPos: THREE.Vector3;
  restWorldQuat: THREE.Quaternion;
  parentRestWorldQuat: THREE.Quaternion;
}

/** Anatomical rest-space metadata for a single hand and its finger chains. */
export interface HandRig {
  side: HandSide;
  restHandDir: THREE.Vector3;
  restPalmNormal: THREE.Vector3;
  restAcrossDir: THREE.Vector3;
  restFingerCurlAxis: THREE.Vector3;
  restFingerSplayAxis: THREE.Vector3;
  restThumbOpposeAxis: THREE.Vector3;
  restThumbFlexAxis: THREE.Vector3;
  restThumbFistAxis: THREE.Vector3;
  restThumbOverFistAxis: THREE.Vector3;
  restForeArmDir: THREE.Vector3;
  palmLength: number;
  fingers: Record<FingerName, RigBoneRef[]>;
  mappedFingerJoints: number;
}

/** Reusable anatomical hand pose definition (curl angles in radians + MCP lateral spread/convergence). */
export interface HandPosePreset {
  readonly id: 'open' | 'relaxed' | 'jog_fist' | 'closed_fist' | 'cart_grip';
  readonly curl: Record<FingerName, readonly [number, number, number]>;
  readonly splay: Record<FingerName, number>;
  readonly thumbMode: 'relaxed' | 'fist';
}

/** Reusable pose snapshot buffer for smooth, interruptible cross-fade transitions. */
export interface RigPoseSnapshot {
  positions: THREE.Vector3[];
  quaternions: THREE.Quaternion[];
  rootYDelta: number;
}

export interface ToyRig {
  root: THREE.Object3D;
  bones: Record<CoreBoneKey, RigBoneRef | null>;
  hands: Record<HandSide, HandRig | null>;
  allRestBones: RigBoneRef[];
  mappedCount: number;
  totalBoneCount: number;
  fingerBoneCount: number;
  toeBoneCount: number;
  mappedBoneNames: string[];
  rigDetected: boolean;
  bindPoseLabel: string;
  /** Orthonormal model basis: [charLeft, charUp, charForward]. */
  charLeft: THREE.Vector3;
  charUp: THREE.Vector3;
  charForward: THREE.Vector3;
  basisQuat: THREE.Quaternion;
  invBasisQuat: THREE.Quaternion;
  /** Measured rest-pose arm vectors & exact lengths for analytical IK. */
  restLeftArmDir: THREE.Vector3;
  restRightArmDir: THREE.Vector3;
  restRightUpperArmLen: number;
  restRightForeArmLen: number;
  restRightForeArmDir: THREE.Vector3;
  restRightShoulderLocal: THREE.Vector3;
  /** Height & exact foot/shoe resting bounds relative to root. */
  charHeight: number;
  restYOffset: number;
  restLeftFootY: number;
  restRightFootY: number;
  restLeftToeY: number;
  restRightToeY: number;
  /** Distance from foot bone down to sneaker sole (prevents sinking or floating!). */
  leftSoleDrop: number;
  rightSoleDrop: number;
  hipsParentInvWorldMatrix: THREE.Matrix4;
  /** Optional debug dot refs mounted directly at joints. */
  skeletonHelper: THREE.SkeletonHelper | null;
}

/** Shared shopping-cart metrics calibrated strictly from Jake's measured arm reach. */
export interface CartPullMetrics {
  handleHeight: number;
  cartWidth: number;
  cartLength: number;
  handleRadius: number;
  wheelRadius: number;
  cartLateralOffset: number;
  gripLocalX: number;
  baseHandleBackDist: number;
}

const FINGER_BONE_RE = /thumb|index|middle|ring|pinky|finger/i;
const FINGER_NAMES: readonly FingerName[] = [
  'thumb',
  'index',
  'middle',
  'ring',
  'pinky',
];

const WALK_FREQ_HZ = 0.94; // natural upbeat walk (~1.88 steps/sec)
const JOG_FREQ_HZ = 1.38; // energetic arcade jog (~2.76 steps/sec)
const CART_PULL_FREQ_HZ = 1.02; // natural purposeful cart-pull walk (~2.04 steps/sec)

/** Normalizes Mixamo, Blender (.L/.R), Rigify, and custom toy bone names. */
function normalizeBoneName(raw: string): string {
  let s = raw.trim();
  const colonIdx = s.lastIndexOf(':');
  if (colonIdx !== -1) s = s.slice(colonIdx + 1);
  const pipeIdx = s.lastIndexOf('|');
  if (pipeIdx !== -1) s = s.slice(pipeIdx + 1);
  // Strip Blender numeric dup suffix like ".001"
  s = s.replace(/\.\d+$/, '');
  // Convert trailing .L / .R / _L / _R / -L / -R into explicit prefix for clean matching
  const sideSuffix = s.match(/^(.+?)[._-]([lr])$/i);
  if (sideSuffix) {
    const base = sideSuffix[1];
    const side = sideSuffix[2].toLowerCase() === 'l' ? 'left' : 'right';
    s = `${side}${base}`;
  }
  s = s.replace(/^mixamorig\d*_?/i, '');
  s = s.replace(/^(def|org|mch|fk|ik|bip\d*|jnt|bone)[._-]/i, '');
  return s.replace(/[\s_.-]+/g, '').toLowerCase();
}

const BONE_ALIASES: Record<CoreBoneKey, string[]> = {
  Hips: ['hips', 'pelvis', 'hip', 'rootbone', 'cog'],
  Spine: ['spine', 'spine0', 'waist', 'lowerback', 'abdomen'],
  Spine1: ['spine1', 'spine01', 'midspine', 'chestlower'],
  Spine2: ['spine2', 'spine02', 'chest', 'upperchest', 'torso', 'upperbody'],
  Neck: ['neck', 'neck1', 'neck01'],
  Head: ['head', 'skull'],
  LeftShoulder: ['leftshoulder', 'leftclavicle', 'claviclel', 'shoulderl'],
  RightShoulder: ['rightshoulder', 'rightclavicle', 'clavicler', 'shoulderr'],
  LeftArm: ['leftarm', 'leftupperarm', 'leftuparm', 'leftbicep', 'upperarml', 'arml'],
  RightArm: ['rightarm', 'rightupperarm', 'rightuparm', 'rightbicep', 'upperarmr', 'armr'],
  LeftForeArm: ['leftforearm', 'leftlowerarm', 'leftelbow', 'lowerarml', 'forearml'],
  RightForeArm: ['rightforearm', 'rightlowerarm', 'rightelbow', 'lowerarmr', 'forearmr'],
  LeftHand: ['lefthand', 'leftwrist', 'leftpalm', 'wristl', 'handl'],
  RightHand: ['righthand', 'rightwrist', 'rightpalm', 'wristr', 'handr'],
  LeftUpLeg: ['leftupleg', 'leftthigh', 'leftupperleg', 'leftlegupper', 'lefthip', 'thighl', 'uplegl'],
  RightUpLeg: ['rightupleg', 'rightthigh', 'rightupperleg', 'rightlegupper', 'righthip', 'thighr', 'uplegr'],
  LeftLeg: ['leftleg', 'leftshin', 'leftcalf', 'leftlowerleg', 'leftknee', 'calfl', 'legl'],
  RightLeg: ['rightleg', 'rightshin', 'rightcalf', 'rightlowerleg', 'rightknee', 'calfr', 'legr'],
  LeftFoot: ['leftfoot', 'leftankle', 'leftshoe', 'footl'],
  RightFoot: ['rightfoot', 'rightankle', 'rightshoe', 'footr'],
  LeftToeBase: ['lefttoebase', 'lefttoe', 'lefttoes', 'leftball', 'toebasel'],
  RightToeBase: ['righttoebase', 'righttoe', 'righttoes', 'rightball', 'toebaser'],
};

const CORE_BONE_KEYS = Object.keys(BONE_ALIASES) as CoreBoneKey[];

function makeRigBoneRef(bone: THREE.Bone): RigBoneRef {
  const restWorldPos = new THREE.Vector3();
  const restWorldQuat = new THREE.Quaternion();
  const parentRestWorldQuat = new THREE.Quaternion();
  bone.getWorldPosition(restWorldPos);
  bone.getWorldQuaternion(restWorldQuat);
  if (bone.parent) {
    bone.parent.getWorldQuaternion(parentRestWorldQuat);
  }
  return {
    bone,
    restLocalPos: bone.position.clone(),
    restLocalQuat: bone.quaternion.clone(),
    restLocalScale: bone.scale.clone(),
    restWorldPos,
    restWorldQuat,
    parentRestWorldQuat,
  };
}

/** Finds ordered finger phalange chains (1..3) ignoring tip/end nubs. */
function findFingerChain(
  byNormName: Map<string, RigBoneRef>,
  side: HandSide,
  finger: FingerName,
): RigBoneRef[] {
  const sidePrefix = side.toLowerCase();
  const shortSide = side === 'Left' ? 'l' : 'r';
  const chain: RigBoneRef[] = [];

  for (let seg = 1; seg <= 3; seg++) {
    const candidates = [
      `${sidePrefix}hand${finger}${seg}`,
      `${sidePrefix}${finger}${seg}`,
      `${sidePrefix}hand${finger}0${seg}`,
      `${sidePrefix}${finger}0${seg}`,
      `hand${finger}${seg}${shortSide}`,
      `${finger}${seg}${shortSide}`,
      `f${finger}${seg}${shortSide}`,
      `${sidePrefix}finger${finger}${seg}`,
    ];
    let found: RigBoneRef | null = null;
    for (const alias of candidates) {
      const ref = byNormName.get(alias);
      if (ref) {
        found = ref;
        break;
      }
    }
    if (found) chain.push(found);
  }

  // Fallback for single-bone simplified finger rigs (e.g., LeftThumb, LeftIndex)
  if (chain.length === 0) {
    const singles = [
      `${sidePrefix}hand${finger}`,
      `${sidePrefix}${finger}`,
      `${finger}${shortSide}`,
    ];
    for (const alias of singles) {
      const ref = byNormName.get(alias);
      if (ref) {
        chain.push(ref);
        break;
      }
    }
  }

  return chain;
}

/**
 * Computes exact anatomical hand axes (direction, palm normal, knuckle axis,
 * curl, splay, and separate thumb axes) directly from rest world joint positions.
 */
function buildHandRig(
  side: HandSide,
  handBone: RigBoneRef | null,
  foreArmBone: RigBoneRef | null,
  byNormName: Map<string, RigBoneRef>,
  charForward: THREE.Vector3,
  charUp: THREE.Vector3,
  fallbackArmDir: THREE.Vector3,
): HandRig | null {
  if (!handBone) return null;

  const fingers: Record<FingerName, RigBoneRef[]> = {
    thumb: findFingerChain(byNormName, side, 'thumb'),
    index: findFingerChain(byNormName, side, 'index'),
    middle: findFingerChain(byNormName, side, 'middle'),
    ring: findFingerChain(byNormName, side, 'ring'),
    pinky: findFingerChain(byNormName, side, 'pinky'),
  };

  let mappedFingerJoints = 0;
  for (const fname of FINGER_NAMES) {
    mappedFingerJoints += fingers[fname].length;
  }

  // 1. Forearm axis (elbow -> wrist)
  const restForeArmDir = fallbackArmDir.clone().normalize();
  if (foreArmBone) {
    const fa = new THREE.Vector3().subVectors(
      handBone.restWorldPos,
      foreArmBone.restWorldPos,
    );
    if (fa.lengthSq() > 1e-6) restForeArmDir.copy(fa.normalize());
  }

  // 2. Hand direction & palm length (wrist -> average proximal knuckle)
  const restHandDir = restForeArmDir.clone();
  const knuckleAvg = new THREE.Vector3();
  let knuckleCount = 0;
  for (const fname of ['index', 'middle', 'ring', 'pinky'] as const) {
    const base = fingers[fname][0];
    if (base) {
      knuckleAvg.add(base.restWorldPos);
      knuckleCount += 1;
    }
  }
  let palmLength = 0.085;
  if (knuckleCount > 0) {
    knuckleAvg.multiplyScalar(1 / knuckleCount);
    const hd = new THREE.Vector3().subVectors(knuckleAvg, handBone.restWorldPos);
    const len = hd.length();
    if (len > 1e-4) {
      palmLength = len;
      restHandDir.copy(hd.normalize());
    }
  }

  // 3. Knuckle lateral axis (pinky -> index), orthogonalized against restHandDir
  const restAcrossDir = new THREE.Vector3();
  const indexBase = fingers.index[0];
  const pinkyBase = fingers.pinky[0];
  if (indexBase && pinkyBase) {
    restAcrossDir.subVectors(indexBase.restWorldPos, pinkyBase.restWorldPos);
  } else if (fingers.thumb[0] && fingers.middle[0]) {
    restAcrossDir.subVectors(
      fingers.thumb[0].restWorldPos,
      fingers.middle[0].restWorldPos,
    );
  } else {
    restAcrossDir.copy(charForward);
  }
  restAcrossDir.addScaledVector(restHandDir, -restAcrossDir.dot(restHandDir));
  if (restAcrossDir.lengthSq() < 1e-6) {
    restAcrossDir.copy(charForward);
    restAcrossDir.addScaledVector(restHandDir, -restAcrossDir.dot(restHandDir));
    if (restAcrossDir.lengthSq() < 1e-6) {
      restAcrossDir.copy(charUp);
      restAcrossDir.addScaledVector(restHandDir, -restAcrossDir.dot(restHandDir));
    }
  }
  restAcrossDir.normalize();

  // 4. Right-handed outward palm normal for both Left and Right hands
  const restPalmNormal = new THREE.Vector3();
  if (side === 'Left') {
    restPalmNormal.crossVectors(restHandDir, restAcrossDir).normalize();
    restAcrossDir.crossVectors(restPalmNormal, restHandDir).normalize();
  } else {
    restPalmNormal.crossVectors(restAcrossDir, restHandDir).normalize();
    restAcrossDir.crossVectors(restHandDir, restPalmNormal).normalize();
  }

  // 5. Finger curl axis (+angle curls restHandDir INTO restPalmNormal)
  const restFingerCurlAxis = new THREE.Vector3()
    .crossVectors(restHandDir, restPalmNormal)
    .normalize();

  // 6. Finger splay/fan axis (+angle spreads toward thumb/index)
  const restFingerSplayAxis = restPalmNormal.clone();
  if (side === 'Right') restFingerSplayAxis.negate();

  // 7. Distinct thumb opposition, flexion, and fist-wrap axes
  const thumbDir = restHandDir.clone();
  if (fingers.thumb.length >= 2) {
    const td = new THREE.Vector3().subVectors(
      fingers.thumb[1].restWorldPos,
      fingers.thumb[0].restWorldPos,
    );
    if (td.lengthSq() > 1e-6) thumbDir.copy(td.normalize());
  } else if (fingers.thumb[0]) {
    const td = new THREE.Vector3().subVectors(
      fingers.thumb[0].restWorldPos,
      handBone.restWorldPos,
    );
    if (td.lengthSq() > 1e-6) thumbDir.copy(td.normalize());
  }

  const thumbOpposeTarget = new THREE.Vector3()
    .addScaledVector(restPalmNormal, 0.52)
    .addScaledVector(restAcrossDir, -0.82)
    .addScaledVector(restHandDir, 0.24)
    .normalize();
  const restThumbOpposeAxis = new THREE.Vector3().crossVectors(
    thumbDir,
    thumbOpposeTarget,
  );
  if (restThumbOpposeAxis.lengthSq() < 1e-6) {
    restThumbOpposeAxis.copy(restFingerCurlAxis);
  } else {
    restThumbOpposeAxis.normalize();
  }

  const thumbFlexTarget = new THREE.Vector3()
    .addScaledVector(restPalmNormal, 0.78)
    .addScaledVector(restAcrossDir, -0.62)
    .normalize();
  const restThumbFlexAxis = new THREE.Vector3().crossVectors(
    thumbDir,
    thumbFlexTarget,
  );
  if (restThumbFlexAxis.lengthSq() < 1e-6) {
    restThumbFlexAxis.copy(restFingerCurlAxis);
  } else {
    restThumbFlexAxis.normalize();
  }

  const thumbFistTarget = new THREE.Vector3()
    .addScaledVector(restPalmNormal, 0.68)
    .addScaledVector(restAcrossDir, -0.71)
    .addScaledVector(restHandDir, 0.16)
    .normalize();
  const restThumbFistAxis = new THREE.Vector3().crossVectors(
    thumbDir,
    thumbFistTarget,
  );
  if (restThumbFistAxis.lengthSq() < 1e-6) {
    restThumbFistAxis.copy(restThumbOpposeAxis);
  } else {
    restThumbFistAxis.normalize();
  }

  const thumbOverFistTarget = new THREE.Vector3()
    .addScaledVector(restPalmNormal, 0.34)
    .addScaledVector(restAcrossDir, -0.94)
    .normalize();
  const restThumbOverFistAxis = new THREE.Vector3().crossVectors(
    thumbDir,
    thumbOverFistTarget,
  );
  if (restThumbOverFistAxis.lengthSq() < 1e-6) {
    restThumbOverFistAxis.copy(restThumbFlexAxis);
  } else {
    restThumbOverFistAxis.normalize();
  }

  return {
    side,
    restHandDir,
    restPalmNormal,
    restAcrossDir,
    restFingerCurlAxis,
    restFingerSplayAxis,
    restThumbOpposeAxis,
    restThumbFlexAxis,
    restThumbFistAxis,
    restThumbOverFistAxis,
    restForeArmDir,
    palmLength,
    fingers,
    mappedFingerJoints,
  };
}

/**
 * Inspects CHAR_JAKE_TOY_RIGGED.glb's existing skeleton and caches every bone's
 * exact rest transform without modifying geometry, materials, scales, or weights.
 */
export function inspectToyRig(root: THREE.Object3D, box: THREE.Box3): ToyRig {
  root.updateMatrixWorld(true);

  const uniqueBones = new Set<THREE.Bone>();
  root.traverse((obj) => {
    if ((obj as THREE.Bone).isBone) {
      uniqueBones.add(obj as THREE.Bone);
    }
    const skinned = obj as THREE.SkinnedMesh;
    if (skinned.isSkinnedMesh && skinned.skeleton?.bones) {
      for (const b of skinned.skeleton.bones) {
        if (b) uniqueBones.add(b);
      }
    }
  });

  const allRestBones: RigBoneRef[] = [];
  const allByNormName = new Map<string, RigBoneRef>();
  const coreByNormName = new Map<string, RigBoneRef>();
  let fingerBoneCount = 0;

  for (const bone of uniqueBones) {
    const ref = makeRigBoneRef(bone);
    allRestBones.push(ref);
    const norm = normalizeBoneName(bone.name);
    if (!allByNormName.has(norm)) {
      allByNormName.set(norm, ref);
    }
    if (FINGER_BONE_RE.test(norm)) {
      fingerBoneCount += 1;
      continue;
    }
    if (!coreByNormName.has(norm)) {
      coreByNormName.set(norm, ref);
    }
  }

  const bones = {} as Record<CoreBoneKey, RigBoneRef | null>;
  const mappedBoneNames: string[] = [];
  let mappedCount = 0;

  for (const key of CORE_BONE_KEYS) {
    let found: RigBoneRef | null = null;
    for (const alias of BONE_ALIASES[key]) {
      const candidate = coreByNormName.get(alias);
      if (candidate) {
        found = candidate;
        break;
      }
    }
    bones[key] = found;
    if (found) {
      mappedCount += 1;
      mappedBoneNames.push(key);
    }
  }

  // Derive character-space right-handed basis: [charLeft, charUp, charForward]
  const charUp = new THREE.Vector3(0, 1, 0);
  const charLeft = new THREE.Vector3(1, 0, 0);

  const leftAnchor = bones.LeftArm ?? bones.LeftShoulder ?? bones.LeftUpLeg;
  const rightAnchor = bones.RightArm ?? bones.RightShoulder ?? bones.RightUpLeg;
  if (leftAnchor && rightAnchor) {
    const diff = new THREE.Vector3().subVectors(
      leftAnchor.restWorldPos,
      rightAnchor.restWorldPos,
    );
    diff.y = 0;
    if (diff.lengthSq() > 1e-6) charLeft.copy(diff.normalize());
  }

  const charForward = new THREE.Vector3()
    .crossVectors(charLeft, charUp)
    .normalize();
  if (charForward.lengthSq() < 1e-6) charForward.set(0, 0, 1);

  const basisMatrix = new THREE.Matrix4().makeBasis(
    charLeft,
    charUp,
    charForward,
  );
  const basisQuat = new THREE.Quaternion().setFromRotationMatrix(basisMatrix);
  const invBasisQuat = basisQuat.clone().invert();

  // Measure actual rest arm directions & exact bone lengths for 2-bone IK
  const downVec = new THREE.Vector3(0, -1, 0);
  const restLeftArmDir = charLeft.clone();
  const restRightArmDir = charLeft.clone().negate();
  let restRightUpperArmLen = 0.25;
  let restRightForeArmLen = 0.23;
  const restRightForeArmDir = charLeft.clone().negate();

  if (bones.LeftArm && bones.LeftForeArm) {
    const d = new THREE.Vector3().subVectors(
      bones.LeftForeArm.restWorldPos,
      bones.LeftArm.restWorldPos,
    );
    if (d.lengthSq() > 1e-6) restLeftArmDir.copy(d.normalize());
  }
  if (bones.RightArm && bones.RightForeArm) {
    const d = new THREE.Vector3().subVectors(
      bones.RightForeArm.restWorldPos,
      bones.RightArm.restWorldPos,
    );
    const len = d.length();
    if (len > 1e-4) {
      restRightUpperArmLen = len;
      restRightArmDir.copy(d.normalize());
    }
  }
  if (bones.RightForeArm && bones.RightHand) {
    const d = new THREE.Vector3().subVectors(
      bones.RightHand.restWorldPos,
      bones.RightForeArm.restWorldPos,
    );
    const len = d.length();
    if (len > 1e-4) {
      restRightForeArmLen = len;
      restRightForeArmDir.copy(d.normalize());
    }
  }

  // Build anatomical hand/finger rigs directly from exported hand joints
  const hands: Record<HandSide, HandRig | null> = {
    Left: buildHandRig(
      'Left',
      bones.LeftHand,
      bones.LeftForeArm,
      allByNormName,
      charForward,
      charUp,
      restLeftArmDir,
    ),
    Right: buildHandRig(
      'Right',
      bones.RightHand,
      bones.RightForeArm,
      allByNormName,
      charForward,
      charUp,
      restRightArmDir,
    ),
  };

  const leftAngleDeg = THREE.MathUtils.radToDeg(restLeftArmDir.angleTo(downVec));
  const rightAngleDeg = THREE.MathUtils.radToDeg(restRightArmDir.angleTo(downVec));
  const avgArmDeg = 0.5 * (leftAngleDeg + rightAngleDeg);
  const bindPoseLabel =
    avgArmDeg > 70
      ? 'T-Pose'
      : avgArmDeg > 28
        ? 'A-Pose'
        : 'Relaxed Pose';

  const charHeight =
    !box.isEmpty() && Number.isFinite(box.max.y - box.min.y)
      ? Math.max(0.4, box.max.y - box.min.y)
      : 1.75;
  const restYOffset =
    !box.isEmpty() && Number.isFinite(box.min.y) ? -box.min.y : 0;

  const restRootWorldPos = new THREE.Vector3();
  root.getWorldPosition(restRootWorldPos);
  const baseMinY = (box.isEmpty() ? 0 : box.min.y) - restRootWorldPos.y;
  const restLeftFootY = bones.LeftFoot
    ? bones.LeftFoot.restWorldPos.y - restRootWorldPos.y
    : baseMinY;
  const restRightFootY = bones.RightFoot
    ? bones.RightFoot.restWorldPos.y - restRootWorldPos.y
    : baseMinY;
  const restLeftToeY = bones.LeftToeBase
    ? bones.LeftToeBase.restWorldPos.y - restRootWorldPos.y
    : restLeftFootY;
  const restRightToeY = bones.RightToeBase
    ? bones.RightToeBase.restWorldPos.y - restRootWorldPos.y
    : restRightFootY;

  const leftSoleDrop = Math.max(0.015, restLeftFootY - baseMinY);
  const rightSoleDrop = Math.max(0.015, restRightFootY - baseMinY);
  const toeBoneCount =
    (bones.LeftToeBase ? 1 : 0) + (bones.RightToeBase ? 1 : 0);

  const hipsParentInvWorldMatrix = new THREE.Matrix4();
  if (bones.Hips?.bone.parent) {
    hipsParentInvWorldMatrix.copy(bones.Hips.bone.parent.matrixWorld).invert();
  }

  const restRightShoulderLocal = new THREE.Vector3(
    -0.18 * (charHeight / 1.75),
    charHeight * 0.80,
    0,
  );
  if (bones.RightArm) {
    const rel = new THREE.Vector3().subVectors(
      bones.RightArm.restWorldPos,
      restRootWorldPos,
    );
    restRightShoulderLocal.set(
      rel.dot(charLeft),
      bones.RightArm.restWorldPos.y - (box.isEmpty() ? restRootWorldPos.y : box.min.y),
      rel.dot(charForward),
    );
  }

  // Optional toggleable SkeletonHelper for rig inspection
  let skeletonHelper: THREE.SkeletonHelper | null = null;
  if (uniqueBones.size > 0) {
    skeletonHelper = new THREE.SkeletonHelper(root);
    skeletonHelper.visible = false;
  }

  const rigDetected = Boolean(
    bones.Hips &&
      bones.LeftUpLeg &&
      bones.RightUpLeg &&
      bones.LeftArm &&
      bones.RightArm,
  );

  return {
    root,
    bones,
    hands,
    allRestBones,
    mappedCount,
    totalBoneCount: uniqueBones.size,
    fingerBoneCount,
    toeBoneCount,
    mappedBoneNames,
    rigDetected,
    bindPoseLabel,
    charLeft,
    charUp,
    charForward,
    basisQuat,
    invBasisQuat,
    restLeftArmDir,
    restRightArmDir,
    restRightUpperArmLen,
    restRightForeArmLen,
    restRightForeArmDir,
    restRightShoulderLocal,
    charHeight,
    restYOffset,
    restLeftFootY,
    restRightFootY,
    restLeftToeY,
    restRightToeY,
    leftSoleDrop,
    rightSoleDrop,
    hipsParentInvWorldMatrix,
    skeletonHelper,
  };
}

/** Restores every single bone in the skeleton to its exact unmodified exported REST transform. */
export function resetRigToRestPose(rig: ToyRig): void {
  for (let i = 0; i < rig.allRestBones.length; i++) {
    const ref = rig.allRestBones[i];
    ref.bone.position.copy(ref.restLocalPos);
    ref.bone.quaternion.copy(ref.restLocalQuat);
    ref.bone.scale.copy(ref.restLocalScale);
  }
}

export function createRigPoseSnapshot(rig: ToyRig): RigPoseSnapshot {
  return {
    positions: rig.allRestBones.map((ref) => ref.restLocalPos.clone()),
    quaternions: rig.allRestBones.map((ref) => ref.restLocalQuat.clone()),
    rootYDelta: 0,
  };
}

export function captureRigPoseSnapshot(
  rig: ToyRig,
  currentRootYDelta: number,
  out: RigPoseSnapshot,
): void {
  for (let i = 0; i < rig.allRestBones.length; i++) {
    const bone = rig.allRestBones[i].bone;
    out.positions[i].copy(bone.position);
    out.quaternions[i].copy(bone.quaternion);
  }
  out.rootYDelta = currentRootYDelta;
}

const _vBlendPos = new THREE.Vector3();
const _qBlendQuat = new THREE.Quaternion();

export function blendRigFromSnapshot(
  rig: ToyRig,
  fromSnapshot: RigPoseSnapshot,
  targetRootYDelta: number,
  alpha: number,
): number {
  const w = THREE.MathUtils.clamp(alpha, 0, 1);
  if (w >= 0.9999) return targetRootYDelta;
  for (let i = 0; i < rig.allRestBones.length; i++) {
    const bone = rig.allRestBones[i].bone;
    _vBlendPos.copy(fromSnapshot.positions[i]).lerp(bone.position, w);
    bone.position.copy(_vBlendPos);
    _qBlendQuat.copy(fromSnapshot.quaternions[i]).slerp(bone.quaternion, w);
    bone.quaternion.copy(_qBlendQuat);
  }
  return THREE.MathUtils.lerp(fromSnapshot.rootYDelta, targetRootYDelta, w);
}

/** Computes shopping-cart dimensions strictly calibrated to Jake's measured shoulder & arm reach. */
export function getCartPullMetrics(rig: ToyRig): CartPullMetrics {
  const h = rig.charHeight;
  const armReach = Math.max(0.32, rig.restRightUpperArmLen + rig.restRightForeArmLen);
  const shoulderY = rig.restRightShoulderLocal.y;
  const shoulderRightX = rig.restRightShoulderLocal.x; // negative along charLeft
  const palmReach = rig.hands.Right ? rig.hands.Right.palmLength * 0.56 : 0.045;

  const cartWidth = h * 0.285;
  const cartLength = h * 0.44;
  const gripLocalX = -cartWidth * 0.22;
  const cartLateralOffset = shoulderRightX - gripLocalX - h * 0.02;

  // Handle height stays comfortably within ~78–86% reach envelope of Jake's right shoulder
  const handleHeight = THREE.MathUtils.clamp(
    shoulderY - armReach * 0.54,
    h * 0.46,
    h * 0.62,
  );
  const wheelRadius = Math.max(0.036, handleHeight * 0.062);
  const handleRadius = Math.max(0.015, h * 0.010);

  const expectedShoulderDrop = 0.026 * h;
  const dy = handleHeight - (shoulderY - expectedShoulderDrop);
  const dx = cartLateralOffset + gripLocalX - shoulderRightX;
  const comfortDist = armReach * 0.80 + palmReach * 0.45;
  const maxBackSq = Math.max(0.012, comfortDist * comfortDist - dy * dy - dx * dx);
  const baseHandleBackDist = THREE.MathUtils.clamp(
    Math.sqrt(maxBackSq) - rig.restRightShoulderLocal.z,
    armReach * 0.42,
    armReach * 0.72,
  );

  return {
    handleHeight,
    cartWidth,
    cartLength,
    handleRadius,
    wheelRadius,
    cartLateralOffset,
    gripLocalX,
    baseHandleBackDist,
  };
}

/**
 * Computes world origin, fallback grip anchor, and wheel spin angle for the
 * temporary test shopping cart placed strictly behind Jake facing his direction.
 */
export function computeCartPullTransform(
  rig: ToyRig,
  elapsedSec: number,
  outCartOrigin: THREE.Vector3,
  outHandleGripWorld: THREE.Vector3,
): { wheelAngle: number; handleBarAxis: THREE.Vector3 } {
  const m = getCartPullMetrics(rig);
  const pL = elapsedSec * Math.PI * 2 * CART_PULL_FREQ_HZ;
  const surgeBack = 0.008 * rig.charHeight * Math.sin(2 * pL - 0.5);
  const backDist = m.baseHandleBackDist + surgeBack;

  outCartOrigin
    .set(0, 0, 0)
    .addScaledVector(rig.charForward, -backDist)
    .addScaledVector(rig.charLeft, m.cartLateralOffset);

  outHandleGripWorld
    .copy(outCartOrigin)
    .addScaledVector(rig.charUp, m.handleHeight)
    .addScaledVector(rig.charLeft, m.gripLocalX);

  const speed = rig.charHeight * 0.96;
  const wheelAngle = (elapsedSec * speed) / m.wheelRadius;
  return { wheelAngle, handleBarAxis: rig.charLeft };
}

// ---------------------------------------------------------------------------
// Reusable Anatomical Hand Pose Presets (zero clawing, zero finger collapse)
// ---------------------------------------------------------------------------
export const HAND_POSES: Record<HandPosePreset['id'], HandPosePreset> = {
  open: {
    id: 'open',
    curl: {
      thumb: [0.06, 0.04, 0.03],
      index: [0.06, 0.07, 0.04],
      middle: [0.08, 0.09, 0.05],
      ring: [0.10, 0.11, 0.06],
      pinky: [0.12, 0.14, 0.08],
    },
    splay: { thumb: 0, index: 0.045, middle: 0.01, ring: -0.025, pinky: -0.055 },
    thumbMode: 'relaxed',
  },
  relaxed: {
    id: 'relaxed',
    curl: {
      thumb: [0.18, 0.14, 0.10],
      index: [0.24, 0.30, 0.16],
      middle: [0.32, 0.38, 0.22],
      ring: [0.40, 0.46, 0.25],
      pinky: [0.48, 0.54, 0.28],
    },
    splay: { thumb: 0, index: 0.02, middle: 0, ring: -0.01, pinky: -0.025 },
    thumbMode: 'relaxed',
  },
  jog_fist: {
    id: 'jog_fist',
    curl: {
      thumb: [0.44, 0.30, 0.20],
      index: [0.98, 1.08, 0.56],
      middle: [1.06, 1.16, 0.62],
      ring: [1.14, 1.24, 0.66],
      pinky: [1.20, 1.28, 0.70],
    },
    splay: { thumb: 0, index: -0.042, middle: -0.005, ring: 0.03, pinky: 0.06 },
    thumbMode: 'fist',
  },
  closed_fist: {
    id: 'closed_fist',
    curl: {
      thumb: [0.56, 0.48, 0.36],
      index: [1.44, 1.62, 0.92],
      middle: [1.50, 1.66, 0.96],
      ring: [1.54, 1.68, 1.00],
      pinky: [1.58, 1.70, 1.04],
    },
    splay: { thumb: 0, index: -0.068, middle: -0.01, ring: 0.045, pinky: 0.092 },
    thumbMode: 'fist',
  },
  cart_grip: {
    id: 'cart_grip',
    curl: {
      thumb: [0.58, 0.46, 0.34],
      index: [1.22, 1.34, 0.76],
      middle: [1.28, 1.38, 0.80],
      ring: [1.32, 1.42, 0.82],
      pinky: [1.36, 1.46, 0.86],
    },
    splay: { thumb: 0, index: -0.035, middle: 0, ring: 0.025, pinky: 0.052 },
    thumbMode: 'fist',
  },
};

// ---------------------------------------------------------------------------
// Pre-allocated scratch math objects (zero allocations inside useFrame loop)
// ---------------------------------------------------------------------------
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _qChar = new THREE.Quaternion();
const _qWorld = new THREE.Quaternion();
const _qWorld2 = new THREE.Quaternion();
const _qSwing = new THREE.Quaternion();
const _qTotal = new THREE.Quaternion();
const _qTargetWorld = new THREE.Quaternion();
const _qInvParent = new THREE.Quaternion();
const _qIdentity = new THREE.Quaternion();
const _qHipsPosed = new THREE.Quaternion();
const _qSpinePosed = new THREE.Quaternion();
const _qSpine1Posed = new THREE.Quaternion();
const _qSpine2Posed = new THREE.Quaternion();
const _qNeckPosed = new THREE.Quaternion();
const _qLeftShoulderPosed = new THREE.Quaternion();
const _qRightShoulderPosed = new THREE.Quaternion();
const _qLeftArmPosed = new THREE.Quaternion();
const _qRightArmPosed = new THREE.Quaternion();
const _qLeftForeArmPosed = new THREE.Quaternion();
const _qRightForeArmPosed = new THREE.Quaternion();
const _qLeftHandPosed = new THREE.Quaternion();
const _qRightHandPosed = new THREE.Quaternion();
const _qLeftUpLegPosed = new THREE.Quaternion();
const _qRightUpLegPosed = new THREE.Quaternion();
const _qLeftLegPosed = new THREE.Quaternion();
const _qRightLegPosed = new THREE.Quaternion();
const _qLeftFootPosed = new THREE.Quaternion();
const _qRightFootPosed = new THREE.Quaternion();
const _qHipsDelta = new THREE.Quaternion();
const _qSpineDelta = new THREE.Quaternion();
const _qSpine1Delta = new THREE.Quaternion();
const _qSpine2Delta = new THREE.Quaternion();
const _qNeckDelta = new THREE.Quaternion();
const _qHeadDelta = new THREE.Quaternion();
const _qLeftShoulderDelta = new THREE.Quaternion();
const _qRightShoulderDelta = new THREE.Quaternion();
const _qLeftArmDelta = new THREE.Quaternion();
const _qRightArmDelta = new THREE.Quaternion();
const _qLeftForeArmDelta = new THREE.Quaternion();
const _qRightForeArmDelta = new THREE.Quaternion();
const _qLeftHandDelta = new THREE.Quaternion();
const _qRightHandDelta = new THREE.Quaternion();
const _qLeftUpLegDelta = new THREE.Quaternion();
const _qRightUpLegDelta = new THREE.Quaternion();
const _qLeftLegDelta = new THREE.Quaternion();
const _qRightLegDelta = new THREE.Quaternion();
const _qLeftFootDelta = new THREE.Quaternion();
const _qRightFootDelta = new THREE.Quaternion();
const _qRollFix = new THREE.Quaternion();
const _qWristFlex = new THREE.Quaternion();
const _qWristDev = new THREE.Quaternion();
const _qSegCurl = new THREE.Quaternion();
const _qSegSplay = new THREE.Quaternion();
const _qChainDeltaA = new THREE.Quaternion();
const _qChainDeltaB = new THREE.Quaternion();
const _qChainPosedA = new THREE.Quaternion();
const _qChainPosedB = new THREE.Quaternion();
const _vTarget = new THREE.Vector3();
const _vOffsetWorld = new THREE.Vector3();
const _vOffsetLocal = new THREE.Vector3();
const _vPosCheckLF = new THREE.Vector3();
const _vPosCheckRF = new THREE.Vector3();
const _vPosCheckLT = new THREE.Vector3();
const _vPosCheckRT = new THREE.Vector3();
const _vForeArmAxis = new THREE.Vector3();
const _vCurPalm = new THREE.Vector3();
const _vTargetPalm = new THREE.Vector3();
const _vCross = new THREE.Vector3();
const _mRotOnly = new THREE.Matrix4();

// IK scratch math objects
const _vShoulderWorld = new THREE.Vector3();
const _vWristTargetWorld = new THREE.Vector3();
const _vToTarget = new THREE.Vector3();
const _vDir = new THREE.Vector3();
const _vPole = new THREE.Vector3();
const _vPoleProj = new THREE.Vector3();
const _vElbowWorld = new THREE.Vector3();
const _vUpperDir = new THREE.Vector3();
const _vForeDir = new THREE.Vector3();
const _vDesiredHandDir = new THREE.Vector3();
const _vDesiredPalmDir = new THREE.Vector3();
const _vDesiredAcrossDir = new THREE.Vector3();
const _qRightShoulderCurWorld = new THREE.Quaternion();
const _qIKArmDelta = new THREE.Quaternion();
const _qIKArmWorld = new THREE.Quaternion();
const _qIKForeBaseDelta = new THREE.Quaternion();
const _qIKForeDelta = new THREE.Quaternion();
const _qIKForeWorld = new THREE.Quaternion();
const _qIKHandWorld = new THREE.Quaternion();
const _qIKHandDelta = new THREE.Quaternion();
const _mRestHand = new THREE.Matrix4();
const _mTargetHand = new THREE.Matrix4();
const _mHandRotDelta = new THREE.Matrix4();

function charEulerToWorld(
  rig: ToyRig,
  pitchX: number,
  yawY: number,
  rollZ: number,
  out: THREE.Quaternion,
): THREE.Quaternion {
  _euler.set(pitchX, yawY, rollZ, 'YXZ');
  _qChar.setFromEuler(_euler);
  out.copy(rig.basisQuat).multiply(_qChar).multiply(rig.invBasisQuat);
  return out;
}

function applyBoneWorldDelta(
  ref: RigBoneRef | null,
  parentPosedWorldQuat: THREE.Quaternion,
  worldDelta: THREE.Quaternion,
  outPosedWorldQuat: THREE.Quaternion,
): THREE.Quaternion {
  if (!ref) {
    outPosedWorldQuat.copy(parentPosedWorldQuat);
    return outPosedWorldQuat;
  }
  _qTargetWorld.copy(worldDelta).multiply(ref.restWorldQuat);
  _qInvParent.copy(parentPosedWorldQuat).invert();
  ref.bone.quaternion.copy(_qInvParent).multiply(_qTargetWorld);
  outPosedWorldQuat.copy(_qTargetWorld);
  return outPosedWorldQuat;
}

function signedAngleAroundAxis(
  from: THREE.Vector3,
  to: THREE.Vector3,
  axis: THREE.Vector3,
): number {
  _vCross.crossVectors(from, to);
  return Math.atan2(_vCross.dot(axis), THREE.MathUtils.clamp(from.dot(to), -1, 1));
}

function applyHandPosePreset(
  handRig: HandRig | null,
  handDelta: THREE.Quaternion,
  handPosed: THREE.Quaternion,
  pose: HandPosePreset,
  elapsedPhase: number,
  curlPulseAmp: number,
): void {
  if (!handRig) return;

  for (let f = 0; f < FINGER_NAMES.length; f++) {
    const fname = FINGER_NAMES[f];
    const chain = handRig.fingers[fname];
    if (chain.length === 0) continue;

    const isThumb = fname === 'thumb';
    const useFistThumb = pose.thumbMode === 'fist';
    const splay = pose.splay[fname];
    const wave = Math.sin(elapsedPhase - f * 0.22);
    const pulseWeight = isThumb ? 0.5 : 0.85 + f * 0.08;

    let parentDelta = handDelta;
    let parentPosed = handPosed;

    for (let j = 0; j < chain.length; j++) {
      const targetDelta = j % 2 === 0 ? _qChainDeltaA : _qChainDeltaB;
      const targetPosed = j % 2 === 0 ? _qChainPosedA : _qChainPosedB;

      const restCurlAxis = isThumb
        ? useFistThumb
          ? j === 0
            ? handRig.restThumbFistAxis
            : handRig.restThumbOverFistAxis
          : j === 0
            ? handRig.restThumbOpposeAxis
            : handRig.restThumbFlexAxis
        : handRig.restFingerCurlAxis;

      const segWeight = j === 0 ? 0.9 : j === 1 ? 1.1 : 0.65;
      const segCurl = THREE.MathUtils.clamp(
        pose.curl[fname][j] + curlPulseAmp * pulseWeight * segWeight * wave,
        0,
        1.76,
      );

      _qSegCurl.setFromAxisAngle(restCurlAxis, segCurl);
      targetDelta.copy(parentDelta).multiply(_qSegCurl);

      if (!isThumb && j === 0 && Math.abs(splay) > 1e-4) {
        _qSegSplay.setFromAxisAngle(handRig.restFingerSplayAxis, splay);
        targetDelta.multiply(_qSegSplay);
      }

      applyBoneWorldDelta(chain[j], parentPosed, targetDelta, targetPosed);
      parentDelta = targetDelta;
      parentPosed = targetPosed;
    }
  }
}

function applyHandWristAndFingers(
  handRig: HandRig | null,
  foreArmRef: RigBoneRef | null,
  armPosedWorldQ: THREE.Quaternion,
  rawForeArmDelta: THREE.Quaternion,
  handRef: RigBoneRef | null,
  desiredPalmWorldDir: THREE.Vector3,
  wristFlexAngle: number,
  wristDevAngle: number,
  pose: HandPosePreset,
  elapsedPhase: number,
  curlPulseAmp: number,
  outForeArmDelta: THREE.Quaternion,
  outForeArmPosed: THREE.Quaternion,
  outHandDelta: THREE.Quaternion,
  outHandPosed: THREE.Quaternion,
): void {
  outForeArmDelta.copy(rawForeArmDelta);

  if (!handRig) {
    applyBoneWorldDelta(foreArmRef, armPosedWorldQ, outForeArmDelta, outForeArmPosed);
    outHandDelta.copy(outForeArmDelta);
    applyBoneWorldDelta(handRef, outForeArmPosed, outHandDelta, outHandPosed);
    return;
  }

  // Split palm pronation 80% forearm / 20% wrist to eliminate candy-wrapper twist
  _vForeArmAxis
    .copy(handRig.restForeArmDir)
    .applyQuaternion(outForeArmDelta)
    .normalize();
  _vCurPalm.copy(handRig.restPalmNormal).applyQuaternion(outForeArmDelta);
  _vCurPalm.addScaledVector(_vForeArmAxis, -_vCurPalm.dot(_vForeArmAxis));

  _vTargetPalm.copy(desiredPalmWorldDir);
  _vTargetPalm.addScaledVector(_vForeArmAxis, -_vTargetPalm.dot(_vForeArmAxis));

  let remainingWristRoll = 0;
  if (_vCurPalm.lengthSq() > 1e-6 && _vTargetPalm.lengthSq() > 1e-6) {
    _vCurPalm.normalize();
    _vTargetPalm.normalize();
    const totalRoll = THREE.MathUtils.clamp(
      signedAngleAroundAxis(_vCurPalm, _vTargetPalm, _vForeArmAxis),
      -1.75,
      1.75,
    );
    const foreArmRoll = totalRoll * 0.80;
    remainingWristRoll = THREE.MathUtils.clamp(totalRoll - foreArmRoll, -0.32, 0.32);
    _qRollFix.setFromAxisAngle(_vForeArmAxis, foreArmRoll);
    outForeArmDelta.premultiply(_qRollFix);
  }

  applyBoneWorldDelta(foreArmRef, armPosedWorldQ, outForeArmDelta, outForeArmPosed);

  outHandDelta.copy(outForeArmDelta);
  if (Math.abs(remainingWristRoll) > 1e-4) {
    _qRollFix.setFromAxisAngle(_vForeArmAxis, remainingWristRoll);
    outHandDelta.premultiply(_qRollFix);
  }
  if (Math.abs(wristFlexAngle) > 1e-4) {
    _qWristFlex.setFromAxisAngle(handRig.restFingerCurlAxis, wristFlexAngle);
    outHandDelta.multiply(_qWristFlex);
  }
  if (Math.abs(wristDevAngle) > 1e-4) {
    _qWristDev.setFromAxisAngle(handRig.restFingerSplayAxis, wristDevAngle);
    outHandDelta.multiply(_qWristDev);
  }
  applyBoneWorldDelta(handRef, outForeArmPosed, outHandDelta, outHandPosed);

  applyHandPosePreset(
    handRig,
    outHandDelta,
    outHandPosed,
    pose,
    elapsedPhase,
    curlPulseAmp,
  );
}

/**
 * Analytical Law-of-Cosines 2-bone IK pinning Jake's RIGHT hand directly onto
 * the live world-space shopping cart handle anchor with zero drift or floating.
 */
export function solveRightArmCartPullIK(
  rig: ToyRig,
  handleGripWorldPos: THREE.Vector3,
  handleBarAxisWorld: THREE.Vector3,
  elapsedSec: number,
): void {
  const shoulderRef = rig.bones.RightShoulder;
  const armRef = rig.bones.RightArm;
  const foreRef = rig.bones.RightForeArm;
  const handRef = rig.bones.RightHand;
  const handRig = rig.hands.Right;

  if (!armRef || !foreRef || !handRef || !handRig) return;

  rig.root.updateMatrixWorld(true);
  armRef.bone.getWorldPosition(_vShoulderWorld);
  if (shoulderRef) {
    shoulderRef.bone.getWorldQuaternion(_qRightShoulderCurWorld);
  } else if (armRef.bone.parent) {
    armRef.bone.parent.getWorldQuaternion(_qRightShoulderCurWorld);
  } else {
    _qRightShoulderCurWorld.identity();
  }

  // Verified right-handed overhand trailing pull grip:
  //   across (pinky->index) = -charLeft (thumb outside/right)
  //   handDir = downward & backward wrapping over the top of the handle
  //   palm = across × handDir -> faces DOWN & FORWARD pressing against the handle!
  const pL = elapsedSec * Math.PI * 2 * CART_PULL_FREQ_HZ;
  const gripRock = 0.035 * Math.sin(2 * pL);

  _vDesiredAcrossDir.copy(handleBarAxisWorld).normalize().negate();
  _vDesiredHandDir
    .set(0, 0, 0)
    .addScaledVector(rig.charUp, -0.72 + gripRock)
    .addScaledVector(rig.charForward, -0.69)
    .normalize();
  _vDesiredHandDir.addScaledVector(
    _vDesiredAcrossDir,
    -_vDesiredHandDir.dot(_vDesiredAcrossDir),
  );
  _vDesiredHandDir.normalize();
  _vDesiredPalmDir
    .crossVectors(_vDesiredAcrossDir, _vDesiredHandDir)
    .normalize();

  // Wrist target places the red handle cylinder snugly inside the cupped palm pocket
  const palmLen = handRig.palmLength;
  const handleR = getCartPullMetrics(rig).handleRadius;
  const gripAlong = palmLen * 0.56;
  const gripOffsetFromPalm = handleR * 1.15 + palmLen * 0.14;
  _vWristTargetWorld
    .copy(handleGripWorldPos)
    .addScaledVector(_vDesiredHandDir, -gripAlong)
    .addScaledVector(_vDesiredPalmDir, -gripOffsetFromPalm);

  const L1 = rig.restRightUpperArmLen;
  const L2 = rig.restRightForeArmLen;
  _vToTarget.subVectors(_vWristTargetWorld, _vShoulderWorld);
  const rawDist = _vToTarget.length();
  const minDist = Math.abs(L1 - L2) + 0.02;
  const maxDist = (L1 + L2) * 0.994;
  const dist = THREE.MathUtils.clamp(rawDist, minDist, maxDist);

  if (rawDist < 1e-4) _vDir.copy(rig.charUp).negate();
  else _vDir.copy(_vToTarget).multiplyScalar(1 / rawDist);

  const cosAngle = THREE.MathUtils.clamp(
    (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist),
    -1,
    1,
  );
  const adj = L1 * cosAngle;
  const opp = Math.sqrt(Math.max(0, L1 * L1 - adj * adj));

  _vPole
    .set(0, 0, 0)
    .addScaledVector(rig.charLeft, -0.50)
    .addScaledVector(rig.charUp, -0.80)
    .addScaledVector(rig.charForward, 0.34)
    .normalize();
  _vPoleProj.copy(_vPole).addScaledVector(_vDir, -_vPole.dot(_vDir));
  if (_vPoleProj.lengthSq() < 1e-6) {
    _vPoleProj.copy(rig.charLeft).negate();
    _vPoleProj.addScaledVector(_vDir, -_vPoleProj.dot(_vDir));
  }
  _vPoleProj.normalize();

  _vElbowWorld
    .copy(_vShoulderWorld)
    .addScaledVector(_vDir, adj)
    .addScaledVector(_vPoleProj, opp);

  _vUpperDir.subVectors(_vElbowWorld, _vShoulderWorld).normalize();
  _vForeDir
    .copy(_vShoulderWorld)
    .addScaledVector(_vDir, dist)
    .sub(_vElbowWorld)
    .normalize();

  _qIKArmDelta.setFromUnitVectors(rig.restRightArmDir, _vUpperDir);
  applyBoneWorldDelta(armRef, _qRightShoulderCurWorld, _qIKArmDelta, _qIKArmWorld);

  _qIKForeBaseDelta.setFromUnitVectors(rig.restRightForeArmDir, _vForeDir);

  _mRestHand.makeBasis(
    handRig.restAcrossDir,
    handRig.restHandDir,
    handRig.restPalmNormal,
  );
  _mTargetHand.makeBasis(
    _vDesiredAcrossDir,
    _vDesiredHandDir,
    _vDesiredPalmDir,
  );
  _mHandRotDelta.copy(_mTargetHand).multiply(_mRestHand.transpose());
  _qIKHandDelta.setFromRotationMatrix(_mHandRotDelta);

  _vCurPalm.copy(handRig.restPalmNormal).applyQuaternion(_qIKForeBaseDelta);
  _vCurPalm.addScaledVector(_vForeDir, -_vCurPalm.dot(_vForeDir));
  _vTargetPalm.copy(_vDesiredPalmDir);
  _vTargetPalm.addScaledVector(_vForeDir, -_vTargetPalm.dot(_vForeDir));

  _qIKForeDelta.copy(_qIKForeBaseDelta);
  if (_vCurPalm.lengthSq() > 1e-6 && _vTargetPalm.lengthSq() > 1e-6) {
    _vCurPalm.normalize();
    _vTargetPalm.normalize();
    const roll = THREE.MathUtils.clamp(
      signedAngleAroundAxis(_vCurPalm, _vTargetPalm, _vForeDir),
      -1.9,
      1.9,
    );
    _qRollFix.setFromAxisAngle(_vForeDir, roll * 0.80);
    _qIKForeDelta.premultiply(_qRollFix);
  }
  applyBoneWorldDelta(foreRef, _qIKArmWorld, _qIKForeDelta, _qIKForeWorld);

  applyBoneWorldDelta(handRef, _qIKForeWorld, _qIKHandDelta, _qIKHandWorld);

  applyHandPosePreset(
    handRig,
    _qIKHandDelta,
    _qIKHandWorld,
    HAND_POSES.cart_grip,
    2 * pL,
    0.02,
  );
}

function applyHipsWorldOffset(
  rig: ToyRig,
  ox: number,
  oy: number,
  oz: number,
): void {
  const hips = rig.bones.Hips;
  if (!hips) return;
  _vOffsetWorld.set(ox, oy, oz);
  _mRotOnly.copy(rig.hipsParentInvWorldMatrix);
  _mRotOnly.setPosition(0, 0, 0);
  _vOffsetLocal.copy(_vOffsetWorld).applyMatrix4(_mRotOnly);
  hips.bone.position.copy(hips.restLocalPos).add(_vOffsetLocal);
}

function buildHangingArmDir(
  rig: ToyRig,
  side: 1 | -1,
  outAngle: number,
  fwdAngle: number,
  out: THREE.Vector3,
): THREE.Vector3 {
  const sx = side * Math.sin(outAngle);
  const sy = -Math.cos(outAngle) * Math.cos(fwdAngle);
  const sz = Math.sin(fwdAngle);
  out
    .set(0, 0, 0)
    .addScaledVector(rig.charLeft, sx)
    .addScaledVector(rig.charUp, sy)
    .addScaledVector(rig.charForward, sz)
    .normalize();
  return out;
}

function computeFootAndToePitch(
  phase: number,
  shinWorldPitch: number,
  energy: number,
): { footWorldPitch: number; toeRelPitch: number; ankleRoll: number } {
  const cosP = Math.cos(phase);
  const sinP = Math.sin(phase);
  const strikePrep = -0.13 * energy * Math.pow(Math.max(0, cosP), 1.35);
  const pushOff = 0.54 * energy * Math.pow(Math.max(0, -cosP), 1.25);
  const recoveryLift = 0.14 * energy * Math.pow(Math.max(0, -sinP), 1.2);
  const rawTargetFootWorld = strikePrep + pushOff + recoveryLift;
  const ankleRelClamped = THREE.MathUtils.clamp(
    rawTargetFootWorld - shinWorldPitch,
    -0.44,
    0.54,
  );
  const footWorldPitch = shinWorldPitch + ankleRelClamped;
  const pushOffWeight = Math.pow(Math.max(0, -cosP), 1.3);
  const midStanceRoll = Math.pow(Math.max(0, sinP), 1.6) * 0.08 * energy;
  const toeRelPitch = THREE.MathUtils.clamp(
    -0.50 * energy * pushOffWeight - midStanceRoll,
    -0.54,
    0.04,
  );
  return { footWorldPitch, toeRelPitch, ankleRoll: 0.022 * sinP };
}

/**
 * Applies REST, IDLE, WALK, JOG, or CART_PULL relative to cached rest transforms
 * (zero bone scaling, zero limb translation, zero rotation accumulation).
 * Returns vertical root offset (world meters) keeping sneakers grounded cleanly on Y = 0.
 */
export function updateToyRigPose(
  rig: ToyRig,
  mode: CharacterAnimMode,
  elapsedSec: number,
): number {
  resetRigToRestPose(rig);
  if (mode === 'REST' || !rig.rigDetected) return 0;

  const h = rig.charHeight;
  const hipsParentQuat = rig.bones.Hips
    ? rig.bones.Hips.parentRestWorldQuat
    : _qIdentity;

  let leftFootWorldPitchOut = 0;
  let rightFootWorldPitchOut = 0;

  if (mode === 'IDLE') {
    const breathPhase = elapsedSec * 1.8;
    const breath = Math.sin(breathPhase);
    const breathLead = Math.sin(breathPhase - 0.35);
    const sway = Math.sin(elapsedSec * 0.68);
    const headYaw =
      0.046 * Math.sin(elapsedSec * 0.48 + 0.5) +
      0.018 * Math.sin(elapsedSec * 0.92 + 1.6);

    const hipBias = -0.3 + sway * 0.6;
    const hipShift = 0.01 * h * hipBias;
    charEulerToWorld(rig, 0.016, -0.04 + 0.025 * sway, 0.028 * hipBias, _qHipsDelta);
    applyBoneWorldDelta(rig.bones.Hips, hipsParentQuat, _qHipsDelta, _qHipsPosed);
    applyHipsWorldOffset(rig, rig.charLeft.x * hipShift, -0.004 * h + 0.0015 * h * breath, rig.charLeft.z * hipShift);

    charEulerToWorld(rig, -0.009 + 0.007 * breath, 0.014 - 0.01 * sway, -0.012 * hipBias, _qWorld);
    _qSpineDelta.copy(_qHipsDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine, _qHipsPosed, _qSpineDelta, _qSpinePosed);

    charEulerToWorld(rig, -0.012 + 0.013 * breath, 0.012 - 0.008 * sway, -0.01 * hipBias, _qWorld);
    _qSpine1Delta.copy(_qSpineDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine1, _qSpinePosed, _qSpine1Delta, _qSpine1Posed);

    charEulerToWorld(rig, -0.01 + 0.016 * breathLead, 0.008, -0.005 * hipBias, _qWorld);
    _qSpine2Delta.copy(_qSpine1Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine2, _qSpine1Posed, _qSpine2Delta, _qSpine2Posed);

    charEulerToWorld(rig, 0.012 - 0.008 * breathLead, 0.38 * headYaw, 0.012 * sway, _qWorld);
    _qNeckDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Neck, _qSpine2Posed, _qNeckDelta, _qNeckPosed);

    charEulerToWorld(rig, 0.006 + 0.015 * Math.sin(elapsedSec * 0.41), 0.62 * headYaw, 0.018 * Math.sin(elapsedSec * 0.33 + 1.4), _qWorld);
    _qHeadDelta.copy(_qNeckDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Head, _qNeckPosed, _qHeadDelta, _qTargetWorld);

    charEulerToWorld(rig, 0, 0.025, 0.014 * breathLead - 0.022, _qWorld);
    _qLeftShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftShoulder, _qSpine2Posed, _qLeftShoulderDelta, _qLeftShoulderPosed);

    charEulerToWorld(rig, 0, -0.025, -0.014 * breathLead + 0.022, _qWorld);
    _qRightShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightShoulder, _qSpine2Posed, _qRightShoulderDelta, _qRightShoulderPosed);

    if (rig.bones.LeftArm) {
      buildHangingArmDir(rig, 1, 0.25 + 0.015 * breath, 0.06 + 0.012 * sway, _vTarget);
      _qLeftArmDelta.setFromUnitVectors(rig.restLeftArmDir, _vTarget);
      applyBoneWorldDelta(rig.bones.LeftArm, _qLeftShoulderPosed, _qLeftArmDelta, _qLeftArmPosed);
    }
    if (rig.bones.RightArm) {
      buildHangingArmDir(rig, -1, 0.25 + 0.015 * breathLead, 0.035 - 0.01 * sway, _vTarget);
      _qRightArmDelta.setFromUnitVectors(rig.restRightArmDir, _vTarget);
      applyBoneWorldDelta(rig.bones.RightArm, _qRightShoulderPosed, _qRightArmDelta, _qRightArmPosed);
    }

    charEulerToWorld(rig, -(0.26 + 0.02 * breathLead), -0.04, 0, _qWorld);
    _qTotal.copy(_qWorld).multiply(_qLeftArmDelta);
    _vTarget.set(0, 0, 0).addScaledVector(rig.charLeft, -0.96).addScaledVector(rig.charForward, -0.28).normalize();
    applyHandWristAndFingers(
      rig.hands.Left, rig.bones.LeftForeArm, _qLeftArmPosed, _qTotal, rig.bones.LeftHand,
      _vTarget, 0.05 + 0.02 * breathLead, -0.04, HAND_POSES.relaxed, breathPhase, 0.026,
      _qLeftForeArmDelta, _qLeftForeArmPosed, _qLeftHandDelta, _qLeftHandPosed,
    );

    charEulerToWorld(rig, -(0.22 + 0.02 * breath), 0.04, 0, _qWorld);
    _qTotal.copy(_qWorld).multiply(_qRightArmDelta);
    _vTarget.set(0, 0, 0).addScaledVector(rig.charLeft, 0.96).addScaledVector(rig.charForward, -0.28).normalize();
    applyHandWristAndFingers(
      rig.hands.Right, rig.bones.RightForeArm, _qRightArmPosed, _qTotal, rig.bones.RightHand,
      _vTarget, 0.045 + 0.02 * breath, -0.04, HAND_POSES.relaxed, breathPhase + 0.6, 0.026,
      _qRightForeArmDelta, _qRightForeArmPosed, _qRightHandDelta, _qRightHandPosed,
    );

    // Soft grounded contrapposto stance
    charEulerToWorld(rig, -0.06, -0.04, 0.036, _qLeftUpLegDelta);
    applyBoneWorldDelta(rig.bones.LeftUpLeg, _qHipsPosed, _qLeftUpLegDelta, _qLeftUpLegPosed);
    charEulerToWorld(rig, 0.10, 0, 0, _qWorld);
    _qLeftLegDelta.copy(_qLeftUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftLeg, _qLeftUpLegPosed, _qLeftLegDelta, _qLeftLegPosed);
    charEulerToWorld(rig, 0, 0.10, 0, _qLeftFootDelta);
    applyBoneWorldDelta(rig.bones.LeftFoot, _qLeftLegPosed, _qLeftFootDelta, _qLeftFootPosed);

    charEulerToWorld(rig, -0.035, 0.03, -0.03, _qRightUpLegDelta);
    applyBoneWorldDelta(rig.bones.RightUpLeg, _qHipsPosed, _qRightUpLegDelta, _qRightUpLegPosed);
    charEulerToWorld(rig, 0.06, 0, 0, _qWorld);
    _qRightLegDelta.copy(_qRightUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightLeg, _qRightUpLegPosed, _qRightLegDelta, _qRightLegPosed);
    charEulerToWorld(rig, 0, -0.07, 0, _qRightFootDelta);
    applyBoneWorldDelta(rig.bones.RightFoot, _qRightLegPosed, _qRightFootDelta, _qRightFootPosed);
  } else if (mode === 'WALK') {
    const pL = elapsedSec * Math.PI * 2 * WALK_FREQ_HZ;
    const pR = pL + Math.PI;
    const cosL = Math.cos(pL);
    const sinL = Math.sin(pL);
    const cosR = Math.cos(pR);
    const sinR = Math.sin(pR);

    const bob = 0.018 * h * (0.5 + 0.5 * Math.cos(2 * pL - 0.35)) - 0.008 * h;
    const hipShift = 0.014 * h * sinL;
    charEulerToWorld(rig, 0.032, -0.088 * cosL, 0.044 * sinL, _qHipsDelta);
    applyBoneWorldDelta(rig.bones.Hips, hipsParentQuat, _qHipsDelta, _qHipsPosed);
    applyHipsWorldOffset(rig, rig.charLeft.x * hipShift, bob, rig.charLeft.z * hipShift);

    const torsoYaw = 0.16 * cosL;
    charEulerToWorld(rig, 0.012, torsoYaw * 0.32, -0.018 * sinL, _qWorld);
    _qSpineDelta.copy(_qHipsDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine, _qHipsPosed, _qSpineDelta, _qSpinePosed);
    charEulerToWorld(rig, 0.010, torsoYaw * 0.36, -0.015 * sinL, _qWorld);
    _qSpine1Delta.copy(_qSpineDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine1, _qSpinePosed, _qSpine1Delta, _qSpine1Posed);
    charEulerToWorld(rig, 0.006, torsoYaw * 0.32, -0.01 * sinL, _qWorld);
    _qSpine2Delta.copy(_qSpine1Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine2, _qSpine1Posed, _qSpine2Delta, _qSpine2Posed);

    charEulerToWorld(rig, -0.025, -0.036 * cosL, 0, _qWorld);
    _qNeckDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Neck, _qSpine2Posed, _qNeckDelta, _qNeckPosed);
    charEulerToWorld(rig, -0.020 + 0.014 * Math.cos(2 * pL - 0.8), -0.044 * cosL, 0.012 * sinL, _qWorld);
    _qHeadDelta.copy(_qNeckDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Head, _qNeckPosed, _qHeadDelta, _qTargetWorld);

    charEulerToWorld(rig, 0.015 * cosR, -0.038 * cosR, -0.018, _qWorld);
    _qLeftShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftShoulder, _qSpine2Posed, _qLeftShoulderDelta, _qLeftShoulderPosed);
    charEulerToWorld(rig, 0.015 * cosL, 0.038 * cosL, 0.018, _qWorld);
    _qRightShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightShoulder, _qSpine2Posed, _qRightShoulderDelta, _qRightShoulderPosed);

    if (rig.bones.LeftArm) {
      buildHangingArmDir(rig, 1, 0.25, 0, _vTarget);
      _qSwing.setFromUnitVectors(rig.restLeftArmDir, _vTarget);
      charEulerToWorld(rig, -(0.34 * cosR + 0.02), -0.05 * cosR, 0, _qWorld);
      _qLeftArmDelta.copy(_qWorld).multiply(_qSwing);
      applyBoneWorldDelta(rig.bones.LeftArm, _qLeftShoulderPosed, _qLeftArmDelta, _qLeftArmPosed);
    }
    if (rig.bones.RightArm) {
      buildHangingArmDir(rig, -1, 0.25, 0, _vTarget);
      _qSwing.setFromUnitVectors(rig.restRightArmDir, _vTarget);
      charEulerToWorld(rig, -(0.34 * cosL + 0.02), 0.05 * cosL, 0, _qWorld);
      _qRightArmDelta.copy(_qWorld).multiply(_qSwing);
      applyBoneWorldDelta(rig.bones.RightArm, _qRightShoulderPosed, _qRightArmDelta, _qRightArmPosed);
    }

    charEulerToWorld(rig, -(0.40 + 0.24 * Math.max(0, cosR + 0.2)), -0.08, 0, _qWorld);
    _qTotal.copy(_qWorld).multiply(_qLeftArmDelta);
    _vTarget.set(0, 0, 0).addScaledVector(rig.charLeft, -0.95).addScaledVector(rig.charForward, -0.30).normalize();
    applyHandWristAndFingers(
      rig.hands.Left, rig.bones.LeftForeArm, _qLeftArmPosed, _qTotal, rig.bones.LeftHand,
      _vTarget, 0.045 + 0.055 * Math.cos(pR - 0.5), -0.03, HAND_POSES.relaxed, pR - 0.3, 0.035,
      _qLeftForeArmDelta, _qLeftForeArmPosed, _qLeftHandDelta, _qLeftHandPosed,
    );
    charEulerToWorld(rig, -(0.40 + 0.24 * Math.max(0, cosL + 0.2)), 0.08, 0, _qWorld);
    _qTotal.copy(_qWorld).multiply(_qRightArmDelta);
    _vTarget.set(0, 0, 0).addScaledVector(rig.charLeft, 0.95).addScaledVector(rig.charForward, -0.30).normalize();
    applyHandWristAndFingers(
      rig.hands.Right, rig.bones.RightForeArm, _qRightArmPosed, _qTotal, rig.bones.RightHand,
      _vTarget, 0.045 + 0.055 * Math.cos(pL - 0.5), -0.03, HAND_POSES.relaxed, pL - 0.3, 0.035,
      _qRightForeArmDelta, _qRightForeArmPosed, _qRightHandDelta, _qRightHandPosed,
    );

    const lHipP = 0.34 * cosL + 0.04;
    const lKnee = 0.08 + 0.14 * sinL * sinL + 0.44 * Math.pow(Math.max(0, -sinL), 1.5);
    const lAnk = computeFootAndToePitch(pL, lKnee - lHipP, 0.65);
    leftFootWorldPitchOut = lAnk.footWorldPitch;
    charEulerToWorld(rig, -lHipP, 0.02, 0.022, _qLeftUpLegDelta);
    applyBoneWorldDelta(rig.bones.LeftUpLeg, _qHipsPosed, _qLeftUpLegDelta, _qLeftUpLegPosed);
    charEulerToWorld(rig, lKnee, 0, 0, _qWorld);
    _qLeftLegDelta.copy(_qLeftUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftLeg, _qLeftUpLegPosed, _qLeftLegDelta, _qLeftLegPosed);
    charEulerToWorld(rig, lAnk.footWorldPitch, 0.06, lAnk.ankleRoll * 0.7, _qLeftFootDelta);
    applyBoneWorldDelta(rig.bones.LeftFoot, _qLeftLegPosed, _qLeftFootDelta, _qLeftFootPosed);
    if (rig.bones.LeftToeBase) {
      charEulerToWorld(rig, lAnk.toeRelPitch, 0, 0, _qWorld2);
      _qTotal.copy(_qLeftFootDelta).multiply(_qWorld2);
      applyBoneWorldDelta(rig.bones.LeftToeBase, _qLeftFootPosed, _qTotal, _qTargetWorld);
    }

    const rHipP = 0.34 * cosR + 0.04;
    const rKnee = 0.08 + 0.14 * sinR * sinR + 0.44 * Math.pow(Math.max(0, -sinR), 1.5);
    const rAnk = computeFootAndToePitch(pR, rKnee - rHipP, 0.65);
    rightFootWorldPitchOut = rAnk.footWorldPitch;
    charEulerToWorld(rig, -rHipP, -0.02, -0.022, _qRightUpLegDelta);
    applyBoneWorldDelta(rig.bones.RightUpLeg, _qHipsPosed, _qRightUpLegDelta, _qRightUpLegPosed);
    charEulerToWorld(rig, rKnee, 0, 0, _qWorld);
    _qRightLegDelta.copy(_qRightUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightLeg, _qRightUpLegPosed, _qRightLegDelta, _qRightLegPosed);
    charEulerToWorld(rig, rAnk.footWorldPitch, -0.06, -rAnk.ankleRoll * 0.7, _qRightFootDelta);
    applyBoneWorldDelta(rig.bones.RightFoot, _qRightLegPosed, _qRightFootDelta, _qRightFootPosed);
    if (rig.bones.RightToeBase) {
      charEulerToWorld(rig, rAnk.toeRelPitch, 0, 0, _qWorld2);
      _qTotal.copy(_qRightFootDelta).multiply(_qWorld2);
      applyBoneWorldDelta(rig.bones.RightToeBase, _qRightFootPosed, _qTotal, _qTargetWorld);
    }
  } else if (mode === 'JOG') {
    const pL = elapsedSec * Math.PI * 2 * JOG_FREQ_HZ;
    const pR = pL + Math.PI;
    const cosL = Math.cos(pL);
    const sinL = Math.sin(pL);
    const cosR = Math.cos(pR);
    const sinR = Math.sin(pR);

    const bob =
      0.036 * h * (0.5 + 0.5 * Math.cos(2 * pL - 0.35) + 0.08 * Math.sin(4 * pL - 0.6)) -
      0.013 * h;
    const hipShift = 0.015 * h * sinL;
    charEulerToWorld(rig, 0.078, -0.105 * cosL, 0.052 * sinL, _qHipsDelta);
    applyBoneWorldDelta(rig.bones.Hips, hipsParentQuat, _qHipsDelta, _qHipsPosed);
    applyHipsWorldOffset(rig, rig.charLeft.x * hipShift, bob, rig.charLeft.z * hipShift);

    const torsoYaw = 0.24 * cosL;
    const sb = 0.018 * Math.cos(2 * pL - 0.5);
    charEulerToWorld(rig, 0.032 + sb * 0.4, torsoYaw * 0.32, -0.022 * sinL, _qWorld);
    _qSpineDelta.copy(_qHipsDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine, _qHipsPosed, _qSpineDelta, _qSpinePosed);
    charEulerToWorld(rig, 0.03 + sb * 0.35, torsoYaw * 0.36, -0.018 * sinL, _qWorld);
    _qSpine1Delta.copy(_qSpineDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine1, _qSpinePosed, _qSpine1Delta, _qSpine1Posed);
    charEulerToWorld(rig, 0.025 + sb * 0.25, torsoYaw * 0.32, -0.012 * sinL, _qWorld);
    _qSpine2Delta.copy(_qSpine1Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine2, _qSpine1Posed, _qSpine2Delta, _qSpine2Posed);

    const headLag = Math.cos(2 * pL - 0.9);
    charEulerToWorld(rig, -0.072 + 0.012 * headLag, -0.052 * cosL, 0, _qWorld);
    _qNeckDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Neck, _qSpine2Posed, _qNeckDelta, _qNeckPosed);
    charEulerToWorld(rig, -0.092 + 0.028 * headLag, -0.068 * cosL, 0.012 * sinL, _qWorld);
    _qHeadDelta.copy(_qNeckDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Head, _qNeckPosed, _qHeadDelta, _qTargetWorld);

    const shB = 0.015 * Math.cos(2 * pL - 0.7);
    charEulerToWorld(rig, 0.025 * cosR, -0.068 * cosR, -0.028 - shB, _qWorld);
    _qLeftShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftShoulder, _qSpine2Posed, _qLeftShoulderDelta, _qLeftShoulderPosed);
    charEulerToWorld(rig, 0.025 * cosL, 0.068 * cosL, 0.028 + shB, _qWorld);
    _qRightShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightShoulder, _qSpine2Posed, _qRightShoulderDelta, _qRightShoulderPosed);

    if (rig.bones.LeftArm) {
      buildHangingArmDir(rig, 1, 0.27 - 0.03 * Math.max(0, cosR), 0, _vTarget);
      _qSwing.setFromUnitVectors(rig.restLeftArmDir, _vTarget);
      charEulerToWorld(rig, -(0.56 * cosR + 0.04), -0.09 * cosR, 0, _qWorld);
      _qLeftArmDelta.copy(_qWorld).multiply(_qSwing);
      applyBoneWorldDelta(rig.bones.LeftArm, _qLeftShoulderPosed, _qLeftArmDelta, _qLeftArmPosed);
    }
    if (rig.bones.RightArm) {
      buildHangingArmDir(rig, -1, 0.27 - 0.03 * Math.max(0, cosL), 0, _vTarget);
      _qSwing.setFromUnitVectors(rig.restRightArmDir, _vTarget);
      charEulerToWorld(rig, -(0.56 * cosL + 0.04), 0.09 * cosL, 0, _qWorld);
      _qRightArmDelta.copy(_qWorld).multiply(_qSwing);
      applyBoneWorldDelta(rig.bones.RightArm, _qRightShoulderPosed, _qRightArmDelta, _qRightArmPosed);
    }

    charEulerToWorld(rig, -(1.48 + 0.22 * cosR), -0.18, 0, _qWorld);
    _qTotal.copy(_qWorld).multiply(_qLeftArmDelta);
    _vTarget.set(0, 0, 0).addScaledVector(rig.charLeft, -0.94).addScaledVector(rig.charUp, -0.25).addScaledVector(rig.charForward, -0.22).normalize();
    applyHandWristAndFingers(
      rig.hands.Left, rig.bones.LeftForeArm, _qLeftArmPosed, _qTotal, rig.bones.LeftHand,
      _vTarget, 0.085 + 0.075 * Math.cos(pR - 0.4), -0.05, HAND_POSES.jog_fist, pR - 0.28, 0.05,
      _qLeftForeArmDelta, _qLeftForeArmPosed, _qLeftHandDelta, _qLeftHandPosed,
    );
    charEulerToWorld(rig, -(1.48 + 0.22 * cosL), 0.18, 0, _qWorld);
    _qTotal.copy(_qWorld).multiply(_qRightArmDelta);
    _vTarget.set(0, 0, 0).addScaledVector(rig.charLeft, 0.94).addScaledVector(rig.charUp, -0.25).addScaledVector(rig.charForward, -0.22).normalize();
    applyHandWristAndFingers(
      rig.hands.Right, rig.bones.RightForeArm, _qRightArmPosed, _qTotal, rig.bones.RightHand,
      _vTarget, 0.085 + 0.075 * Math.cos(pL - 0.4), -0.05, HAND_POSES.jog_fist, pL - 0.28, 0.05,
      _qRightForeArmDelta, _qRightForeArmPosed, _qRightHandDelta, _qRightHandPosed,
    );

    const lHipP = 0.48 * cosL + 0.08;
    const lKnee = 0.22 + 0.22 * sinL * sinL + 0.86 * Math.pow(Math.max(0, -sinL), 1.40);
    const lAnk = computeFootAndToePitch(pL, lKnee - lHipP, 1.0);
    leftFootWorldPitchOut = lAnk.footWorldPitch;
    charEulerToWorld(rig, -lHipP, 0.02, 0.026, _qLeftUpLegDelta);
    applyBoneWorldDelta(rig.bones.LeftUpLeg, _qHipsPosed, _qLeftUpLegDelta, _qLeftUpLegPosed);
    charEulerToWorld(rig, lKnee, 0, 0, _qWorld);
    _qLeftLegDelta.copy(_qLeftUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftLeg, _qLeftUpLegPosed, _qLeftLegDelta, _qLeftLegPosed);
    charEulerToWorld(rig, lAnk.footWorldPitch, 0.06, lAnk.ankleRoll, _qLeftFootDelta);
    applyBoneWorldDelta(rig.bones.LeftFoot, _qLeftLegPosed, _qLeftFootDelta, _qLeftFootPosed);
    if (rig.bones.LeftToeBase) {
      charEulerToWorld(rig, lAnk.toeRelPitch, 0, 0, _qWorld2);
      _qTotal.copy(_qLeftFootDelta).multiply(_qWorld2);
      applyBoneWorldDelta(rig.bones.LeftToeBase, _qLeftFootPosed, _qTotal, _qTargetWorld);
    }

    const rHipP = 0.48 * cosR + 0.08;
    const rKnee = 0.22 + 0.22 * sinR * sinR + 0.86 * Math.pow(Math.max(0, -sinR), 1.40);
    const rAnk = computeFootAndToePitch(pR, rKnee - rHipP, 1.0);
    rightFootWorldPitchOut = rAnk.footWorldPitch;
    charEulerToWorld(rig, -rHipP, -0.02, -0.026, _qRightUpLegDelta);
    applyBoneWorldDelta(rig.bones.RightUpLeg, _qHipsPosed, _qRightUpLegDelta, _qRightUpLegPosed);
    charEulerToWorld(rig, rKnee, 0, 0, _qWorld);
    _qRightLegDelta.copy(_qRightUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightLeg, _qRightUpLegPosed, _qRightLegDelta, _qRightLegPosed);
    charEulerToWorld(rig, rAnk.footWorldPitch, -0.06, -rAnk.ankleRoll, _qRightFootDelta);
    applyBoneWorldDelta(rig.bones.RightFoot, _qRightLegPosed, _qRightFootDelta, _qRightFootPosed);
    if (rig.bones.RightToeBase) {
      charEulerToWorld(rig, rAnk.toeRelPitch, 0, 0, _qWorld2);
      _qTotal.copy(_qRightFootDelta).multiply(_qWorld2);
      applyBoneWorldDelta(rig.bones.RightToeBase, _qRightFootPosed, _qTotal, _qTargetWorld);
    }
  } else if (mode === 'CART_PULL') {
    const pL = elapsedSec * Math.PI * 2 * CART_PULL_FREQ_HZ;
    const pR = pL + Math.PI;
    const cosL = Math.cos(pL);
    const sinL = Math.sin(pL);
    const cosR = Math.cos(pR);
    const sinR = Math.sin(pR);

    const bob = 0.022 * h * (0.5 + 0.5 * Math.cos(2 * pL - 0.35)) - 0.01 * h;
    const hipShift = 0.014 * h * sinL;
    charEulerToWorld(rig, 0.088, -0.09 * cosL, 0.042 * sinL, _qHipsDelta);
    applyBoneWorldDelta(rig.bones.Hips, hipsParentQuat, _qHipsDelta, _qHipsPosed);
    applyHipsWorldOffset(rig, rig.charLeft.x * hipShift, bob, rig.charLeft.z * hipShift);

    const openRightBias = -0.14;
    const torsoYaw = 0.14 * cosL;
    const sb = 0.012 * Math.cos(2 * pL - 0.45);
    charEulerToWorld(rig, 0.038 + sb * 0.4, openRightBias * 0.35 + torsoYaw * 0.3, -0.016 * sinL, _qWorld);
    _qSpineDelta.copy(_qHipsDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine, _qHipsPosed, _qSpineDelta, _qSpinePosed);
    charEulerToWorld(rig, 0.032 + sb * 0.35, openRightBias * 0.35 + torsoYaw * 0.35, -0.014 * sinL, _qWorld);
    _qSpine1Delta.copy(_qSpineDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine1, _qSpinePosed, _qSpine1Delta, _qSpine1Posed);
    charEulerToWorld(rig, 0.024 + sb * 0.25, openRightBias * 0.30 + torsoYaw * 0.35, -0.01 * sinL, _qWorld);
    _qSpine2Delta.copy(_qSpine1Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Spine2, _qSpine1Posed, _qSpine2Delta, _qSpine2Posed);

    charEulerToWorld(rig, -0.085, -openRightBias * 0.55 - 0.03 * cosL, 0, _qWorld);
    _qNeckDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Neck, _qSpine2Posed, _qNeckDelta, _qNeckPosed);
    charEulerToWorld(rig, -0.092 + 0.018 * Math.cos(2 * pL - 0.8), -openRightBias * 0.45 - 0.04 * cosL, 0.01 * sinL, _qWorld);
    _qHeadDelta.copy(_qNeckDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.Head, _qNeckPosed, _qHeadDelta, _qTargetWorld);

    charEulerToWorld(rig, 0.02 * cosR, -0.052 * cosR, -0.022, _qWorld);
    _qLeftShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftShoulder, _qSpine2Posed, _qLeftShoulderDelta, _qLeftShoulderPosed);
    charEulerToWorld(rig, -0.02, -0.09 - 0.02 * Math.cos(2 * pL), 0.042, _qWorld);
    _qRightShoulderDelta.copy(_qSpine2Delta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightShoulder, _qSpine2Posed, _qRightShoulderDelta, _qRightShoulderPosed);

    // Free Left arm swings naturally opposite left leg
    if (rig.bones.LeftArm) {
      buildHangingArmDir(rig, 1, 0.25, 0, _vTarget);
      _qSwing.setFromUnitVectors(rig.restLeftArmDir, _vTarget);
      charEulerToWorld(rig, -(0.44 * cosR + 0.04), -0.07 * cosR, 0, _qWorld);
      _qLeftArmDelta.copy(_qWorld).multiply(_qSwing);
      applyBoneWorldDelta(rig.bones.LeftArm, _qLeftShoulderPosed, _qLeftArmDelta, _qLeftArmPosed);
    }
    charEulerToWorld(rig, -(0.85 + 0.24 * cosR), -0.10, 0, _qWorld);
    _qTotal.copy(_qWorld).multiply(_qLeftArmDelta);
    _vTarget.set(0, 0, 0).addScaledVector(rig.charLeft, -0.94).addScaledVector(rig.charUp, -0.22).addScaledVector(rig.charForward, -0.25).normalize();
    applyHandWristAndFingers(
      rig.hands.Left, rig.bones.LeftForeArm, _qLeftArmPosed, _qTotal, rig.bones.LeftHand,
      _vTarget, 0.065 + 0.055 * Math.cos(pR - 0.4), -0.035, HAND_POSES.jog_fist, pR - 0.25, 0.04,
      _qLeftForeArmDelta, _qLeftForeArmPosed, _qLeftHandDelta, _qLeftHandPosed,
    );

    // Purposeful pulling walk legs
    const lHipP = 0.39 * cosL + 0.06;
    const lKnee = 0.14 + 0.16 * sinL * sinL + 0.56 * Math.pow(Math.max(0, -sinL), 1.45);
    const lAnk = computeFootAndToePitch(pL, lKnee - lHipP, 0.78);
    leftFootWorldPitchOut = lAnk.footWorldPitch;
    charEulerToWorld(rig, -lHipP, 0.02, 0.024, _qLeftUpLegDelta);
    applyBoneWorldDelta(rig.bones.LeftUpLeg, _qHipsPosed, _qLeftUpLegDelta, _qLeftUpLegPosed);
    charEulerToWorld(rig, lKnee, 0, 0, _qWorld);
    _qLeftLegDelta.copy(_qLeftUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.LeftLeg, _qLeftUpLegPosed, _qLeftLegDelta, _qLeftLegPosed);
    charEulerToWorld(rig, lAnk.footWorldPitch, 0.05, lAnk.ankleRoll, _qLeftFootDelta);
    applyBoneWorldDelta(rig.bones.LeftFoot, _qLeftLegPosed, _qLeftFootDelta, _qLeftFootPosed);
    if (rig.bones.LeftToeBase) {
      charEulerToWorld(rig, lAnk.toeRelPitch, 0, 0, _qWorld2);
      _qTotal.copy(_qLeftFootDelta).multiply(_qWorld2);
      applyBoneWorldDelta(rig.bones.LeftToeBase, _qLeftFootPosed, _qTotal, _qTargetWorld);
    }

    const rHipP = 0.39 * cosR + 0.06;
    const rKnee = 0.14 + 0.16 * sinR * sinR + 0.56 * Math.pow(Math.max(0, -sinR), 1.45);
    const rAnk = computeFootAndToePitch(pR, rKnee - rHipP, 0.78);
    rightFootWorldPitchOut = rAnk.footWorldPitch;
    charEulerToWorld(rig, -rHipP, -0.02, -0.024, _qRightUpLegDelta);
    applyBoneWorldDelta(rig.bones.RightUpLeg, _qHipsPosed, _qRightUpLegDelta, _qRightUpLegPosed);
    charEulerToWorld(rig, rKnee, 0, 0, _qWorld);
    _qRightLegDelta.copy(_qRightUpLegDelta).multiply(_qWorld);
    applyBoneWorldDelta(rig.bones.RightLeg, _qRightUpLegPosed, _qRightLegDelta, _qRightLegPosed);
    charEulerToWorld(rig, rAnk.footWorldPitch, -0.05, -rAnk.ankleRoll, _qRightFootDelta);
    applyBoneWorldDelta(rig.bones.RightFoot, _qRightLegPosed, _qRightFootDelta, _qRightFootPosed);
    if (rig.bones.RightToeBase) {
      charEulerToWorld(rig, rAnk.toeRelPitch, 0, 0, _qWorld2);
      _qTotal.copy(_qRightFootDelta).multiply(_qWorld2);
      applyBoneWorldDelta(rig.bones.RightToeBase, _qRightFootPosed, _qTotal, _qTargetWorld);
    }
  }

  // Exact sneaker ground clamping (heels + toes never sink below or float above Y = 0)
  rig.root.updateMatrixWorld(true);
  rig.root.getWorldPosition(_vOffsetWorld);
  let maxSink = 0;

  if (rig.bones.LeftFoot) {
    rig.bones.LeftFoot.bone.getWorldPosition(_vPosCheckLF);
    const heelDropL = rig.leftSoleDrop * 0.55 * Math.sin(Math.max(0, -leftFootWorldPitchOut));
    const sinkFL = rig.restLeftFootY - (_vPosCheckLF.y - _vOffsetWorld.y - heelDropL);
    if (sinkFL > maxSink) maxSink = sinkFL;
  }
  if (rig.bones.RightFoot) {
    rig.bones.RightFoot.bone.getWorldPosition(_vPosCheckRF);
    const heelDropR = rig.rightSoleDrop * 0.55 * Math.sin(Math.max(0, -rightFootWorldPitchOut));
    const sinkFR = rig.restRightFootY - (_vPosCheckRF.y - _vOffsetWorld.y - heelDropR);
    if (sinkFR > maxSink) maxSink = sinkFR;
  }
  if (rig.bones.LeftToeBase) {
    rig.bones.LeftToeBase.bone.getWorldPosition(_vPosCheckLT);
    const sinkTL = rig.restLeftToeY - (_vPosCheckLT.y - _vOffsetWorld.y);
    if (sinkTL > maxSink) maxSink = sinkTL;
  }
  if (rig.bones.RightToeBase) {
    rig.bones.RightToeBase.bone.getWorldPosition(_vPosCheckRT);
    const sinkTR = rig.restRightToeY - (_vPosCheckRT.y - _vOffsetWorld.y);
    if (sinkTR > maxSink) maxSink = sinkTR;
  }

  if (mode === 'IDLE') {
    let minDiff = Infinity;
    if (rig.bones.LeftFoot) {
      minDiff = Math.min(minDiff, _vPosCheckLF.y - _vOffsetWorld.y - rig.restLeftFootY);
    }
    if (rig.bones.RightFoot) {
      minDiff = Math.min(minDiff, _vPosCheckRF.y - _vOffsetWorld.y - rig.restRightFootY);
    }
    if (rig.bones.LeftToeBase) {
      minDiff = Math.min(minDiff, _vPosCheckLT.y - _vOffsetWorld.y - rig.restLeftToeY);
    }
    if (rig.bones.RightToeBase) {
      minDiff = Math.min(minDiff, _vPosCheckRT.y - _vOffsetWorld.y - rig.restRightToeY);
    }
    return Number.isFinite(minDiff) ? -minDiff : 0;
  }

  // Prevent clipping beneath Y = 0 while preserving airborne jog phase
  return maxSink > 0 ? maxSink : 0;
}
