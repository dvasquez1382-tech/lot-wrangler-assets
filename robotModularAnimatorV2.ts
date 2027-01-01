import * as THREE from 'three';

// Rigid articulated GLB: no bones, skin weights, or embedded clips.
// GLTF coordinates: +Y up, +Z forward. Each elbow's static parent
// ElbowFrame aligns its own local X with its physical hinge.
const AXIS_X = new THREE.Vector3(1, 0, 0);
const AXIS_Z = new THREE.Vector3(0, 0, 1);
const AXIS_Y = new THREE.Vector3(0, 1, 0);
const radians = THREE.MathUtils.degToRad;
const names = [
  'Pelvis', 'Torso', 'Head', 'Mouth', 'Antenna', 'Pupil_L', 'Pupil_R',
  'Claw_L_Neg', 'Claw_L_Pos', 'Claw_R_Neg', 'Claw_R_Pos',
  'UpperArm_L', 'Forearm_L', 'Hand_L', 'Thigh_L', 'LowerLeg_L', 'Foot_L',
  'UpperArm_R', 'Forearm_R', 'Hand_R', 'Thigh_R', 'LowerLeg_R', 'Foot_R',
] as const;
type Joint = typeof names[number];

export function createRobotModularAnimator(model: THREE.Object3D) {
  const joints = new Map<Joint, { node: THREE.Object3D; rest: THREE.Quaternion; scale: THREE.Vector3; position: THREE.Vector3 }>();
  for (const name of names) {
    const node = model.getObjectByName(name);
    if (!node) throw new Error('Robot modular node missing: ' + name);
    joints.set(name, {node, rest: node.quaternion.clone(), scale: node.scale.clone(), position: node.position.clone()});
  }
  for (const side of ['L', 'R']) {
    const elbow = model.getObjectByName('Forearm_' + side)!;
    if (elbow.parent?.name !== 'ElbowFrame_' + side) {
      throw new Error('Unexpected elbow pivot hierarchy: ' + side);
    }
  }
  const q = new THREE.Quaternion();
  const r = new THREE.Quaternion();
  const apply = (name: Joint, x = 0, z = 0, y = 0) => {
    const j = joints.get(name)!;
    j.node.quaternion.copy(j.rest);
    q.setFromAxisAngle(AXIS_X, radians(x));
    r.setFromAxisAngle(AXIS_Z, radians(z));
    j.node.quaternion.multiply(q).multiply(r);
    r.setFromAxisAngle(AXIS_Y, radians(y));
    j.node.quaternion.multiply(r);
  };
  const neutral = () => {
    joints.forEach(({node, rest, scale, position}) => {
      node.quaternion.copy(rest);
      node.scale.copy(scale);
      node.position.copy(position);
    });
  };
  const idle = () => {
    neutral();
    apply('UpperArm_L', 0, -29);
    apply('UpperArm_R', 0, 29);
    apply('Forearm_L', -12);
    apply('Forearm_R', -12);
  };
  const elbowTest = (degrees = 90) => {
    neutral();
    const bend = -THREE.MathUtils.clamp(degrees, 0, 110);
    apply('Forearm_L', bend);
    apply('Forearm_R', bend);
    model.updateMatrixWorld(true);
  };
  const kneeTest = (degrees = 90) => {
    neutral();
    apply('LowerLeg_L', THREE.MathUtils.clamp(degrees, 0, 110));
    model.updateMatrixWorld(true);
  };
  const walk = (elapsedSeconds: number, rate = 1) => {
    neutral();
    const p = elapsedSeconds * Math.PI * 2 * rate;
    for (const side of ['L', 'R'] as const) {
      const phase = p + (side === 'R' ? Math.PI : 0);
      const stride = Math.sin(phase);
      const swing = Math.max(0, Math.cos(phase));
      const thigh = -25 * stride;
      const knee = 8 + 43 * swing;
      apply(`UpperArm_${side}`, 20 * stride, side === 'L' ? -29 : 29);
      apply(`Forearm_${side}`, -18 - 14 * swing);
      apply(`Thigh_${side}`, thigh);
      apply(`LowerLeg_${side}`, knee);
      apply(`Foot_${side}`, -thigh - knee * (swing < 0.45 ? 1 : 0.5));
    }
    apply('Torso', 0, 0, 4 * Math.sin(p));
    apply('Head', 0, 0, -2 * Math.sin(p));
    model.updateMatrixWorld(true);
  };
  const talk = (amount: number) => {
    const {node, scale} = joints.get('Mouth')!;
    node.scale.copy(scale);
    node.scale.y *= 1 + 0.35 * THREE.MathUtils.clamp(amount, 0, 1);
  };
  const look = (x: number, y: number) => {
    const offset = new THREE.Vector2(x, y).clampLength(0, 1).multiplyScalar(0.022);
    for (const name of ['Pupil_L', 'Pupil_R'] as const) {
      const { node, position } = joints.get(name)!;
      node.position.copy(position);
      node.position.x += offset.x;
      node.position.y += offset.y;
    }
  };
  const claw = (amount: number) => {
    const close = 18 * THREE.MathUtils.clamp(amount, 0, 1);
    for (const side of ['L', 'R'] as const) {
      apply(`Claw_${side}_Neg`, 0, close);
      apply(`Claw_${side}_Pos`, 0, -close);
    }
  };
  const celebrate = (amount: number) => {
    neutral();
    const t = THREE.MathUtils.clamp(amount, 0, 1);
    apply('UpperArm_L', 0, 125 * t);
    apply('UpperArm_R', 0, -125 * t);
    apply('Forearm_L', -12 * t);
    apply('Forearm_R', -12 * t);
    apply('Head', 12 * t);
    apply('Antenna', 0, 12 * t);
    model.updateMatrixWorld(true);
  };
  return { neutral, idle, elbowTest, kneeTest, walk, talk, look, claw, celebrate };
}
