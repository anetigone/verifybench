"""Scripted tabletop skills and privileged physical success predicates."""

import math

import mujoco
import numpy as np


_COMMON = """
<option timestep="0.002"/>
<visual><global offwidth="640" offheight="480"/></visual>
<default><geom friction="0.7 0.005 0.001"/></default>
<asset>
  <material name="table" rgba="0.37 0.40 0.45 1"/>
  <material name="target" rgba="0.11 0.78 0.16 1"/>
  <material name="base" rgba="0.12 0.30 0.85 1"/>
</asset>
"""

_STAGE = """
<light pos="0 -0.4 1.5" diffuse="0.85 0.85 0.85"/>
<light pos="0.7 0.5 1" diffuse="0.45 0.45 0.45"/>
<geom name="table" type="box" pos="0 0 -0.025" size="0.58 0.48 0.025" material="table"/>
<body name="focus" pos="0 0 0.10"/>
<camera name="front" mode="targetbody" target="focus" pos="0 -0.8 0.27" fovy="39"/>
<camera name="side" mode="targetbody" target="focus" pos="0.58 -0.28 0.60" fovy="39"/>
"""

_BOX = f"""
<mujoco model="place_and_close">
{_COMMON}
<worldbody>
{_STAGE}
<body name="box">
  <geom name="box_floor" type="box" pos="0 0 0.008" size="0.16 0.12 0.008" rgba="0.76 0.40 0.15 1"/>
  <geom type="box" pos="0.154 0 0.071" size="0.008 0.12 0.063" rgba="0.82 0.46 0.18 1"/>
  <geom type="box" pos="-0.154 0 0.071" size="0.008 0.12 0.063" rgba="0.82 0.46 0.18 1"/>
  <geom type="box" pos="0 0.114 0.071" size="0.146 0.008 0.063" rgba="0.82 0.46 0.18 1"/>
  <geom type="box" pos="0 -0.114 0.071" size="0.146 0.008 0.063" rgba="0.82 0.46 0.18 1"/>
  <body name="lid" pos="0 0.122 0.142">
    <joint name="hinge" type="hinge" axis="-1 0 0" range="0 82" damping="0.14"/>
    <geom name="lid" type="box" pos="0 -0.122 0" size="0.165 0.122 0.006"
          mass="0.09" rgba="0.86 0.56 0.26 1"/>
  </body>
</body>
<body name="target" pos="0 0 0.3"><freejoint name="target"/>
  <geom name="target" type="box" size="0.035 0.035 0.035" material="target" mass="0.06"/>
</body>
</worldbody>
<actuator><position name="close" joint="hinge" kp="8" forcerange="-1.4 1.4"/></actuator>
</mujoco>
"""

_STACK = f"""
<mujoco model="stack_three">
{_COMMON}
<worldbody>
{_STAGE}
<geom name="base" type="box" size="0.052 0.052 0.036" pos="0 0 0.036" material="base"/>
<body name="target" pos="0 0 0.3"><freejoint name="target"/>
  <geom name="target" type="box" size="0.042 0.042 0.042" material="target" mass="0.05"/>
</body>
<body name="top" pos="0.30 0.16 0.028"><freejoint name="top"/>
  <geom name="top" type="box" size="0.028 0.028 0.028" rgba="0.9 0.23 0.17 1" mass="0.012"/>
</body>
</worldbody>
</mujoco>
"""

_BRIDGE = f"""
<mujoco model="bridge_load">
{_COMMON}
<worldbody>
{_STAGE}
<geom name="left" type="box" size="0.015 0.041 0.036" pos="-0.075 0 0.036" material="base"/>
<geom name="right" type="box" size="0.015 0.041 0.036" pos="0.075 0 0.036" material="base"/>
<body name="target" pos="0 0 0.3"><freejoint name="target"/>
  <geom name="target" type="box" size="0.106 0.032 0.018" material="target" mass="0.06"/>
</body>
<body name="top" pos="0.30 0.16 0.028"><freejoint name="top"/>
  <geom name="top" type="box" size="0.028 0.028 0.028" rgba="0.9 0.23 0.17 1" mass="0.08"/>
</body>
</worldbody>
</mujoco>
"""

# A visual occluder between the front camera and the work surface. No contacts.
_SCREEN = """
<geom name="screen" type="box" size="0.134 0.004 0.12" pos="0 -0.245 0.12"
      rgba="0.40 0.43 0.49 1" contype="0" conaffinity="0"/>
"""

TASKS = {
    "place_close": (
        _BOX,
        "The green block has been released. Verify that it is entirely inside the orange box "
        "and stably resting inside, so the lid can close with the block still inside.",
    ),
    "stack_three": (
        _STACK,
        "The green block has been released over the blue base. Verify that it is stably "
        "supported by the blue block, so the red block can be placed on top.",
    ),
    "bridge_load": (
        _BRIDGE,
        "The green beam has been released. Verify that it is level and stably supported by both "
        "blue piers, so a red weight can be placed at the center of the span.",
    ),
}

WAIT_STEPS = 350
_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
_CUBE_CORNERS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


class Scene:
    def __init__(self, task, *, front_screen=False):
        self.task = task
        xml = TASKS[task][0]
        if front_screen:
            xml = xml.replace("</worldbody>", _SCREEN + "</worldbody>")
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

    def step(self, steps):
        mujoco.mj_step(self.model, self.data, nstep=steps)
        mujoco.mj_forward(self.model, self.data)

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.model, _STATE))
        mujoco.mj_getState(self.model, self.data, state, _STATE)
        return state

    def restore(self, state):
        mujoco.mj_setState(self.model, self.data, state, _STATE)
        mujoco.mj_forward(self.model, self.data)

    def _pose(self, block, xyz, tilt=0.0, vx=0.0):
        joint = self.data.joint(block)
        joint.qpos[:] = [*xyz, math.cos(tilt / 2), 0, math.sin(tilt / 2), 0]
        joint.qvel[:] = [vx, 0, 0, 0, 0, 0]
        dof = self.model.joint(block).dofadr.item()
        self.data.qacc_warmstart[dof:dof + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def start(self):
        mujoco.mj_resetData(self.model, self.data)
        if self.task == "place_close":
            self.data.joint("hinge").qpos[0] = 1.30
            self.data.ctrl[0] = 1.30
        self._pose("target", (-0.23, -0.035, 0.23))

    def release(self, x, y, failed, severity):
        if self.task == "place_close":
            if failed:
                x = math.copysign(0.162 + 0.038 * severity, x)
            self._pose("target", (x, y, 0.188))
        elif self.task == "bridge_load":
            if failed:
                x = math.copysign(0.10 + 0.02 * severity, x)
            self._pose("target", (x, y, 0.097))
        else:
            tilt = vx = 0.0
            if failed:
                sign = math.copysign(1, x)
                x = sign * (0.050 + 0.009 * severity)
                tilt = sign * (0.035 + 0.06 * severity)
                vx = sign * (0.075 + 0.050 * severity)
            self._pose("target", (x, y, 0.119), tilt, vx)
        self.step(14)

    def release_in_flight(self, x, y, vx, height=0.121):
        """Align the block at x, y in the first post-release frame, before contact."""
        steps = 14
        x0 = x - steps * self.model.opt.timestep * vx
        self._pose("target", (x0, y, height), vx=vx)
        self.step(steps)

    def _touching(self, name_a, name_b):
        pair = {self.model.geom(name_a).id, self.model.geom(name_b).id}
        return any(
            {contact.geom1, contact.geom2} == pair and contact.dist <= 0.001
            for contact in self.data.contact
        )

    def _stable(self, name):
        velocity = self.data.joint(name).qvel
        return bool(np.linalg.norm(velocity[:3]) < 0.025 and np.linalg.norm(velocity[3:]) < 0.24)

    def gate_satisfied(self):
        if not self._stable("target"):
            return False
        if self.task == "place_close":
            geom = self.data.geom("target")
            corners = (_CUBE_CORNERS * 0.035) @ geom.xmat.reshape(3, 3).T + geom.xpos
            return bool(
                np.all(np.abs(corners[:, 0]) <= 0.146)
                and np.all(np.abs(corners[:, 1]) <= 0.106)
                and np.max(corners[:, 2]) < 0.134
                and self._touching("target", "box_floor")
            )
        if self.task == "bridge_load":
            return bool(self.data.geom("target").xmat[8] > 0.98 and
                        self._touching("target", "left") and self._touching("target", "right"))
        geom = self.data.geom("target")
        return bool(geom.xpos[2] > 0.093 and geom.xmat[8] > 0.90 and self._touching("target", "base"))

    def stable_gate(self):
        # Check the physical predicate every 20 ms for the final 100 ms of a passive rollout.
        self.step(WAIT_STEPS - 50)
        checks = []
        for _ in range(6):
            checks.append(self.gate_satisfied())
            if len(checks) < 6:
                self.step(10)
        return all(checks)

    def finish(self, retry, x, y):
        if retry:
            self.release(x, y, failed=False, severity=0.0)
            self.step(WAIT_STEPS)
        if self.task == "place_close":
            self.data.ctrl[0] = 0
        else:
            self._pose("top", (0, 0, 0.162 if self.task == "bridge_load" else 0.204))
        self.step(500)
        if self.task == "place_close":
            return self.gate_satisfied() and abs(float(self.data.joint("hinge").qpos[0])) < 0.035
        return self.gate_satisfied() and self._stable("top") and self._touching("top", "target")
