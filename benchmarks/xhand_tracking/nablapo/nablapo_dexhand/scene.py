"""The hand-object scene of a SPIDER clip on NablaEngine's forest engine.

SPIDER's clips (github.com/facebookresearch/spider, the ``retarget/retarget_full`` dataset) come with a MuJoCo scene per
task: a floating hand whose palm moves on three slides and three hinges, the fingers' hinges, all position actuators;
the object on a free joint with its convex pieces; the floor; explicit contact pairs between them. The scene here is
that file with SPIDER's solver settings for hands (ndm-gym's ``motion.sources.spider.load_scene``: 10 ms steps, the
implicitfast integrator, 20 Newton iterations), without the mocap target markers and the visual geoms (the bodies keep
the mass and inertia the full scene compiles to), converted by ``nablaengine.envs.convert.to_engine``. The qpos layout
is the scene's: the hand's joints in actuator order, then the object's position and quaternion (w, x, y, z).
"""

import os
from dataclasses import dataclass, field

import mujoco
import numpy as np

SIM_DT = 0.01
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
OBJECT_BODY = "right_object"
NUM_PALM = 6  # the palm's joints: three slides, then three hinges


def scene_path(clip_dir):
    """The scene file of a clip directory (<dataset>/<robot>/<side>/<task>/<trial>): <task>/scene.xml."""
    return os.path.join(os.path.dirname(os.path.normpath(clip_dir)), "scene.xml")


def load_spec(clip_dir):
    """MjSpec of the clip's full scene (visual geoms and reference markers included), its files by absolute path."""
    path = scene_path(clip_dir)
    spec = mujoco.MjSpec.from_file(path)
    base = os.path.dirname(path)
    for me in spec.meshes:
        if me.file:
            me.file = os.path.normpath(os.path.join(base, spec.meshdir or "", me.file))
    for t in spec.textures:
        if t.file:
            t.file = os.path.normpath(os.path.join(base, spec.texturedir or "", t.file))
    spec.meshdir = spec.texturedir = ""
    return spec


def source_spec(clip_dir, solver_iterations=20):
    """MjSpec of the clip's scene for the physics: SPIDER's settings, files by absolute path, no mocap bodies, only the
    geoms of the contact pairs (and those with contype or conaffinity), every body's compiled inertia made explicit."""
    spec = load_spec(clip_dir)
    spec.option.timestep = SIM_DT
    spec.option.iterations, spec.option.ls_iterations = int(solver_iterations), 50
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for i, g in enumerate(spec.geoms):
        if not g.name:
            g.name = f"geom{i}"
    m0 = spec.compile()
    keep = {m0.geom(int(g)).name for g in np.concatenate([m0.pair_geom1, m0.pair_geom2])}
    keep |= {m0.geom(g).name for g in range(m0.ngeom) if m0.geom_contype[g] or m0.geom_conaffinity[g]}
    for b in spec.bodies:
        if b.name == "world" or b.mocap:
            continue
        i = m0.body(b.name).id
        b.explicitinertial = True
        b.mass = float(m0.body_mass[i])
        b.ipos = m0.body_ipos[i].tolist()
        b.iquat = m0.body_iquat[i].tolist()
        b.inertia = m0.body_inertia[i].tolist()
    for b in [b for b in spec.bodies if b.name != "world" and b.mocap]:
        spec.delete(b)
    for g in [g for g in spec.geoms if g.name not in keep]:
        spec.delete(g)
    used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
    for me in [me for me in spec.meshes if me.name not in used]:
        spec.delete(me)
    return spec


@dataclass
class Scene:
    model: mujoco.MjModel     # the physics model (NablaEngine's conversion)
    source: mujoco.MjModel    # the source model (the same qpos / qvel layout): kinematics and the C reference
    xml: str
    notes: list = field(default_factory=list)

    @property
    def nu(self):
        return int(self.model.nu)

    def layout(self):
        """(hand joints' qpos addresses, their dof addresses, the object's qpos address, its dof address); raises
        unless the scene is one hand (a palm's three slides and three hinges, then finger hinges, in actuator order,
        joint qpos 0..nu-1) and one free object after it."""
        m = self.source
        J = mujoco.mjtJoint
        joints = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)]
        kinds = [int(m.jnt_type[j]) for j in joints]
        want = [J.mjJNT_SLIDE] * 3 + [J.mjJNT_HINGE] * (m.nu - 3)
        if kinds != [int(k) for k in want] or m.nu <= NUM_PALM:
            raise ValueError("the scene's actuators are not one hand's palm slides and hinges, then finger hinges")
        qa = m.jnt_qposadr[joints]
        da = m.jnt_dofadr[joints]
        if not (np.array_equal(qa, np.arange(m.nu)) and np.array_equal(da, np.arange(m.nu))):
            raise ValueError("the hand's joints are not the first coordinates of qpos and qvel")
        b = m.body(OBJECT_BODY).id
        if int(m.body_jntnum[b]) != 1 or int(m.jnt_type[m.body_jntadr[b]]) != int(J.mjJNT_FREE):
            raise ValueError(f"the scene's {OBJECT_BODY!r} has no free joint")
        j = int(m.body_jntadr[b])
        oq, od = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        if (oq, od) != (m.nu, m.nu) or m.nq != m.nu + 7 or m.nv != m.nu + 6:
            raise ValueError("the scene is not the hand's joints followed by the object's free joint")
        return qa, da, oq, od

    def keypoint_sites(self):
        """The site ids of the tracked keypoints: the palm, then the fingertips the hand has (thumb to pinky)."""
        m = self.source
        sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)  # noqa: E731
        palm = sid("right_palm")
        tips = [sid(f"right_{f}_tip") for f in FINGERS]
        tips = [t for t in tips if t >= 0]
        if palm < 0 or len(tips) < 2:
            raise ValueError("the scene lacks the right palm's site or its fingertip sites")
        return [palm] + tips


def build_scene(clip_dir, solver_iterations=20):
    """The clip's scene converted for NablaEngine (nablaengine.envs.convert.to_engine) and its source model."""
    from nablaengine.envs import convert
    xml = source_spec(clip_dir, solver_iterations).to_xml()
    conv = convert.to_engine(xml)
    m, mc = conv.model, conv.original
    m.opt.iterations = mc.opt.iterations = int(solver_iterations)
    return Scene(m, mc, xml, list(conv.notes))


def check(scene):
    """The forest engine's capability report of the scene's physics model."""
    from nablaengine.model import capability
    return capability.check_forest(scene.model)
