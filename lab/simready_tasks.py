"""Environments built from a prompt, for robots imported from SimReady Central.

assets/registry.json holds two lists:
  robots  what simready_import.py read from each imported USD
  envs    what the agent was asked for: which robot, which terrain, how fast, pushes or not

Every entry in envs becomes a gym task with the id stored in the entry. The task reuses
Isaac Lab's stock velocity-tracking environment and swaps in the imported robot and the
requested settings. Imported by launch.py before the isaaclab CLI starts; the Isaac Lab
config classes are built lazily, only when the CLI asks for them.
"""
import json
import os
import re
from pathlib import Path

import gymnasium as gym

ASSETS_DIR = Path(os.environ.get("SIMREADY_ASSETS", Path(__file__).resolve().parents[1] / "assets"))
REGISTRY = ASSETS_DIR / "registry.json"


def _registry():
    try:
        return json.loads(REGISTRY.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def envs():
    reg = _registry()
    robots = {r["name"]: r for r in reg.get("robots", []) if r.get("trainable")}
    return [(e, robots[e["robot"]]) for e in reg.get("envs", []) if e.get("robot") in robots]


def _safe(env_id):
    return re.sub(r"[^A-Za-z0-9]", "_", env_id)


def _env_cfg(env, robot):
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets.articulation import ArticulationCfg
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils import configclass

    from isaaclab_tasks.core.velocity import mdp
    from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg

    height = robot["standing_height"]
    rough = env.get("terrain") == "rough"
    speed = float(env.get("max_speed", 1.0))

    @configclass
    class Rewards(RewardsCfg):
        # Without a height term a legged robot can collect the alive bonus from a crouch.
        base_height_l2 = RewTerm(func=mdp.base_height_l2, weight=-30.0,
                                 params={"target_height": height, "sensor_cfg": None})

    robot_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=robot["usd_path"],
            activate_contact_sensors=True,
            rigid_props=PhysxRigidBodyCfg(disable_gravity=False, retain_accelerations=False, linear_damping=0.0,
                                          angular_damping=0.0, max_linear_velocity=1000.0,
                                          max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
            articulation_props=[
                PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=4,
                                     solver_velocity_iteration_count=0),
                NewtonArticulationCfg(self_collision_enabled=False),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, height + 0.03),
                                                   joint_pos=robot["default_joint_pos"], joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=0.9,
        actuators={"legs": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=robot["stiffness"],
                                               damping=robot["damping"], effort_limit_sim=robot["effort_limit"])},
    )

    @configclass
    class EnvCfg(LocomotionVelocityRoughEnvCfg):
        rewards: Rewards = Rewards()

        def __post_init__(self):
            super().__post_init__()
            self.scene.robot = robot_cfg
            base = robot["base_body"]
            # bodies are not always direct children of the robot prim (X30 keeps them under Geometry/)
            parent = os.path.dirname(robot.get("base_path", base))
            self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/" + (parent + "/" if parent else "") + "[^/]*"
            if rough:
                # scale the stock terrains to the robot: step heights as a share of its standing height
                # the root body is not always a direct child of the robot prim (X30: Geometry/TORSO)
                self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + robot.get("base_path", base)
                k = min(1.0, height / 0.6)
                terrains = self.scene.terrain.terrain_generator.sub_terrains
                terrains["boxes"].grid_height_range = (0.025 * k, 0.17 * k)
                terrains["random_rough"].noise_range = (0.01, 0.1 * k)
                terrains["random_rough"].noise_step = 0.01
                terrains["pyramid_stairs"].step_height_range = (0.03 * k, 0.2 * k)
                terrains["pyramid_stairs_inv"].step_height_range = (0.03 * k, 0.2 * k)
                self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
            else:
                newton_mjwarp = self.sim.physics.newton_mjwarp
                newton_mjwarp.solver_cfg.njmax = 80
                newton_mjwarp.solver_cfg.nconmax = 40
                self.sim.physics.default = newton_mjwarp
                self.scene.terrain.terrain_type = "plane"
                self.scene.terrain.terrain_generator = None
                self.scene.height_scanner = None
                self.observations.policy.height_scan = None
                self.curriculum.terrain_levels = None
            # what the prompt asked for
            ranges = self.commands.base_velocity.ranges
            ranges.lin_vel_x = (-speed, speed)
            ranges.lin_vel_y = (-speed / 2, speed / 2)
            if not env.get("pushes", True):
                self.events.push_robot = None
            # the robot's own body names
            self.actions.joint_pos.scale = 0.25
            self.rewards.feet_air_time.params["sensor_cfg"].body_names = robot["feet_regex"]
            self.rewards.feet_air_time.weight = 0.25 if not rough else 0.01
            self.rewards.undesired_contacts = None
            self.rewards.flat_orientation_l2.weight = -2.5 if not rough else 0.0
            self.rewards.dof_torques_l2.weight = -0.0002
            self.rewards.track_lin_vel_xy_exp.weight = 1.5
            self.rewards.track_ang_vel_z_exp.weight = 0.75
            self.rewards.dof_acc_l2.weight = -2.5e-7
            self.rewards.action_rate_l2.weight = -0.005
            self.terminations.base_contact.params["sensor_cfg"].body_names = base
            for term in ("add_base_mass", "base_com", "base_external_force_torque"):
                ev = getattr(self.events, term, None)
                if ev is not None and "asset_cfg" in ev.params:
                    ev.params["asset_cfg"].body_names = base

    EnvCfg.__name__ = f"Env_{_safe(env['id'])}"
    return EnvCfg


def _agent_cfg(env, robot):
    from isaaclab.utils import configclass

    from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg

    @configclass
    class AgentCfg(UnitreeGo2RoughPPORunnerCfg):
        def __post_init__(self):
            super().__post_init__()
            self.experiment_name = _safe(env["id"]).lower()
            self.max_iterations = 600

    return AgentCfg


def scenes():
    reg = _registry()
    assets = {r["name"]: r for r in reg.get("robots", [])}
    out = []
    for s in reg.get("scenes", []):
        if s.get("robot") in assets and all(p["name"] in assets for p in s.get("props", [])):
            out.append((s, assets))
    return out


def _scene_cfg(scene, assets):
    """A scene to look at and test: one robot holding its default pose, plus props, on a floor."""
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.envs import ManagerBasedEnvCfg, mdp
    from isaaclab.managers import ObservationGroupCfg as ObsGroup
    from isaaclab.managers import ObservationTermCfg as ObsTerm
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.utils import configclass

    from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

    robot = assets[scene["robot"]]
    stiffness, damping = robot["stiffness"], robot["damping"]
    if robot.get("fixed_base"):
        # an arm bolted down has to hold its own links out against gravity: much stiffer than a
        # walking robot of the same mass, and well damped
        stiffness = min(max(40.0 * float(robot.get("mass") or 5.0), 40.0), 2000.0)
        damping = stiffness / 10.0
    robot_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=robot["usd_path"],
            fix_root_link=bool(robot.get("fixed_base")),
            articulation_props=[PhysxArticulationCfg(enabled_self_collisions=False),
                                NewtonArticulationCfg(self_collision_enabled=False)],
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(scene["robot_pos"]),
                                                   joint_pos=robot["default_joint_pos"], joint_vel={".*": 0.0}),
        actuators={"all": ImplicitActuatorCfg(
            joint_names_expr=[".*"], stiffness=stiffness, damping=damping,
            effort_limit_sim=(robot.get("effort_limits") if len(robot.get("effort_limits") or {}) == robot.get("joints")
                              else robot.get("effort_limit")))},
    )

    fields = {
        "plane": AssetBaseCfg(prim_path="/World/GroundPlane", init_state=AssetBaseCfg.InitialStateCfg(),
                              spawn=sim_utils.GroundPlaneCfg(color=(1.0, 1.0, 1.0)), collision_group=-1),
        "sky_light": AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=1500.0)),
        "robot": robot_cfg,
    }
    for i, p in enumerate(scene.get("props", [])):
        a = assets[p["name"]]
        collision = [sim_utils.UsdPhysicsCollisionCfg(),
                     sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull")]
        if p.get("static"):
            # furniture: a fixed collider, not a body. SimReady props ship with a rigid body on an
            # inner prim, so it is switched off; a kinematic flag alone did not hold under Newton.
            fields[f"prop_{i}"] = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Prop_" + str(i),
                spawn=sim_utils.UsdFileCfg(usd_path=a["usd_path"], collision_props=collision,
                                           rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=False)),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(p["pos"])),
            )
        else:
            fields[f"prop_{i}"] = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Prop_" + str(i),
                spawn=sim_utils.UsdFileCfg(usd_path=a["usd_path"], collision_props=collision,
                                           rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                                           mass_props=sim_utils.MassCfg(mass=float(p.get("mass") or 0.2))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(p["pos"])),
            )
    SceneCfg = configclass(type("SceneCfg", (InteractiveSceneCfg,), dict(fields, __annotations__={k: type(v) for k, v in fields.items()})))

    @configclass
    class ActionsCfg:
        joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.5,
                                               use_default_offset=True)

    @configclass
    class ObservationsCfg:
        @configclass
        class PolicyCfg(ObsGroup):
            joint_pos = ObsTerm(func=mdp.joint_pos_rel)

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = True

        policy: PolicyCfg = PolicyCfg()

    @configclass
    class EnvCfg(ManagerBasedEnvCfg):
        sim: SimulationCfg = SimulationCfg(dt=0.005, physics=RoughPhysicsCfg())
        scene: SceneCfg = SceneCfg(num_envs=1, env_spacing=4.0)
        observations: ObservationsCfg = ObservationsCfg()
        actions: ActionsCfg = ActionsCfg()

        def __post_init__(self):
            self.decimation = 4
            self.sim.render_interval = self.decimation
            self.sim.physics.default = self.sim.physics.newton_mjwarp
            # the camera build_scene worked out from the sizes of what was placed
            view = scene.get("view")
            if view:
                self.viewer.lookat = tuple(view["lookat"])
                self.viewer.eye = tuple(view["eye"])

    EnvCfg.__name__ = f"Scene_{_safe(scene['id'])}"
    return EnvCfg


_built = {}


def __getattr__(name):                       # PEP 562: build config classes on first use
    for env, robot in envs():
        for prefix, make in (("Env_", _env_cfg), ("Agent_", _agent_cfg)):
            if name == prefix + _safe(env["id"]):
                if name not in _built:
                    _built[name] = make(env, robot)
                return _built[name]
    for scene, assets in scenes():
        if name == "Scene_" + _safe(scene["id"]):
            if name not in _built:
                _built[name] = _scene_cfg(scene, assets)
            return _built[name]
    raise AttributeError(name)


for _env, _robot in envs():
    if _env["id"] not in gym.registry:
        gym.register(
            id=_env["id"],
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}:Env_{_safe(_env['id'])}",
                    "rsl_rl_cfg_entry_point": f"{__name__}:Agent_{_safe(_env['id'])}",
                    "default_agent": "rsl_rl"},
        )

for _scene, _assets in scenes():
    if _scene["id"] not in gym.registry:
        gym.register(id=_scene["id"], entry_point="isaaclab.envs:ManagerBasedEnv", disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": f"{__name__}:Scene_{_safe(_scene['id'])}"})
