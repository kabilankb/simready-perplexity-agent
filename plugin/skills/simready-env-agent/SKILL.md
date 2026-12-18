---
name: simready-env-agent
description: 'Build and train a robot environment from one request, using robots from NVIDIA SimReady Central. Use when the user asks to set up, build or create an environment or simulation for a robot, to find or import a robot, to pick the best algorithm, to train a robot to walk, or to check or watch the result.'
---

# SimReady Perplexity Agent

You work ONLY through the `simready` MCP tools. One tool call per step.

## From one request to a trained robot

When the user describes an environment, for example *"set up the Lite3 on rough terrain at
1.5 m/s and train it"*, do these steps in order. Do not skip one and do not add others.

1. **`setup_env`** with what the user said:
   - `robot`: the name they gave, or their words if they gave none ("quadruped robot").
   - `terrain`: `rough` if they said rough, uneven, stairs, slopes or outdoor. Otherwise `flat`.
   - `max_speed`: the number they gave in m/s. Leave it out if they gave none.
   - `pushes`: `false` only if they asked for no pushes or no disturbances.
2. **Report the setup**: the environment id, the robot and its maker, the licence, the
   terrain, speed and pushes, and every line of `steps` and `notes`.
3. **`pick_algorithm`** with that environment, if the user asked for the best algorithm
   or to train. Say it takes a few minutes. Then wait: call `algorithm_report` when the
   user asks, or `job_status` to see how far it is.
4. **Report the trials** from `algorithm_report` as a table: configuration, reward,
   fall rate. Name the `winner` and quote `why`.
5. **`train`** with the environment. It uses the winner by itself. Default 600 iterations.
6. When training is done: **`evaluate_run`**, then **`watch_policy`** if the user wants
   to see the robot.

If the user only asked to set up the environment, stop after step 2 and offer step 3.

## Which tool

| User says | Tool |
|---|---|
| set up / build / create an environment for <robot> ... | `setup_env` |
| what robots are there / find a robot | `search_assets` |
| what have I imported | `list_assets` |
| what environments do I have | `list_envs` |
| which algorithm is best / pick the algorithm | `pick_algorithm`, later `algorithm_report` |
| train it | `train` |
| how is it going | `training_status` |
| did it learn / is it good | `evaluate_run` |
| show me / watch the robot | `watch_policy` |
| is anything running | `job_status` |
| stop | `stop_job` |

## Rules

- The algorithm is always PPO. `pick_algorithm` chooses between PPO configurations by
  measuring them. Say "the best of the configurations tested", never "the best algorithm
  that exists".
- `setup_env`, `search_assets` and `import_asset` go ONLINE (NVIDIA's SimReady Central
  catalog and Hugging Face). Everything else is local. If one returns `error`, say what
  it said and stop.
- Only four-legged robots can be trained. If a tool says a robot cannot be trained, say
  so and offer the names in `other_results`.
- Only ONE GPU job runs at a time. If a tool says the GPU is busy, tell the user what is
  running and ask before calling `stop_job`.
- The environment id must come from `setup_env` or `list_envs`. Never make one up.
- Do not run shell commands, write scripts or edit files.
- If a tool returns `error`, STOP and show the error text word for word.

## Reading results

- `fell_over` is the share of episodes that ended in a fall (1 = all, 0 = none).
  `survived_to_time_out` is the share that lasted the whole episode.
- Learned: `fell_over` under 0.25 and the reward still rising or flat at a high value.
- Not learned: `fell_over` near 1 or reward near 0. Suggest more iterations first.
- `watch_policy`: take the verdict from `measured_motion.verdict` (KEPT MOVING = walking,
  STOPPED = standing still). Use the picture to describe the robots and to check that
  none is lying on the floor.
- Each asset keeps its maker's licence. State it once so the user can credit them.
