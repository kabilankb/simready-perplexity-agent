# SimReady Perplexity Agent

[![Self-test](https://github.com/kabilankb/simready-perplexity-agent/actions/workflows/selftest.yml/badge.svg)](https://github.com/kabilankb/simready-perplexity-agent/actions/workflows/selftest.yml)

**One prompt builds a robot training environment.** Tell Perplexity Portable Computer which robot you want and where it should walk. The agent finds the robot on NVIDIA SimReady Central, imports it, builds the environment you described, picks a training configuration by measuring the options, and trains it, on a local model and one Dell machine: PPLX 27B on a Pro Max 16 Plus laptop, or Qwen 27B on a Pro Max with GB10.

**[Project page](https://kabilankb.github.io/simready-perplexity-agent/)** · [On the GB10](#on-the-dell-pro-max-with-gb10-with-qwen-27b) · [Setup](#setup) · [Results](#results-on-the-laptop) · [How it works](#how-it-works) · [Limits](#limits)

![DEEP Robotics Lite3 walking, shown as a motion trail](docs/media/lite3-trail.jpg)

*DEEP Robotics Lite3, found, imported, set up and trained from one request. Asset by DEEP Robotics, CC-BY-4.0, via NVIDIA SimReady Central. Recording: [`docs/media/lite3-walk.mp4`](docs/media/lite3-walk.mp4).*

## Watch it run in the Perplexity chat on the GB10

**The project in 48 seconds:** [watch on the project page](https://kabilankb.github.io/simready-perplexity-agent/#overview) or open [`docs/media/overview.mp4`](docs/media/overview.mp4).

A screen recording of Perplexity Portable Computer on the Dell Pro Max with GB10, working locally. It was recorded before the project switched to Qwen 27B on the GB10, so the model label in the recording shows the earlier model: [watch on the project page](https://kabilankb.github.io/simready-perplexity-agent/#chat) or open [`docs/media/gb10-chat.mp4`](docs/media/gb10-chat.mp4).

[![Perplexity chat on the GB10: the scene test passed with all four checks](docs/media/gb10-chat-poster.jpg)](https://kabilankb.github.io/simready-perplexity-agent/#chat)

Two requests in the chat. *Search SimReady Central for robot arms* calls `search_assets` and lists nine arms in 18 seconds. *Put so101_new_calib and screw driver and test it* calls `build_scene` then `test_scene`, and reports PASS with all four checks in 46 seconds.

## The prompt

```
Set up the Lite3 on flat ground, pick the best algorithm and train it.
```

That one sentence builds a **training environment** and becomes six steps, each a single tool call:

| Step | Tool | What it does |
|---|---|---|
| 1 | `setup_env` | Searches SimReady Central, downloads the robot at a pinned revision, reads it from its USD, builds the environment |
| 2 | `pick_algorithm` | Trains each candidate configuration for a short while and keeps the one that learned most |
| 3 | `algorithm_report` | Shows each configuration's reward and fall rate, and the winner |
| 4 | `train` | Trains with the winner |
| 5 | `evaluate_run` | Judges the result: reward trend, share of episodes that fell or survived |
| 6 | `watch_policy` | Records the robot and returns a picture the local model can read |

What you can say in the prompt:

| You say | What changes |
|---|---|
| a robot name, or just "a quadruped robot" | which asset is found and imported |
| "flat" / "rough", "stairs", "slopes", "outdoor" | flat ground, or rough terrain scaled to the robot's size |
| "at 1.5 m/s" | the top commanded walking speed (0.2 to 3.0 m/s) |
| "no pushes" | turns off the random shoves used to teach recovery |

## Any robot, any assets: build, launch, test

The same agent builds a scene from a robot and objects you name, launches it in Isaac Lab and tests it.

```
Put the SO-101 arm on a stainless table with a torx screwdriver, and test it.
```

![SO-101 arm on a stainless steel table with a torx screwdriver beside it](docs/media/scene-arm.jpg)

*Three SimReady assets from two makers, laid out and simulated from one request. SO-101 from nvidia/isaacsim-assets (Apache-2.0); table and screwdriver from nvidia/simready-assets (CC-BY-4.0).*

| Step | Tool | What it does |
|---|---|---|
| 1 | `build_scene` | Finds and imports each asset, then lays them out: furniture on the floor, small objects on top of it, the robot beside it or on it |
| 2 | `test_scene` | Launches the scene, holds the robot in its default pose and checks the physics. Returns PASS or FAIL with a picture |
| 3 | `view_scene` | Opens the live 3D web viewer |

What the test checks, and what it found on that scene:

| Check | Result |
|---|---|
| The scene loads in the simulator | Passed, loaded in 8.3 s |
| Nothing blows up (all positions stay finite) | Passed, 300 steps |
| The robot holds its default pose | Passed, largest joint error 0.037 rad |
| The screwdriver stays where it was put | Passed, moved 1.7 cm while settling |

The whole test took 21 seconds. Any robot can go in a scene: arms, grippers, humanoids and quadrupeds. A robot without feet is pinned by its base. The same request with the Lite3 quadruped standing beside the table also passed.

**One request now does all three.** Since that recording, `build_scene` builds the scene, tests it and, when the test passes, opens the live 3D viewer in the browser by itself. Measured with Qwen 27B on the GB10: one tool call, 31 seconds from request to a tested scene with the viewer running.

### It reads the whole request

The agent takes the robot, every object with its count and describing words, the surface and where the robot goes out of one sentence, and decides which SimReady asset each word means before anything is downloaded:

- **Counts:** "two torx screwdrivers" or "3 apples" places that many.
- **The right table:** the catalogue gives each asset's size before download, so a table or bench for an arm is chosen at working height (0.6 to 1.1 m). "wooden table" picks a 0.76 m wood table over a 0.44 m coffee table.
- **Says how sure it is:** every item comes back as already imported, exact, likely or guess, with up to three alternatives. A named model is never swapped for another: "Unitree G1" is refused with the closest robots, because SimReady Central does not list it.
- **Asks when unsure:** `plan_scene` shows the choices without downloading anything. For "a robot arm and some kitchen stuff" it flags "kitchen stuff" as a guess and asks which of four items you mean.
- **Follow-ups change the scene:** "now replace the screwdrivers with a cardboard box" keeps the robot and table, removes the screwdrivers and adds the box, as a new scene id.
- **Objects stay off the robot:** when an arm's default pose lies along the table, small objects go in a lane beside it, and anything that does not fit goes on the floor, with the reason in `steps`.

Tested with Qwen 27B on the GB10, driven directly with the skill and the real tools: the first two requests took one `build_scene` call each and passed the scene test (74 s and 57 s), and the third took one `plan_scene` call (26 s) and stopped to ask. `server/test_scene_words.py` checks the matching offline. Not yet recorded in the Perplexity chat.

### Checked against NVIDIA's SimReady specification

The agent can also ask NVIDIA's own validator, `simready-validate` from [SimReady Foundation](https://github.com/NVIDIA/simready-foundation), whether an imported asset meets the specification (`validate_asset`). This is a static check of the USD file, separate from the physics test.

| Asset | Profile | Result |
|---|---|---|
| Stainless table, torx screwdriver | Robotics-Prop 4.0.0 | passed |
| SO-101 arm, UR10e arm | Robot-Body 4.0.0 | passed |
| Sealed cardboard box | Robotics-Prop 4.0.0 | not passed: one texture rule (VM.TEX.003) |
| Lite3, X30 quadrupeds | Robot-Body 4.0.0 | not passed: RV.004, and for the Lite3 three rigid-body rules |
| All three props | Robotics-Prop 5.0.0 (newest) | not passed: the new forward-axis rule (AF.001) |

Asked in plain English ("Is the UR10e a valid SimReady asset?"), Qwen 27B on the GB10 made one `validate_asset` call and answered in 18 seconds: passed Robot-Body 4.0.0, no blocking requirements.

The assets that did not pass still loaded and simulated in the tests above: the validator checks the file against the written specification, not whether it runs. The validator is optional: install it with `uv venv ~/simready-foundation/.venv --python 3.12 && uv pip install --python ~/simready-foundation/.venv/bin/python simready-validate simready-foundation-tier-core usd-core`.

What the first chat runs exposed, and what changed:

| Small scenes | A big arm on a box |
|---|---|
| ![SO-101 arm on the floor with a screwdriver within reach](docs/media/scene-arm-floor.jpg) | ![UR10e arm mounted on a cardboard box, holding its arm out level](docs/media/scene-ur10e.jpg) |
| The camera stood too far back from a 27 cm arm and the screwdriver lay out of reach. The camera now frames what was placed, and objects go within reach | The arm was placed past the edge of the box, and drooped. Placement now uses each asset's real footprint, and each joint gets its own torque limit: joint error fell from 0.37 to 0.09 rad |

- **Results were hard to find.** The picture and video are now also copied to `~/simready-results/` under the scene's name, and the agent gives both paths.
- **A named model was swapped for another.** Asking for an SO-101 once imported a Fanuc arm. Model names are now matched against file names, and the tool refuses rather than substitute.
- **One session used a different tool server.** With a second MCP server connected, the model once answered a SimReady search from that server's catalogue. The skill now tells it to use only the `simready` tools for these requests.

The test earned its place on the first run: the table fell through the floor and took the screwdriver with it, because a "kinematic" flag did not hold under the Newton physics engine. Fixed furniture is now created as a fixed collider instead.

## The problem

A simulation-ready robot file is not a training environment. Between the two sits work only a specialist does: reading the robot's joints and limits, choosing a standing pose and gains, naming its feet and root body for the rewards and sensors, scaling terrain to its size, and choosing training settings. Each robot needs a hand-written config.

NVIDIA's [SimReady Central](https://huggingface.co/spaces/nvidia/simready-central) now puts makers' robots in one searchable catalog with consistent metadata. This project closes the remaining gap, for students, small labs and robot makers who want to see their robot walk without writing that config.

## Results on the laptop

Measured on 18 December 2026 on the laptop below, with PPLX 27B loaded in Perplexity the whole time.

### One request, start to finish: Lite3 on flat ground

| Step | Result | Time |
|---|---|---:|
| Find and import | Lite3 by DEEP Robotics, CC-BY-4.0, 36.9 MB, 16 files, sizes checked | 3 s, files cached |
| Read from the USD | 17 bodies, 12 revolute joints with limits and torque limits, four feet, root body, 11.9 kg | included |
| Derived | Standing pose (knee 1.55 rad, thigh −0.77 rad), standing height 0.31 m, starting gains from the mass | included |
| Pick the configuration | Three trials of 80 iterations each, 4,096 robots | 3 min 11 s |
| Train with the winner | 600 iterations, 4,096 robots, 149,000 simulation steps per second | 6 min 43 s |
| Outcome | Mean reward 40.1. 98.9% of episodes ran to the end, 1.1% ended in a fall | |
| Watch | Measured motion: KEPT MOVING (1.18). PPLX 27B: "a row of copies of the robot spread out along the floor… none of them is lying on the floor" | 31 s |

### The trials

| Configuration | Reward after 80 iterations | Episodes ending in a fall | Time |
|---|---:|---:|---:|
| `compact`: PPO, 3×128 network | 5.90 | 63% | 53 s |
| `wide`: PPO, 512-256-128 network | 8.23 | 62% | 68 s |
| **`wide_steady`**: the same network, half the exploration bonus | **9.86** | **38%** | 69 s |

The algorithm is PPO from RSL-RL in every case: it is what Isaac Lab ships for thousands of robots in parallel, and the only training library installed here. What the trials choose is its configuration. "Best" means best of these three, measured on this environment.

### A second robot and rough terrain

- **X30 on rough terrain at 1.5 m/s.** One `setup_env` call found the X30 (DEEP Robotics, 55.8 kg), downloaded its 74.7 MB package and built the environment in 28 seconds.
- **Rough-terrain trials were inconclusive, and the tool said so.** After 80 iterations every configuration still fell in every episode. The report sets `conclusive: false`, keeps Isaac Lab's default and explains why, instead of naming a winner from noise.
- **X30 on flat ground is learning but not finished.** After 300 iterations its reward was rising and 36% of episodes ran to the end.
- **Peak GPU memory** during the trials was 23.9 GB of 24.5 GB.

## How it works

```
You ──► Perplexity Portable Computer ──► simready MCP server ──► local server ──► Isaac Lab 3
        (harness, Local mode)            (19 tools, stdio)       127.0.0.1:5571   Newton + RSL-RL
              ▲                          + skill                      │
              ▼                                                       ▼ only for search and import
          PPLX 27B (same GPU)                              NVIDIA SimReady Central · Hugging Face
```

- **`lab/simready_import.py`** downloads a package through SimReady Central's manifest and reads the robot from the USD with OpenUSD: bodies, joints, limits, drive limits, mass, feet and root body. It derives a standing pose from the joint limits: a knee is a joint whose range excludes zero, and the thigh is set to half the knee angle so the foot sits under the hip.
- **`lab/simready_tasks.py`** turns each environment request into an Isaac Lab task. It starts from Isaac Lab's stock velocity-tracking environment and swaps in the robot, its body names, the terrain, the speed range and the pushes.
- **`server/simready_server.py`** is a standard-library Python server: search, import, environment specs, the trials, one GPU job at a time, log parsing and checkpoints.
- **`mcp/simready-mcp.mjs`** exposes 19 tools to Perplexity. Environment ids are offered as a fixed list.
- **`plugin/`** holds the skill that turns one request into the six steps.

Nothing here is specific to one robot. The two robots tested store their bodies at different depths in the USD, and the same code handled both after it was taught to follow the asset's own structure.

**What goes online:** `setup_env`, `build_scene`, `plan_scene`, `search_assets` and `import_asset` contact NVIDIA's SimReady Central search service and download from Hugging Face. They send your search words and nothing else; `plan_scene` only searches and downloads nothing. Training, trials, evaluation and watching are local, and no cloud model is called at any point.

## On the Dell Pro Max with GB10, with Qwen 27B

The same project runs unchanged on the GB10 desktop. There Perplexity Portable Computer serves **Qwen 27B** as the local model, and the simulator trains beside it in the same 128 GB of unified memory.

![SO-101 arm on a stainless table with a screwdriver, rendered on the GB10](docs/media/scene-gb10.jpg)

Measured on the GB10 with the model loaded:

| What | Result |
|---|---|
| Train the Lite3: 300 iterations, 4,096 robots | 2 min 44 s, about 180,000 simulation steps per second |
| Outcome | Reward 35.65; 97.3% of episodes ran to the end |
| Arm scene built, tested and opened in the viewer, one tool call | 31 s |
| Arm scene test alone | PASS in 23 s, all four checks |
| Memory in use, model loaded | 94 GB of 121 GB usable before training, 97 GB during |

| Component | Specification |
|---|---|
| System | Dell Pro Max with GB10 (FCM1253) |
| Chip | NVIDIA GB10: Blackwell GPU with a 20-core Arm CPU (10 Cortex-X925 + 10 Cortex-A725) |
| Memory / storage | 128 GB unified memory shared by CPU and GPU; 4 TB NVMe SSD |
| Operating system | Ubuntu 24.04.5 LTS (arm64), NVIDIA driver 580.196 |
| Harness | Perplexity Portable Computer 26.12.1, Local mode, cloud models blocked |
| Local model | Qwen 27B (Perplexity's Qwen 3.8 27B build, 26 GB on disk), served by vLLM in a container Perplexity manages, on 127.0.0.1, with speculative decoding, a 262,144-token context and 65% of GPU memory reserved; it reads pictures as well as text |
| Simulation and training | Isaac Lab 3.0 (arm64, installed with uv in 7 minutes), Newton physics, PyTorch 2.11, RSL-RL |

Setup on the GB10 is the same as below, with two differences: the MCP command is `/usr/bin/node`, and the server is best left running in tmux:

```bash
tmux new-session -d -s simready "bash ~/simready-perplexity-agent/server/start.sh > ~/simready-server.log 2>&1"
```

The timings in these tables come from calling the same MCP tools directly while Qwen 27B was loaded and serving. Qwen 27B was also driven directly with the skill as its instructions and the real tool lists: it chose `search_assets` for a search (14 s) and a single `build_scene` call for a scene, and described the test picture correctly when given it. The chat recording at the top was made earlier, before the switch to Qwen 27B, and its model label shows the model in use then; a chat recording with Qwen 27B has not been made yet.

## The laptop

| Component | Specification |
|---|---|
| System | Dell Pro Max 16 Plus (MB16250) |
| GPU | NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU, 24 GB |
| CPU / memory | Intel Core Ultra 9 285HX, 128 GB |
| Operating system | Ubuntu 24.04.4 LTS, NVIDIA driver 595.99 |
| Harness and model | Perplexity Portable Computer 26.12.1, Local mode, PPLX 27B |
| Simulation and training | Isaac Lab 3.0, Newton physics, PyTorch 2.11, RSL-RL 5.5 |

## Setup

You need an NVIDIA RTX GPU with 24 GB or more, or a Dell Pro Max with GB10; Ubuntu, Node.js 18+ and Python 3.

**1. Install Perplexity Portable Computer** and download PPLX 27B under Settings → Local Inference.

```bash
sudo curl -fsSL https://packages.perplexity.ai/perplexity.gpg -o /usr/share/keyrings/perplexity.gpg
echo "deb [signed-by=/usr/share/keyrings/perplexity.gpg] https://packages.perplexity.ai/deb stable main" | sudo tee /etc/apt/sources.list.d/perplexity.list
sudo apt-get update && sudo apt-get install perplexity
```

**2. Install Isaac Lab 3** with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/isaac-sim/IsaacLab ~/IsaacLab
cd ~/IsaacLab && UV_HTTP_TIMEOUT=600 uv sync
uv pip install moviepy viser    # for the recordings and the live 3D viewer
```

**3. Get this project and check it.** The self-test needs no GPU, no Isaac Lab and no network.

```bash
git clone https://github.com/kabilankb/simready-perplexity-agent ~/simready-perplexity-agent
cd ~/simready-perplexity-agent
server/selftest.sh
```

**4. Start the server** in a terminal and leave it running.

```bash
server/start.sh
```

It looks for Isaac Lab in `~/IsaacLab`. Override with `SIMREADY_LAB_DIR` and `SIMREADY_LAB_PYTHON`.

**5. Add the MCP server in Perplexity:** Settings → MCP servers → Add MCP server → Local (stdio).

| Field | Value |
|---|---|
| Name | `simready` |
| Command | the absolute path from `which node`, for example `/usr/bin/node` |
| Arguments | `/home/YOU/simready-perplexity-agent/mcp/simready-mcp.mjs` |

**6. Import the skill:** Plugins → upload `dist/simready-plugin.zip`.

**7. Ask.** Start a new session, pick PPLX 27B under Local, and try:

```
Set up the Lite3 on flat ground, pick the best algorithm and train it.
```

Then: `what did the trials show?`, `did it learn?`, `show me the robot`.

For a scene:

```
Put the SO-101 arm on a stainless table with a torx screwdriver, and test it.
```

## Security

The local server has no login, so it is built to be reachable only from this machine and only by the MCP server:

- It listens on `127.0.0.1` by default. Setting `SIMREADY_HOST` to anything else prints a warning.
- It refuses any request that carries an `Origin` header or names another host, so a web page open in your browser cannot drive it, and it accepts only JSON.
- Assets are imported only from `huggingface.co/datasets` pages. Every file a package lists must belong to that package and must land inside the asset folder; a package that points anywhere else is refused.
- A checkpoint must be a model file inside the Isaac Lab logs folder.

`server/selftest.sh` checks these on every push, including an offline test that feeds the importer packages pointing outside its folder.

## Limits

- **Training is for four-legged robots only.** Any robot can go in a scene, but only quadrupeds get a training environment.
- **A scene test checks that the scene loads and holds still.** It does not make the robot perform a task such as picking up the tool.
- **Scenes tested:** an arm on a table with a tool, and a quadruped beside the same table. Humanoids and grippers are untested in scenes.
- **Layout is automatic and simple:** one piece of furniture, small objects in a row on top of it.
- **Two robots tested.** Lite3 trained to a walking policy. X30 builds and trains but was not trained to completion.
- **Rough terrain builds and runs but no policy has been trained on it to completion.**
- **Partly shown in the chat.** Search and scene build-and-test are recorded in the Perplexity chat on the GB10. The training flow, and the fixes listed above, were run by calling the same MCP tools directly and have not been recorded in the chat.
- **The local model does not always see the picture.** The picture reading was measured with PPLX 27B on the laptop and with Qwen 27B on the GB10, both called directly. Whether the Perplexity chat passes a tool's picture to the model has not been confirmed.
- **The gains are a starting point** worked out from the robot's mass, not the maker's controller gains.
- **One algorithm.** The trials compare three PPO configurations, not different algorithms.
- **Evaluation reads training metrics.** It is not a held-out test suite.

## Repository layout

```
server/   simready_server.py, start.sh, selftest.sh, test_import_paths.py
mcp/      simready-mcp.mjs            the 19 tools
plugin/   plugin.json + skills/simready-env-agent/SKILL.md
lab/      simready_import.py          SimReady package → local files + robot description
          simready_tasks.py           environment request → Isaac Lab task
          launch.py                   runs the isaaclab CLI with those tasks registered
          motion_trail.py             recording → one picture the local model can read
          scene_test.py               launches a scene and checks the physics
          frame.py                    recording → one still picture
docs/     the project page
```

Downloaded assets go to `assets/` and training logs to `runs/`. Neither is committed.

## Credits

[NVIDIA SimReady Central](https://huggingface.co/spaces/nvidia/simready-central) and the makers who publish there, [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton) and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). The Lite3 and X30 assets are by DEEP Robotics (CC-BY-4.0).

An independent community project by Kabilan KB. Not an official product of Dell Technologies, NVIDIA, Perplexity or DEEP Robotics.

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Each imported asset keeps its maker's licence.
