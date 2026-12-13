# forgis

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The registered tasks are:
- `Forgis-Balance-Sun-Gear`
- `Forgis-Gear-Rotation`: the UR12e cell with the 130 mm planetary gearbox assembled on the plateau
  (static carrier plate, dynamic sun gear, four planet gears and ring gear, all phased to mesh).
- `Forgis-Sun-Gear-Insertion`: insert the sun gear between the four seated planet gears. The policy controls only
  the end-effector yaw rate (1-D action); a scripted force-limited descent pushes the gear down. It observes the
  contact force/torque (as a wrist F/T sensor would), the insertion depth and its yaw travel. Success is the gear
  reaching the carrier plate. The sun gear is modeled as a kinematic body rigidly held by the end effector, so
  the arm itself is not simulated in this task. Trains with PPO: `uv run isaaclab train --rl_library rsl_rl
  --task Forgis-Sun-Gear-Insertion physics=isaacsim_physx`.
- `Forgis-Ring-Gear-Insertion`: insert the 57-tooth ring gear around the four planets (sun already fitted) onto a
  **free-standing** gearbox. The gripper pinches the ring's wall (one finger inside, one outside), so the tool
  pivots about a point on the rim. The policy outputs a 6-D tool velocity (x, y, z, rotations) and must learn to
  tilt, engage one or two planets, turn to match the rest and level out, without shoving the gearbox (the carrier
  slides and tips when pushed; its start pose is only roughly known). A contact-force limit retreats the tool
  when pushing too hard. The actor sees only the wrist wrench, its tool pose relative to the start and its last
  action; the critic also sees the carrier and ring poses. Success is the ring seated in the carrier frame;
  pushing the gearbox more than 3 cm or tipping it ends the episode.

## Evaluate a gear insertion policy

`scripts/evaluate_insertion.py` runs one episode per environment with the trained policy and then with a scripted
baseline from the same start states (sun task: never turn; ring task: move straight down), and prints success
rate, every termination reason, time to insert, peak contact force and deepest insertion for both. A policy has
learned the task only if its success rate clearly beats the baseline's.
It takes the same arguments as `isaaclab play`:

```bash
uv run python scripts/evaluate_insertion.py --task Forgis-Ring-Gear-Insertion --num_envs 256 \
    --checkpoint latest --headless --output ring_eval.json
```

## Gearbox CAD assets

The gearbox STL files live in `cad_files/` (millimeters). `forgis.assets.gearbox` converts them on first use into
USD files under `src/forgis/assets/data/gearbox/` (meters, with rigid body, collision and mass schemas). These files
are git-ignored and regenerated automatically when an STL changes. To regenerate them by hand:

```bash
uv run python -c "from forgis.assets.gearbox import ensure_gearbox_usd; ensure_gearbox_usd(force=True)"
```

Measured part geometry, physics settings (density, collision approximation) and the layout on the plateau are
defined at the top of `src/forgis/assets/gearbox.py`.

## Implement the Task

This project contains task scaffolding. Before running or training, replace `MISSING` configuration values and
implement functions that raise `NotImplementedError`. Define the scene and robot assets, physics and timing,
action and observation spaces, rewards, termination conditions, and reset behavior. Manager-based task terms live
in the family's `mdp` package. Define assets in the scene configuration; direct environments inherit scene creation
from the framework. If AMP is selected, implement reference-motion collection as well. Direct AMP tasks must also
update observation history and supply `self.extras["amp_obs"]` on every step.

Registrations and agent configurations are provided so you can build on the same structure as the runnable example.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

This project's `pyproject.toml` uses editable relative paths to an Isaac Lab source checkout. Update
`[tool.uv.sources]` if either directory moves.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Isaac Sim with PhysX and RTX rendering
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# Isaac Sim with the Rerun visualizer
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Run the tasks

Replace the placeholders below with a task listed above and a selected RL library.

```bash
# List this project's environments and their available presets
uv run isaaclab list_envs --show_presets

# Exercise an environment without a trained policy
uv run isaaclab zero_agent --task <TASK_NAME> --num_envs 16
uv run isaaclab random_agent --task <TASK_NAME> --num_envs 16

# Train and play
uv run isaaclab train --rl_library <RL_LIBRARY> --task <TASK_NAME>
uv run isaaclab play --rl_library <RL_LIBRARY> --task <TASK_NAME> --checkpoint latest

# Distributed training
uv run isaaclab train_multigpu --rl_library <RL_LIBRARY> --task <TASK_NAME> --num_gpus 2

# Benchmark startup, runtime, training, or play
uv run isaaclab benchmark runtime --task <TASK_NAME> --num_envs 16 --num_steps 1000
uv run isaaclab benchmark training --rl_library <RL_LIBRARY> --task <TASK_NAME> --max_iterations 10
```

Use `physics=<PRESET>` to select one of the presets shown by `isaaclab list_envs`.

## Project structure

Task families live in `src/forgis/tasks`. Within a manager-based family, task-wide MDP terms live in `mdp`, while
robot-specific scenes, registrations, and agent configurations live in `config/sun_gear`. Add another robot by
creating a sibling of `config/sun_gear`; add another task by creating a sibling task-family directory.

## Project assets

Keep project-owned USD files and related data under `src/forgis/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from forgis.assets import FORGIS_ASSETS_DIR

robot_usd_path = FORGIS_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `forgis.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
