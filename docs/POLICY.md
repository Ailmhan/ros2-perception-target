# Pick policy (classical, not learned)

The cell runs a **policy** in the robotics sense: `observation → action`.

| | |
| --- | --- |
| Observation | cup `PoseStamped` in `base_link`, current joints, gripper |
| Action | six arm joints + two finger positions |
| Internals | workspace gate, N-frame stability, table-plane snap, closed-form IK with XY jitter retries, cosine joint interpolation, abort → home |
| Learned weights | **none**. No RL, no imitation, no fine-tuned controller |

A recruiter who hears “policy” on this repo should read **FSM + IK**, not PPO.

Why this and not a trained policy: the EU seats this campaign targets are perception and integration. A one-week RL run on a URDF would not survive a cell question and would contradict the letter (“I have not trained a robot policy”). The same `observe` / `act` split is how a learned policy would plug in later.

## Live

```
/cell/state          string of the FSM
/cell/cycle_ms       last home-to-home time
/cell/abort          std_srvs/Trigger — interrupt and return home
/diagnostics         pick_policy status, cycle count, ik_fails, aborts
```

```bash
ros2 service call /cell/abort std_srvs/srv/Trigger
ros2 topic echo /diagnostics --once
```

Unit tests: `test/test_pick_policy.py` (cycle, workspace, low score, IK fail, abort).
