"""
Constant-velocity baseline for TrajAir trajectory prediction.

WHY THIS EXISTS
---------------
Slice A needs two reference points so every model you build later has a floor
and a ceiling to be judged against:

  * FLOOR  = this constant-velocity model. It does no learning at all: it looks
             at the last two observed points, computes velocity, and extends it
             in a straight line. If a fancy neural net can't beat THIS, the net
             is broken. In real trajectory-prediction papers, constant velocity
             is a famously hard-to-beat baseline over short horizons.
  * CEILING = the published TrajAirNet numbers you reproduce in the notebook.

It reports the same metrics as the repo: ADE and FDE.

  ADE = Average Displacement Error = mean Euclidean distance between the
        predicted and true positions across ALL predicted timesteps.
  FDE = Final Displacement Error   = Euclidean distance at the LAST timestep.

Lower is better for both.

DATA FORMAT
-----------
TrajAir processed files are whitespace/tab-delimited text, one row per
timestep per agent, matching the repo's own loader. Each row contains at least:

    frame_id   agent_id   x   y   z   (+ possible extra context columns)

We only need frame_id, agent_id, and the x, y, z position columns. Positions
are in kilometres in an airport-centred local frame (that's how TrajAir ships
its processed data), so the ADE/FDE here are in km, same units as the repo.

This script is deliberately dependency-light: numpy only. It does NOT import
the repo, so it can't be broken by the repo's environment issues.

USAGE
-----
    python constant_velocity.py --data_dir dataset/7days1/processed_data/test
    python constant_velocity.py --data_dir dataset/7days1/processed_data/test --obs 11 --preds 12

Notes on --preds: the repo's default is preds=120 with preds_step=10, i.e. it
predicts 120 timesteps but evaluates every 10th -> 12 evaluated points. Here
--preds is expressed directly in EVALUATED points (default 12) to keep the
baseline simple and comparable. Set --obs and --preds to match whatever setup
you quote from the paper, and state the setup next to your numbers.
"""

import argparse
import glob
import os

import numpy as np


def load_file(path):
    """Load one TrajAir processed text file.

    Returns a dict: agent_id -> (T, 3) array of xyz positions, ordered by frame.
    Rows that don't parse are skipped rather than crashing the run.
    """
    rows = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                frame = float(parts[0])
                agent = float(parts[1])
                x = float(parts[2])
                y = float(parts[3])
                z = float(parts[4])
            except ValueError:
                # header or malformed line
                continue
            rows.append((frame, agent, x, y, z))

    if not rows:
        return {}

    arr = np.array(rows)  # (N, 5): frame, agent, x, y, z
    agents = {}
    for agent_id in np.unique(arr[:, 1]):
        sub = arr[arr[:, 1] == agent_id]
        sub = sub[np.argsort(sub[:, 0])]  # sort by frame
        agents[agent_id] = sub[:, 2:5]    # (T, 3) xyz
    return agents


def predict_constant_velocity(obs_traj):
    """Given observed (obs, 3) positions, return a velocity vector (3,).

    Uses the last two observed points. If only one point is available,
    velocity is zero (predict staying in place).
    """
    if obs_traj.shape[0] >= 2:
        return obs_traj[-1] - obs_traj[-2]
    return np.zeros(3)


def ade_fde_for_track(track, obs, preds):
    """Compute displacement errors for one agent's full track.

    Slides a window over the track: use `obs` points to predict the next
    `preds` points with constant velocity, then measure error. Returns lists
    of per-window ADE and FDE (may be empty if the track is too short).
    """
    ade_list, fde_list = [], []
    need = obs + preds
    T = track.shape[0]
    for start in range(0, T - need + 1):
        obs_traj = track[start:start + obs]
        true_future = track[start + obs:start + obs + preds]  # (preds, 3)

        v = predict_constant_velocity(obs_traj)
        last = obs_traj[-1]
        steps = np.arange(1, preds + 1).reshape(-1, 1)  # (preds, 1)
        pred_future = last + steps * v                  # (preds, 3)

        dists = np.linalg.norm(pred_future - true_future, axis=1)  # (preds,)
        ade_list.append(dists.mean())
        fde_list.append(dists[-1])
    return ade_list, fde_list


def main():
    ap = argparse.ArgumentParser(description="Constant-velocity baseline for TrajAir")
    ap.add_argument("--data_dir", required=True,
                    help="Folder of TrajAir processed text files, e.g. dataset/7days1/processed_data/test")
    ap.add_argument("--obs", type=int, default=11,
                    help="Observation length in timesteps (repo default 11)")
    ap.add_argument("--preds", type=int, default=12,
                    help="Number of EVALUATED future points (repo default 120 steps / step 10 = 12)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*")))
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        raise SystemExit(
            f"No files found in {args.data_dir!r}.\n"
            f"Check the path — it should point at a folder of processed text files "
            f"(e.g. dataset/7days1/processed_data/test)."
        )

    all_ade, all_fde = [], []
    n_tracks = 0
    for path in files:
        agents = load_file(path)
        for _, track in agents.items():
            a, f = ade_fde_for_track(track, args.obs, args.preds)
            if a:
                all_ade.extend(a)
                all_fde.extend(f)
                n_tracks += 1

    if not all_ade:
        raise SystemExit(
            "No windows long enough to evaluate. Every track was shorter than "
            f"obs+preds = {args.obs + args.preds} timesteps. "
            "Lower --obs/--preds, or check you're pointing at the right split."
        )

    ade = float(np.mean(all_ade))
    fde = float(np.mean(all_fde))

    print("=" * 48)
    print("Constant-velocity baseline (TrajAir)")
    print("=" * 48)
    print(f"data_dir : {args.data_dir}")
    print(f"obs      : {args.obs} timesteps")
    print(f"preds    : {args.preds} evaluated points")
    print(f"files    : {len(files)}")
    print(f"tracks   : {n_tracks}")
    print(f"windows  : {len(all_ade)}")
    print("-" * 48)
    print(f"ADE      : {ade:.4f}  (km)")
    print(f"FDE      : {fde:.4f}  (km)")
    print("=" * 48)
    print("Record these as your FLOOR. Any learned model should beat them.")


if __name__ == "__main__":
    main()
