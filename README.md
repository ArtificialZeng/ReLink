# ReLink — measuring a changed command interface without training

**ArtificialZeng** · AI-assisted research prototype. CPU simulation only. For a Chinese summary see [简体中文](README.zh-CN.md). The reproducible result is a separation between an existing skill and its interface correction. It does not replace perception or teach a manipulator new skills.

- **16,580 scored simulator episodes** = 1,500 standard PushT + 4,048 in three paired stress tests + 1,536 mechanism + 2,048 known-noise + 2,048 hidden-noise + 3,000 cross-robot comparisons + 2,400 additional mismatch tests. **12 separate Fetch measurements** use three commands each and are not scored episodes. Conditions share resets. The total is not the number of independent trials.
- No neural network, demonstration, gradient-based optimizer, external agent, token call or stored episode lookup is in the control path. Human and coding-agent work, simulator access during development, known geometry, fixed physical constants and engineering decisions are part of the cost.
- The signal to transfer is a **deliberately shared full-rank mapping on normalized Cartesian commands**. It was introduced in software. The experiment cannot demonstrate repair of a damaged joint, transfer of dexterity or operation on hardware. Do not deploy these probes on physical equipment.

[![Six Sawyer tasks including a failed door-opening trial](media/jobs.png)](https://raw.githubusercontent.com/ArtificialZeng/ReLink/main/media/bridge.mp4)

[Watch the 26-second transfer experiment](https://raw.githubusercontent.com/ArtificialZeng/ReLink/main/media/bridge.mp4) · [Side-by-side recoveries and failures](https://raw.githubusercontent.com/ArtificialZeng/ReLink/main/media/replay.mp4) · [Task results](results/by_task.csv) · [Scope and attribution](NOTICE.md)

## What do nine coefficients buy?

Apply the same unknown 3D transform to the translation commands of two different simulated arms. Probe Fetch along three axes. Give the resulting matrix to Sawyer, which keeps its original 50 task scripts. Repeat for 12 shared maps. Each row below has the same 600 starting conditions.

| Sawyer condition | Native successes | Mean steps including timeouts |
| --- | ---: | ---: |
| No transformation | 596/600 | 78.42 |
| Transformed, no correction | 22/600 | 487.24 |
| Wrong calibration from another map | 49/600 | 471.80 |
| **Three Fetch probes per map, no Sawyer probes** | **591/600** | **87.76** |
| Exact transform supplied | 592/600 | 86.78 |

The three source commands per map are additional to the target step counts. Only 12 independent transforms were tested. Reuse depends on the interface. An additional target-only rotation of 5°, 15°, 30° or 60° reduced successes to 587, 549, 473 and 214 respectively. See [sensitivity](results/sensitivity.json). The nine coefficients describe the correction alone.

## Fast verification

Use CPython 3.12 from the extracted directory. The first command requires only the standard library, with no network. Run without -O. SHA files detect unintentional changes. They are local snapshots, not independent timestamping, peer review or a public preregistration.

    python3.12 -B check.py
    python3.12 -B reference.py  # optional network check of the published JSON, no weights

check.py verifies the complete manifest, frozen source and protocol snapshots, pairing and coverage of each seed set, consistency of endpoint metrics where recorded, and regenerates summary statistics and tables in memory. Rerunning a simulator is a distinct step. The original timing field is host-specific.

## Reproduction

The original host was Apple Silicon macOS 26.6, CPython 3.12.13. Use three isolated environments. The two MuJoCo package versions are intentionally different. Set P, F, S to absolute Python executable paths if moving between folders. The text lock files contain package versions, not downloaded wheels. A compiler with C++17 support is required for the image policy only.

    for a in venv arm mw; do
        python3.12 -m venv ".$a"
        ".$a/bin/python" -m pip install -r "$a.txt"
    done
    P="$PWD/.venv/bin/python"; F="$PWD/.arm/bin/python"; S="$PWD/.mw/bin/python"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
    bash build.sh
    "$P" -B -m unittest test_relink
    "$P" -B spot.py push
    "$F" -B spot.py fetch
    "$S" -B spot.py sawyer

The spot checks include successes, failures, diagnostics, all 12 source measurements and four transfer controls. They compare exact command digests and ignore CPU time. A different build, math library, renderer or chip may change floating-point trajectories. Compare success and step distributions separately if exact replay fails. Pygame and OpenCV can emit duplicate SDL library warnings on macOS. No graphics context is required for scoring MuJoCo runs. For video, choose a MuJoCo rendering backend supported on your system (cgl here).

Full experiments write new files. Use a fresh destination. The regular evaluation does not overwrite archived rows.

    mkdir rerun
    for g in public extra push; do "$P" -B run.py "$g" "rerun/$g.jsonl" --workers 4; done
    "$F" -B run.py fetch rerun/fetch.jsonl --workers 4
    "$S" -B run.py sawyer rerun/sawyer.jsonl --workers 4
    "$F" -B transfer.py rerun/secondary.jsonl 4
    "$F" -B noise.py rerun/noise.jsonl 4
    "$F" -B blind.py rerun/blind.jsonl 4
    "$F" -B bridge.py source rerun/calibration.jsonl
    "$S" -B bridge.py target rerun/calibration.jsonl rerun/bridge.jsonl 4
    "$S" -B drift.py rerun/drift.jsonl 4  # uses archived source estimates
    python3.12 -B compare.py rerun

## Smallest reusable example

For analysis or a virtual agent, use only NumPy and relink.py. No simulator import. Column j of U holds the jth command. Column j of Y holds the measured change in position after accounting for the normal actuator response. This example illustrates the ideal transform, not measured robot performance.

    import numpy as np
    from relink import Relink
    link = Relink(3, response=1., lag=0., probe=.25)
    U = .25 * np.eye(3)
    Y = np.array([[0., -.25, 0.], [.25, 0., 0.], [0., 0., .25]])
    assert link.identify(U, Y, 3)
    wanted = np.array([.2, 0., 0.])
    command = link.inv @ wanted
    assert np.allclose(command, [0., -.2, 0.])

For in-episode alarms call link.step(observed_position, desired_command, lower_bound, upper_bound) once per step before sending the returned command. Make a fresh object per episode. See hand.py and core.py for two different response models and bridge.relay for a stateless correction. A probe changes the trajectory. Treat all physical safety constraints and state estimation as outside this demonstration.

## Explanation and negative controls

After accounting for the platform response, approximate the observed movement by y = M u. An unconstrained d by d transformation has d² entries. If the d probe vectors span the space and the noiseless mapping stays fixed, Y = M U gives M = Y U⁻¹. If their span is smaller, a nonzero vector v orthogonal to every probe permits a second map M + a vᵀ with exactly the same responses. A sufficiently small nonzero a preserves invertibility. Thus d independent probes are necessary and sufficient for identifying an arbitrary such linear map in this ideal model. The argument does not cover unknown offsets, unmodeled dynamics, delays, clipping, changing contacts or noisy measurements.

For Fetch, y = (Δx − 0.11 previous_Δx) / 0.0295. PushT uses its own PD response. A large discrepancy triggers one pulse along each axis. The code solves a linear system, rejects singular or implausible estimates and compensates subsequent desired movements. Every tested mapping has singular values in [0.7, 1.3]. The test harness clips commands after transforming them. The gripper is untouched. These priors are important. A truly lost degree of freedom has no general inverse.

- **Primary** (plan.md). PushT uses a 96×96 RGB observation and public pusher XY, plus fixed goal, palette, shape and controller priors. The C++ code estimates pose by discrete contour matching, chooses contact points and routes, and replans. Fetch uses a scripted grasp controller with object and goal positions. Sawyer uses all 50 existing goal-observable Meta-World v3 scripted experts, each on its own task. Its slower servo uses 55 waiting steps and six 22-step pulse windows within the 500-step budget. This is not the MT50 reinforcement learning protocol.
- **Mechanism** (supplement.md, transfer.py). Passive uses ordinary task motions in a rolling least squares estimator, with the same alarm and acceptance test. Active uses dedicated motions. Oracle receives the true map and timing. A passive implementation is one comparator, not the entire field of adaptive control.
- **Noise** (noise.md and blind.md). Add independent Gaussian noise to gripper position only, keeping object and goal exact. Guard scales probe amplitude and alarm threshold. All hidden-noise arms wait four steps and receive the same noise in each reset. Only the known arm gets the true noise scale. The constant arm fixes it at 1.5 mm. These sequential follow-ups were motivated by earlier failures and used fresh seeds.
- **Cross-robot** (bridge.md). Twelve new common maps, one three-command measurement on Fetch per map, 50 tasks per map in Sawyer. Correct, cyclically shuffled and oracle corrections use the same normalization. The harness sees the true map to apply the perturbation and supply the oracle. relay receives just a task command and one matrix. No targets were used to fit the source matrix. No additional readout noise in this experiment. Software transform, task types and sensor assumptions are known. The target tasks have already been studied. This isolates reuse of the interface calibration, not transfer to unseen task types. The 187-step and shared-map schedules are distinct experiments with different data.

- **Mismatch** (drift.md). Post hoc stress test on the same targets. Apply an extra rotation in Sawyer only, after the common map. Evaluate the unchanged transferred estimate. This measures sensitivity, with no uncorrected baseline at each new angle. The axis varies between panels, not within.

## Data index

results/summary.json summarizes the first 11,180 rows. results/panels.json separately summarizes 3,000 transfer rows. results/sensitivity.json scores 2,400 additional trials plus a reused zero-degree reference from the transfer study. Each JSONL row is one episode except calibration.jsonl (one source measurement). Data fields include condition, seed, success, and initial observation digest. Primary and bridge scores also record step counts and the full applied-command stream's SHA-256, not raw command arrays. The first five suites have CPU time, final metric, zero-based changes, alarms, accepted fits and corresponding relative Frobenius errors. Extra tests record compact diagnostic fields. Success is native PushT coverage >95% by 300 steps, native Fetch is_success at step 50, or first native Sawyer success by 500 steps. Sawyer success need not indicate a sustained grasp.

sawyer.csv has the original four conditions per task, out of ten. panels.csv groups the transfer experiment by map, out of 50. by_task.csv groups it by task, out of 12. Paired rescue and regress count discordant binary outcomes. Bootstrap intervals resample tasks for the first Sawyer study, maps for the cross-robot study. They are descriptive and depend on the sampled distribution. Exploratory p-values are two-sided exact paired tests without multiplicity correction. The cyclic control shares matrices across groups.

## Published anchors

[LeRobot evaluation](https://huggingface.co/lerobot/diffusion_pusht#evaluation) reported 327/500 successful runs. [Pinned log](https://huggingface.co/lerobot/diffusion_pusht/blob/046fc281b07dcb97b191aaf3d48b457347f3dabe/eval_info.json) has the same seed numbers 1000–1499. We did not rerun the neural network and cannot certify identical resets. [Xie, Chen and Goldberg, Table 1](https://arxiv.org/pdf/2608.18227#page=3) already reported 100% with state and 97.2% with a vision-based scripted controller. Our 500/500 and mean 35.338 steps, plus 1,000/1,000 extra, are a historical reference only. Input details and protocols vary. We make no record or general neural superiority claim.

[PushT](https://github.com/huggingface/gym-pusht) · [Fetch](https://robotics.farama.org/envs/fetch/pick_and_place/) · [Meta-World](https://github.com/Farama-Foundation/Metaworld) · [Meta-World benchmarks](https://metaworld.farama.org/benchmark/benchmark_descriptions/)

## Recreate the videos in a working copy

Requires FFmpeg on PATH and a CJK typeface. Set CJK_FONT to a suitable font path outside macOS. Re-rendering can replace media stills, so keep the original archive for checksum tests. MuJoCo scenes are re-rendered from matched simulator states. Fetch backgrounds and object colors and the displayed goal marker are for readability. Variable playback speed, held endpoints and frame skipping are not wall-clock benchmarks.

    "$F" scenes.py source ../scenes
    "$S" scenes.py target ../scenes
    "$P" cinema.py ../scenes ../bridge.mp4
    "$F" capture.py fetch fetch 91001 1 ../frames/fetch
    "$F" capture.py fetch fetch 91045 1 ../frames/miss
    "$S" capture.py sawyer assembly-v3 5100 6 ../frames/assembly
    "$P" capture.py push PushT 91000 1 ../frames/push
    "$P" film.py ../frames ../replay.mp4

Recreate the standard PushT shots in the Chinese article with the following command. Step labels count from 1, and the four image filenames in the capture folder count from 0 (000, 011, 023, 035).

    "$P" capture.py public PushT 1001 1 ../frames/public nominal
