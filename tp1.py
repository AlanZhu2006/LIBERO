
"""
LIBERO Human Demo Camera Pose Extraction Script
------------------------------------------------

This script demonstrates how to:

1. Load a LIBERO human demonstration (HDF5 file)
2. Reconstruct simulator state from stored MuJoCo states
3. Extract camera pose (position + quaternion)
4. Align camera pose with actions and images

Requirements:
- LIBERO installed
- Dataset downloaded
- Correct ~/.libero/config.yaml dataset path

Author: Auto-generated summary script
"""

import os
import h5py
import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from scipy.spatial.transform import Rotation as R


def extract_camera_pose_from_demo(benchmark_name="libero_spatial", task_id=0):
    # Load benchmark
    benchmark_dict = benchmark.get_benchmark_dict()
    benchmark_instance = benchmark_dict[benchmark_name]()

    # Get task
    import pdb; pdb.set_trace()
    task = benchmark_instance.get_task(task_id)

    # ------------ load demo data  ------------ 
    datasets_path = get_libero_path("datasets")
    demo_rel_path = benchmark_instance.get_task_demonstration(task_id)
    demo_file = os.path.join(datasets_path, demo_rel_path)

    if not os.path.exists(demo_file):
        raise FileNotFoundError(f"Demo file not found: {demo_file}")

    print("Loading demo:", demo_file)

    # Load stored MuJoCo states
    with h5py.File(demo_file, "r") as f:
        states = f["data/demo_0/states"][()]
        actions = f["data/demo_0/actions"][()]

    print("States shape:", states.shape)
    print("Actions shape:", actions.shape)

    # ------------ Recreate environment using task BDDL ------------ 
    bddl_root = get_libero_path("bddl_files")

    env_args = {
        "bddl_file_name": os.path.join(
            bddl_root,
            task.problem_folder,
            task.bddl_file,
        ),
        "camera_heights": 128,
        "camera_widths": 128,
    }

    env = OffScreenRenderEnv(**env_args)
    env.reset()

    # Get camera ID

    cam_id_agent= env.sim.model.camera_name2id("agentview")
    cam_id_wrist = env.sim.model.camera_name2id("robot0_eye_in_hand")

    camera_poses_agent, camera_poses_wrist= [], []

    # ------------  Loop through trajectory ------------ 
    for t in range(len(states)):
        env.sim.set_state_from_flattened(states[t])
        env.sim.forward()

        cam_pos_agent = env.sim.model.cam_pos[cam_id_agent].copy()
        cam_quat_agent = env.sim.model.cam_quat[cam_id_agent].copy()
        
        cam_pos_wrist = env.sim.model.cam_pos[cam_id_wrist].copy()
        cam_quat_wrist = env.sim.model.cam_quat[cam_id_wrist].copy()

        camera_poses_agent.append(np.concatenate([cam_pos_agent, cam_quat_agent]))
        camera_poses_wrist.append(np.concatenate([cam_pos_wrist, cam_quat_wrist]))

    env.close()

    camera_poses_agent = np.array(camera_poses_agent)
    camera_poses_wrist = np.array(camera_poses_wrist)

    print("Extracted camera poses shape:", camera_poses_agent.shape)

    return camera_poses_agent, camera_poses_wrist, actions


if __name__ == "__main__":
    poses, actions = extract_camera_pose_from_demo()
    print("Done.")
