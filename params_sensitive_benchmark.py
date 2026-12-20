import numpy as np
import pandas as pd

from src.core import NodeGraph, PRM2D
from src.evaluate.benchmarking import create_bug_trap_map
from src.samplers import BridgeTestValidStateSampler

NUM_RUNS = 50
MAP_SIZE = 20.0
TARGET_WIDTH = 0.25
SAMPLE_NUM = 2000
P_UNIFORM = 0.15

if __name__ == '__main__':
    env, q_start, q_goal = create_bug_trap_map(width=TARGET_WIDTH, size=MAP_SIZE)
    si = env.create_space_information()

    sigma_records = []
    ALPHAS = [0.25, 0.5, 1.0, 1.5, 3.0, 6.0, 10.0]

    for alpha in ALPHAS:
        std = alpha * TARGET_WIDTH
        succ, checks, times = 0, [], []

        for run_idx in range(NUM_RUNS):
            graph = NodeGraph()
            sampler = BridgeTestValidStateSampler(
                space_info=si,
                max_attempts=500,
                std=std,
                uniform_prob=P_UNIFORM,
                seed=run_idx,
            )
            planner = PRM2D(
                space_information=si,
                graph=graph,
                q_start=q_start,
                q_goal=q_goal,
                sampler=sampler,
            )
            path = planner.run(sample_num=SAMPLE_NUM, k=15, stop_when_found=True)

            if path is not None:
                succ += 1
            checks.append(planner.num_collision_checks)
            times.append(planner.total_time * 1000.0)

        sigma_records.append({
            "Alpha (std/w)": alpha,
            "Sigma": round(std, 4),
            "Success Rate (%)": 100.0 * succ / NUM_RUNS,
            "Avg Checks": np.mean(checks),
            "Median Checks": np.median(checks),
            "Avg Time (ms)": np.mean(times),
        })

    df_sigma = pd.DataFrame(sigma_records)
    df_sigma.to_csv("sensitivity_sigma.csv", index=False)
    print("=== SENSITIVITY: SIGMA ===")
    print(df_sigma.to_string(index=False))

    k_records = []
    K_VALUES = [3, 5, 10, 15, 25, 40]
    fixed_std = 1.5 * TARGET_WIDTH

    for k_val in K_VALUES:
        succ, checks, times = 0, [], []

        for run_idx in range(NUM_RUNS):
            graph = NodeGraph()
            sampler = BridgeTestValidStateSampler(
                space_info=si,
                max_attempts=500,
                std=fixed_std,
                uniform_prob=P_UNIFORM,
                seed=run_idx,
            )
            planner = PRM2D(
                space_information=si,
                graph=graph,
                q_start=q_start,
                q_goal=q_goal,
                sampler=sampler,
            )
            path = planner.run(sample_num=SAMPLE_NUM, k=k_val, stop_when_found=True)

            if path is not None:
                succ += 1
            checks.append(planner.num_collision_checks)
            times.append(planner.total_time * 1000.0)

        k_records.append({
            "K_Neighbors": k_val,
            "Success Rate (%)": 100.0 * succ / NUM_RUNS,
            "Avg Checks": np.mean(checks),
            "Median Checks": np.median(checks),
            "Avg Time (ms)": np.mean(times),
        })

    df_k = pd.DataFrame(k_records)
    df_k.to_csv("sensitivity_k.csv", index=False)
    print("\n=== SENSITIVITY: K-NEIGHBORS ===")
    print(df_k.to_string(index=False))
