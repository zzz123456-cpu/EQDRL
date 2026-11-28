# -*- coding: utf-8 -*-
# overhead_analysis.py: 五档架构消融的计算开销分析
# 分析维度:
#   1) 参数量: QGA 量子比特参数 + DDQN 神经网络参数 + PER 内存
#   2) 决策时间: 聚类决策时间、路由决策时间、DDQN 训练时间

import csv
import json
import os
import time

import numpy as np
import torch

from config import Config
from env import WSN
from iqga import IQGA
from iddqn import QNetwork, iDDQN


def energy_based_clustering(wsn):
    """DDQN Only 使用的非量子基线聚类: 剩余能量高且靠近 BS 的节点当选 CH。"""
    alive = np.where(wsn.alive)[0]
    target = max(1, int(Config.CH_RATIO * alive.size))
    score = wsn.energies[alive] - 0.05 * wsn.dist_to_bs[alive]
    order = alive[np.argsort(score)[::-1]]
    chs = list(order[:target])
    assignment = {}
    for node in alive:
        if node in chs:
            assignment[int(node)] = int(node)
        else:
            dists = wsn.dist_matrix[node, chs]
            assignment[int(node)] = int(chs[np.argmin(dists)])
    return np.asarray(chs, dtype=int), assignment


def greedy_route(wsn, start_ch):
    """QGA Only 使用的非学习路由: 每次跳到离 BS 更近、能量更高的邻居 CH。"""
    path = [start_ch]
    visited = {start_ch}
    current = start_ch
    for _ in range(10):
        if wsn.dist_to_bs[current] <= Config.COMM_RADIUS:
            path.append(-1)
            break
        candidates = [
            n for n in wsn.neighbor_lists[current]
            if n not in visited and wsn.alive[n]
        ]
        if not candidates:
            path.append(-1)
            break
        current = min(candidates, key=lambda n: (wsn.dist_to_bs[n], -wsn.energies[n]))
        path.append(current)
        visited.add(current)
    if path[-1] != -1:
        path.append(-1)
    return path


def qga_cluster_once(wsn, full=False):
    """运行一次 QGA/iQGA 聚类并返回 CH、决策时间和量子比特参数规模。"""
    algorithm = IQGA(
        wsn,
        use_elite=full,
        use_shuffle=full,
        use_aqr=full,
    )
    start = time.perf_counter()
    chs, assignment = algorithm.run()
    elapsed = time.perf_counter() - start
    if chs is None:
        chs = np.asarray([], dtype=int)
    return np.asarray(chs, dtype=int), assignment, elapsed, int(algorithm.total_bits)


def ddqn_decision_and_train(wsn, chs, use_per):
    """训练 iDDQN 并测量训练时间与整轮路由推理时间。"""
    torch.set_num_threads(1)
    router = iDDQN(wsn, list(chs), use_per=use_per)
    start = time.perf_counter()
    router.train()
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    for ch in chs:
        if wsn.alive[ch]:
            router.get_route(int(ch))
    decision_time = time.perf_counter() - start
    return training_time, decision_time


def greedy_decision_time(wsn, chs):
    """QGA Only 的整轮贪心路由决策时间。"""
    start = time.perf_counter()
    for ch in chs:
        greedy_route(wsn, int(ch))
    return time.perf_counter() - start


def q_network_parameters():
    """单个 Q 网络的参数量; iDDQN 使用评价网络 + 目标网络。"""
    single = sum(p.numel() for p in QNetwork().parameters())
    return int(single), int(2 * single)


def warmup_torch():
    """预热 PyTorch, 避免第一次张量/优化器初始化进入计时。"""
    model = QNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LR)
    x = torch.randn(Config.BATCH_SIZE, Config.STATE_DIM)
    y = torch.randn(Config.BATCH_SIZE, 1)
    for _ in range(3):
        loss = torch.mean((model(x) - y) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def per_memory_bytes():
    """PER sum tree 的树数组 + 数据指针数组内存。"""
    capacity = Config.REPLAY_SIZE
    tree_floats = 2 * capacity - 1
    return int(tree_floats * 8 + capacity * 8)


def run_architecture(name, qga_mode, use_ddqn, use_per, trials=5):
    """对一种架构多次测量, 返回均值与统计。"""
    records = []
    single_nn, total_nn = q_network_parameters()
    per_mem = per_memory_bytes()
    for seed in range(2026, 2026 + trials):
        wsn = WSN(seed=seed)
        np.random.seed(seed)

        if qga_mode is None:
            chs, _ = energy_based_clustering(wsn)
            qga_bits = 0
            # 能量基线聚类的耗时可忽略, 但为公平仍计时一次
            start = time.perf_counter()
            energy_based_clustering(wsn)
            cluster_time = time.perf_counter() - start
        else:
            chs, _, cluster_time, qga_bits = qga_cluster_once(
                wsn, full=(qga_mode == "full")
            )

        training_time = 0.0
        if use_ddqn:
            training_time, routing_time = ddqn_decision_and_train(wsn, chs, use_per)
        else:
            routing_time = greedy_decision_time(wsn, chs)

        records.append(
            {
                "cluster_time_ms": 1000.0 * cluster_time,
                "routing_time_ms": 1000.0 * routing_time,
                "training_time_ms": 1000.0 * training_time,
                "qga_bits": int(qga_bits),
                "qga_angle_params": int(Config.NP * qga_bits),
                "qga_amplitude_params": int(2 * Config.NP * qga_bits),
                "nn_params_single": single_nn,
                "nn_params_total": total_nn if use_ddqn else 0,
                "per_memory_bytes": per_mem if use_per else 0,
                "total_model_params": (
                    (2 * Config.NP * qga_bits if qga_mode is not None else 0)
                    + (total_nn if use_ddqn else 0)
                ),
            }
        )

    summary = {"architecture": name}
    for key in records[0]:
        values = [row[key] for row in records]
        summary[key + "_mean"] = float(np.mean(values))
        summary[key + "_std"] = float(np.std(values))
    summary["online_decision_ms"] = (
        summary["cluster_time_ms_mean"] + summary["routing_time_ms_mean"]
    )
    return summary, records


def main():
    warmup_torch()
    architectures = [
        ("QGA Only", "plain", False, False),
        ("DDQN Only", None, True, False),
        ("QGA-DDQN", "plain", True, False),
        ("QGA-DDQN-PER", "plain", True, True),
        ("EQDRL (Full)", "full", True, True),
    ]
    summaries, all_records = [], []
    for name, qga_mode, use_ddqn, use_per in architectures:
        summary, records = run_architecture(name, qga_mode, use_ddqn, use_per)
        summaries.append(summary)
        for row in records:
            row["architecture"] = name
        all_records.extend(records)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "overhead_ablation.json")
    csv_path = os.path.join(out_dir, "overhead_ablation.csv")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summaries, handle, ensure_ascii=False, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    header = [
        "Architecture",
        "QGA振幅参数",
        "DDQN参数",
        "总参数量",
        "PER内存(KB)",
        "聚类决策(ms)",
        "路由决策(ms)",
        "DDQN训练(ms)",
        "在线决策合计(ms)",
    ]
    print("\n========== 五档架构计算开销 ==========")
    print(" | ".join("%-14s" % text for text in header))
    for row in summaries:
        print(
            " | ".join(
                [
                    "%-14s" % row["architecture"],
                    "%-14d" % int(row["qga_amplitude_params_mean"]),
                    "%-14d" % int(row["nn_params_total_mean"]),
                    "%-14d" % int(row["total_model_params_mean"]),
                    "%-14.1f" % (row["per_memory_bytes_mean"] / 1024.0),
                    "%8.1f±%-5.1f" % (row["cluster_time_ms_mean"], row["cluster_time_ms_std"]),
                    "%8.1f±%-5.1f" % (row["routing_time_ms_mean"], row["routing_time_ms_std"]),
                    "%8.1f±%-5.1f" % (row["training_time_ms_mean"], row["training_time_ms_std"]),
                    "%-14.1f" % row["online_decision_ms"],
                ]
            )
        )
    print("结果文件:", json_path)
    print("结果文件:", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
