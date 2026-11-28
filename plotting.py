# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import os


def plot_results(results):
    save_dir = os.path.dirname(os.path.abspath(__file__))

    # 图1：生命周期（存活节点数）
    plt.figure(figsize=(8, 5))
    for name, hist in results.items():
        plt.plot(hist['alive'], label=name, linewidth=2)
    plt.xlabel('Rounds')
    plt.ylabel('Number of Alive Nodes')
    plt.title('Network Lifetime')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'lifetime.png'), dpi=300)
    plt.close()

    # 图2：端到端延迟
    plt.figure(figsize=(8, 5))
    for name, hist in results.items():
        plt.plot(hist['delay'], label=name, linewidth=2)
    plt.xlabel('Rounds')
    plt.ylabel('Average End-to-End Delay (ms)')
    plt.title('End-to-End Delay')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'delay.png'), dpi=300)
    plt.close()

    # 图3：能耗
    plt.figure(figsize=(8, 5))
    for name, hist in results.items():
        plt.plot(hist['energy'], label=name, linewidth=2)
    plt.xlabel('Rounds')
    plt.ylabel('Total Energy Consumption (J)')
    plt.title('Energy Consumption')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'energy.png'), dpi=300)
    plt.close()

    # 图4：吞吐量柱状图
    plt.figure(figsize=(10, 5))
    names = list(results.keys())
    throughputs = [results[n]['throughput'][-1] / 1e6 if len(results[n]['throughput']) > 0 else 0 for n in names]

    bars = plt.bar(names, throughputs, color=['#2ca02c', '#d62728', '#1f77b4', '#ff7f0e', '#9467bd'])
    plt.xlabel('Protocols / Ablations')
    plt.ylabel('Total Throughput (Mbits)')
    plt.title('Network Throughput Comparison')
    plt.grid(True, axis='y', linestyle='--', alpha=0.6)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.5, round(yval, 2), ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'throughput.png'), dpi=300)
    plt.close()