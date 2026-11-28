# -*- coding: utf-8 -*-
# main.py: 运行复现和消融实验
from simulation import run_all_ablations
from plotting import plot_results

if __name__ == "__main__":
    print("开始运行完整的 EQDRL 复现及消融实验...")
    # 运行所有实验
    results = run_all_ablations()

    print("仿真结束，正在生成图表...")
    # 生成并保存所需图表
    plot_results(results)
    print("所有图表已保存至当前目录：lifetime.png, delay.png, energy.png, throughput.png")