# -*- coding: utf-8 -*-
# env.py: 网络模型与能量消耗计算
import numpy as np
from config import Config


class WSN:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        # 随机部署节点
        self.positions = np.column_stack((
            self.rng.uniform(0, Config.AREA_WIDTH, Config.NUM_NODES),
            self.rng.uniform(0, Config.AREA_HEIGHT, Config.NUM_NODES)
        ))
        self.energies = np.full(Config.NUM_NODES, Config.INIT_ENERGY)
        self.alive = np.ones(Config.NUM_NODES, dtype=bool)
        self.bs_pos = np.array(Config.BS_POS)

        # 计算距离矩阵和邻居
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        self.dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
        self.neighbor_lists = [
            np.where((self.dist_matrix[i] <= Config.COMM_RADIUS) & (np.arange(Config.NUM_NODES) != i))[0] for i in
            range(Config.NUM_NODES)]
        self.dist_to_bs = np.linalg.norm(self.positions - self.bs_pos, axis=1)

    def tx_energy(self, bits, distance):
        """计算发送能耗 (Eq.1)"""
        if distance < Config.D0:
            return bits * Config.E_ELEC + bits * Config.EPS_FS * distance ** 2
        else:
            return bits * Config.E_ELEC + bits * Config.EPS_MP * distance ** 4

    def rx_energy(self, bits):
        """计算接收能耗 (Eq.2)"""
        return bits * Config.E_ELEC

    def consume(self, node_idx, energy):
        """扣除能量并判断死亡"""
        self.energies[node_idx] -= energy
        if self.energies[node_idx] <= 0:
            self.energies[node_idx] = 0
            self.alive[node_idx] = False