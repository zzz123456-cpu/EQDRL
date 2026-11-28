# -*- coding: utf-8 -*-
# iqga.py: 改进量子遗传算法
import numpy as np
import math
from config import Config


class IQGA:
    def __init__(self, wsn, use_elite=True, use_shuffle=True, use_aqr=True):
        self.wsn = wsn
        self.use_elite = use_elite
        self.use_shuffle = use_shuffle
        self.use_aqr = use_aqr
        self.alive_ids = np.where(wsn.alive)[0]

        # 构建 Q-bit 编码映射
        self.node_genes = {}
        self.total_bits = 0
        for i in self.alive_ids:
            neigh = self.wsn.neighbor_lists[i]
            k = max(1, math.ceil(math.log2(max(2, len(neigh))))) if len(neigh) > 0 else 1
            self.node_genes[i] = {'k': k, 'start': self.total_bits, 'neigh': neigh}
            self.total_bits += k

    def run(self):
        if len(self.alive_ids) == 0: return np.array([]), {}

        # 初始化种群
        pop = np.random.rand(Config.NP, self.total_bits) * (np.pi / 4)
        best_fit = -1
        best_assignment = None
        best_chs = []
        elite_pool = []  # 精英池

        for it in range(Config.MAX_ITER):
            fitnesses = []
            results = []

            for p in pop:
                # 1. 塌缩并解码为候选簇头 (Sec 4.1.2)
                candidate = np.full(Config.NUM_NODES, -1)
                for i in self.alive_ids:
                    gene = self.node_genes[i]
                    probs = np.sin(p[gene['start']:gene['start'] + gene['k']]) ** 2
                    bits = (np.random.rand(gene['k']) < probs).astype(int)
                    val = int("".join(map(str, bits)), 2)
                    if len(gene['neigh']) == 0:
                        candidate[i] = i
                    else:
                        candidate[i] = gene['neigh'][min(val, len(gene['neigh']) - 1)]

                # 2. 选出 10% 簇头
                valid = [c for c in candidate[self.alive_ids] if c != -1]
                uniq, counts = np.unique(valid, return_counts=True)
                vote = dict(zip(uniq, counts))
                sorted_cands = sorted(vote.keys(), key=lambda x: vote[x] + self.wsn.energies[x], reverse=True)
                m = max(1, int(Config.CH_RATIO * len(self.alive_ids)))

                chs = sorted_cands[:m]
                if len(chs) < m:  # 补充
                    rem = [i for i in self.alive_ids if i not in chs]
                    rem.sort(key=lambda x: self.wsn.energies[x], reverse=True)
                    chs.extend(rem[:m - len(chs)])

                # 分配成员
                assignment = {i: -1 for i in self.alive_ids}
                for i in self.alive_ids:
                    if i in chs:
                        assignment[i] = i
                    else:
                        dists = self.wsn.dist_matrix[i, chs]
                        nearest_idx = np.argmin(dists)
                        assignment[i] = chs[nearest_idx]

                # 3. 计算适应度 (Eqs.4-8)
                ch_energies = [self.wsn.energies[c] for c in chs]
                cm_energies = [self.wsn.energies[i] for i in self.alive_ids if i not in chs]
                rto_energy = np.mean(ch_energies) / max(np.mean(cm_energies) if cm_energies else 1e-5, 1e-5)

                dist_factor = sum(
                    [self.wsn.dist_matrix[i, assignment[i]] for i in self.alive_ids if i != assignment[i]])
                dist_factor += sum([self.wsn.dist_to_bs[c] for c in chs])
                avg_dist = dist_factor / m

                load_ratios = []
                for c in chs:
                    members = sum(1 for i in self.alive_ids if assignment[i] == c and i != c)
                    load_ratios.append((members + 1) / max(self.wsn.dist_to_bs[c], 1.0))
                dev_load = np.std(load_ratios)

                sig_e = 1 / (1 + np.exp(-(rto_energy - 1)))
                sig_d = 1 / (1 + np.exp(-(avg_dist / (Config.COMM_RADIUS + np.max(self.wsn.dist_to_bs)))))
                sig_l = 1 / (1 + np.exp(-(dev_load / 10.0)))  # 简化归一化

                fit = Config.ALPHA * sig_e + Config.BETA * (1 - sig_d) + Config.GAMMA * (1 - sig_l)
                fitnesses.append(fit)
                results.append((chs, assignment))

                if fit > best_fit:
                    best_fit = fit
                    best_assignment = assignment
                    best_chs = chs

            # 精英选择
            if self.use_elite:
                elite_pool.append((best_fit, best_chs, best_assignment))
                elite_pool.sort(key=lambda x: x[0], reverse=True)
                elite_pool = elite_pool[:Config.ELITE_POOL_SIZE]

            # 个体洗牌与量子旋转
            order = np.argsort(fitnesses)[::-1]
            f_avg = np.mean(fitnesses)
            f_max = np.max(fitnesses)

            # 量子旋转 (Eq.12-13)
            for i in range(Config.NP):
                delta_theta = (0.05 * np.pi) / max(f_max - fitnesses[i], 1e-5) * np.pi if self.use_aqr else 0.05 * np.pi
                delta_theta = np.clip(delta_theta, -np.pi, np.pi)
                pop[i] += delta_theta
                pop[i] = np.clip(pop[i], 0, np.pi / 2)

            # 洗牌 (Eq.9-11)
            if self.use_shuffle and it > 0:
                probs_shuffle = (fitnesses - f_avg) / max(f_max - f_avg, 1e-5)
                for i in range(Config.NP):
                    if np.random.rand() < probs_shuffle[i]:
                        # 转置洗牌逻辑简化为随机交换基因段
                        swap_idx = np.random.randint(0, Config.NP)
                        pop[i] = pop[swap_idx].copy()

        return np.array(best_chs), best_assignment