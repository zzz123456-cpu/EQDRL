# -*- coding: utf-8 -*-
# simulation.py: 运行仿真并收集数据
import numpy as np
from config import Config
from env import WSN
from iqga import IQGA
from iddqn import iDDQN


def run_simulation(label="EQDRL", use_elite=True, use_shuffle=True, use_aqr=True, use_per=True):
    wsn = WSN()
    history = {'alive': [], 'energy': [], 'delay': [], 'throughput': []}
    total_delivered = 0

    print(f"\n========== 开始运行: {label} ==========")

    for r in range(Config.MAX_ROUNDS):
        if not np.any(wsn.alive):
            print(f"[{label}] 所有节点在第 {r} 轮死亡。")
            break

        iqga = IQGA(wsn, use_elite, use_shuffle, use_aqr)
        chs, assignment = iqga.run()
        if len(chs) == 0: break

        router = iDDQN(wsn, chs, use_per)
        router.train()
        routes = {ch: router.get_route(ch) for ch in chs if wsn.alive[ch]}

        round_energy = 0
        round_delivered_bits = 0
        total_success_delay = 0.0
        success_packets = 0

        # 1. 簇内传输 (CM -> CH)
        for cm, ch in assignment.items():
            if cm == ch or not wsn.alive[cm] or not wsn.alive[ch]: continue
            d = wsn.dist_matrix[cm, ch]
            e_tx = wsn.tx_energy(Config.DATA_BITS, d)
            e_rx = wsn.rx_energy(Config.DATA_BITS)
            wsn.consume(cm, e_tx)
            wsn.consume(ch, e_rx + Config.DATA_BITS * Config.E_DA)
            round_energy += e_tx + e_rx + Config.DATA_BITS * Config.E_DA

        # 2. 簇间传输 (CH -> BS 多跳)
        for ch in chs:
            if not wsn.alive[ch] or ch not in routes: continue
            path = routes[ch]

            # 核心修正：融合后的数据包大小固定为 4000 bits
            bits = Config.DATA_BITS

            curr_node, path_delay, path_success = ch, 0, False

            for nxt_node in path[1:]:
                if not wsn.alive[curr_node]: break
                if nxt_node == -1:
                    d = wsn.dist_to_bs[curr_node]
                    e_tx = wsn.tx_energy(bits, d)
                    wsn.consume(curr_node, e_tx)
                    round_energy += e_tx
                    path_delay += (d / 3e8) + (bits / 250000) + 0.002
                    round_delivered_bits += bits
                    path_success = True
                    break
                else:
                    d = wsn.dist_matrix[curr_node, nxt_node]
                    e_tx = wsn.tx_energy(bits, d)
                    e_rx = wsn.rx_energy(bits)
                    if wsn.alive[nxt_node]:
                        wsn.consume(curr_node, e_tx)
                        wsn.consume(nxt_node, e_rx)
                        round_energy += e_tx + e_rx
                        path_delay += (d / 3e8) + (bits / 250000) + 0.002
                        curr_node = nxt_node
                    else:
                        wsn.consume(curr_node, e_tx)
                        round_energy += e_tx
                        break

            if path_success:
                num_cms = sum(1 for i, c in assignment.items() if c == ch and i != ch)
                if num_cms > 0:
                    avg_d = sum(
                        wsn.dist_matrix[cm, ch] for cm, c in assignment.items() if c == ch and cm != ch) / num_cms
                    intra_delay = (avg_d / 3e8) + (Config.DATA_BITS / 250000) + 0.002
                else:
                    intra_delay = 0.0

                total_success_delay += (num_cms + 1) * path_delay + num_cms * intra_delay
                success_packets += (num_cms + 1)

        total_delivered += round_delivered_bits
        current_alive = np.sum(wsn.alive)
        current_energy = np.sum(Config.INIT_ENERGY - wsn.energies)
        current_delay = total_success_delay / max(1, success_packets)

        history['alive'].append(current_alive)
        history['energy'].append(current_energy)
        history['delay'].append(current_delay * 1000)
        history['throughput'].append(total_delivered)

        if (r + 1) % 20 == 0:
            print(f"[{label}] Round {r + 1:04d} | "
                  f"存活: {current_alive:03d}/{Config.NUM_NODES} | "
                  f"能耗: {current_energy:7.3f} J | "
                  f"CH: {len(chs):02d} | "
                  f"吞吐: {total_delivered / 1e6:6.2f} Mbits | "
                  f"延迟: {current_delay * 1000:6.2f} ms")

    return history


def run_all_ablations():
    results = {}
    results['EQDRL'] = run_simulation("EQDRL", True, True, True, True)
    results['w/o Elite'] = run_simulation("w/o Elite", False, True, True, True)
    results['w/o Shuffle'] = run_simulation("w/o Shuffle", True, False, True, True)
    results['w/o AQR'] = run_simulation("w/o AQR", True, True, False, True)
    results['w/o PER'] = run_simulation("w/o PER", True, True, True, False)
    print("\n所有消融实验运行完毕。")
    return results