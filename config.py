# -*- coding: utf-8 -*-
# config.py: 全局参数配置

class Config:
    # 网络模型参数
    AREA_WIDTH = 200.0
    AREA_HEIGHT = 200.0
    NUM_NODES = 100
    INIT_ENERGY = 0.5
    COMM_RADIUS = 87.7
    BS_POS = (100.0, 100.0)
    CH_RATIO = 0.1  # 10% 节点作为簇头

    # 能量模型参数 (Eq.1-3)
    E_ELEC = 50e-9
    EPS_FS = 10e-12
    EPS_MP = 0.0013e-12
    E_DA = 5e-9
    DATA_BITS = 2000
    CTRL_BITS = 200
    D0 = (EPS_FS / EPS_MP) ** 0.5

    # iQGA 参数
    NP = 20
    MAX_ITER = 20
    ELITE_POOL_SIZE = 5
    P_SHUFFLE_INIT = 0.85
    ALPHA = 0.4
    BETA = 0.3
    GAMMA = 0.3

    # iDDQN 参数
    STATE_DIM = 10
    HIDDEN_DIM = 64
    LR = 5e-4
    GAMMA_DQN = 0.95
    REPLAY_SIZE = 10000
    BATCH_SIZE = 64
    EPS_START = 0.9
    EPS_END = 0.05
    TARGET_UPDATE = 200
    PER_ALPHA = 0.6
    PER_BETA = 0.4

    # 仿真控制
    MAX_ROUNDS = 2000
    EPISODES = 2  # 加快收敛