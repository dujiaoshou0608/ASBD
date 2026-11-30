"""Explicit implementation choices; see README before reporting reproduction results."""
from dataclasses import dataclass, asdict

@dataclass
class Config:
    n_min: int = 5
    n_max: int = 10
    slots: int = 10
    dt: float = .2
    area: float = 100.
    altitude: float = 60.
    bits_min: float = 2e9
    bits_max: float = 20e9
    cycles: float = 1550.
    efficiency: float = 1e-28
    bandwidth: float = 1e7
    noise_dbm: float = -130.
    rho0_db: float = -38.
    los_db: float = 3.
    nlos_db: float = 23.
    k1: float = 11.95
    k2: float = .14
    path_exponent: float = 2.
    power_up: float = 1.
    power_down: float = 10.
    output_ratio: float = .2
    max_speed: float = 50.
    max_cpu: float = 40e9
    # Unreported details / reproducible choices, not author-provided values.
    mobility_memory: float = .9
    mean_id_speed: float = 1.
    speed_std: float = .2
    angle_std: float = .2
    message_dim: int = 16
    feature_dim: int = 16
    hidden: int = 128
    gamma: float = .99
    tau_actor: float = .005
    tau_critic: float = .005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    noise_variance: float = .9995
    noise_decay: float = .45
    reward_scale: float = 1e12
    rate_scale: float = 1e8
    replay_capacity: int = 100000
    batch_size: int = 256
    seed: int = 2026

    def validate(self):
        assert 1 <= self.n_min <= self.n_max
        assert self.slots > 0 and self.dt > 0 and self.area > 0
        assert self.bits_max >= self.bits_min > 0
        assert self.reward_scale > 0 and self.rate_scale > 0
        assert 0 < self.gamma <= 1
        assert 0 < self.tau_actor <= 1 and 0 < self.tau_critic <= 1
        assert self.replay_capacity >= self.batch_size > 0
        assert 0 <= self.mobility_memory <= 1
        assert 0 < self.noise_decay <= 1 and self.noise_variance >= 0
        return self

    def dict(self):
        return asdict(self)
