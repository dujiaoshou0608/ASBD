"""Differentiable physical maps, equations (3)-(13), (31), (33)."""
import math
import torch


def move_uav(position, motion, c):
    # Eq. (3) and constraint (14a): beta is polar, eta azimuth.
    speed = motion[..., 0] * c.max_speed
    beta = motion[..., 1] * math.pi
    eta = motion[..., 2] * (2 * math.pi)
    direction = torch.stack((beta.sin()*eta.cos(), beta.sin()*eta.sin(), beta.cos()), -1)
    proposed = position + c.dt * speed.unsqueeze(-1) * direction
    limits = position.new_tensor([c.area, c.area, c.altitude])
    return torch.minimum(proposed.clamp_min(0), limits)


def rates(uav, ids, mask, c):
    difference = uav.unsqueeze(-2) - ids
    distance = torch.linalg.vector_norm(difference, dim=-1).clamp_min(1.)
    angle = torch.asin((difference[..., 2].abs()/distance).clamp(0, 1))*180/math.pi
    p_los = 1/(1+c.k1*torch.exp(-c.k2*(angle-c.k1)))
    # Literal denominator rho_0 in Eq. (6), not the usual numerator convention.
    gain = distance.pow(-c.path_exponent) / (
        10**(c.rho0_db/10)*(p_los*10**(c.los_db/10)+(1-p_los)*10**(c.nlos_db/10)))
    count = mask.sum(-1, keepdim=True).clamp_min(1)
    noise = 10**((c.noise_dbm-30)/10)
    up = c.bandwidth/count*torch.log2(1+count*c.power_up*gain/(c.bandwidth*noise))
    down = c.bandwidth/count*torch.log2(1+count*c.power_down*gain/(c.bandwidth*noise))
    return up*mask, down*mask


def decode_physical(uav_obs, id_obs, mask, motion, shares, off_fraction, c):
    position = move_uav(uav_obs*c.area, motion, c)
    up, down = rates(position, id_obs[..., :3]*c.area, mask, c)
    bits = id_obs[..., 5]*c.bits_max
    cpu = shares*c.max_cpu
    per_bit = 1/up.clamp_min(1e-12) + c.output_ratio/down.clamp_min(1e-12) + c.cycles/cpu.clamp_min(1e-12)
    maximum = (c.dt*c.slots/(bits.clamp_min(1)*per_bit)).clamp(0, 1)*mask
    offload = off_fraction*maximum
    return dict(position=position, up=up, down=down, bits=bits, cpu=cpu,
                offload=offload, maximum=maximum, shares=shares)


def energy_and_delay(p, mask, c):
    bits = p['bits']/c.slots
    local = c.efficiency*(c.cycles*(1-p['offload'])*bits)**3/c.dt**2
    transmit = c.power_up*p['offload']*bits/p['up'].clamp_min(1e-12)
    latency = p['offload']*bits*(1/p['up'].clamp_min(1e-12)+c.cycles/p['cpu'].clamp_min(1e-12)+c.output_ratio/p['down'].clamp_min(1e-12))
    return (local+transmit)*mask, latency*mask
