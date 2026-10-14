"""Conditional monocular ballistic reconstruction, never constrained to touch table.

World positions are ball centres in metres. Bottom clearance is centre Z - .02.
Camera convention: q = R @ P + t; image ~ K @ q. No event labels are inputs.
"""
import numpy as np

GRAVITY = np.array([0., 0., -9.81])


def project(camera, positions):
    positions = np.asarray(positions, float)
    q = positions @ np.asarray(camera['R']).T + np.asarray(camera['t'])
    h = q @ np.asarray(camera['K']).T
    return h[:, :2] / h[:, 2:3]


def design(times, t0, broken=True):
    tau = np.asarray(times, float) - t0
    scale = max(np.max(np.abs(tau)), .01)
    D = np.zeros((len(tau), 3, 9 if broken else 6))
    D[:, :, :3] = np.eye(3)
    if broken:
        D[tau <= 0, :, 3:6] = (tau[tau <= 0] / scale)[:, None, None] * np.eye(3)
        D[tau > 0, :, 6:9] = (tau[tau > 0] / scale)[:, None, None] * np.eye(3)
    else:
        D[:, :, 3:6] = (tau / scale)[:, None, None] * np.eye(3)
    gravity = .5 * tau[:, None] ** 2 * GRAVITY
    return D, gravity, scale


def huber(residuals, sigma):
    norm = np.linalg.norm(residuals, axis=1) / sigma
    weights = np.minimum(1., 1. / np.maximum(norm, 1e-15))
    loss = np.sum(np.where(norm <= 1., .5 * norm ** 2, norm - .5))
    return loss, weights


def fit_ballistic(times, uv, camera, t0=0., broken=True, sigma=1.5, max_steps=60):
    """Free contact position and velocities; gravity supplies assumed metric scale.

    Uncertainty is conditional on exact camera, fixed event time, independent
    noise and ballistic model. It is not a calibrated real-world confidence interval.
    """
    times, uv = np.asarray(times, float), np.asarray(uv, float)
    K, R, t = [np.asarray(camera[k], float) for k in ('K', 'R', 't')]
    D, g, scale = design(times, t0, broken)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
    rays = rays[:, :2] / rays[:, 2:3]
    a = R[None, :2, :] - rays[:, :, None] * R[None, 2:3, :]
    b = -(t[None, :2] - rays * t[2]) - np.einsum('nij,nj->ni', a, g)
    A = np.einsum('nij,njk->nik', a, D).reshape(-1, D.shape[-1])
    p, _, ray_rank, _ = np.linalg.lstsq(A, b.ravel(), rcond=None)

    def evaluate(v, with_jacobian=True):
        P = np.einsum('nij,j->ni', D, v) + g
        q = P @ R.T + t
        h = q @ K.T
        pred = h[:, :2] / h[:, 2:3]
        residuals = pred - uv
        if not with_jacobian:
            return huber(residuals, sigma)[0]
        dh = (K[None, :2, :] * h[:, 2:3, None] -
              h[:, :2, None] * K[None, 2:3, :]) / h[:, 2:3, None] ** 2
        J = np.einsum('nij,jk,nkl->nil', dh, R, D).reshape(-1, len(v))
        return P, q, pred, residuals, J

    damping = 1e-5
    for step in range(max_steps):
        P, q, pred, residuals, J = evaluate(p)
        loss, weights = huber(residuals, sigma)
        w = np.repeat(np.sqrt(weights), 2)
        JW, rW = J * w[:, None], residuals.ravel() * w
        H = JW.T @ JW
        diag = np.maximum(np.diag(H), 1e-8)
        delta = np.linalg.lstsq(H + damping * np.diag(diag), -JW.T @ rW, rcond=None)[0]
        if np.linalg.norm(delta) < 1e-10 * (1 + np.linalg.norm(p)):
            break
        trial = evaluate(p + delta, False)
        if np.isfinite(trial) and trial < loss:
            p += delta
            damping = max(damping * .25, 1e-12)
        else:
            damping = min(damping * 10., 1e12)
            if damping >= 1e12:
                break
    P, q, pred, residuals, J = evaluate(p)
    loss, weights = huber(residuals, sigma)
    JW = J * np.repeat(np.sqrt(weights), 2)[:, None]
    s = np.linalg.svd(JW, compute_uv=False)
    rank = int(np.linalg.matrix_rank(JW))
    condition = float(s[0] / s[-1]) if s[-1] else float('inf')
    dof = max(1, 2 * len(uv) - len(p))
    sigma_hat = max(sigma, float(np.sqrt(np.sum(residuals ** 2) / dof)))
    covariance = np.linalg.pinv(JW.T @ JW, rcond=1e-14) * sigma_hat ** 2
    z_std = float(np.sqrt(max(0., covariance[2, 2]))) if rank == len(p) and condition < 1e7 else float('inf')
    state = np.r_[p[:3], p[3:] / scale]
    return {
        't0': float(t0), 'broken': broken, 'state': state.tolist(),
        'z_center_m': float(p[2]), 'z_bottom_m': float(p[2] - .02),
        'z_conditional_std_m': z_std, 'sigma_used_px': sigma_hat,
        'rms_euclidean_px': float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
        'robust_deviance': float(2 * loss), 'rank': rank,
        'ray_rank': int(ray_rank), 'n_parameters': len(p), 'condition': condition,
        'positive_depth': bool(np.all(q[:, 2] > 0)),
        'positions': P.tolist(), 'predicted_uv': pred.tolist(),
        'residuals': residuals.tolist(), 'iterations': step + 1,
    }


def classify(fit, null, config):
    reasons = []
    state = fit['state']
    gain = null['robust_deviance'] - fit['robust_deviance'] - 3 * np.log(2 * len(fit['positions']))
    if not (fit['positive_depth'] and fit['rank'] == 9 and fit['condition'] < config['maximum_condition']):
        reasons.append('degenerate_or_behind_camera')
    if fit['rms_euclidean_px'] > config['maximum_rms_px']:
        reasons.append('poor_ballistic_fit')
    if gain <= 0:
        reasons.append('no_complexity_adjusted_break')
    if not (state[5] < 0 and state[8] > 0):
        reasons.append('not_down_then_up')
    if abs(fit['z_bottom_m']) > config['maximum_contact_height_error_m']:
        reasons.append('estimated_height_not_near_table')
    if not (-.02 <= state[0] <= 1.525 + .02 and -.02 <= state[1] <= 2.74 + .02):
        reasons.append('estimated_xy_outside_table')
    if 1.96 * fit['z_conditional_std_m'] > config['maximum_conditional_95_halfwidth_m']:
        reasons.append('height_uncertainty_too_large')
    return {'status': 'nominal_candidate_needs_camera_check' if not reasons else 'unknown_or_rejected',
            'reasons': reasons, 'complexity_adjusted_gain': float(gain)}
