"""Pure NumPy/SciPy forward & inverse kinematics for SO-101 from official URDF."""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def rpy_to_mat(rpy: np.ndarray) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def mat_to_rpy(R: np.ndarray) -> np.ndarray:
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(float(-R[2, 0]), sy)
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def _axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(ax)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = ax / n
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def _make_tf(xyz: np.ndarray, R: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


class SO101Kinematics:
    def __init__(self, urdf_path: str | Path, target_link: str = "gripper_frame_link"):
        tree = ET.parse(str(urdf_path))
        root = tree.getroot()
        by_child = {}
        for j in root.findall("joint"):
            child = j.find("child").attrib["link"]
            parent = j.find("parent").attrib["link"]
            o = j.find("origin")
            xyz = np.fromstring(o.attrib.get("xyz", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
            rpy = np.fromstring(o.attrib.get("rpy", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
            ax = j.find("axis")
            axis = np.fromstring(ax.attrib.get("xyz", "0 0 1"), sep=" ") if ax is not None else np.array([0, 0, 1.0])
            lim = j.find("limit")
            lower = float(lim.attrib["lower"]) if (lim is not None and "lower" in lim.attrib) else -math.pi
            upper = float(lim.attrib["upper"]) if (lim is not None and "upper" in lim.attrib) else math.pi
            by_child[child] = {
                "name": j.attrib["name"],
                "type": j.attrib["type"],
                "parent": parent,
                "child": child,
                "T_origin": _make_tf(xyz, rpy_to_mat(rpy)),
                "axis": axis,
                "lower": lower,
                "upper": upper,
            }

        chain = []
        cur = target_link
        while cur in by_child:
            chain.append(by_child[cur])
            cur = by_child[cur]["parent"]
        chain.reverse()
        self.chain = chain
        self.joint_names = [j["name"] for j in chain if j["type"] == "revolute"]
        if tuple(self.joint_names) != ARM_JOINTS:
            raise ValueError(f"Unexpected SO-101 joint chain: {self.joint_names}")
        self.lower_rad = np.array([j["lower"] for j in chain if j["type"] == "revolute"], dtype=np.float64)
        self.upper_rad = np.array([j["upper"] for j in chain if j["type"] == "revolute"], dtype=np.float64)

        # Pre-collapse consecutive fixed joints into 5 segment transforms + tail transform
        # so fast_fk() runs with zero dynamic matrix allocations per revolute joint.
        self._seg_R: list[np.ndarray] = []
        self._seg_t: list[np.ndarray] = []
        self._seg_axis_kind: list[str] = []
        acc = np.eye(4, dtype=np.float64)
        for j in chain:
            acc = acc @ j["T_origin"]
            if j["type"] == "revolute":
                self._seg_R.append(acc[:3, :3].copy())
                self._seg_t.append(acc[:3, 3].copy())
                ax = j["axis"]
                n = float(np.linalg.norm(ax))
                unit = ax / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])
                if abs(unit[2] - 1.0) < 1e-9 and abs(unit[0]) < 1e-9 and abs(unit[1]) < 1e-9:
                    kind = "z"
                else:
                    kind = "gen"
                self._seg_axis_kind.append(kind)
                acc = np.eye(4, dtype=np.float64)
        self._tail_R = acc[:3, :3].copy()
        self._tail_t = acc[:3, 3].copy()
        self._all_z = all(k == "z" for k in self._seg_axis_kind)

        # Scalar-unrolled constants for pure-Z 5-joint SO-101 fast path (<0.3 ms for 60 ticks)
        self._sR = [tuple(float(v) for v in R.ravel()) for R in self._seg_R]
        self._st = [tuple(float(v) for v in t) for t in self._seg_t]
        self._tR = tuple(float(v) for v in self._tail_R.ravel())
        self._tt = tuple(float(v) for v in self._tail_t)

    def fast_fk(self, q_rad: np.ndarray) -> np.ndarray:
        """Pre-unrolled forward kinematics (<0.3 ms for 60 ticks)."""
        if self._all_z:
            r00 = 1.0; r01 = 0.0; r02 = 0.0
            r10 = 0.0; r11 = 1.0; r12 = 0.0
            r20 = 0.0; r21 = 0.0; r22 = 1.0
            px = 0.0; py = 0.0; pz = 0.0

            sR = self._sR
            st = self._st
            cos = math.cos
            sin = math.sin
            for i in range(5):
                tx, ty, tz = st[i]
                px += r00 * tx + r01 * ty + r02 * tz
                py += r10 * tx + r11 * ty + r12 * tz
                pz += r20 * tx + r21 * ty + r22 * tz

                a00, a01, a02, a10, a11, a12, a20, a21, a22 = sR[i]
                b00 = r00 * a00 + r01 * a10 + r02 * a20
                b01 = r00 * a01 + r01 * a11 + r02 * a21
                b02 = r00 * a02 + r01 * a12 + r02 * a22
                b10 = r10 * a00 + r11 * a10 + r12 * a20
                b11 = r10 * a01 + r11 * a11 + r12 * a21
                b12 = r10 * a02 + r11 * a12 + r12 * a22
                b20 = r20 * a00 + r21 * a10 + r22 * a20
                b21 = r20 * a01 + r21 * a11 + r22 * a21
                b22 = r20 * a02 + r21 * a12 + r22 * a22

                ang = float(q_rad[i])
                c = cos(ang)
                s = sin(ang)
                r00 = b00 * c + b01 * s; r01 = -b00 * s + b01 * c; r02 = b02
                r10 = b10 * c + b11 * s; r11 = -b10 * s + b11 * c; r12 = b12
                r20 = b20 * c + b21 * s; r21 = -b20 * s + b21 * c; r22 = b22

            tx, ty, tz = self._tt
            px += r00 * tx + r01 * ty + r02 * tz
            py += r10 * tx + r11 * ty + r12 * tz
            pz += r20 * tx + r21 * ty + r22 * tz

            a00, a01, a02, a10, a11, a12, a20, a21, a22 = self._tR
            f00 = r00 * a00 + r01 * a10 + r02 * a20
            f01 = r00 * a01 + r01 * a11 + r02 * a21
            f02 = r00 * a02 + r01 * a12 + r02 * a22
            f10 = r10 * a00 + r11 * a10 + r12 * a20
            f11 = r10 * a01 + r11 * a11 + r12 * a21
            f12 = r10 * a02 + r11 * a12 + r12 * a22
            f20 = r20 * a00 + r21 * a10 + r22 * a20
            f21 = r20 * a01 + r21 * a11 + r22 * a21
            f22 = r20 * a02 + r21 * a12 + r22 * a22
            return np.array(
                [
                    [f00, f01, f02, px],
                    [f10, f11, f12, py],
                    [f20, f21, f22, pz],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )

        T = np.eye(4, dtype=np.float64)
        idx = 0
        for j in self.chain:
            T = T @ j["T_origin"]
            if j["type"] == "revolute":
                R_j = _axis_angle_mat(j["axis"], float(q_rad[idx]))
                T[:3, :3] = T[:3, :3] @ R_j
                idx += 1
        return T

    def fast_fk_xyz(self, q_rad: np.ndarray) -> tuple[float, float, float]:
        """Ultra-fast position-only FK returning (x, y, z) in metres."""
        if self._all_z:
            r00 = 1.0; r01 = 0.0; r02 = 0.0
            r10 = 0.0; r11 = 1.0; r12 = 0.0
            r20 = 0.0; r21 = 0.0; r22 = 1.0
            px = 0.0; py = 0.0; pz = 0.0
            sR = self._sR
            st = self._st
            cos = math.cos
            sin = math.sin
            for i in range(5):
                tx, ty, tz = st[i]
                px += r00 * tx + r01 * ty + r02 * tz
                py += r10 * tx + r11 * ty + r12 * tz
                pz += r20 * tx + r21 * ty + r22 * tz

                a00, a01, a02, a10, a11, a12, a20, a21, a22 = sR[i]
                b00 = r00 * a00 + r01 * a10 + r02 * a20
                b01 = r00 * a01 + r01 * a11 + r02 * a21
                b02 = r00 * a02 + r01 * a12 + r02 * a22
                b10 = r10 * a00 + r11 * a10 + r12 * a20
                b11 = r10 * a01 + r11 * a11 + r12 * a21
                b12 = r10 * a02 + r11 * a12 + r12 * a22
                b20 = r20 * a00 + r21 * a10 + r22 * a20
                b21 = r20 * a01 + r21 * a11 + r22 * a21
                b22 = r20 * a02 + r21 * a12 + r22 * a22

                ang = float(q_rad[i])
                c = cos(ang)
                s = sin(ang)
                r00 = b00 * c + b01 * s; r01 = -b00 * s + b01 * c; r02 = b02
                r10 = b10 * c + b11 * s; r11 = -b10 * s + b11 * c; r12 = b12
                r20 = b20 * c + b21 * s; r21 = -b20 * s + b21 * c; r22 = b22

            tx, ty, tz = self._tt
            px += r00 * tx + r01 * ty + r02 * tz
            py += r10 * tx + r11 * ty + r12 * tz
            pz += r20 * tx + r21 * ty + r22 * tz
            return px, py, pz
        T = self.fast_fk(q_rad)
        return float(T[0, 3]), float(T[1, 3]), float(T[2, 3])

    def fast_fk_xyz_batch(self, q_batch_rad: np.ndarray) -> np.ndarray:
        """Vectorized position-only FK for shape (N, 5) joint trajectory -> (N, 3) xyz (<0.15 ms for 60 ticks)."""
        q = np.asarray(q_batch_rad, dtype=np.float64)
        if q.ndim == 1:
            q = q.reshape(1, 5)
        n = q.shape[0]
        if not self._all_z:
            out = np.empty((n, 3), dtype=np.float64)
            for k in range(n):
                out[k] = self.fast_fk_xyz(q[k])
            return out
        # Vectorized 3x3 rotation + 3-vec translation across all N ticks simultaneously
        R = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
        p = np.zeros((n, 3), dtype=np.float64)
        cos_q = np.cos(q)
        sin_q = np.sin(q)
        for i in range(5):
            p += R @ self._seg_t[i]
            B = R @ self._seg_R[i]
            c = cos_q[:, i:i + 1]
            s = sin_q[:, i:i + 1]
            b0 = B[:, :, 0]
            b1 = B[:, :, 1]
            R[:, :, 0] = b0 * c + b1 * s
            R[:, :, 1] = -b0 * s + b1 * c
            R[:, :, 2] = B[:, :, 2]
        p += R @ self._tail_t
        return p

    def fk_rad(self, q_rad: np.ndarray) -> np.ndarray:
        return self.fast_fk(q_rad)

    def fk_deg(self, q_deg: np.ndarray) -> np.ndarray:
        return self.fast_fk(np.deg2rad(np.asarray(q_deg, dtype=np.float64)))

    def ik_deg(
        self,
        target_xyz: np.ndarray,
        target_rpy: np.ndarray | None = None,
        q_init_deg: np.ndarray | None = None,
        ori_weight: float = 0.08,
        reg_weight: float = 0.01,
        *,
        warm_start_fallback: bool = True,
        fallback_pos_err_m: float = 0.0025,
        fallback_ori_err_deg: float = 5.0,
    ) -> tuple[np.ndarray, float, float]:
        target_xyz = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        R_tgt = rpy_to_mat(np.asarray(target_rpy, dtype=np.float64)) if target_rpy is not None else None
        q0 = np.zeros(5, dtype=np.float64) if q_init_deg is None else np.deg2rad(np.asarray(q_init_deg, dtype=np.float64))
        q0 = np.clip(q0, self.lower_rad + 1e-4, self.upper_rad - 1e-4)
        fast_fk = self.fast_fk
        z_scale = ori_weight * 3.0
        r_scale = ori_weight * 0.5

        if R_tgt is not None:
            rt_z = R_tgt[:3, 2]
            rt_flat = R_tgt.ravel()

            def residual(q):
                T = fast_fk(q)
                out = np.empty(20, dtype=np.float64)
                out[0:3] = (T[:3, 3] - target_xyz) * 10.0
                out[3:6] = (T[:3, 2] - rt_z) * z_scale
                out[6:15] = (T[:3, :3].ravel() - rt_flat) * r_scale
                out[15:20] = (q - q0) * reg_weight
                return out
        else:
            def residual(q):
                T = fast_fk(q)
                out = np.empty(8, dtype=np.float64)
                out[0:3] = (T[:3, 3] - target_xyz) * 10.0
                out[3:8] = (q - q0) * reg_weight
                return out

        def _eval_solution(q_sol: np.ndarray) -> tuple[float, float]:
            T_sol = fast_fk(q_sol)
            pos_err = float(np.linalg.norm(T_sol[:3, 3] - target_xyz))
            ori_err = 0.0
            if R_tgt is not None:
                cos_a = float(np.clip(np.dot(T_sol[:3, 2], R_tgt[:3, 2]), -1.0, 1.0))
                ori_err = math.degrees(math.acos(cos_a))
            return pos_err, ori_err

        bounds = (self.lower_rad, self.upper_rad)
        best_res = least_squares(residual, q0, bounds=bounds, ftol=1e-5, xtol=1e-5, max_nfev=150)
        pos_err_m, ori_err_deg = _eval_solution(best_res.x)

        need_fallback = (not warm_start_fallback) or (
            pos_err_m > fallback_pos_err_m
            or (R_tgt is not None and ori_err_deg > fallback_ori_err_deg)
        )
        if need_fallback:
            pan_guess = math.atan2(-target_xyz[1], max(target_xyz[0], 1e-3))
            fallback_seeds = (
                np.clip(np.deg2rad([math.degrees(pan_guess), 0.0, 25.0, 60.0, 0.0]), self.lower_rad + 1e-4, self.upper_rad - 1e-4),
                np.clip(np.deg2rad([math.degrees(pan_guess), 20.0, 0.0, 65.0, 0.0]), self.lower_rad + 1e-4, self.upper_rad - 1e-4),
            )
            for seed in fallback_seeds:
                r = least_squares(residual, seed, bounds=bounds, ftol=1e-5, xtol=1e-5, max_nfev=250)
                if r.cost < best_res.cost:
                    best_res = r
            pos_err_m, ori_err_deg = _eval_solution(best_res.x)

        return np.rad2deg(best_res.x), pos_err_m, ori_err_deg


if __name__ == "__main__":
    kin = SO101Kinematics(Path(__file__).resolve().parent / "assets" / "so101_new_calib.urdf")
    q_test = np.array([15.0, -25.0, 40.0, 30.0, -10.0])
    T = kin.fk_deg(q_test)
    q_sol, pos_err, ori_err = kin.ik_deg(T[:3, 3], mat_to_rpy(T[:3, :3]), q_init_deg=np.zeros(5))
    print(f"FK xyz={np.round(T[:3, 3], 4)} -> IK pos_err={pos_err*1000:.3f} mm, ori_err={ori_err:.2f} deg")
    assert pos_err < 1e-3, f"IK pos_err too large: {pos_err}"
    print("SO101 KINEMATICS SELF-TEST OK")
