"""Augment the existing RGB/EEF observation with state and predicted depths."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import time

import numpy as np

from .depth import (
    CAMERAS,
    GUIDE as DEPTH_GUIDE,
    DepthPro,
    _env_flag,
    depth_format_from_env,
    encode_depth,
    predicted_image,
    prepare_rgb,
)
from .readings import GRIPPER_GUIDE, GEOMETRY_GUIDE


SENSOR_GUIDE = '\n\n'.join((GRIPPER_GUIDE, GEOMETRY_GUIDE, DEPTH_GUIDE))


def _selected_cameras():
    raw = os.environ.get('JUSTRUA_DEPTH_CAMERAS', 'all').strip().lower()
    if raw in ('', 'all'):
        return CAMERAS
    if raw == 'head':
        return ('cam_head',)
    if raw == 'none':
        return ()
    requested = {item.strip() for item in raw.split(',') if item.strip()}
    unknown = requested - set(CAMERAS)
    if unknown:
        raise ValueError(f'Unknown JUSTRUA_DEPTH_CAMERAS entries: {sorted(unknown)}')
    return tuple(camera for camera in CAMERAS if camera in requested)


class Observer:
    """One instance per episode. ``launch`` attaches synchronized native sensors."""

    guide = SENSOR_GUIDE

    def __init__(self, task_env, *, checkpoint_dir=None, device=None, backend=None):
        self.backend = backend if backend is not None else DepthPro(
            checkpoint_dir or os.environ.get('JUSTRUA_DEPTHPRO_CHECKPOINT'),
            device or os.environ.get('JUSTRUA_DEPTHPRO_DEVICE', 'cuda:0'))
        self._latest_step = -1
        self._last_key = None
        self._parts = []
        self._closed = False
        self._encode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='justrua-depth-enc')
        self.last_timings = {
            'depth_infer_s': 0.0,
            'depth_encode_s': 0.0,
            'depth_total_s': 0.0,
            'cameras_computed': [],
        }

    def _encode_result(self, depth, shape, infer_err, depth_fmt):
        if infer_err is not None:
            return None, infer_err, 0.0
        t0 = time.perf_counter()
        uri, reason = encode_depth(depth, shape, fmt=depth_fmt)
        return uri, reason, time.perf_counter() - t0

    def enrich(self, observation):
        """Return extra state text and labelled image parts, after the original three RGBs."""
        if self._closed:
            raise RuntimeError('The episode observer is closed')
        record = observation.state.get('justrua_sensors')
        if not isinstance(record, dict):
            raise RuntimeError('Missing native robot readings. Start RoboDojo with observations.launch before reset.')
        step = record['physics_step']
        if type(step) is not int or step < 0 or step < self._latest_step:
            raise ValueError('Invalid or stale native sensor observation')
        if set(observation.images) != set(CAMERAS):
            raise ValueError('Expected the original head, left-wrist and right-wrist RGB cameras')
        hashes = []
        for camera in CAMERAS:
            rgb = observation.images[camera]
            if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
                    or rgb.shape[2] not in (3, 4) or min(rgb.shape[:2]) < 1):
                raise ValueError(f'Invalid original RGB observation for {camera}')
            size = record['calibrated_sizes'].get(camera)
            if size is not None and list(rgb.shape[:2][::-1]) != size:
                raise ValueError(f'{camera} calibration resolution differs from the RGB frame')
            hashes.append((rgb.shape[:2], hashlib.sha256(np.ascontiguousarray(rgb[:, :, :3])).digest()))

        selected = _selected_cameras()
        depth_fmt = depth_format_from_env()
        use_batch = _env_flag('JUSTRUA_DEPTHPRO_BATCH', default=False)
        key = (step, *hashes, selected, depth_fmt)
        if key != self._last_key:
            t_total0 = time.perf_counter()
            infer_s = 0.0
            encode_s = 0.0
            futures = []

            batched_ok = False
            infer_batch_fn = getattr(self.backend, 'infer_batch', None)
            if use_batch and len(selected) > 1 and callable(infer_batch_fn):
                pixels_list = [prepare_rgb(observation.images[camera]) for camera in selected]
                t_inf0 = time.perf_counter()
                try:
                    depths = infer_batch_fn(pixels_list)
                    if len(depths) != len(selected):
                        raise ValueError('Batch depth output length mismatch')
                    infer_s += time.perf_counter() - t_inf0
                    batched_ok = True
                    for camera, pixels, depth in zip(selected, pixels_list, depths):
                        futures.append((
                            camera,
                            self._encode_pool.submit(
                                self._encode_result, depth, pixels.shape[:2], None, depth_fmt),
                        ))
                except Exception:
                    batched_ok = False

            if not batched_ok:
                for camera in selected:
                    pixels = prepare_rgb(observation.images[camera])
                    t_inf0 = time.perf_counter()
                    try:
                        depth = self.backend.infer(pixels)
                        infer_err = None
                    except Exception as exc:
                        depth = None
                        infer_err = f'prediction failed ({type(exc).__name__})'
                    infer_s += time.perf_counter() - t_inf0
                    futures.append((
                        camera,
                        self._encode_pool.submit(
                            self._encode_result, depth, pixels.shape[:2], infer_err, depth_fmt),
                    ))

            parts = []
            for camera, fut in futures:
                uri, reason, enc_dt = fut.result()
                encode_s += enc_dt
                label = f"Predicted depth '{camera}'"
                if reason:
                    parts.append({'type': 'text', 'text': f'{label}: unknown ({reason})'})
                else:
                    parts.append({'type': 'text', 'text': label + ':'})
                    parts.append({'type': 'image_url', 'image_url': {'url': uri}})

            total_s = time.perf_counter() - t_total0
            self._parts = parts
            self._last_key = key
            self.last_timings = {
                'depth_infer_s': round(infer_s, 6),
                'depth_encode_s': round(encode_s, 6),
                'depth_total_s': round(total_s, 6),
                'cameras_computed': list(selected),
            }
        else:
            self.last_timings = {
                'depth_infer_s': 0.0,
                'depth_encode_s': 0.0,
                'depth_total_s': 0.0,
                'cameras_computed': [],
            }
        self._latest_step = step
        return record['text'], list(self._parts)

    def close(self):
        if self._encode_pool is not None:
            self._encode_pool.shutdown(wait=True)
            self._encode_pool = None
        if not self._closed and hasattr(self.backend, 'close'):
            self.backend.close()
        self._parts = []
        self._closed = True
