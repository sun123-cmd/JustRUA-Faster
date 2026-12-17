"""Original-resolution metric depth from each RGB image and Depth Pro's learned FOV."""
import base64
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image


CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
MODEL = 'apple/DepthPro-hf'
REVISION = 'de816c8ce7168afcb231f96d501d72b869d0beda'
CHECKPOINT_FILES = {
    'config.json': '995993be477aefdf41468ca51e171afd26b59aeee4b0afc4ef16957f0b622222',
    'preprocessor_config.json': '88c3e95c10d3780840674bfd52581de03c547cf0a4976b9c4779dd8e2fc5af05',
    'model.safetensors': '9c6811e3165485b9a94a204329860cb333a79877e757eb795a179a4ea34bbcf7',
}
GUIDE = '''Each predicted depth image comes from its named RGB view and the predictor's learned field of view. Colors estimate camera-forward distance in metres. Blue = 0, cyan = 0.5, green = 1, yellow = 1.5 and red = 2. White = above 2 m, magenta = unknown. Scale, thin objects and occlusion boundaries can be wrong. Original RGB and measured camera calibration are available for checking geometry. An unavailable view is explicitly labelled and omitted.'''

_ORIN_GPU_FREQ_PATHS = (
    Path('/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq'),
    Path('/sys/class/devfreq/17000000.gpu/cur_freq'),
)


def _read_orin_gpu_mhz():
    for path in _ORIN_GPU_FREQ_PATHS:
        try:
            if path.is_file():
                return int(path.read_text().strip()) / 1e6
        except OSError:
            continue
        except ValueError:
            continue
    return None


def warmup_orin_gpu_clock(target_mhz=1200, max_ms=280, device='cuda:0'):
    """Ramp Jetson Orin GPU devfreq out of idle (306 MHz) before DepthPro runs.

    Zero-cost no-op on non-Jetson hosts or when cur_freq >= target_mhz (e.g.
    when jetson_clocks is active). Otherwise runs bounded sustained FP16
    matmuls until cur_freq >= target_mhz or max_ms elapses.
    """
    start_mhz = _read_orin_gpu_mhz()
    if start_mhz is None:
        return {
            'ramped': False, 'reason': 'non_jetson',
            'start_mhz': None, 'end_mhz': None, 'elapsed_ms': 0.0, 'iters': 0,
        }
    if target_mhz <= 0 or max_ms <= 0 or start_mhz >= float(target_mhz):
        return {
            'ramped': False, 'reason': 'already_warm',
            'start_mhz': round(start_mhz, 1), 'end_mhz': round(start_mhz, 1),
            'elapsed_ms': 0.0, 'iters': 0,
        }
    import torch

    if not torch.cuda.is_available():
        return {
            'ramped': False, 'reason': 'cuda_unavailable',
            'start_mhz': round(start_mhz, 1), 'end_mhz': round(start_mhz, 1),
            'elapsed_ms': 0.0, 'iters': 0,
        }
    dev = torch.device(device)
    if dev.type != 'cuda':
        return {
            'ramped': False, 'reason': 'non_cuda_device',
            'start_mhz': round(start_mhz, 1), 'end_mhz': round(start_mhz, 1),
            'elapsed_ms': 0.0, 'iters': 0,
        }

    t0 = time.perf_counter()
    iters = 0
    cur_mhz = start_mhz
    with torch.inference_mode():
        a = torch.full((2048, 2048), 0.01, device=dev, dtype=torch.float16)
        b = torch.full((2048, 2048), 0.01, device=dev, dtype=torch.float16)
        while True:
            for _ in range(4):
                _ = torch.mm(a, b)
                iters += 1
            torch.cuda.synchronize(dev)
            cur_mhz = _read_orin_gpu_mhz() or cur_mhz
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if cur_mhz >= float(target_mhz) or elapsed_ms >= float(max_ms):
                break
        del a, b
    return {
        'ramped': cur_mhz >= float(target_mhz),
        'reason': 'ramped' if cur_mhz >= float(target_mhz) else 'timeout',
        'start_mhz': round(start_mhz, 1),
        'end_mhz': round(cur_mhz, 1),
        'elapsed_ms': round(elapsed_ms, 1),
        'iters': iters,
    }


def _env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ('1', 'true', 'yes', 'on'):
        return True
    if val in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError(f'Invalid boolean value for {name}: {raw!r}')


def depth_format_from_env(depth_format=None):
    raw = depth_format if depth_format is not None else os.environ.get('JUSTRUA_DEPTH_FORMAT', 'png')
    fmt = (raw or 'png').strip().lower()
    if fmt == 'png':
        return 'png'
    if fmt in ('jpeg', 'jpg'):
        return 'jpeg'
    raise ValueError(f'Unsupported JUSTRUA_DEPTH_FORMAT: {raw!r} (expected png or jpeg)')


def prepare_rgb(rgb):
    pixels = np.array(rgb[:, :, :3], copy=True, order='C')
    pixels.setflags(write=False)
    return pixels


def verify_checkpoint(directory):
    for name, expected in CHECKPOINT_FILES.items():
        digest = hashlib.sha256()
        with (directory / name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'{MODEL} {REVISION}: {name} does not match the pinned checkpoint')
    if json.loads((directory / 'config.json').read_text()).get('use_fov_model') is not True:
        raise ValueError('Depth Pro requires the learned field-of-view head')


class DepthPro:
    def __init__(self, directory, device, verify=None):
        if not directory:
            raise ValueError(f'Set JUSTRUA_DEPTHPRO_CHECKPOINT to the local {MODEL} directory at revision {REVISION}')
        directory = Path(directory).expanduser().resolve()
        if verify is None:
            verify = not _env_flag('JUSTRUA_SKIP_DEPTHPRO_VERIFY', default=False)
        if verify:
            verify_checkpoint(directory)
        elif json.loads((directory / 'config.json').read_text()).get('use_fov_model') is not True:
            raise ValueError('Depth Pro requires the learned field-of-view head')
        if importlib.metadata.version('transformers') != '4.57.6':
            raise ValueError('Install transformers==4.57.6 for the evaluated Depth Pro decoder')
        import torch
        from transformers import DepthProForDepthEstimation, DepthProImageProcessor

        self.device = torch.device(device)
        dtype_env = os.environ.get('JUSTRUA_DEPTHPRO_DTYPE', '').strip().lower()
        if self.device.type == 'cpu':
            self.dtype = torch.float32
        elif dtype_env in ('bf16', 'bfloat16'):
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float16
        options = dict(local_files_only=True, trust_remote_code=False)
        self.processor = DepthProImageProcessor.from_pretrained(directory, **options)
        self.model = DepthProForDepthEstimation.from_pretrained(
            directory, use_safetensors=True, torch_dtype=self.dtype,
            attn_implementation='sdpa', **options).to(self.device).eval()
        self.gpu_preproc = self.device.type == 'cuda' and _env_flag('JUSTRUA_DEPTHPRO_GPU_PREPROC', default=True)
        size_cfg = getattr(self.processor, 'size', None) or {'height': 1536, 'width': 1536}
        self._target_size = (int(size_cfg['height']), int(size_cfg['width']))
        self._do_resize = bool(getattr(self.processor, 'do_resize', True))
        self._do_rescale = bool(getattr(self.processor, 'do_rescale', True))
        self._rescale_factor = float(getattr(self.processor, 'rescale_factor', 1.0 / 255.0))
        self._do_normalize = bool(getattr(self.processor, 'do_normalize', True))
        mean = getattr(self.processor, 'image_mean', 0.5)
        std = getattr(self.processor, 'image_std', 0.5)
        self._norm_mean = torch.as_tensor(mean, device=self.device, dtype=torch.float32).reshape(1, -1, 1, 1)
        self._norm_std = torch.as_tensor(std, device=self.device, dtype=torch.float32).reshape(1, -1, 1, 1)

    def _prepare_pixel_values(self, pixels_list):
        import torch
        import torch.nn.functional as F

        if self.gpu_preproc:
            same_shape = len({p.shape[:2] for p in pixels_list}) == 1
            if same_shape:
                batch_np = np.ascontiguousarray(np.stack(pixels_list, axis=0))
                x = torch.from_numpy(batch_np).to(self.device).permute(0, 3, 1, 2).to(torch.float32)
                if self._do_resize and (x.shape[2], x.shape[3]) != self._target_size:
                    x = F.interpolate(x, size=self._target_size, mode='bilinear', align_corners=False, antialias=True)
            else:
                resized = []
                for p in pixels_list:
                    t = torch.from_numpy(np.array(p, copy=True, order='C')).to(self.device).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
                    if self._do_resize and (t.shape[2], t.shape[3]) != self._target_size:
                        t = F.interpolate(t, size=self._target_size, mode='bilinear', align_corners=False, antialias=True)
                    resized.append(t)
                x = torch.cat(resized, dim=0)
            if self._do_rescale:
                x = x * self._rescale_factor
            if self._do_normalize:
                x = (x - self._norm_mean) / self._norm_std
            return x.to(dtype=self.dtype)

        pil_images = Image.fromarray(pixels_list[0]) if len(pixels_list) == 1 else [Image.fromarray(p) for p in pixels_list]
        inputs = self.processor(images=pil_images, return_tensors='pt')
        if set(inputs) != {'pixel_values'}:
            raise ValueError('Depth Pro inputs must contain only RGB pixel values')
        return inputs['pixel_values'].to(self.device, dtype=self.dtype)

    def infer_batch(self, rgbs):
        import torch

        if not rgbs:
            return []
        pixels_list = [np.ascontiguousarray(rgb[:, :, :3]) for rgb in rgbs]
        pixel_values = self._prepare_pixel_values(pixels_list)
        with torch.inference_mode():
            output = self.model(pixel_values=pixel_values)
            if output.field_of_view is None:
                raise ValueError('The model did not predict the field of view')
            output.field_of_view = output.field_of_view.float()
            output.predicted_depth = output.predicted_depth.float()
            decoded = self.processor.post_process_depth_estimation(
                output, target_sizes=[p.shape[:2] for p in pixels_list])
            results = []
            for item in decoded:
                for key in ('field_of_view', 'focal_length'):
                    value = float(item[key].cpu())
                    if not np.isfinite(value) or value <= 0:
                        raise ValueError(f'Invalid predicted {key}')
                results.append(item['predicted_depth'].to('cpu', dtype=torch.float32).numpy())
            return results

    def infer(self, rgb):
        return self.infer_batch([rgb])[0]

    def close(self):
        self.model = self.processor = self._norm_mean = self._norm_std = None


def _build_colorize_lut():
    anchors = np.array(
        [[0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0]],
        dtype=np.float64,
    )
    loc = np.linspace(0.0, 4.0, 1025, dtype=np.float64)
    low = np.minimum(loc.astype(np.intp), 3)
    fraction = (loc - low)[:, None]
    return np.rint(anchors[low] * (1.0 - fraction) + anchors[low + 1] * fraction).astype(np.uint8)


_COLORIZE_LUT = _build_colorize_lut()


def colorize_lut(depth, valid):
    """Vectorized 1025-entry uint8 LUT matching float64 colorize() within <=1 uint8."""
    scaled = np.where(valid, depth, 0.0)
    idx = np.rint(np.clip(scaled * 512.0, 0.0, 1024.0)).astype(np.intp)
    image = _COLORIZE_LUT[idx]
    image[valid & (depth > 2.0)] = (255, 255, 255)
    image[~valid] = (255, 0, 255)
    return image


def colorize(depth, valid):
    return colorize_lut(depth, valid)


def encode_depth(depth, expected_shape, *, fmt=None, jpeg_quality=None, depth_format=None):
    """Validate, colorize, and base64-encode a predicted depth map."""
    if not isinstance(depth, np.ndarray) or depth.dtype != np.float32 or depth.shape != expected_shape:
        return None, 'prediction shape or dtype mismatch'
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return None, 'no positive finite predictions'
    resolved_fmt = depth_format_from_env(fmt if fmt is not None else depth_format)
    rgb_u8 = colorize_lut(depth, valid)
    buffer = io.BytesIO()
    if resolved_fmt == 'jpeg':
        quality = int(jpeg_quality if jpeg_quality is not None else os.environ.get('JUSTRUA_DEPTH_JPEG_QUALITY', '80'))
        Image.fromarray(rgb_u8).save(buffer, format='JPEG', quality=quality)
        uri = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
    else:
        Image.fromarray(rgb_u8).save(buffer, format='PNG', compress_level=1)
        uri = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
    return uri, None


def predicted_image(backend, rgb, fmt=None, jpeg_quality=None, *, depth_format=None):
    """Return a data URI or the reason this view is unavailable."""
    pixels = prepare_rgb(rgb)
    try:
        depth = backend.infer(pixels)
    except Exception as exc:
        return None, f'prediction failed ({type(exc).__name__})'
    return encode_depth(
        depth, pixels.shape[:2],
        fmt=fmt, jpeg_quality=jpeg_quality, depth_format=depth_format,
    )
