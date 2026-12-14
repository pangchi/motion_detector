"""
Video sources for the motion detector.

    [camera] source = usb   -> a USB / V4L2 camera chosen by [camera] device
    [camera] source = vnc   -> a remote screen read over VNC ([vnc] section)

Up to two sources run at once. Source 1 uses [camera] / [vnc]; source 2 uses
[camera2] / [vnc2] (with [camera2] enabled = true). Frame size and fps always
come from [camera], so both sources record at the same size.

Every source behaves like cv2.VideoCapture (isOpened / read / release) and
returns frames at the configured [camera] width x height, so recording and
motion detection do not care where frames come from.
"""

import glob
import os
import platform

import cv2

from vnc_source import VncCapture

SOURCE_TYPES = ('usb', 'vnc')
SLOTS = (1, 2)


def sections(slot):
    """(camera section, vnc section) for source slot 1 or 2."""
    return ('camera', 'vnc') if slot == 1 else (f'camera{slot}', f'vnc{slot}')


def slot_enabled(config, slot):
    if slot == 1:
        return True
    cam, _ = sections(slot)
    return config.get(cam, 'enabled', fallback='false').strip().lower() == 'true'


def parse_device(value):
    """'0' -> 0 (camera index); anything else (e.g. /dev/video2) stays a path."""
    value = str(value).strip()
    return int(value) if value.lstrip('-').isdigit() else value


class UsbCapture:
    """cv2.VideoCapture wrapper that always yields frames of out_size."""

    def __init__(self, device, out_size, fps):
        self.out_w, self.out_h = out_size
        dev = parse_device(device)
        system = platform.system()
        if system == 'Windows':
            self.cap = cv2.VideoCapture(dev, cv2.CAP_DSHOW)
        elif system == 'Darwin':
            self.cap = cv2.VideoCapture(dev, cv2.CAP_AVFOUNDATION)
        else:
            self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.out_w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.out_h)
            self.cap.set(cv2.CAP_PROP_FPS, fps)

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        ok, frame = self.cap.read()
        if ok and frame is not None and frame.shape[1::-1] != (self.out_w, self.out_h):
            # Some cameras ignore the requested size; VideoWriter silently drops
            # frames of the wrong size, so scale them to the configured size.
            frame = cv2.resize(frame, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        return ok, frame

    def release(self):
        self.cap.release()


def source_settings(config, slot=1):
    """Current settings of one source slot (password excluded)."""
    cam, vnc = sections(slot)
    return {
        'slot': slot,
        'enabled': slot_enabled(config, slot),
        'source': config.get(cam, 'source', fallback='usb').strip().lower(),
        'device': config.get(cam, 'device', fallback=str(slot - 1)).strip(),
        'vnc_host': config.get(vnc, 'host', fallback='').strip(),
        'vnc_port': config.getint(vnc, 'port', fallback=5900),
        'vnc_fps': config.getfloat(vnc, 'fps', fallback=5.0),
        'vnc_has_password': bool(config.get(vnc, 'password', fallback='')),
    }


def describe_source(config, slot=1):
    s = source_settings(config, slot)
    if s['source'] == 'vnc':
        return f"VNC screen {s['vnc_host']}:{s['vnc_port']}"
    return f"USB camera {s['device']}"


def open_source(config, slot=1):
    """Open the source configured for a slot. Returns (capture, error_message)."""
    s = source_settings(config, slot)
    _, vnc = sections(slot)
    out_size = (int(config['camera']['width']), int(config['camera']['height']))

    if s['source'] == 'vnc':
        if not s['vnc_host']:
            return None, 'VNC host is not set'
        cap = VncCapture(
            s['vnc_host'], s['vnc_port'],
            password=config.get(vnc, 'password', fallback=''),
            out_size=out_size, fps=s['vnc_fps'],
        )
        if cap.isOpened():
            return cap, None
        return None, cap.error or 'Could not connect to VNC server'

    if s['source'] != 'usb':
        return None, f"Unknown source '{s['source']}' (use usb or vnc)"
    cap = UsbCapture(s['device'], out_size, int(config['camera']['fps']))
    if cap.isOpened():
        return cap, None
    cap.release()
    return None, f"Could not open USB camera {s['device']}"


def list_video_devices():
    """Video devices on this machine, for the source settings page (Linux)."""
    devices = []
    if platform.system() != 'Linux':
        return devices
    # Stable names first: they survive reboots and re-plugging.
    for path in sorted(glob.glob('/dev/v4l/by-id/*')):
        real = os.path.realpath(path)
        devices.append({'device': path, 'label': f'{os.path.basename(path)} ({real})'})
    for path in sorted(glob.glob('/dev/video*'),
                       key=lambda p: int(''.join(c for c in p if c.isdigit()) or 0)):
        name = ''
        try:
            with open(f'/sys/class/video4linux/{os.path.basename(path)}/name') as f:
                name = f.read().strip()
        except OSError:
            pass
        devices.append({'device': path, 'label': f'{path} {name}'.strip()})
    return devices
