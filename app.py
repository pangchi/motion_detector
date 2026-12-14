import cv2
import os
import re
import threading
from collections import deque
import time
import shutil
import socket
import configparser
import requests
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
import numpy as np

from sources import (SLOTS, SOURCE_TYPES, describe_source, list_video_devices,
                     open_source, sections, slot_enabled, source_settings)

app = Flask(__name__)

RECORDING_MODES = ('async', 'sync')


class SourceChannel:
    """
    One video source (USB camera or VNC screen) with its own capture,
    reconnect watchdog, motion zone, rotation, motion detection and recorder.

    Source 1 keeps the original config keys ([camera], [vnc], zone in [motion]);
    source 2 uses [camera2] / [vnc2] with the zone stored in [camera2].
    """

    def __init__(self, detector, slot):
        self.detector = detector
        self.config = detector.config
        self.slot = slot
        self.cam_section, self.vnc_section = sections(slot)
        self.zone_section = 'motion' if slot == 1 else self.cam_section

        self.motion_zone = {
            k: float(self.config.get(self.zone_section, f'zone_{k}',
                                     fallback='1.0' if k in 'wh' else '0.0'))
            for k in ('x', 'y', 'w', 'h')
        }
        self.rotation = int(self.config.get(self.cam_section, 'rotation', fallback='0'))
        self._update_frame_size()

        self.background_subtractor = cv2.createBackgroundSubtractorMOG2()
        self._bg_lock = threading.Lock()
        self.is_recording = False
        self._rec_lock = threading.Lock()
        self.last_motion_time = 0
        self.recording_end_time = 0          # time last recording finished
        self._post_rec_freeze = 3.0          # seconds to freeze BG learning after recording
        self._motion_frame_count = 0         # consecutive frames with motion
        self._MOTION_DEBOUNCE = 3            # frames required before triggering record
        # Screens update in bursts, so motion frames are not always consecutive:
        # for VNC, 3 motion frames among the last 6 reads count as motion.
        self._screen_window = deque(maxlen=6)
        self.motion_now = False              # latest result, shown on the live view

        self.camera = None
        self.camera_ready = False
        self.source_error = None
        self.screen_source = False           # True for VNC (affects motion filtering)
        self._read_fail_count = 0
        self._READ_FAIL_THRESHOLD = 10       # consecutive failures before declaring disconnect
        self._disconnect_lock = threading.Lock()
        self._camera_lock = threading.Lock() # guards open / read / release
        self._watchdog_running = False

        if self.enabled:
            self._open_camera()

        threading.Thread(target=self._motion_loop, daemon=True,
                         name=f'motion-src{slot}').start()

    # ------------------------------------------------------------------
    # Properties / labels
    # ------------------------------------------------------------------

    @property
    def enabled(self):
        return slot_enabled(self.config, self.slot)

    def source_label(self):
        return describe_source(self.config, self.slot)

    def full_label(self):
        return f"Source {self.slot}: {self.source_label()}"

    def _update_frame_size(self):
        w = int(self.config['camera']['width'])
        h = int(self.config['camera']['height'])
        if self.rotation in (90, 270):
            w, h = h, w
        self.frame_width, self.frame_height = w, h

    def status(self):
        return {
            'slot': self.slot,
            'enabled': self.enabled,
            'camera_ready': self.camera_ready,
            'source': self.source_label(),
            'source_error': self.source_error if self.enabled else None,
            'is_recording': self.is_recording,
            'motion_zone': self.motion_zone,
            'rotation': self.rotation,
        }

    # ------------------------------------------------------------------
    # Open / watchdog / disconnect
    # ------------------------------------------------------------------

    def _open_camera(self):
        """Open this slot's configured source. Returns True on success."""
        cap, err = open_source(self.config, self.slot)
        with self._camera_lock:
            if self.camera is not None:
                self.camera.release()
                self.camera = None
            if cap is None:
                self.camera_ready = False
                if err != self.source_error:
                    print(f"Source {self.slot} unavailable: {err}")
                self.source_error = err
                return False
            self.camera = cap
            self.source_error = None
            self.screen_source = source_settings(self.config, self.slot)['source'] == 'vnc'
            self.camera_ready = True
            self._read_fail_count = 0
            # Fresh BG model so reconnect doesn't trigger a false detection
            with self._bg_lock:
                self.background_subtractor = cv2.createBackgroundSubtractorMOG2()
            self._motion_frame_count = 0
            self.recording_end_time = time.time()  # enforce post-rec freeze on reconnect
            print(f"Source {self.slot} opened: {self.source_label()}")
            return True

    def close(self):
        with self._camera_lock:
            self.camera_ready = False
            if self.camera is not None:
                self.camera.release()
                self.camera = None
        self.source_error = None

    def start_watchdog(self):
        """Poll every 5 s until the source is available, then send a restored alert."""
        if self._watchdog_running:
            return
        self._watchdog_running = True

        def watchdog():
            print(f"Source {self.slot} watchdog started – polling…")
            try:
                while not self.camera_ready and self.enabled:
                    time.sleep(5)
                    if not self.enabled:
                        break
                    if self.camera_ready or self._open_camera():
                        break
            finally:
                self._watchdog_running = False
            if self.camera_ready:
                print(f"Source {self.slot} reconnected.")
                self.detector.send_status_message(f"✅ Source connected: {self.full_label()}")
        threading.Thread(target=watchdog, daemon=True).start()

    def reconfigure(self):
        """Reopen after settings changed. Returns (ok, error)."""
        with self._disconnect_lock:
            if not self.enabled:
                self.close()
                return True, None
            ok = self._open_camera()
        if not ok:
            self.start_watchdog()
        return ok, self.source_error

    def _handle_disconnect(self):
        """Called once when a live source stops responding."""
        if not self.camera_ready:
            return  # already handled, avoid duplicate alerts
        with self._camera_lock:
            self.camera_ready = False
            if self.camera is not None:
                self.camera.release()
                self.camera = None
        print(f"Source {self.slot} disconnected.")
        self.detector.send_status_message(
            f"🔌 Source lost: {self.full_label()}\nWaiting for it to come back…")
        self.start_watchdog()

    # ------------------------------------------------------------------
    # Frames / motion
    # ------------------------------------------------------------------

    def _rotate_frame(self, frame):
        if self.rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def get_frame(self):
        with self._camera_lock:
            cam = self.camera
            if not self.camera_ready or cam is None:
                return None
            ret, frame = cam.read()
        if not ret or frame is None:
            self._read_fail_count += 1
            if self._read_fail_count >= self._READ_FAIL_THRESHOLD:
                with self._disconnect_lock:
                    if self.camera_ready:  # recheck inside lock
                        self._handle_disconnect()
            return None
        self._read_fail_count = 0  # reset on any successful read
        return self._rotate_frame(frame)

    def zone_pixels(self, frame):
        h, w = frame.shape[:2]
        zx = max(0, min(int(self.motion_zone['x'] * w), w - 1))
        zy = max(0, min(int(self.motion_zone['y'] * h), h - 1))
        zw = max(1, min(int(self.motion_zone['w'] * w), w - zx))
        zh = max(1, min(int(self.motion_zone['h'] * h), h - zy))
        return zx, zy, zw, zh

    def detect_motion(self, frame):
        zx, zy, zw, zh = self.zone_pixels(frame)
        roi = frame[zy:zy + zh, zx:zx + zw]
        # Freeze background learning while recording OR during post-recording cool-down
        freeze = self.is_recording or (time.time() - self.recording_end_time < self._post_rec_freeze)
        learning_rate = 0 if freeze else 0.05
        with self._bg_lock:
            if self.background_subtractor is None:
                return False
            fg_mask = self.background_subtractor.apply(roi, learningRate=learning_rate)
        _, fg_mask = cv2.threshold(fg_mask, self.detector.threshold, 255, cv2.THRESH_BINARY)
        if self.screen_source:
            # A screen has no sensor noise, but changes are thin (text, lines):
            # join nearby changed pixels into blobs instead of eroding them away.
            fg_mask = cv2.dilate(fg_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        else:
            fg_mask = cv2.morphologyEx(
                fg_mask,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return any(cv2.contourArea(c) > self.detector.min_area for c in contours)

    def _motion_loop(self):
        while True:
            if not self.enabled or not self.camera_ready:
                self._motion_frame_count = 0
                self.motion_now = False
                time.sleep(1)
                continue
            frame = self.get_frame()
            if frame is not None:
                motion = self.detect_motion(frame)
                self.motion_now = motion
                if self.is_recording:
                    triggered = False
                    self._motion_frame_count = 0
                    self._screen_window.clear()
                elif self.screen_source:
                    self._screen_window.append(motion)
                    triggered = sum(self._screen_window) >= self._MOTION_DEBOUNCE
                else:
                    self._motion_frame_count = self._motion_frame_count + 1 if motion else 0
                    triggered = self._motion_frame_count >= self._MOTION_DEBOUNCE
                if triggered:
                    now = time.time()
                    if now - self.last_motion_time > 5:
                        self._motion_frame_count = 0
                        self._screen_window.clear()
                        self.last_motion_time = now
                        self.detector.on_motion(self)
            time.sleep(0.1)

    def reset_background(self):
        with self._bg_lock:
            self.background_subtractor = cv2.createBackgroundSubtractorMOG2()
        self._motion_frame_count = 0
        self._screen_window.clear()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def try_begin_recording(self):
        """Reserve this channel for a recording. False if it is busy or offline."""
        with self._rec_lock:
            if self.is_recording or not self.camera_ready:
                return False
            self.is_recording = True
            return True

    def record(self, filename):
        """Record one clip to filename. The caller must have reserved the channel."""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = int(self.config['camera']['fps'])
        width, height = self.frame_width, self.frame_height
        out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
        start_time = time.time()
        frames = 0
        print(f"Recording started (source {self.slot}): {filename}")
        try:
            while time.time() - start_time < self.detector.recording_duration:
                t0 = time.time()
                frame = self.get_frame()
                if frame is not None and frame.shape[1::-1] == (width, height):
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    cv2.putText(frame, ts, (10, height - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    out.write(frame)
                    frames += 1
                elapsed = time.time() - t0
                time.sleep(max(0, (1.0 / fps) - elapsed))
        finally:
            out.release()
            self.recording_end_time = time.time()
            # Fresh background model so stale state doesn't trigger immediately
            self.reset_background()
            self.is_recording = False
        print(f"Recording completed (source {self.slot}, {frames} frames): {filename}")
        return frames

    # ------------------------------------------------------------------
    # Live view
    # ------------------------------------------------------------------

    def annotated_jpeg(self, quality=65):
        frame = self.get_frame()
        if frame is None:
            return None
        fh, fw = frame.shape[:2]
        zx, zy, zw, zh = self.zone_pixels(frame)
        cv2.rectangle(frame, (zx, zy), (zx + zw, zy + zh), (255, 165, 0), 2)

        status = "RECORDING" if self.is_recording else "MONITORING"
        color = (0, 0, 255) if self.is_recording else (0, 255, 0)
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        if self.detector.dual:
            cv2.putText(frame, f"SRC {self.slot}", (fw - 90, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if self.motion_now:
            cv2.putText(frame, "MOTION DETECTED", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        alerts = self.detector.alerts_enabled
        cv2.putText(frame, "ALERTS: ON" if alerts else "ALERTS: OFF", (10, fh - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100) if alerts else (0, 100, 255), 2)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame, timestamp, (10, fh - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buffer.tobytes() if ret else None

    def generate_frames(self):
        while True:
            frame_bytes = self.annotated_jpeg(65)
            if frame_bytes is None:
                time.sleep(0.1)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n'
                   b'\r\n' +
                   frame_bytes +
                   b'\r\n')
            time.sleep(0.05)


class MotionDetector:
    def __init__(self):

        # No '%' interpolation, so passwords and tokens may contain '%'
        self.config = configparser.ConfigParser(interpolation=None)
        self.config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.ini')
        if not os.path.exists(self.config_path):
            raise FileNotFoundError("config.ini not found. Copy config.ini.example to config.ini (or run install.sh on a Raspberry Pi)")
        self.config.read(self.config_path)
        self._config_lock = threading.Lock()

        # Configuration
        self.bot_token = self.config['telegram']['bot_token']
        self.chat_id = self.config['telegram']['chat_id']
        self.recordings_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.config['storage']['recordings_path'])
        self.max_usage = int(self.config['storage']['max_usage_percent'])
        self.recording_duration = int(self.config['motion']['recording_duration'])
        self.threshold = int(self.config['motion']['threshold'])
        self.min_area = int(self.config['motion']['min_area'])
        mode = self.config.get('motion', 'recording_mode', fallback='async').strip().lower()
        self.recording_mode = mode if mode in RECORDING_MODES else 'async'
        self._sync_lock = threading.Lock()

        # Telegram alert toggle (persisted in config)
        alerts_val = self.config.get('telegram', 'alerts_enabled', fallback='true')
        self.alerts_enabled = alerts_val.strip().lower() == 'true'

        # Runtime port (set by __main__ after find_free_port())
        self.port = None

        os.makedirs(self.recordings_path, exist_ok=True)

        self.channels = {slot: SourceChannel(self, slot) for slot in SLOTS}

        self.start_storage_monitor()

    # ------------------------------------------------------------------
    # Channels
    # ------------------------------------------------------------------

    def channel(self, slot):
        return self.channels.get(slot)

    @property
    def dual(self):
        """True when source 2 is switched on."""
        return self.channels[2].enabled

    def active_channels(self):
        return [c for c in self.channels.values() if c.enabled]

    @property
    def is_recording(self):
        return any(c.is_recording for c in self.channels.values())

    def _clip_path(self, timestamp, channel):
        # Single source: unchanged names. Two sources: _src1 / _src2 suffix.
        suffix = f"_src{channel.slot}" if self.dual else ""
        return os.path.join(self.recordings_path, f"motion_{timestamp}{suffix}.mp4")

    def on_motion(self, channel):
        """Motion confirmed on a channel: start recording(s) per recording_mode."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if self.recording_mode == 'sync' and self.dual:
            # Synchronous: one trigger records every active source together.
            with self._sync_lock:
                if any(c.is_recording for c in self.active_channels()):
                    return
                targets = [c for c in self.active_channels() if c.try_begin_recording()]
            if not targets:
                return

            def run_sync():
                results = {}
                threads = []
                for c in targets:
                    path = self._clip_path(timestamp, c)
                    t = threading.Thread(target=lambda c=c, p=path: results.__setitem__(c.slot, c.record(p)),
                                         daemon=True)
                    t.start()
                    threads.append(t)
                for t in threads:
                    t.join()
                saved = ", ".join(f"source {s}" for s in sorted(results) if results[s])
                missing = [c.slot for c in self.active_channels() if c.slot not in results]
                msg = (f"📹 Motion on {channel.full_label()}\n"
                       f"Recorded together ({saved or 'nothing saved'}): {timestamp}")
                if missing:
                    msg += "\nNot recorded (offline): " + ", ".join(f"source {s}" for s in missing)
                self.send_telegram_message(msg)
            threading.Thread(target=run_sync, daemon=True).start()
            return

        # Asynchronous: each source records on its own motion only.
        if not channel.try_begin_recording():
            return

        def run_async():
            frames = channel.record(self._clip_path(timestamp, channel))
            if not frames:
                return
            if self.dual:
                self.send_telegram_message(
                    f"📹 Motion on {channel.full_label()}\nRecording saved: {timestamp}")
            else:
                self.send_telegram_message(f"📹 Motion detected! Recording saved: {timestamp}")
        threading.Thread(target=run_async, daemon=True).start()

    # ------------------------------------------------------------------
    # Config persistence helpers
    # ------------------------------------------------------------------

    def _ensure_section(self, section):
        if not self.config.has_section(section):
            self.config.add_section(section)

    def save_config(self):
        """Write current in-memory config back to config.ini."""
        with self._config_lock:
            with open(self.config_path, 'w') as f:
                self.config.write(f)

    def save_motion_zone(self, channel, x, y, w, h):
        """Persist a source's normalised motion zone to config.ini."""
        channel.motion_zone = {'x': x, 'y': y, 'w': w, 'h': h}
        self._ensure_section(channel.zone_section)
        for k, v in channel.motion_zone.items():
            self.config.set(channel.zone_section, f'zone_{k}', str(v))
        self.save_config()

    def save_alerts_enabled(self, enabled: bool):
        """Persist alerts toggle to config.ini."""
        self.alerts_enabled = enabled
        self._ensure_section('telegram')
        self.config.set('telegram', 'alerts_enabled', 'true' if enabled else 'false')
        self.save_config()

    def set_recording_mode(self, mode):
        self.recording_mode = mode
        self._ensure_section('motion')
        self.config.set('motion', 'recording_mode', mode)

    def update_source(self, slot, settings):
        """Apply new settings for one source slot, save them and reopen it."""
        cam, vnc = sections(slot)
        self._ensure_section(cam)
        self._ensure_section(vnc)
        for key, (section, option) in {
            'enabled': (cam, 'enabled'),
            'source': (cam, 'source'), 'device': (cam, 'device'),
            'vnc_host': (vnc, 'host'), 'vnc_port': (vnc, 'port'),
            'vnc_password': (vnc, 'password'), 'vnc_fps': (vnc, 'fps'),
        }.items():
            if key in settings:
                val = settings[key]
                if isinstance(val, bool):
                    val = 'true' if val else 'false'
                self.config.set(section, option, str(val))
        self.save_config()
        return self.channels[slot].reconfigure()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_local_ip(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except:
            return "Unable to get IP"

    def get_hostname(self):
        try:
            return socket.gethostname()
        except:
            return "Unknown"

    def send_telegram_message(self, message, override=False):
        if not self.alerts_enabled and not override:
            return
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            requests.post(url, data={'chat_id': self.chat_id, 'text': message}, timeout=5)
        except Exception as e:
            print(f"Failed to send Telegram message: {e}")

    def send_status_message(self, headline):
        """Source connect / lost messages (always sent, like before)."""
        ip = self.get_local_ip()
        port = self.port or 5000
        self.send_telegram_message(
            f"{headline}\n"
            f"Host: {self.get_hostname()}\n"
            f"IP: {ip}\n"
            f"Web Interface: http://{ip}:{port}",
            override=True
        )

    def send_startup_message(self):
        host = self.get_hostname()
        ip = self.get_local_ip()
        port = self.port or 5000
        lines = []
        all_ok = True
        for c in self.active_channels():
            if c.camera_ready:
                lines.append(f"🟢 {c.full_label()}")
            else:
                all_ok = False
                lines.append(f"🔴 {c.full_label()} — {c.source_error}")
        if self.dual:
            lines.append(f"Recording mode: {self.recording_mode}")
        title = ("🎥 Motion Detector Started" if all_ok
                 else "⚠️ Motion Detector Started — SOURCE NOT AVAILABLE")
        message = (
            f"{title}\n" + "\n".join(lines) + "\n"
            f"Host: {host}\n"
            f"IP: {ip}\n"
            f"Web Interface: http://{ip}:{port}"
        )
        if not all_ok:
            message += "\nWaiting for the source to become available…"
        self.send_telegram_message(message, override=True)
        for c in self.active_channels():
            if not c.camera_ready:
                c.start_watchdog()

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    def get_storage_usage(self):
        total, used, free = shutil.disk_usage(self.recordings_path)
        return (used / total) * 100

    def cleanup_old_recordings(self):
        recordings = []
        for filename in os.listdir(self.recordings_path):
            if filename.endswith('.mp4'):
                fp = os.path.join(self.recordings_path, filename)
                recordings.append((fp, os.path.getctime(fp)))
        recordings.sort(key=lambda x: x[1])
        deleted_count = 0
        while self.get_storage_usage() > self.max_usage and recordings:
            filepath, _ = recordings.pop(0)
            try:
                os.remove(filepath)
                deleted_count += 1
                print(f"Deleted old recording: {os.path.basename(filepath)}")
            except Exception as e:
                print(f"Error deleting {filepath}: {e}")
        if deleted_count > 0:
            self.send_telegram_message(f"🗑️ Storage cleanup: {deleted_count} old recordings deleted")

    def start_storage_monitor(self):
        def storage_loop():
            while True:
                if self.get_storage_usage() > self.max_usage:
                    self.cleanup_old_recordings()
                time.sleep(60)
        threading.Thread(target=storage_loop, daemon=True).start()

    # ------------------------------------------------------------------
    # Recording list helper (shared by UI + API)
    # ------------------------------------------------------------------

    def get_sorted_recordings(self):
        """Return list of recording dicts sorted newest-first."""
        recs = []
        for filename in os.listdir(self.recordings_path):
            if filename.endswith('.mp4'):
                filepath = os.path.join(self.recordings_path, filename)
                size = os.path.getsize(filepath)
                created = datetime.fromtimestamp(os.path.getctime(filepath))
                recs.append({
                    'filename': filename,
                    'size_mb': round(size / (1024 * 1024), 2),
                    'created': created.strftime('%Y-%m-%d %H:%M:%S'),
                    'created_ts': os.path.getctime(filepath),
                })
        for r in recs:
            m = re.search(r'_src(\d)\.mp4$', r['filename'])
            r['source'] = int(m.group(1)) if m else 1
        recs.sort(key=lambda x: x['created_ts'], reverse=True)
        # Remove internal sort key before returning
        for r in recs:
            del r['created_ts']
        return recs


# Initialize
detector = MotionDetector()
RECORDINGS_DIR = detector.recordings_path

# ------------------------------------------------------------------
# Path safety helper
# ------------------------------------------------------------------

def safe_path(filename):
    path = os.path.abspath(os.path.join(RECORDINGS_DIR, filename))
    if not path.startswith(os.path.abspath(RECORDINGS_DIR)):
        raise ValueError("Invalid path")
    return path


def requested_channel(data=None):
    """Source slot from ?src= or a JSON 'src' field (default 1)."""
    raw = (data or {}).get('src', request.args.get('src', 1))
    try:
        slot = int(raw)
    except (TypeError, ValueError):
        slot = 0
    ch = detector.channel(slot)
    if ch is None:
        raise ValueError('src must be 1 or 2')
    return ch


NO_CACHE = {
    'Cache-Control': 'no-cache, no-store, must-revalidate',
    'Pragma': 'no-cache',
    'Expires': '0',
}


# ==================================================================
# Routes – UI pages
# ==================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/telegram')
def telegram_page():
    return render_template('telegram.html')

@app.route('/source')
def source_page():
    return render_template('source.html')


# ==================================================================
# Routes – Live feed   (?src=1 or ?src=2, default 1)
# ==================================================================

@app.route('/video_feed')
def video_feed():
    try:
        ch = requested_channel()
    except ValueError as e:
        return str(e), 400
    return Response(
        ch.generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame',
        headers=NO_CACHE,
    )

@app.route('/snapshot')
def snapshot():
    try:
        ch = requested_channel()
    except ValueError as e:
        return str(e), 400
    frame = ch.annotated_jpeg(70)
    if frame is None:
        return "No frame", 500
    return Response(frame, mimetype='image/jpeg', headers=NO_CACHE)


# ==================================================================
# Routes – Status / settings
# ==================================================================

@app.route('/status')
def status():
    ch1 = detector.channel(1)
    return jsonify({
        'is_recording': detector.is_recording,
        'storage_usage': round(detector.get_storage_usage(), 2),
        'recordings_count': len([f for f in os.listdir(detector.recordings_path) if f.endswith('.mp4')]),
        'alerts_enabled': detector.alerts_enabled,
        'recording_mode': detector.recording_mode,
        'dual': detector.dual,
        'sources': [c.status() for c in detector.channels.values()],
        # Source 1 fields kept at top level for existing clients
        'motion_zone': ch1.motion_zone,
        'camera_ready': ch1.camera_ready,
        'source': ch1.source_label(),
        'source_error': ch1.source_error,
    })

@app.route('/settings')
def get_settings():
    return jsonify({
        'threshold': detector.threshold,
        'min_area': detector.min_area,
        'recording_duration': detector.recording_duration,
        'recording_mode': detector.recording_mode,
        'rotation': detector.channel(1).rotation,
        'rotations': {c.slot: c.rotation for c in detector.channels.values()},
    })

@app.route('/network_info')
def network_info():
    return jsonify({
        'hostname': detector.get_hostname(),
        'ip': detector.get_local_ip(),
    })

@app.route('/save_zone', methods=['POST'])
def save_zone():
    data = request.get_json(silent=True) or {}
    try:
        ch = requested_channel(data)
        x = float(data['x'])
        y = float(data['y'])
        w = float(data['w'])
        h = float(data['h'])
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError("Values out of range")
        detector.save_motion_zone(ch, x, y, w, h)
        return jsonify({'success': True, 'src': ch.slot, 'motion_zone': ch.motion_zone})
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/toggle_alerts', methods=['POST'])
def toggle_alerts():
    data = request.get_json(silent=True) or {}
    if 'enabled' in data:
        new_state = bool(data['enabled'])
    else:
        new_state = not detector.alerts_enabled
    detector.save_alerts_enabled(new_state)
    return jsonify({'success': True, 'alerts_enabled': detector.alerts_enabled})

@app.route('/update_settings', methods=['POST'])
def update_settings():
    data = request.get_json(silent=True) or {}
    errors = {}
    updated = {}

    if 'threshold' in data:
        try:
            val = int(data['threshold'])
            if not (1 <= val <= 255):
                raise ValueError("Must be between 1 and 255")
            detector.threshold = val
            detector._ensure_section('motion')
            detector.config.set('motion', 'threshold', str(val))
            updated['threshold'] = val
        except (ValueError, TypeError) as e:
            errors['threshold'] = str(e)

    if 'min_area' in data:
        try:
            val = int(data['min_area'])
            if not (1 <= val <= 100000):
                raise ValueError("Must be between 1 and 100000")
            detector.min_area = val
            detector._ensure_section('motion')
            detector.config.set('motion', 'min_area', str(val))
            updated['min_area'] = val
        except (ValueError, TypeError) as e:
            errors['min_area'] = str(e)

    if 'recording_duration' in data:
        try:
            val = int(data['recording_duration'])
            if not (5 <= val <= 600):
                raise ValueError("Must be between 5 and 600 seconds")
            detector.recording_duration = val
            detector._ensure_section('motion')
            detector.config.set('motion', 'recording_duration', str(val))
            updated['recording_duration'] = val
        except (ValueError, TypeError) as e:
            errors['recording_duration'] = str(e)

    if 'recording_mode' in data:
        val = str(data['recording_mode']).strip().lower()
        if val in RECORDING_MODES:
            detector.set_recording_mode(val)
            updated['recording_mode'] = val
        else:
            errors['recording_mode'] = "Must be 'sync' or 'async'"

    if updated:
        detector.save_config()

    if errors:
        return jsonify({'success': False, 'errors': errors, 'updated': updated}), 400
    return jsonify({'success': True, 'updated': updated})

@app.route('/set_rotation', methods=['POST'])
def set_rotation():
    data = request.get_json(silent=True) or {}
    try:
        ch = requested_channel(data)
        val = int(data['rotation'])
        if val not in (0, 90, 180, 270):
            raise ValueError("Must be 0, 90, 180, or 270")
        if ch.is_recording:
            raise ValueError("Wait for the current recording to finish")
        ch.rotation = val
        detector._ensure_section(ch.cam_section)
        detector.config.set(ch.cam_section, 'rotation', str(val))
        detector.save_config()
        ch._update_frame_size()
        ch.reset_background()
        return jsonify({'success': True, 'src': ch.slot, 'rotation': val})
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/update_telegram', methods=['POST'])
def update_telegram():
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'error': 'No data provided'}), 400

    updated = {}
    errors = {}

    if 'bot_token' in data:
        val = str(data['bot_token']).strip()
        if not val:
            errors['bot_token'] = 'Cannot be empty'
        else:
            detector.bot_token = val
            detector._ensure_section('telegram')
            detector.config.set('telegram', 'bot_token', val)
            updated['bot_token'] = True

    if 'chat_id' in data:
        val = str(data['chat_id']).strip()
        if not val:
            errors['chat_id'] = 'Cannot be empty'
        else:
            detector.chat_id = val
            detector._ensure_section('telegram')
            detector.config.set('telegram', 'chat_id', val)
            updated['chat_id'] = val

    if updated:
        detector.save_config()

    if errors:
        return jsonify({'success': False, 'errors': errors, 'updated': updated}), 400
    if not updated:
        return jsonify({'success': False, 'error': 'No valid fields provided'}), 400
    return jsonify({'success': True, 'updated': updated})

@app.route('/api/source')
def api_get_source():
    """Settings and state of both sources, plus the recording mode."""
    out = []
    for c in detector.channels.values():
        d = source_settings(detector.config, c.slot)
        d.update({
            'label': c.source_label(),
            'camera_ready': c.camera_ready,
            'error': c.source_error if c.enabled else None,
        })
        out.append(d)
    return jsonify({
        'sources': out,
        'recording_mode': detector.recording_mode,
        'devices': list_video_devices(),
    })

@app.route('/api/source', methods=['POST'])
def api_set_source():
    """
    Change one source. Body: src (1 or 2, default 1), source ('usb'/'vnc'),
    device, vnc_host, vnc_port, vnc_password, clear_vnc_password, vnc_fps,
    and for source 2 'enabled' (true/false). 'recording_mode' may be sent too.
    """
    data = request.get_json(silent=True) or {}
    new = {}
    try:
        ch = requested_channel(data)
        cam, vnc = sections(ch.slot)

        if 'recording_mode' in data:
            mode = str(data['recording_mode']).strip().lower()
            if mode not in RECORDING_MODES:
                raise ValueError("recording_mode must be 'sync' or 'async'")
        else:
            mode = None

        if 'enabled' in data:
            if ch.slot == 1 and not data['enabled']:
                raise ValueError('Source 1 cannot be switched off')
            if ch.slot != 1:
                new['enabled'] = bool(data['enabled'])

        if 'source' in data:
            source = str(data['source']).strip().lower()
            if source not in SOURCE_TYPES:
                raise ValueError("source must be 'usb' or 'vnc'")
            new['source'] = source
        source = new.get('source', source_settings(detector.config, ch.slot)['source'])

        if 'device' in data:
            dev = str(data['device']).strip()
            if not dev or '\n' in dev:
                raise ValueError('device cannot be empty')
            new['device'] = dev
        if 'vnc_host' in data:
            host = str(data['vnc_host']).strip()
            if any(c.isspace() for c in host):
                raise ValueError('VNC host must not contain spaces')
            new['vnc_host'] = host
        if 'vnc_port' in data:
            port = int(data['vnc_port'])
            if not 1 <= port <= 65535:
                raise ValueError('VNC port must be 1-65535')
            new['vnc_port'] = port
        if 'vnc_fps' in data:
            fps = float(data['vnc_fps'])
            if not 0.5 <= fps <= 30:
                raise ValueError('VNC fps must be 0.5-30')
            new['vnc_fps'] = fps
        if data.get('vnc_password') not in (None, ''):
            pw = str(data['vnc_password'])
            if '\n' in pw:
                raise ValueError('Invalid password')
            new['vnc_password'] = pw
        if data.get('clear_vnc_password'):
            new['vnc_password'] = ''

        will_be_enabled = new.get('enabled', ch.enabled)
        if will_be_enabled and source == 'vnc' and not new.get(
                'vnc_host', detector.config.get(vnc, 'host', fallback='')):
            raise ValueError('VNC host is required')
        if will_be_enabled and source == 'usb':
            other = detector.channel(2 if ch.slot == 1 else 1)
            other_s = source_settings(detector.config, other.slot)
            dev = new.get('device', source_settings(detector.config, ch.slot)['device'])
            if other.enabled and other_s['source'] == 'usb' and other_s['device'] == dev:
                raise ValueError(f'Device {dev} is already used by source {other.slot}')
    except (ValueError, TypeError) as e:
        return jsonify({'success': False, 'error': str(e)}), 400

    if mode:
        detector.set_recording_mode(mode)
        detector.save_config()

    ok, err = detector.update_source(ch.slot, new) if new else (ch.camera_ready or not ch.enabled, ch.source_error)
    return jsonify({
        'success': ok,
        'src': ch.slot,
        'enabled': ch.enabled,
        'label': ch.source_label(),
        'recording_mode': detector.recording_mode,
        'error': err,
        'saved': True,
    }), (200 if ok else 502)

@app.route('/test_telegram', methods=['POST'])
def test_telegram():
    try:
        detector.send_telegram_message("🔔 Test alert from Motion Detector", override=True)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ==================================================================
# Routes – Recordings (UI + streaming)
# ==================================================================

@app.route('/recordings')
def recordings():
    """Full list, newest first. Includes index field for prev/next navigation."""
    recs = detector.get_sorted_recordings()
    for i, r in enumerate(recs):
        r['index'] = i          # 0 = newest
    return jsonify(recs)

@app.route('/recordings/<filename>')
def view_recording(filename):
    path = safe_path(filename)
    return send_from_directory(
        RECORDINGS_DIR,
        os.path.basename(path),
        mimetype='video/mp4',
        conditional=True,
        as_attachment=False,
    )

@app.route('/download/<filename>')
def download_recording(filename):
    try:
        path = safe_path(filename)
        return send_from_directory(RECORDINGS_DIR, os.path.basename(path), as_attachment=True)
    except Exception:
        return "Invalid file", 400


# ==================================================================
# API – Remote recording browser  (JSON, paginated, with neighbour links)
# ==================================================================

@app.route('/api/recordings')
def api_recordings():
    """
    Paginated recording list for remote clients.

    Query parameters:
        page    – 1-based page number (default: 1)
        per_page – items per page (default: 20, max: 100)

    Response:
    {
        "page": 1,
        "per_page": 20,
        "total": 42,
        "total_pages": 3,
        "recordings": [
            {
                "index": 0,           // 0 = newest
                "filename": "motion_20240101_120000.mp4",
                "size_mb": 12.3,
                "created": "2024-01-01 12:00:00",
                "view_url": "/api/recordings/motion_20240101_120000.mp4/stream",
                "download_url": "/download/motion_20240101_120000.mp4",
                "prev": "motion_...",  // older recording filename or null
                "next": "motion_...",  // newer recording filename or null
            },
            ...
        ]
    }
    """
    try:
        page = max(1, int(request.args.get('page', 1)))
        per_page = min(100, max(1, int(request.args.get('per_page', 20))))
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid pagination parameters'}), 400

    all_recs = detector.get_sorted_recordings()
    total = len(all_recs)
    total_pages = max(1, (total + per_page - 1) // per_page)
    page = min(page, total_pages)

    start = (page - 1) * per_page
    end = start + per_page
    page_recs = all_recs[start:end]

    result = []
    for local_i, rec in enumerate(page_recs):
        global_i = start + local_i          # index within all_recs (0 = newest)
        prev_filename = all_recs[global_i + 1]['filename'] if global_i + 1 < total else None   # older
        next_filename = all_recs[global_i - 1]['filename'] if global_i - 1 >= 0 else None      # newer

        result.append({
            'index': global_i,
            'filename': rec['filename'],
            'size_mb': rec['size_mb'],
            'created': rec['created'],
            'view_url': f"/api/recordings/{rec['filename']}/stream",
            'download_url': f"/download/{rec['filename']}",
            'prev': prev_filename,
            'next': next_filename,
        })

    return jsonify({
        'page': page,
        'per_page': per_page,
        'total': total,
        'total_pages': total_pages,
        'recordings': result,
    })


@app.route('/api/recordings/<filename>/info')
def api_recording_info(filename):
    """
    Return metadata + neighbour links for a single recording by filename.

    Response:
    {
        "filename": "...",
        "size_mb": 12.3,
        "created": "...",
        "index": 5,
        "total": 42,
        "prev": "<older filename or null>",
        "next": "<newer filename or null>",
        "view_url": "/api/recordings/.../stream",
        "download_url": "/download/..."
    }
    """
    all_recs = detector.get_sorted_recordings()
    idx = next((i for i, r in enumerate(all_recs) if r['filename'] == filename), None)
    if idx is None:
        return jsonify({'error': 'Recording not found'}), 404

    rec = all_recs[idx]
    return jsonify({
        'filename': rec['filename'],
        'size_mb': rec['size_mb'],
        'created': rec['created'],
        'index': idx,
        'total': len(all_recs),
        'prev': all_recs[idx + 1]['filename'] if idx + 1 < len(all_recs) else None,
        'next': all_recs[idx - 1]['filename'] if idx - 1 >= 0 else None,
        'view_url': f"/api/recordings/{rec['filename']}/stream",
        'download_url': f"/download/{rec['filename']}",
    })


@app.route('/api/recordings/<filename>/stream')
def api_stream_recording(filename):
    """
    Stream a recording with HTTP Range support (byte-range requests).
    This allows seek/scrub in remote video players.
    """
    try:
        filepath = safe_path(filename)
    except ValueError:
        return jsonify({'error': 'Invalid filename'}), 400

    if not os.path.isfile(filepath):
        return jsonify({'error': 'Recording not found'}), 404

    file_size = os.path.getsize(filepath)
    range_header = request.headers.get('Range', None)

    if range_header:
        # Parse "bytes=start-end"
        try:
            byte_range = range_header.replace('bytes=', '').split('-')
            start = int(byte_range[0])
            end = int(byte_range[1]) if byte_range[1] else file_size - 1
        except (IndexError, ValueError):
            return jsonify({'error': 'Invalid Range header'}), 416

        end = min(end, file_size - 1)
        chunk_size = end - start + 1

        def generate_range():
            with open(filepath, 'rb') as f:
                f.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            'Content-Range': f'bytes {start}-{end}/{file_size}',
            'Accept-Ranges': 'bytes',
            'Content-Length': str(chunk_size),
            'Content-Type': 'video/mp4',
            'Cache-Control': 'no-cache',
        }
        return Response(generate_range(), status=206, headers=headers)

    # Full file
    def generate_full():
        with open(filepath, 'rb') as f:
            while True:
                data = f.read(65536)
                if not data:
                    break
                yield data

    headers = {
        'Accept-Ranges': 'bytes',
        'Content-Length': str(file_size),
        'Content-Type': 'video/mp4',
        'Cache-Control': 'no-cache',
    }
    return Response(generate_full(), status=200, headers=headers)


@app.route('/api/recordings/latest')
def api_latest_recording():
    """Shortcut – returns info for the most recent recording."""
    all_recs = detector.get_sorted_recordings()
    if not all_recs:
        return jsonify({'error': 'No recordings found'}), 404
    rec = all_recs[0]
    return jsonify({
        'filename': rec['filename'],
        'size_mb': rec['size_mb'],
        'created': rec['created'],
        'index': 0,
        'total': len(all_recs),
        'prev': all_recs[1]['filename'] if len(all_recs) > 1 else None,
        'next': None,
        'view_url': f"/api/recordings/{rec['filename']}/stream",
        'download_url': f"/download/{rec['filename']}",
    })


# ==================================================================
# Startup
# ==================================================================

def find_free_port(start=5000, end=5100):
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('', port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free port found in range 5000–5100")

if __name__ == '__main__':
    port = find_free_port()
    if port != 5000:
        print(f"Port 5000 in use, using port {port} instead")
    detector.port = port
    detector.send_startup_message()
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
