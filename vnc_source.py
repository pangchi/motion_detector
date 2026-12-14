"""
Minimal, view-only VNC (RFB) client that behaves like cv2.VideoCapture.

Only the standard library, NumPy and OpenCV are used, so nothing extra has to
be installed on a Raspberry Pi.

Supported:
  * RFB protocol 3.3, 3.7 and 3.8
  * Security: None, and classic VNC password authentication
  * Encodings: ZRLE, CopyRect, Raw, and the DesktopSize pseudo-encoding
    (the remote screen may change resolution while connected)

The client never sends keyboard or mouse events, and it connects as a
*shared* client, so other people viewing the same VNC server are not kicked.
"""

import select
import socket
import struct
import threading
import time
import zlib

import cv2
import numpy as np


class VncError(Exception):
    pass


# ----------------------------------------------------------------------
# DES (encryption only) for VNC password authentication.
# VNC auth is DES-ECB over a 16-byte challenge; speed is irrelevant here,
# so a small pure-Python implementation avoids an extra dependency.
# ----------------------------------------------------------------------

_PC1 = [57, 49, 41, 33, 25, 17, 9, 1, 58, 50, 42, 34, 26, 18,
        10, 2, 59, 51, 43, 35, 27, 19, 11, 3, 60, 52, 44, 36,
        63, 55, 47, 39, 31, 23, 15, 7, 62, 54, 46, 38, 30, 22,
        14, 6, 61, 53, 45, 37, 29, 21, 13, 5, 28, 20, 12, 4]
_PC2 = [14, 17, 11, 24, 1, 5, 3, 28, 15, 6, 21, 10,
        23, 19, 12, 4, 26, 8, 16, 7, 27, 20, 13, 2,
        41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48,
        44, 49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32]
_SHIFTS = [1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1]
_IP = [58, 50, 42, 34, 26, 18, 10, 2, 60, 52, 44, 36, 28, 20, 12, 4,
       62, 54, 46, 38, 30, 22, 14, 6, 64, 56, 48, 40, 32, 24, 16, 8,
       57, 49, 41, 33, 25, 17, 9, 1, 59, 51, 43, 35, 27, 19, 11, 3,
       61, 53, 45, 37, 29, 21, 13, 5, 63, 55, 47, 39, 31, 23, 15, 7]
_FP = [40, 8, 48, 16, 56, 24, 64, 32, 39, 7, 47, 15, 55, 23, 63, 31,
       38, 6, 46, 14, 54, 22, 62, 30, 37, 5, 45, 13, 53, 21, 61, 29,
       36, 4, 44, 12, 52, 20, 60, 28, 35, 3, 43, 11, 51, 19, 59, 27,
       34, 2, 42, 10, 50, 18, 58, 26, 33, 1, 41, 9, 49, 17, 57, 25]
_E = [32, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11, 12, 13,
      12, 13, 14, 15, 16, 17, 16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25,
      24, 25, 26, 27, 28, 29, 28, 29, 30, 31, 32, 1]
_P = [16, 7, 20, 21, 29, 12, 28, 17, 1, 15, 23, 26, 5, 18, 31, 10,
      2, 8, 24, 14, 32, 27, 3, 9, 19, 13, 30, 6, 22, 11, 4, 25]
_S = [
    [14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7,
     0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8,
     4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0,
     15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13],
    [15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10,
     3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5,
     0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15,
     13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9],
    [10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8,
     13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1,
     13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7,
     1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12],
    [7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15,
     13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9,
     10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4,
     3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14],
    [2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9,
     14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6,
     4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14,
     11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3],
    [12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11,
     10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8,
     9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6,
     4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13],
    [4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1,
     13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6,
     1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2,
     6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12],
    [13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7,
     1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2,
     7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8,
     2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11],
]


def _permute(value, table, in_bits):
    out = 0
    for pos in table:
        out = (out << 1) | ((value >> (in_bits - pos)) & 1)
    return out


def _des_encrypt_block(key8: bytes, block8: bytes) -> bytes:
    k = _permute(int.from_bytes(key8, 'big'), _PC1, 64)
    c, d = k >> 28, k & 0x0FFFFFFF
    subkeys = []
    for s in _SHIFTS:
        c = ((c << s) | (c >> (28 - s))) & 0x0FFFFFFF
        d = ((d << s) | (d >> (28 - s))) & 0x0FFFFFFF
        subkeys.append(_permute((c << 28) | d, _PC2, 56))

    b = _permute(int.from_bytes(block8, 'big'), _IP, 64)
    left, right = b >> 32, b & 0xFFFFFFFF
    for sk in subkeys:
        x = _permute(right, _E, 32) ^ sk
        f = 0
        for i in range(8):
            six = (x >> (42 - 6 * i)) & 0x3F
            row = ((six & 0x20) >> 4) | (six & 1)
            col = (six >> 1) & 0xF
            f = (f << 4) | _S[i][row * 16 + col]
        left, right = right, left ^ _permute(f, _P, 32)
    return _permute((right << 32) | left, _FP, 64).to_bytes(8, 'big')


def vnc_auth_response(password: str, challenge: bytes) -> bytes:
    """VNC auth: DES-encrypt the challenge with the (bit-reversed) password."""
    key = password.encode('latin-1', 'replace')[:8].ljust(8, b'\0')
    key = bytes(int(f'{b:08b}'[::-1], 2) for b in key)
    return _des_encrypt_block(key, challenge[:8]) + _des_encrypt_block(key, challenge[8:16])


# ----------------------------------------------------------------------
# RFB client
# ----------------------------------------------------------------------

ENC_RAW = 0
ENC_COPYRECT = 1
ENC_ZRLE = 16
ENC_DESKTOPSIZE = -223


class VncCapture:
    """
    Drop-in stand-in for cv2.VideoCapture reading a remote VNC screen.

    read() returns (True, BGR frame) with the latest screen contents, scaled
    and letter-boxed to out_size (width, height) so recordings keep a fixed
    size. It returns (False, None) once the connection has dropped, which the
    app's disconnect watchdog turns into an alert and a reconnect loop.
    """

    IDLE_TIMEOUT = 15      # seconds of silence before a keep-alive request
    MSG_TIMEOUT = 30       # seconds allowed to finish reading a started message

    def __init__(self, host, port=5900, password='', out_size=(640, 480),
                 fps=5, connect_timeout=10):
        self.host = host
        self.port = int(port)
        self.password = password or ''
        self.out_w, self.out_h = int(out_size[0]), int(out_size[1])
        self.min_interval = 1.0 / max(0.5, float(fps))
        self.connect_timeout = connect_timeout

        self.sock = None
        self.fb = None                # H x W x 4 uint8 (B, G, R, X)
        self.width = self.height = 0
        self.desktop_name = ''
        self._lock = threading.Lock()
        self._running = False
        self._opened = False
        self._dirty = True
        self._last_out = None
        self._zlib = zlib.decompressobj()
        self.error = None

        try:
            self._connect()
            self._running = True
            self._opened = True
            threading.Thread(target=self._loop, daemon=True,
                             name=f'vnc-{host}:{port}').start()
        except Exception as e:
            self.error = str(e)
            self._close_socket()

    # -- cv2.VideoCapture-like API ------------------------------------

    def isOpened(self):
        return self._opened

    def read(self):
        if not self._opened:
            return False, None
        with self._lock:
            if self.fb is None:
                return False, None
            if not self._dirty and self._last_out is not None:
                return True, self._last_out.copy()
            src = self.fb[:, :, :3].copy()
            self._dirty = False
        out = self._letterbox(src)
        with self._lock:
            self._last_out = out
        return True, out.copy()

    def set(self, *_):
        return False

    def release(self):
        self._running = False
        self._opened = False
        self._close_socket()

    # -- helpers ------------------------------------------------------

    def _letterbox(self, img):
        h, w = img.shape[:2]
        scale = min(self.out_w / w, self.out_h / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
        if (nw, nh) == (self.out_w, self.out_h):
            return resized
        canvas = np.zeros((self.out_h, self.out_w, 3), np.uint8)
        x, y = (self.out_w - nw) // 2, (self.out_h - nh) // 2
        canvas[y:y + nh, x:x + nw] = resized
        return canvas

    def _close_socket(self):
        s, self.sock = self.sock, None
        if s is not None:
            try:
                s.close()
            except OSError:
                pass

    def _recv(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(min(n - len(buf), 1 << 20))
            if not chunk:
                raise VncError('Connection closed by VNC server')
            buf += chunk
        return bytes(buf)

    def _send(self, data):
        self.sock.sendall(data)

    def _request_update(self, incremental, x=0, y=0, w=None, h=None):
        w = self.width if w is None else w
        h = self.height if h is None else h
        self._send(struct.pack('>BBHHHH', 3, 1 if incremental else 0, x, y, w, h))

    # -- handshake ----------------------------------------------------

    def _connect(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        banner = self._recv(12)
        if not banner.startswith(b'RFB '):
            raise VncError(f'Not a VNC server (got {banner!r})')
        major, minor = int(banner[4:7]), int(banner[8:11])
        if major != 3:
            minor = 8
        minor = 8 if minor >= 8 else 7 if minor == 7 else 3
        self._send(b'RFB 003.%03d\n' % minor)

        if minor == 3:
            (sec,) = struct.unpack('>I', self._recv(4))
            if sec == 0:
                raise VncError(self._read_reason())
        else:
            (count,) = struct.unpack('>B', self._recv(1))
            if count == 0:
                raise VncError(self._read_reason())
            offered = list(self._recv(count))
            if self.password and 2 in offered:
                sec = 2
            elif 1 in offered:
                sec = 1
            elif 2 in offered:
                sec = 2
            else:
                raise VncError(
                    f'No supported security type offered {offered}. Set the VNC server '
                    'to use "VNC password" (or no) authentication.')
            self._send(struct.pack('>B', sec))

        if sec == 2:
            if not self.password:
                raise VncError('VNC server requires a password')
            self._send(vnc_auth_response(self.password, self._recv(16)))
        elif sec != 1:
            raise VncError(f'Unsupported security type {sec}')

        if sec == 2 or minor == 8:
            (result,) = struct.unpack('>I', self._recv(4))
            if result != 0:
                reason = self._read_reason() if minor == 8 else ''
                raise VncError('VNC authentication failed' + (f': {reason}' if reason else ''))

        self._send(b'\x01')  # ClientInit, shared = true
        w, h = struct.unpack('>HH', self._recv(4))
        self._recv(16)       # server pixel format; we set our own below
        (name_len,) = struct.unpack('>I', self._recv(4))
        self.desktop_name = self._recv(name_len).decode('utf-8', 'replace')
        self._resize(w, h)

        # 32 bpp, depth 24, little endian, true colour, R<<16 G<<8 B -> bytes B,G,R,X
        self._send(struct.pack('>BxxxBBBBHHHBBBxxx', 0, 32, 24, 0, 1,
                               255, 255, 255, 16, 8, 0))
        encodings = [ENC_ZRLE, ENC_COPYRECT, ENC_RAW, ENC_DESKTOPSIZE]
        self._send(struct.pack('>BxH', 2, len(encodings)) +
                   b''.join(struct.pack('>i', e) for e in encodings))

        # Receive the first full screen before reporting success.
        self._request_update(False)
        deadline = time.time() + max(self.connect_timeout, 20)
        while not self._handle_message():
            if time.time() > deadline:
                raise VncError('Timed out waiting for the first screen update')
        self.sock.settimeout(self.MSG_TIMEOUT)

    def _read_reason(self):
        try:
            (n,) = struct.unpack('>I', self._recv(4))
            return self._recv(n).decode('utf-8', 'replace')
        except Exception:
            return 'connection refused by server'

    def _resize(self, w, h):
        with self._lock:
            self.width, self.height = w, h
            self.fb = np.zeros((h, w, 4), np.uint8)
            self._dirty = True

    # -- main loop ----------------------------------------------------

    def _loop(self):
        last_request = time.time()
        pending = False          # incremental request outstanding?
        silent_since = time.time()
        keepalive_sent = False
        try:
            while self._running:
                now = time.time()
                if not pending and now - last_request >= self.min_interval:
                    self._request_update(True)
                    last_request, pending = now, True

                wait = 0.05 if not pending else 0.5
                r, _, _ = select.select([self.sock], [], [], wait)
                if r:
                    got_update = self._handle_message()
                    silent_since = time.time()
                    keepalive_sent = False
                    if got_update:
                        pending = False
                    continue

                if pending and time.time() - silent_since > self.IDLE_TIMEOUT:
                    # A still screen sends nothing; ask for one pixel to prove
                    # the link is alive. A second silent period = dead link.
                    if keepalive_sent:
                        raise VncError('VNC server stopped responding')
                    self._request_update(False, 0, 0, 1, 1)
                    keepalive_sent = True
                    silent_since = time.time()
        except Exception as e:
            if self._running:
                self.error = str(e)
                print(f'VNC connection to {self.host}:{self.port} lost: {e}')
        finally:
            self._opened = False
            self._running = False
            self._close_socket()

    def _handle_message(self):
        """Read one server message. Returns True if it was a framebuffer update."""
        (mtype,) = struct.unpack('>B', self._recv(1))
        if mtype == 0:
            self._recv(1)
            (nrects,) = struct.unpack('>H', self._recv(2))
            for _ in range(nrects):
                x, y, w, h, enc = struct.unpack('>HHHHi', self._recv(12))
                self._handle_rect(x, y, w, h, enc)
            with self._lock:
                self._dirty = True
            return True
        if mtype == 1:      # SetColourMapEntries (not used in true colour)
            self._recv(1)
            _, n = struct.unpack('>HH', self._recv(4))
            self._recv(6 * n)
        elif mtype == 2:    # Bell
            pass
        elif mtype == 3:    # ServerCutText
            self._recv(3)
            (n,) = struct.unpack('>I', self._recv(4))
            self._recv(n)
        else:
            raise VncError(f'Unknown server message type {mtype}')
        return False

    def _handle_rect(self, x, y, w, h, enc):
        if enc == ENC_DESKTOPSIZE:
            self._resize(w, h)
            self._request_update(False)
            return
        if w == 0 or h == 0:
            return
        if enc == ENC_RAW:
            data = np.frombuffer(self._recv(w * h * 4), np.uint8).reshape(h, w, 4)
            with self._lock:
                self.fb[y:y + h, x:x + w] = data
        elif enc == ENC_COPYRECT:
            sx, sy = struct.unpack('>HH', self._recv(4))
            with self._lock:
                self.fb[y:y + h, x:x + w] = self.fb[sy:sy + h, sx:sx + w].copy()
        elif enc == ENC_ZRLE:
            (n,) = struct.unpack('>I', self._recv(4))
            data = self._zlib.decompress(self._recv(n))
            self._decode_zrle(data, x, y, w, h)
        else:
            raise VncError(f'Server sent unrequested encoding {enc}')

    # -- ZRLE ---------------------------------------------------------

    def _decode_zrle(self, data, rx, ry, rw, rh):
        # CPIXEL is 3 bytes (B, G, R) for our 32 bpp / depth 24 pixel format.
        mv = memoryview(data)
        pos = 0
        out = np.empty((rh, rw, 3), np.uint8)
        for ty in range(0, rh, 64):
            th = min(64, rh - ty)
            for tx in range(0, rw, 64):
                tw = min(64, rw - tx)
                sub = data[pos]
                pos += 1
                tile = out[ty:ty + th, tx:tx + tw]
                npx = tw * th
                if sub == 0:                       # raw
                    tile[:] = np.frombuffer(mv[pos:pos + npx * 3], np.uint8).reshape(th, tw, 3)
                    pos += npx * 3
                elif sub == 1:                     # solid
                    tile[:] = np.frombuffer(mv[pos:pos + 3], np.uint8)
                    pos += 3
                elif 2 <= sub <= 16:               # packed palette
                    pal = np.frombuffer(mv[pos:pos + sub * 3], np.uint8).reshape(sub, 3)
                    pos += sub * 3
                    bits = 1 if sub == 2 else 2 if sub <= 4 else 4
                    row_bytes = (tw * bits + 7) // 8
                    packed = np.frombuffer(mv[pos:pos + row_bytes * th], np.uint8).reshape(th, row_bytes)
                    pos += row_bytes * th
                    unpacked = np.unpackbits(packed, axis=1)[:, :tw * bits]
                    if bits > 1:
                        unpacked = unpacked.reshape(th, tw, bits)
                        weights = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint8)
                        idx = (unpacked * weights).sum(axis=2)
                    else:
                        idx = unpacked
                    tile[:] = pal[np.minimum(idx, sub - 1)]
                elif sub == 128:                   # plain RLE
                    flat = tile.reshape(-1, 3) if tile.flags['C_CONTIGUOUS'] else None
                    buf = flat if flat is not None else np.empty((npx, 3), np.uint8)
                    i = 0
                    while i < npx:
                        px = data[pos:pos + 3]
                        pos += 3
                        run = 1
                        while True:
                            b = data[pos]
                            pos += 1
                            run += b
                            if b != 255:
                                break
                        buf[i:i + run] = np.frombuffer(px, np.uint8)
                        i += run
                    if flat is None:
                        tile[:] = buf.reshape(th, tw, 3)
                elif sub >= 130:                   # palette RLE
                    n = sub - 128
                    pal = np.frombuffer(mv[pos:pos + n * 3], np.uint8).reshape(n, 3)
                    pos += n * 3
                    idx = np.empty(npx, np.uint8)
                    i = 0
                    while i < npx:
                        b = data[pos]
                        pos += 1
                        if b & 0x80:
                            run = 1
                            while True:
                                r = data[pos]
                                pos += 1
                                run += r
                                if r != 255:
                                    break
                            idx[i:i + run] = b & 0x7F
                            i += run
                        else:
                            idx[i] = b
                            i += 1
                    tile[:] = pal[idx].reshape(th, tw, 3)
                else:
                    raise VncError(f'Invalid ZRLE sub-encoding {sub}')
        with self._lock:
            self.fb[ry:ry + rh, rx:rx + rw, :3] = out
