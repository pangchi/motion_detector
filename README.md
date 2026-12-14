# Motion Detector

A Python-based motion detection system that watches a USB webcam **or a remote screen over VNC** to detect movement, record video clips, and send alerts via Telegram. It includes a web interface for live monitoring and remote management of recordings.

---

## Features

- **Live video stream** with motion zone overlay and status indicators
- **Two kinds of source** — a USB camera (any index or `/dev/video*` path) or a VNC screen session, switchable from the web UI at `/source`
- **Two sources at once** — e.g. a camera and a screen, or two cameras, recorded **asynchronously** (each on its own motion) or **synchronously** (motion on either records both)
- **Automatic recording** triggered by motion detection (with debounce to reduce false positives)
- **Telegram alerts** on motion detection, startup, and camera connect/disconnect events
- **Configurable motion zone** — draw a region of interest directly in the web UI
- **Storage management** — automatically deletes oldest recordings when disk usage exceeds a threshold
- **Source watchdog** — detects a lost camera or dropped VNC connection and resumes automatically when it comes back
- **REST API** for remote access to recordings, with pagination, byte-range streaming, and neighbour navigation
- **Cross-platform** — supports Windows (DirectShow), macOS (AVFoundation), and Linux (V4L2)

---

## Quick install on a Raspberry Pi

On Raspberry Pi OS (Bookworm or later) with a USB webcam plugged in:

```bash
git clone https://github.com/pangchi/motion_detector.git
cd motion_detector
sudo ./install.sh
```

The installer:

- installs Python, OpenCV, Flask, NumPy and Requests from the Raspberry Pi OS packages (no slow `pip` build, no "externally managed environment" error)
- adds your user to the `video` group so it can use the camera
- creates `config.ini` from `config.ini.example` and asks for your Telegram bot token and chat ID (press Enter to skip; you can set them later at `/telegram`)
- installs and starts a `motion-detector` systemd service that runs as your user, starts at boot and restarts if it crashes
- prints the web UI address when it's done

It is safe to run again (for example after `git pull`): an existing `config.ini` is never overwritten.

| Option | What it does |
|---|---|
| `--token TOKEN --chat-id ID` | Set Telegram details without prompting |
| `-y`, `--no-prompt` | Don't prompt; leave Telegram unset |
| `--user NAME` | Run the service as a different user |
| `--with-hostname` | Also install `hostname-manager.service`, which sets the hostname to `motiondetector-XXXX` from the last 4 digits of the wlan0 MAC (the Pi reboots once if the name changes) |
| `--uninstall` | Stop and remove the services; code, `config.ini` and recordings are kept |

Useful commands afterwards:

```bash
systemctl status motion-detector       # is it running?
journalctl -u motion-detector -f       # live logs (shows the port it picked)
sudo systemctl restart motion-detector # after editing config.ini
```

> **Camera note:** by default the app opens camera index `0` through V4L2 (change it at `/source` or with `[camera] device`), so a USB webcam is the simplest option. A Raspberry Pi ribbon camera on Bookworm uses libcamera and does not appear as a standard V4L2 device at index 0 without extra setup.

---

## Manual install (any platform)

### Requirements

- Python 3.8+
- A webcam, or a VNC server to watch
- A Telegram bot token and chat ID (for alerts)

Install dependencies:

```bash
pip install opencv-python flask requests numpy
```

---

### Configuration

Copy `config.ini.example` to `config.ini` and fill in your values (`install.sh` does this for you on a Pi):

```ini
[telegram]
bot_token = YOUR_BOT_TOKEN
chat_id = YOUR_CHAT_ID
alerts_enabled = true

[storage]
recordings_path = recordings
max_usage_percent = 90

[camera]
source = usb        # usb or vnc
device = 0          # USB camera index or path, e.g. /dev/video2
width = 640
height = 480
fps = 20
rotation = 0        # 0, 90, 180, or 270

[vnc]
host = 192.168.1.50 # only used when source = vnc
port = 5900         # display :1 = 5901, and so on
password = secret
fps = 5             # screen updates per second

[motion]
recording_duration = 30     # seconds
threshold = 25              # binary threshold (1–255)
min_area = 500              # minimum contour area in pixels
zone_x = 0.0               # normalised 0.0–1.0
zone_y = 0.0
zone_w = 1.0
zone_h = 1.0
recording_mode = async      # two sources: async or sync

[camera2]                   # optional second source
enabled = false
source = usb                # usb or vnc ([vnc2] works like [vnc])
device = 1
rotation = 0
```

> **Note:** `config.ini` is required at startup. The application will raise a `FileNotFoundError` if it is missing. It is git-ignored because it holds your bot token and is rewritten whenever you change settings in the web UI.

---

### Usage

```bash
python app.py
```

The server will start on the first available port in the range `5000–5100`. A startup message with the host, IP address, and web interface URL will be sent to your Telegram chat.

Open the web interface in your browser:

```
http://<your-ip>:<port>
```

---

## Video sources

Open **🎥 Video Source** on the dashboard (`/source`) to choose where frames come from. Saving reconnects straight away and writes the choice to `config.ini`. If the new source can't be reached, the error is shown and the app keeps retrying every 5 seconds.

### USB camera

Pick a detected device from the list or type an index (`0`, `1`, …) or a path. On Linux, the `/dev/v4l/by-id/...` names are the best choice when more than one camera is plugged in, because they don't change after a reboot or re-plug. Frames are scaled to `[camera] width × height` if the camera ignores the requested size.

### VNC screen

Watches the desktop of any VNC server (a PC, another Pi, a panel PC on a machine) and records when something on screen changes.

- Enter the host, port (display `:0` = 5900, `:1` = 5901, …), password and updates per second.
- The connection is **view-only and shared**: no mouse or keyboard input is sent, and other people viewing the same server are not disconnected.
- The remote screen is scaled and letter-boxed to `[camera] width × height`, and resolution changes on the remote side are followed automatically.
- No extra packages are needed: the VNC client (`vnc_source.py`) uses only Python, NumPy and OpenCV. It speaks RFB 3.3/3.7/3.8 with ZRLE, CopyRect and Raw encodings.
- Authentication must be **VNC password** or none. TigerVNC, TightVNC, x11vnc, UltraVNC and wayvnc offer this. RealVNC Server (the default on Raspberry Pi OS) uses UNIX-password login by default: in its Options → Security set *Authentication* to *VNC password* and set one.
- Motion filtering is tuned for screens: thin changes such as text are grouped into blobs instead of being filtered out as camera noise. A ticking clock or other always-changing area will keep triggering, so draw the motion zone around the part you care about.
- The VNC password is stored in `config.ini` in plain text (like the Telegram token), and VNC itself only uses the first 8 characters. Run VNC over a trusted network or an SSH tunnel.

### Two sources

On the **Video Source** page, open the **Source 2** tab, tick *Use a second source*, choose USB or VNC and click **Save & Connect**. Each source has its own motion zone and rotation; detection settings (threshold, minimum area, duration) and the recording size and fps are shared.

On the dashboard, the **Source 1 / Source 2** tabs above the live view choose which feed you see; the motion zone and rotate buttons apply to that source.

**Recording mode** (on the Video Source page or in Detection Settings):

| Mode | What happens |
|---|---|
| `async` (default) | Each source records only when it sees motion. Both can record at the same time if both see motion. |
| `sync` | Motion on either source starts a recording on **both**, as two files with the same timestamp. New triggers are ignored until both have finished. |

With two sources, files are named `motion_<timestamp>_src1.mp4` and `motion_<timestamp>_src2.mp4`, so synchronous pairs sort together. With one source, names are unchanged (`motion_<timestamp>.mp4`). Two sources cannot use the same USB device.

On a Raspberry Pi, two sources roughly double the CPU used for detection and recording; keep the size at 640×480 and use a modest fps if it struggles.

---

## Remote recordings client

`remote_download/remote_download.pyw` is a small desktop app (Tkinter) for browsing and downloading recordings from another computer on the network.

```bash
pip install requests
python remote_download/remote_download.pyw   # on Windows, double-click it
```

Type the Pi's IP address and click **Connect**. Leave the port blank and it scans ports 5000–5100 to find the server. Select one or more recordings and download them to a folder of your choice. It uses the `/api/recordings` and `/download/<filename>` endpoints below.

---

## Hostname manager

`hostname_manager.py` sets a Raspberry Pi's hostname to `motiondetector-` plus the last 4 hex digits of the `wlan0` MAC address, so several Pis on one network are easy to tell apart. It reboots only if the name changed, and a guard file prevents reboot loops. Install it as a boot service with `sudo ./install.sh --with-hostname`, or run it once by hand with `sudo python3 hostname_manager.py`.

---

## Web Interface

| Page | URL | Description |
|---|---|---|
| Dashboard | `/` | Live feed, recording list, status |
| Video source | `/source` | Choose USB camera or VNC screen |
| Telegram settings | `/telegram` | Update bot token, chat ID, test alerts |

---

## API Reference

All API endpoints return JSON unless otherwise noted.

### Status & Settings

| Method | Endpoint | Description |
|---|---|---|
| GET | `/status` | Recording status, storage, alert toggle, `recording_mode`, and per-source state in `sources` (source 1 fields are also kept at the top level) |
| GET | `/api/source` | Settings (no passwords) and connection state of both sources, recording mode, detected video devices |
| POST | `/api/source` | Change a source: `src` (1/2, default 1), `enabled` (source 2), `source` (`usb`/`vnc`), `device`, `vnc_host`, `vnc_port`, `vnc_password`, `clear_vnc_password`, `vnc_fps`, optional `recording_mode` |
| GET | `/settings` | Current motion detection settings |
| GET | `/network_info` | Hostname and local IP |
| POST | `/update_settings` | Update `threshold`, `min_area`, `recording_duration`, `recording_mode` (`async`/`sync`) |
| POST | `/set_rotation` | Set rotation (`0`, `90`, `180`, `270`); optional `src` |
| POST | `/save_zone` | Set motion zone (`x`, `y`, `w`, `h` as normalised floats); optional `src` |
| POST | `/toggle_alerts` | Enable or disable Telegram alerts |
| POST | `/update_telegram` | Update `bot_token` and/or `chat_id` |
| POST | `/test_telegram` | Send a test Telegram message |

### Live Feed

| Method | Endpoint | Description |
|---|---|---|
| GET | `/video_feed?src=1` | MJPEG stream of source 1 or 2 (default 1) |
| GET | `/snapshot?src=1` | Single JPEG frame of source 1 or 2 |

### Recordings

| Method | Endpoint | Description |
|---|---|---|
| GET | `/recordings` | Full list, newest first, with index and `source` (1 or 2) |
| GET | `/recordings/<filename>` | Serve recording for in-browser playback |
| GET | `/download/<filename>` | Download recording as attachment |
| GET | `/api/recordings` | Paginated list (`?page=1&per_page=20`) |
| GET | `/api/recordings/latest` | Metadata for the most recent recording |
| GET | `/api/recordings/<filename>/info` | Metadata + prev/next neighbours for one recording |
| GET | `/api/recordings/<filename>/stream` | Byte-range streaming (supports seek/scrub) |

---

## Project Structure

```
.
├── app.py                  # Flask server + motion detection
├── sources.py              # USB camera / VNC source selection
├── vnc_source.py           # View-only VNC client (no extra dependencies)
├── hostname_manager.py     # Optional: MAC-based hostname for Raspberry Pi
├── install.sh              # Raspberry Pi installer (systemd service)
├── config.ini.example      # Template to copy from
├── config.ini              # Your local config (git-ignored)
├── recordings/             # Auto-created; stores .mp4 files (git-ignored)
├── remote_download/
│   └── remote_download.pyw # Desktop client for downloading recordings
├── templates/
│   ├── index.html
│   ├── source.html
│   └── telegram.html
├── README.md
└── CHANGELOG.md
```

---

## Notes

- Recordings are saved as `.mp4` files using the `mp4v` codec. Some browsers may require re-encoding for direct playback; the byte-range streaming endpoint is provided to improve compatibility with remote players.
- The background subtractor learning rate is frozen during recording and for 3 seconds afterwards to prevent the end of a recording from immediately triggering another.
- Motion must be detected in at least 3 consecutive frames before a recording is triggered, reducing false positives from noise or lighting changes. VNC screens update in bursts, so for them 3 motion frames among the last 6 are enough.
- All settings changes made via the API or web UI are persisted back to `config.ini` immediately.
