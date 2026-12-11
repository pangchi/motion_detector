# Motion Detector

A Python-based motion detection system that uses your webcam to detect movement, record video clips, and send alerts via Telegram. It includes a web interface for live monitoring and remote management of recordings.

---

## Features

- **Live video stream** with motion zone overlay and status indicators
- **Automatic recording** triggered by motion detection (with debounce to reduce false positives)
- **Telegram alerts** on motion detection, startup, and camera connect/disconnect events
- **Configurable motion zone** — draw a region of interest directly in the web UI
- **Storage management** — automatically deletes oldest recordings when disk usage exceeds a threshold
- **Camera watchdog** — detects disconnection and resumes automatically when the camera is reconnected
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

> **Camera note:** the app opens camera index `0` through V4L2, so a USB webcam is the simplest option. A Raspberry Pi ribbon camera on Bookworm uses libcamera and does not appear as a standard V4L2 device at index 0 without extra setup.

---

## Manual install (any platform)

### Requirements

- Python 3.8+
- A webcam accessible at device index `0`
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
width = 640
height = 480
fps = 20
rotation = 0        # 0, 90, 180, or 270

[motion]
recording_duration = 30     # seconds
threshold = 25              # binary threshold (1–255)
min_area = 500              # minimum contour area in pixels
zone_x = 0.0               # normalised 0.0–1.0
zone_y = 0.0
zone_w = 1.0
zone_h = 1.0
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
| Telegram settings | `/telegram` | Update bot token, chat ID, test alerts |

---

## API Reference

All API endpoints return JSON unless otherwise noted.

### Status & Settings

| Method | Endpoint | Description |
|---|---|---|
| GET | `/status` | Camera state, recording status, storage usage, alert toggle |
| GET | `/settings` | Current motion detection settings |
| GET | `/network_info` | Hostname and local IP |
| POST | `/update_settings` | Update `threshold`, `min_area`, `recording_duration` |
| POST | `/set_rotation` | Set camera rotation (`0`, `90`, `180`, `270`) |
| POST | `/save_zone` | Set motion zone (`x`, `y`, `w`, `h` as normalised floats) |
| POST | `/toggle_alerts` | Enable or disable Telegram alerts |
| POST | `/update_telegram` | Update `bot_token` and/or `chat_id` |
| POST | `/test_telegram` | Send a test Telegram message |

### Live Feed

| Method | Endpoint | Description |
|---|---|---|
| GET | `/video_feed` | MJPEG stream |
| GET | `/snapshot` | Single JPEG frame |

### Recordings

| Method | Endpoint | Description |
|---|---|---|
| GET | `/recordings` | Full list, newest first, with index |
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
├── hostname_manager.py     # Optional: MAC-based hostname for Raspberry Pi
├── install.sh              # Raspberry Pi installer (systemd service)
├── config.ini.example      # Template to copy from
├── config.ini              # Your local config (git-ignored)
├── recordings/             # Auto-created; stores .mp4 files (git-ignored)
├── remote_download/
│   └── remote_download.pyw # Desktop client for downloading recordings
├── templates/
│   ├── index.html
│   └── telegram.html
├── README.md
└── CHANGELOG.md
```

---

## Notes

- Recordings are saved as `.mp4` files using the `mp4v` codec. Some browsers may require re-encoding for direct playback; the byte-range streaming endpoint is provided to improve compatibility with remote players.
- The background subtractor learning rate is frozen during recording and for 3 seconds afterwards to prevent the end of a recording from immediately triggering another.
- Motion must be detected in at least 3 consecutive frames before a recording is triggered, reducing false positives from noise or lighting changes.
- All settings changes made via the API or web UI are persisted back to `config.ini` immediately.
