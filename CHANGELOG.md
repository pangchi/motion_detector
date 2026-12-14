# Changelog

All notable changes to this project are recorded here.

## [Unreleased] - 2026-12-14 (2)

### Added
- Second video source: record two sources at once (USB + VNC, two USB
  cameras, or two VNC screens). Source 2 is configured in `[camera2]` /
  `[vnc2]` and switched on from the Source 2 tab on the Video Source page.
- Recording mode (`[motion] recording_mode`): `async` — each source records
  on its own motion; `sync` — motion on either source records both together
  as a pair of files with the same timestamp.
- Each source has its own motion zone, rotation, reconnect watchdog and live
  view; Source 1 / Source 2 tabs on the dashboard, recording mode selector in
  Detection Settings and on the Video Source page.
- `?src=1|2` on `/video_feed` and `/snapshot`; optional `src` on `/save_zone`
  and `/set_rotation`; `sources`, `dual` and `recording_mode` in `/status`;
  `recording_mode` in `/settings` and `/update_settings`; `source` on each
  entry from `/recordings`.
- With two sources, clips are named `..._src1.mp4` / `..._src2.mp4`. With one
  source, names are unchanged.
- Two sources can't be set to the same USB device.

### Changed
- `app.py` restructured: each source is a `SourceChannel`; `MotionDetector`
  holds shared settings, Telegram, storage and the recording coordinator.
  Existing single-source configs work unchanged.
- The live view now shows the motion loop's latest result instead of running
  detection again for every viewer, so open browser tabs no longer feed the
  background model (less CPU, steadier detection).
- `/api/source` GET now returns `{sources: [...], recording_mode, devices}`.
- Rotation can't be changed while that source is recording.

### Fixed
- VNC screens that update in bursts (e.g. x11vnc) could show motion without
  ever starting a recording, because the 3-consecutive-frames check kept
  resetting. Screen sources now need 3 motion frames among the last 6.

## 2026-12-14

### Added
- VNC screen as a video source: watch a remote desktop and record when it
  changes. Built-in view-only, shared VNC client (`vnc_source.py`, RFB
  3.3/3.7/3.8, ZRLE/CopyRect/Raw, VNC password or no auth, follows remote
  resolution changes) with no new dependencies.
- USB camera selection: `[camera] device` takes an index or a path such as
  `/dev/video2` or a `/dev/v4l/by-id/...` name (was always index 0).
- **Video Source** page (`/source`) to switch between USB and VNC, with a list
  of detected video devices; `GET/POST /api/source`.
- Dashboard shows the active source and whether it is connected.
- `[camera] source`, `[camera] device` and a `[vnc]` section in
  `config.ini.example`.

### Changed
- Telegram startup / lost / reconnected messages name the source.
- Motion filtering on VNC sources dilates changes instead of removing small
  ones, so text changes are detected; USB camera filtering is unchanged.
- USB frames are scaled to the configured size if the camera ignores it
  (previously such frames were silently dropped from recordings).
- Camera reads, opens and releases are now serialised by a lock, and only one
  reconnect watchdog runs at a time.
- `config.ini` is read without `%` interpolation, so values may contain `%`.

## 2026-12-11 (2)

### Changed
- `config.ini` is no longer tracked in git and is now git-ignored. Copy it from
  `config.ini.example`, or let `install.sh` create it.

## 2026-12-11

### Added
- `install.sh`: one-command Raspberry Pi installer. Installs dependencies from
  Raspberry Pi OS packages, adds the user to the `video` group, creates
  `config.ini` (optionally with Telegram details), and installs a
  `motion-detector` systemd service that starts at boot and restarts on failure.
  Options: `--token`, `--chat-id`, `--no-prompt`, `--user`, `--with-hostname`,
  `--uninstall`.
- `--with-hostname` installs `hostname-manager.service` to run
  `hostname_manager.py` at boot.
- `config.ini.example`, a template for `config.ini` (the README and app referred
  to a `config_template.ini` that was never committed).
- `.gitignore` for `recordings/` and Python caches.
- This changelog.

### Changed
- The missing-config error in `app.py` now says how to create one.
- README: Raspberry Pi install section, remote recordings client, hostname
  manager, and an updated project structure.

### Fixed
- Renamed `remote_download/remote_download,pyw` to `remote_download.pyw`
  (a comma had replaced the dot, so Windows didn't treat it as a Python script).

## 2026 - earlier

- Added the remote recordings download client.
- Motion detection with Telegram alerts, web UI, motion zone, camera watchdog,
  storage management, and the recordings REST API.
