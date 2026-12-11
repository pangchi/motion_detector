# Changelog

All notable changes to this project are recorded here.

## [Unreleased] - 2026-12-11 (2)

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
