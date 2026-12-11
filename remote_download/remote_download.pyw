#!/usr/bin/env python3
"""
Remote Recordings Client for motion_detector (https://github.com/pangchi/motion_detector)

A small Tkinter GUI that:
  - Lets you type in the remote system's IP (and optionally port)
  - Connects and probes ports 5000-5100 if no port is given, since the
    server picks "the first available port in the range 5000-5100"
  - Lists all recordings via GET /api/recordings (paginated under the hood,
    auto-walked here so you get the full list in one go)
  - Lets you select one (or more) recordings and download them with one
    button, via GET /download/<filename>

No extra dependencies beyond the Python standard library + requests.
    pip install requests
"""

import json
import os
import threading
import queue
import time
from datetime import datetime

import requests

import tkinter as tk
from tkinter import ttk, filedialog, messagebox


DEFAULT_PORT_RANGE = range(5000, 5101)
REQUEST_TIMEOUT = 4  # seconds, used for port probing
DOWNLOAD_TIMEOUT = 30  # seconds, connect timeout for downloads (read is unbounded via stream)


class RecordingsClient:
    """Thin wrapper around the motion_detector REST API."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _get(self, path, **kwargs):
        url = f"{self.base_url}{path}"
        resp = requests.get(url, timeout=kwargs.pop("timeout", 10), **kwargs)
        resp.raise_for_status()
        return resp

    def status(self):
        return self._get("/status").json()

    def list_recordings(self, per_page=100, progress_cb=None):
        """Walk /api/recordings?page=N&per_page=M until exhausted.
        Returns a list of recording dicts (server-defined fields, typically
        including filename/size/timestamp - we don't assume the exact shape
        beyond needing a filename-like key).
        """
        all_items = []
        page = 1
        while True:
            resp = self._get(
                "/api/recordings", params={"page": page, "per_page": per_page}
            ).json()

            # Server response shape isn't fully pinned down by the README,
            # so handle the common possibilities defensively.
            if isinstance(resp, list):
                items = resp
                has_more = len(items) == per_page
            elif isinstance(resp, dict):
                items = (
                    resp.get("recordings")
                    or resp.get("items")
                    or resp.get("data")
                    or []
                )
                total_pages = resp.get("total_pages") or resp.get("pages")
                has_more = (
                    (total_pages is not None and page < total_pages)
                    if total_pages is not None
                    else len(items) == per_page
                )
            else:
                items = []
                has_more = False

            all_items.extend(items)
            if progress_cb:
                progress_cb(len(all_items))

            if not items or not has_more:
                break
            page += 1

        return all_items

    def download(self, filename, dest_path, progress_cb=None, cancel_event=None):
        """Stream-download a recording to dest_path. progress_cb(bytes_done, total_bytes)."""
        url = f"{self.base_url}/download/{filename}"
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            tmp_path = dest_path + ".part"
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("download cancelled")
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if progress_cb:
                            progress_cb(done, total)
            os.replace(tmp_path, dest_path)
        return dest_path


def probe_for_server(ip, ports=DEFAULT_PORT_RANGE, stop_check=None):
    """Try /status on each candidate port, return the first base_url that responds."""
    for port in ports:
        if stop_check and stop_check():
            return None
        base = f"http://{ip}:{port}"
        try:
            r = requests.get(f"{base}/status", timeout=REQUEST_TIMEOUT)
            if r.ok:
                return base
        except requests.RequestException:
            continue
    return None


def human_size(n):
    if not n:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def guess_timestamp(item):
    for key in ("timestamp", "created", "created_at", "date", "mtime"):
        if key in item:
            return str(item[key])
    return ""


def guess_size(item):
    for key in ("size", "filesize", "size_bytes", "bytes"):
        if key in item:
            try:
                return int(item[key])
            except (TypeError, ValueError):
                pass
    return None


def guess_filename(item):
    for key in ("filename", "name", "file"):
        if key in item:
            return item[key]
    return None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Motion Detector - Remote Recordings")
        self.geometry("780x520")
        self.minsize(620, 420)

        self.client = None
        self.recordings = []  # list of raw dicts from server
        self.ui_queue = queue.Queue()
        self.cancel_event = threading.Event()

        self._build_widgets()
        self._poll_queue()

    # ---------- UI construction ----------

    def _build_widgets(self):
        pad = {"padx": 6, "pady": 4}

        top = ttk.Frame(self)
        top.pack(fill="x", **pad)

        ttk.Label(top, text="Remote IP:").pack(side="left")
        self.ip_var = tk.StringVar(value="192.168.1.")
        ttk.Entry(top, textvariable=self.ip_var, width=18).pack(side="left", padx=(4, 10))

        ttk.Label(top, text="Port (optional):").pack(side="left")
        self.port_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.port_var, width=8).pack(side="left", padx=(4, 10))

        self.connect_btn = ttk.Button(top, text="Connect", command=self.on_connect)
        self.connect_btn.pack(side="left", padx=(0, 10))

        self.status_var = tk.StringVar(value="Not connected.")
        ttk.Label(top, textvariable=self.status_var, foreground="#555").pack(
            side="left", fill="x", expand=True
        )

        # Recordings table
        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, **pad)

        columns = ("filename", "timestamp", "size")
        self.tree = ttk.Treeview(
            mid, columns=columns, show="headings", selectmode="extended"
        )
        self.tree.heading("filename", text="Filename")
        self.tree.heading("timestamp", text="Timestamp")
        self.tree.heading("size", text="Size")
        self.tree.column("filename", width=380)
        self.tree.column("timestamp", width=200)
        self.tree.column("size", width=100, anchor="e")
        self.tree.pack(side="left", fill="both", expand=True)

        scroll = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        scroll.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scroll.set)

        # Bottom controls
        bottom = ttk.Frame(self)
        bottom.pack(fill="x", **pad)

        self.refresh_btn = ttk.Button(
            bottom, text="Refresh List", command=self.on_refresh, state="disabled"
        )
        self.refresh_btn.pack(side="left")

        self.download_btn = ttk.Button(
            bottom, text="Download Selected", command=self.on_download, state="disabled"
        )
        self.download_btn.pack(side="left", padx=(8, 0))

        self.dest_var = tk.StringVar(value=os.path.expanduser("~/Downloads"))
        ttk.Label(bottom, text="Save to:").pack(side="left", padx=(16, 4))
        ttk.Entry(bottom, textvariable=self.dest_var, width=30).pack(side="left")
        ttk.Button(bottom, text="Browse...", command=self.on_browse_dest).pack(
            side="left", padx=(4, 0)
        )

        # Progress
        prog = ttk.Frame(self)
        prog.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(prog, mode="determinate")
        self.progress.pack(fill="x", side="left", expand=True)
        self.progress_label = ttk.Label(prog, text="")
        self.progress_label.pack(side="left", padx=(8, 0))

    # ---------- Connection ----------

    def on_connect(self):
        ip = self.ip_var.get().strip()
        if not ip:
            messagebox.showwarning("Missing IP", "Please enter the remote IP address.")
            return

        port_text = self.port_var.get().strip()
        self._set_busy(True, "Connecting...")

        def worker():
            try:
                if port_text:
                    base_url = f"http://{ip}:{port_text}"
                    r = requests.get(f"{base_url}/status", timeout=REQUEST_TIMEOUT)
                    r.raise_for_status()
                else:
                    base_url = probe_for_server(ip)
                    if base_url is None:
                        self.ui_queue.put(
                            ("connect_failed", "No server found on ports 5000-5100.")
                        )
                        return

                client = RecordingsClient(base_url)
                status = client.status()
                self.ui_queue.put(("connected", (client, base_url, status)))
            except requests.RequestException as e:
                self.ui_queue.put(("connect_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def on_browse_dest(self):
        chosen = filedialog.askdirectory(initialdir=self.dest_var.get() or os.getcwd())
        if chosen:
            self.dest_var.set(chosen)

    # ---------- Listing ----------

    def on_refresh(self):
        if not self.client:
            return
        self._set_busy(True, "Loading recordings...")
        self.tree.delete(*self.tree.get_children())
        self.recordings = []

        def progress_cb(count):
            self.ui_queue.put(("list_progress", count))

        def worker():
            try:
                items = self.client.list_recordings(progress_cb=progress_cb)
                self.ui_queue.put(("list_done", items))
            except requests.RequestException as e:
                self.ui_queue.put(("list_failed", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    # ---------- Downloading ----------

    def on_download(self):
        if not self.client:
            return
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("Nothing selected", "Select one or more recordings first.")
            return

        dest_dir = self.dest_var.get().strip()
        if not dest_dir:
            messagebox.showwarning("No destination", "Choose a folder to save to.")
            return
        os.makedirs(dest_dir, exist_ok=True)

        filenames = [self.tree.item(i, "values")[0] for i in selected]
        self.cancel_event.clear()
        self._set_busy(True, f"Downloading 0/{len(filenames)}...")

        def worker():
            done_count = 0
            errors = []
            for fname in filenames:
                dest_path = os.path.join(dest_dir, fname)

                def progress_cb(done, total, fname=fname):
                    self.ui_queue.put(("download_progress", (fname, done, total)))

                try:
                    self.client.download(
                        fname, dest_path, progress_cb=progress_cb,
                        cancel_event=self.cancel_event,
                    )
                    done_count += 1
                    self.ui_queue.put(("download_one_done", (fname, done_count, len(filenames))))
                except InterruptedError:
                    self.ui_queue.put(("download_cancelled", None))
                    return
                except (requests.RequestException, OSError) as e:
                    errors.append((fname, str(e)))

            self.ui_queue.put(("download_all_done", (done_count, len(filenames), errors)))

        threading.Thread(target=worker, daemon=True).start()

    # ---------- Queue / UI thread pump ----------

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                self._handle_event(kind, payload)
        except queue.Empty:
            pass
        self.after(80, self._poll_queue)

    def _handle_event(self, kind, payload):
        if kind == "connected":
            client, base_url, status = payload
            self.client = client
            self._set_busy(False)
            self.status_var.set(f"Connected: {base_url}")
            self.refresh_btn.config(state="normal")
            self.on_refresh()

        elif kind == "connect_failed":
            self._set_busy(False)
            self.status_var.set("Connection failed.")
            messagebox.showerror("Connection failed", payload)

        elif kind == "list_progress":
            self.progress_label.config(text=f"Loaded {payload} recordings...")

        elif kind == "list_done":
            self.recordings = payload
            self._populate_tree(payload)
            self._set_busy(False)
            self.status_var.set(f"{self.status_var.get().split(' | ')[0]} | {len(payload)} recordings")
            self.download_btn.config(state="normal" if payload else "disabled")

        elif kind == "list_failed":
            self._set_busy(False)
            messagebox.showerror("Failed to list recordings", payload)

        elif kind == "download_progress":
            fname, done, total = payload
            if total:
                pct = int(done / total * 100)
                self.progress["value"] = pct
                self.progress_label.config(
                    text=f"{fname}: {human_size(done)}/{human_size(total)} ({pct}%)"
                )
            else:
                self.progress_label.config(text=f"{fname}: {human_size(done)}")

        elif kind == "download_one_done":
            fname, n, total = payload
            self.progress_label.config(text=f"Saved {fname} ({n}/{total})")

        elif kind == "download_all_done":
            done_count, total, errors = payload
            self._set_busy(False)
            self.progress["value"] = 0
            if errors:
                msg = "\n".join(f"{f}: {e}" for f, e in errors)
                messagebox.showwarning(
                    "Some downloads failed",
                    f"{done_count}/{total} succeeded.\n\nFailures:\n{msg}",
                )
            else:
                messagebox.showinfo("Done", f"Downloaded {done_count}/{total} recording(s).")
            self.progress_label.config(text="")

        elif kind == "download_cancelled":
            self._set_busy(False)
            self.progress_label.config(text="Cancelled.")

    def _populate_tree(self, items):
        self.tree.delete(*self.tree.get_children())
        for item in items:
            fname = guess_filename(item)
            if not fname:
                continue
            ts = guess_timestamp(item)
            size_bytes = guess_size(item)
            size_str = human_size(size_bytes) if size_bytes is not None else ""
            self.tree.insert("", "end", values=(fname, ts, size_str))

    def _set_busy(self, busy, status_text=None):
        state = "disabled" if busy else "normal"
        self.connect_btn.config(state=state)
        if self.client:
            self.refresh_btn.config(state=state)
            self.download_btn.config(state=state if self.recordings else "disabled")
        if status_text:
            self.progress_label.config(text=status_text)
        if not busy:
            self.progress_label.config(text="")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
