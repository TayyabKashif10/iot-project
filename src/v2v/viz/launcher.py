"""A small window to choose a demo and start it in SUMO: ``v2v menu`` or start.bat."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[3]

SCENARIOS = {
    "Blind intersection: a building hides the other car": "intersection",
    "Sudden braking: the first car in a line brakes hard": "braking",
    "Traffic grid: nine junctions with random traffic": "traffic",
}
ARMS = {
    "V2V: own sensors and messages": "v2v",
    "Own sensors only": "local",
    "Perfect information": "oracle",
    "No collision avoidance": "none",
}
NETWORK = {
    "Delay": ("radio.delay", {"20 ms (normal)": None, "0.5 s": 0.5, "1 s": 1.0, "2.5 s": 2.5}),
    "Packet loss": ("radio.loss", {"None (normal)": None, "50%": 0.5, "80%": 0.8, "95%": 0.95, "100% (radio dead)": 1.0}),
    "Messages per second": ("beacon.rate_hz", {"10 (normal)": None, "5": 5, "2": 2, "1": 1}),
}
SPEEDS = {"Slow": 150, "Normal": 75, "Fast": 25}


def command(action: str, scenario: str, arm: str = "v2v", settings: dict | None = None, delay: int = 75,
            packets: bool = False) -> list[str]:
    """Arguments for the v2v command line. Network settings only matter if a V2V car is shown."""
    args = [action, scenario]
    if action == "demo":
        args += ["--arm", arm, "--delay", str(delay)] + (["--packets"] if packets else [])
    if action == "compare" or arm == "v2v":
        for key, value in (settings or {}).items():
            if value is not None:
                args += ["--set", f"{key}={value}"]
    if action == "compare" and len(args) > 2:              # do not overwrite the video made with normal settings
        args += ["--out", f"results/videos/{scenario}_custom.mp4"]
    return args


class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("V2V collision avoidance")
        self.minsize(620, 600)
        self.process: subprocess.Popen | None = None
        self.stopped = False
        self.lines: queue.Queue = queue.Queue()
        self.scenario = tk.StringVar(value="intersection")
        self.arm = tk.StringVar(value="v2v")
        self.speed = tk.StringVar(value="Normal")
        self.packets = tk.BooleanVar()
        self.status = tk.StringVar(value="Choose a situation and press Start.")
        self.network = {name: tk.StringVar(value=next(iter(options))) for name, (_, options) in NETWORK.items()}
        self._build()
        self.arm.trace_add("write", lambda *_: self._refresh())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self._refresh()
        self._poll()

    def _build(self):
        main = ttk.Frame(self, padding=14)
        main.pack(fill="both", expand=True)
        for title, options, var in (("1. Situation", SCENARIOS, self.scenario), ("2. What the cars know", ARMS, self.arm)):
            box = ttk.LabelFrame(main, text=title, padding=8)
            box.pack(fill="x", pady=(0, 10))
            for text, value in options.items():
                ttk.Radiobutton(box, text=text, value=value, variable=var).pack(anchor="w", pady=1)
        box = ttk.LabelFrame(main, text="3. Network (V2V only)", padding=8)
        box.pack(fill="x", pady=(0, 10))
        self.boxes = []
        for i, (name, (_, options)) in enumerate(NETWORK.items()):
            ttk.Label(box, text=name).grid(row=0, column=i, sticky="w", padx=(0, 12))
            c = ttk.Combobox(box, textvariable=self.network[name], values=list(options), state="readonly", width=19)
            c.grid(row=1, column=i, sticky="w", padx=(0, 12))
            self.boxes.append(c)
        row = ttk.Frame(main)
        row.pack(fill="x", pady=(0, 10))
        ttk.Label(row, text="Playback").pack(side="left")
        ttk.Combobox(row, textvariable=self.speed, values=list(SPEEDS), state="readonly", width=9).pack(side="left", padx=(6, 18))
        self.packets_box = ttk.Checkbutton(row, text="List every packet below", variable=self.packets)
        self.packets_box.pack(side="left")
        row = ttk.Frame(main)
        row.pack(fill="x", pady=(0, 8))
        self.start = ttk.Button(row, text="Start in SUMO", command=lambda: self.launch("demo"))
        self.video = ttk.Button(row, text="Make video: sensors only vs. V2V", command=lambda: self.launch("compare"))
        self.stop = ttk.Button(row, text="Stop", command=self.halt)
        for b in (self.start, self.video, self.stop):
            b.pack(side="left", padx=(0, 8))
        ttk.Button(row, text="Open videos", command=self._videos).pack(side="right")
        ttk.Label(main, textvariable=self.status, font=("Segoe UI", 10, "bold"), wraplength=580).pack(anchor="w", pady=(0, 6))
        frame = ttk.Frame(main)
        frame.pack(fill="both", expand=True)
        self.output = tk.Text(frame, height=10, wrap="word", state="disabled", font=("Consolas", 9))
        bar = ttk.Scrollbar(frame, command=self.output.yview)
        self.output.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.output.pack(side="left", fill="both", expand=True)

    def _refresh(self):
        running = self.process is not None
        for b in (self.start, self.video):
            b.configure(state="disabled" if running else "normal")
        self.stop.configure(state="normal" if running else "disabled")
        v2v = self.arm.get() == "v2v"
        for c in self.boxes:
            c.configure(state="readonly" if v2v else "disabled")
        self.packets_box.configure(state="normal" if v2v else "disabled")

    def arguments(self, action: str) -> list[str]:
        # The video always shows V2V, but greyed-out network choices must not affect it.
        active = self.arm.get() == "v2v"
        settings = {key: options[self.network[name].get()] for name, (key, options) in NETWORK.items()} if active else {}
        return command(action, self.scenario.get(), self.arm.get(), settings, SPEEDS[self.speed.get()],
                       self.packets.get() and active)

    def launch(self, action: str):
        if self.process is not None:
            return
        args = self.arguments(action)
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.configure(state="disabled")
        self._write("> v2v " + " ".join(args) + "\n\n")
        exe = Path(sys.executable)
        exe = exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" else exe
        quiet = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        self.stopped = False
        self.process = subprocess.Popen([str(exe), "-u", "-m", "v2v.cli", *args], cwd=ROOT, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                        errors="replace", env=os.environ | {"PYTHONUTF8": "1"}, **quiet)
        self.status.set("SUMO is opening..." if action == "demo" else "Making the video, please wait...")
        threading.Thread(target=self._read, args=(self.process,), daemon=True).start()
        self._refresh()

    def _read(self, process):
        for line in process.stdout:
            self.lines.put(line)
        self.lines.put(process.wait())

    def _poll(self):
        for _ in range(300):
            try:
                item = self.lines.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, int):
                self.process = None
                if self.stopped:
                    self.status.set("Stopped.")
                elif item:
                    self.status.set("The run ended early. If you closed the SUMO window, that is normal; otherwise see below.")
                elif not self.status.get().startswith(("Result", "Video")):
                    self.status.set("Finished.")
                self._refresh()
            else:
                self._write(item)
                if item.startswith("["):
                    self.status.set("Running. The SUMO window shows the cars.")
                elif item.startswith("Result:"):
                    self.status.set(item.strip())
                elif item.startswith("wrote "):
                    self.status.set("Video ready: " + item[6:].strip())
        self.timer = self.after(50, self._poll)

    def _write(self, text: str):
        self.output.configure(state="normal")
        self.output.insert("end", text)
        self.output.see("end")
        self.output.configure(state="disabled")

    def halt(self):
        """Stop the run started here, including its SUMO window; nothing else."""
        if self.process is None:
            return
        self.stopped = True
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            import signal
            os.killpg(self.process.pid, signal.SIGTERM)

    def _videos(self):
        folder = ROOT / "results" / "videos"
        folder.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(folder)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])

    def _close(self):
        self.halt()
        self.after_cancel(self.timer)
        self.destroy()


def main():
    Launcher().mainloop()


if __name__ == "__main__":
    main()
