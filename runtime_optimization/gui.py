from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from datetime import datetime
import io
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from PIL import Image, ImageDraw, ImageOps, ImageTk
import yushi_art as art

APP_ROOT = Path(__file__).resolve().parent.parent
MODES = {"高精度融合版": "selected", "上一版 N": "baseline"}
DETECTION_MODES = {"分块补检（优先找小鸟）": "tiled", "普通整图（更快）": "normal"}
DEVICES = {"自动（优先 NVIDIA）": "auto", "NVIDIA GPU": "cuda", "CPU（较慢）": "cpu"}
IMAGE_TYPES = [("照片", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"), ("所有文件", "*.*")]

CARD_HEX = art.hex_color(art.CARD)
CARD_ALT_HEX = art.hex_color(art.CARD_ALT)
BG = CARD_HEX
INK = art.hex_color(art.INK)
MUTED = art.hex_color(art.INK_SOFT)
ACCENT = art.hex_color(art.JADE)
GOLD_HEX = art.hex_color(art.GOLD)
RED_HEX = art.hex_color(art.STAMP_RED)


def read_photo(path):
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def fit_image(image, width, height):
    width, height = max(1, int(width)), max(1, int(height))
    ratio = min(width / image.width, height / image.height)
    size = (max(1, min(width, round(image.width * ratio))),
            max(1, min(height, round(image.height * ratio))))
    return image.resize(size, Image.Resampling.LANCZOS)


def open_local(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(str(path))
    if os.name == "nt":
        os.startfile(str(path))
    else:
        import subprocess
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def _pick_ui_family(root) -> str:
    families = set(tkfont.families(root))
    for name in ("Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC",
                 "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"):
        if name in families:
            return name
    return tkfont.nametofont("TkDefaultFont", root).actual("family")


class InferenceWorker(threading.Thread):
    def __init__(self, package_root, commands, messages, cancel, logger,
                 engine_factory=None, saver=None):
        super().__init__(name="bird-recognition-worker", daemon=True)
        self.package_root = Path(package_root)
        self.commands, self.messages, self.cancel, self.logger = commands, messages, cancel, logger
        self.factory, self.saver = engine_factory, saver
        self.engine = None
        self.audio_recognizer = None
        self.engine_config = None
        self.stopping = threading.Event()

    def emit(self, kind, **values):
        self.messages.put({"type": kind, **values})

    def progress(self, message):
        self.emit("progress", text=str(message))

    def close_engine(self):
        if self.engine is not None:
            engine, self.engine = self.engine, None
            self.engine_config = None
            try:
                engine.close()
            except Exception:
                self.logger.exception("Model cleanup failed")

    def ensure_engine(self, mode, device):
        config = (mode, device)
        if self.engine is not None and self.engine_config == config:
            return
        self.close_engine()
        self.progress("正在准备识别模型，首次打开需要一些时间…")
        if self.factory is None:
            from engine import BirdRecognizer, save_result
            self.factory, self.saver = BirdRecognizer, save_result
        self.engine = self.factory(self.package_root, device=device, mode=mode, progress=self.progress)
        self.engine_config = config

    def request_stop(self):
        self.cancel.set()
        self.stopping.set()
        self.commands.put({"type": "stop"})

    def run_batch(self, command):
        jobs, output_root = command["jobs"], Path(command["output_root"])
        detection_mode = command.get("detection_mode", "normal")
        for index, job in enumerate(jobs):
            if self.cancel.is_set() or self.stopping.is_set():
                self.emit("cancelled", ids=[j["id"] for j in jobs[index:]])
                break
            self.emit("begin", id=job["id"], index=index + 1, total=len(jobs), source=job["path"])
            from desktop_review.bird_audio import AUDIO_SUFFIXES
            if Path(job["path"]).suffix.lower() in AUDIO_SUFFIXES:
                try:
                    from desktop_review.bird_audio import AudioRecognizer
                    from desktop_review.local_library import Archive, sha256
                    if self.audio_recognizer is None:
                        self.audio_recognizer = AudioRecognizer(self.package_root)
                    digest = sha256(job["path"])
                    public = self.audio_recognizer.recognize(job["path"], cancel=self.cancel, progress=self.progress)
                    if sha256(job["path"]) != digest:
                        raise ValueError("分析期间录音文件发生改变，请重新导入")
                    public['source_sha256'] = digest
                    public['created_utc'] = datetime.now().astimezone().isoformat()
                    folder = output_root / ('audio_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                    folder.mkdir(parents=True, exist_ok=False)
                    public['event_dir'] = str(folder)
                    public['result_json'] = str(folder/'result.json')
                    with Archive(self.package_root) as archive:
                        public['archive_id'] = archive.ingest(public)
                    (folder/'result.json').write_text(json.dumps(public,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
                    self.emit('success',id=job['id'],result=public,elapsed=public['total_seconds'],device_label='鸟声 CPU · 离线',device_warning='')
                except InterruptedError:
                    self.emit('cancelled',ids=[j['id'] for j in jobs[index:]])
                    break
                except Exception as exc:
                    self.logger.exception('Audio recognition failed: %s',job['path'])
                    self.emit('failure',id=job['id'],text='录音识别未完成：'+str(exc))
                continue
            try:
                image = read_photo(job["path"])
            except Exception as exc:
                self.logger.exception("Cannot read image: %s", job["path"])
                self.emit("failure", id=job["id"], text=f"照片无法读取：{exc}")
                continue
            try:
                output_root.mkdir(parents=True, exist_ok=True)
                self.ensure_engine(command["mode"], command["device"])
                self.progress(f"正在识别第 {index + 1} / {len(jobs)} 张照片…")
                started = time.perf_counter()
                result = self.engine.predict(image, detection_mode=detection_mode)
                self.progress("正在保存标框照片和每只鸟的裁切…")
                public = self.saver(image, result, Path(job["path"]), output_root)
                public = json.loads(json.dumps(public, ensure_ascii=False, allow_nan=False))
                try:
                    from desktop_review.local_library import Archive
                    with Archive(self.package_root) as archive:
                        public['archive_id'] = archive.ingest(public)
                except Exception as archive_error:
                    self.logger.exception('Photo result preserved, archive failed')
                    public['archive_error'] = str(archive_error)
                self.emit("success", id=job["id"], result=public,
                          elapsed=time.perf_counter() - started,
                          device_label=str(public.get("device_label", getattr(self.engine, "device_label", ""))),
                          device_warning=str(public.get("device_warning") or ""))
            except Exception as exc:
                self.logger.exception("Recognition failed: %s", job["path"])
                self.emit("failure", id=job["id"], text=f"识别未完成：{exc}")
                self.close_engine()
                self.cancel.set()
                self.emit("cancelled", ids=[j["id"] for j in jobs[index + 1:]])
                break
        self.emit("finished")

    def run(self):
        try:
            while not self.stopping.is_set():
                command = self.commands.get()
                if command["type"] == "stop":
                    break
                if command["type"] == "run":
                    self.run_batch(command)
        except Exception as exc:
            self.logger.exception("Worker stopped unexpectedly")
            self.emit("fatal", text=str(exc))
        finally:
            self.close_engine()
            self.emit("stopped")


class BirdApplication:
    def __init__(self, window, package_root=APP_ROOT, *, engine_factory=None,
                 saver=None, output_root=None, synthetic=False):
        self.window, self.package_root = window, Path(package_root).resolve()
        self.synthetic = synthetic
        self.output_root = Path(output_root or self.package_root / "outputs").resolve()
        self.commands, self.messages = queue.Queue(), queue.Queue()
        self.cancel = threading.Event()
        self.jobs, self.current_id = {}, None
        self.busy = self.closing = self.stopped = False
        self.preview_source = self.crop_source = None
        self.preview_tk = self.crop_tk = self.placeholder_tk = None
        self.current_result = None
        self.modal_windows = []
        self._style_images = []
        self._wall_key = None
        self._wall_tk = None
        self._bg_size = None
        self._bg_after_id = None
        self._hero_photos = art.load_hero_photos(self.package_root)
        self._hero_index = 0
        self._hero_click_box = (0, 0, 0, 0)

        self.mode = tk.StringVar(master=window, value=next(iter(MODES)))
        self.detection_mode = tk.StringVar(master=window, value=next(iter(DETECTION_MODES)))
        self.device = tk.StringVar(master=window, value=next(iter(DEVICES)))
        self.status = tk.StringVar(master=window, value="导入鸟类照片后点击「开始识别」——多鸟同框将逐只裁切与辨认。")
        self.subtitle = tk.StringVar(master=window, value="Avifauna Sinica · 1,343 种中国鸟类离线逐鸟辨认")
        self.count_text = tk.StringVar(master=window, value="等待导入鸟类照片")
        self.detection_text = tk.StringVar(master=window, value="本机离线推理 · 照片不上传云端")
        self.device_text = tk.StringVar(master=window, value="自动选择可用的 NVIDIA 显卡")
        self.crop_caption = tk.StringVar(master=window, value="选择左侧名录中的一只鸟，查看实际识别裁切")
        self.candidate_text = tk.StringVar(master=window, value="识别完成后，在此查看第一候选、Top-5 排序与分类确认状态。")
        self.output_text = tk.StringVar(master=window, value=f"保存目录：{self.output_root}")
        self.queue_count_text = tk.StringVar(master=window, value="0 张待审")

        self.log_path, self.logger = self.make_logger()
        self.worker = InferenceWorker(self.package_root, self.commands, self.messages,
                                      self.cancel, self.logger, engine_factory, saver)
        self.setup_window()
        self.build_ui()
        self.subtitle.trace_add("write", lambda *_: self._refresh_subtitle_banner())
        self.window.protocol("WM_DELETE_WINDOW", self.request_close)
        self.window.report_callback_exception = self.tk_exception
        self.worker.start()
        self.poll_id = self.window.after(80, self.poll)

    def _px(self, value: float) -> int:
        return max(1, int(round(value * self.ui_scale)))

    @staticmethod
    def _png_b64(image: Image.Image) -> bytes:
        buf = io.BytesIO()
        image.save(buf, "PNG")
        return base64.b64encode(buf.getvalue())

    def make_logger(self):
        log_dir = self.package_root / "logs"
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            path = log_dir / ("gui_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".log")
            handler = logging.FileHandler(path, encoding="utf-8")
        except OSError:
            path = Path(tempfile.gettempdir()) / ("bird_gui_" + str(os.getpid()) + ".log")
            handler = logging.FileHandler(path, encoding="utf-8")
        logger = logging.getLogger("bird_gui." + str(id(self)))
        logger.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
        logger.info("Photo GUI starting; package=%s synthetic=%s", self.package_root, self.synthetic)
        return path, logger

    def setup_window(self):
        w = self.window
        title = "羽识 · 中国鸟类识别 v1.1"
        if self.synthetic:
            title += " — 界面自检（合成示例）"
        w.title(title)
        self.ui_scale = max(1.0, float(w.tk.call("tk", "scaling")) / (96.0 / 72.0))
        self.family = _pick_ui_family(w)
        P = self._px
        sw, sh = max(1, w.winfo_screenwidth()), max(1, w.winfo_screenheight())
        min_width = min(P(960), max(640, sw - 40))
        min_height = min(P(650), max(480, sh - 70))
        width = min(P(1220), max(min_width, sw - 60))
        height = min(P(860), max(min_height, sh - 90))
        w.geometry(f"{width}x{height}")
        w.minsize(min_width, min_height)
        w.configure(bg=art.hex_color(art.DEEP_PINE))

        self.f_body = (self.family, 10)
        self.f_bold = (self.family, 10, "bold")
        self.f_small = (self.family, 9)
        self.f_head = (self.family, 11, "bold")
        self.f_verdict = (self.family, 13, "bold")

        style = ttk.Style(w)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        prefix = f"Y{id(self)}"
        self._style_prefix = prefix
        style.configure("TFrame", background=CARD_HEX)
        style.configure("TLabel", background=CARD_HEX, foreground=INK, font=self.f_body)
        style.configure("Muted.TLabel", background=CARD_HEX, foreground=MUTED, font=self.f_small)
        style.configure("Head.TLabel", background=CARD_HEX, foreground=ACCENT, font=self.f_head)
        style.configure("Count.TLabel", background=CARD_HEX, foreground=INK, font=self.f_verdict)
        style.configure("TCheckbutton", background=CARD_HEX, foreground=INK, font=self.f_small)
        style.map("TCheckbutton", background=[("active", CARD_HEX)])
        style.configure("TLabelframe", background=CARD_ALT_HEX, bordercolor="#d3dccf", relief="solid", borderwidth=1)
        style.configure("TLabelframe.Label", background=CARD_HEX, foreground=ACCENT, font=self.f_bold)

        # Combobox styling
        style.configure("TCombobox", font=self.f_small, padding=P(3),
                        fieldbackground="#ffffff", background= art.HEAD_BG,
                        bordercolor="#c6d3c4", arrowcolor=INK)
        style.map("TCombobox",
                  fieldbackground=[("readonly", "#ffffff"), ("disabled", "#f0efe8")],
                  foreground=[("readonly", INK), ("disabled", "#9aa49c")])

        # Treeview styling (warm botanical field-guide headers)
        self.tree_style = f"{prefix}.Treeview"
        style.configure(self.tree_style, font=self.f_body, rowheight=P(26),
                        background="#ffffff", fieldbackground="#ffffff",
                        foreground=INK, borderwidth=0, relief="flat")
        style.configure(f"{self.tree_style}.Heading", font=self.f_bold,
                        background=art.HEAD_BG, foreground=INK,
                        borderwidth=0, relief="flat", padding=(P(6), P(4)))
        style.map(f"{self.tree_style}.Heading", background=[("active", "#dbe7d8")])
        style.map(self.tree_style,
                  background=[("selected", art.SELECT_BG)],
                  foreground=[("selected", INK)])

        # Scrollbar & Progressbar styling
        style.configure("Vertical.TScrollbar", background="#dfe8dc", troughcolor=CARD_HEX,
                        bordercolor=CARD_HEX, arrowcolor=MUTED, width=P(11))
        style.configure("Horizontal.TScrollbar", background="#dfe8dc", troughcolor=CARD_HEX,
                        bordercolor=CARD_HEX, arrowcolor=MUTED, width=P(11))
        style.configure(f"{prefix}.Horizontal.TProgressbar", troughcolor="#e8ece2",
                        background=ACCENT, bordercolor="#e8ece2", lightcolor=ACCENT, darkcolor=ACCENT,
                        thickness=P(5))

        # 9-slice supersampled pill buttons (matching SomePhylloscopus aesthetic)
        bh = P(32)
        br = bh // 2
        variants = {
            "Primary": (art.JADE, art.JADE_HOVER, art.JADE_PRESS, art.JADE_BORDER, "#ffffff"),
            "Pill": ((255, 255, 252), (235, 244, 234), (218, 234, 220), (186, 202, 184), INK),
            "Danger": ((253, 244, 242), (248, 226, 222), (238, 206, 200), (216, 152, 144), "#a13328"),
            "Subtle": ((244, 246, 238), (232, 238, 226), (220, 228, 214), (198, 208, 192), INK),
        }
        dis_pil = art.pill_button_image(br * 2 + 8, bh, (240, 240, 233), (214, 216, 208), radius=br)
        dis_img = tk.PhotoImage(master=w, data=self._png_b64(dis_pil))
        self._style_images.append(dis_img)
        self.btn_styles = {}
        for name, (normal, hover, pressed, border, fg) in variants.items():
            imgs = [
                tk.PhotoImage(master=w, data=self._png_b64(art.pill_button_image(br * 2 + 8, bh, c, border, radius=br)))
                for c in (normal, hover, pressed)
            ]
            self._style_images.extend(imgs)
            elem = f"{prefix}.{name}.bg"
            style.element_create(
                elem, "image", imgs[0],
                ("disabled", dis_img), ("pressed", imgs[2]), ("active", imgs[1]),
                border=(br + 2, br + 2, br + 2, br + 3),
                padding=(P(4), P(2), P(4), P(3)), sticky="nsew",
            )
            sname = f"{prefix}.{name}.TButton"
            style.layout(sname, [(elem, {"sticky": "nsew", "children": [
                ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})
            ]})])
            font_use = self.f_bold if name == "Primary" else self.f_small
            pad_x = P(13) if name == "Primary" else P(10)
            style.configure(sname, padding=(pad_x, P(3), pad_x, P(3)),
                            font=font_use, foreground=fg, background=CARD_HEX, anchor="center")
            style.map(sname, foreground=[("disabled", "#a3a89f")])
            self.btn_styles[name] = sname

        # Alias legacy Accent.TButton / Review.TButton to pill styles for compatibility
        style.configure("TButton", font=self.f_small, padding=(P(9), P(4)))
        style.configure("Accent.TButton", background=ACCENT, foreground="white", font=self.f_bold)

    def _make_card(self) -> tk.Frame:
        return tk.Frame(self.window, bg=CARD_HEX, bd=0, highlightthickness=0)

    def build_ui(self):
        P = self._px
        w = self.window
        if self.synthetic:
            self.subtitle.set("界面自检：下方为合成示例，不是模型识别结果")

        # 1) Full-window atmospheric background canvas (hero band + rounded card shadows)
        self.bg_canvas = tk.Canvas(w, highlightthickness=0, bd=0, bg=art.hex_color(art.DEEP_PINE))
        self.bg_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        self.bg_image_item = self.bg_canvas.create_image(0, 0, anchor="nw")

        # Brand wordmark + soaring bird emblem + subtitle & credit on hero band
        wordmark_pil = art.brand_wordmark("羽识", P(42))
        self._wordmark_tk = ImageTk.PhotoImage(wordmark_pil, master=w)
        self._wordmark_size = wordmark_pil.size
        self.wordmark_item = self.bg_canvas.create_image(P(20), P(8), anchor="nw", image=self._wordmark_tk)

        bird_pil = art.soaring_bird_emblem(P(34))
        self._emblem_tk = ImageTk.PhotoImage(bird_pil, master=w)
        self.emblem_item = self.bg_canvas.create_image(
            P(24) + wordmark_pil.width, P(12), anchor="nw", image=self._emblem_tk
        )

        self.version_shadow = self.bg_canvas.create_text(
            P(26) + wordmark_pil.width + bird_pil.width + 1, P(24) + 1,
            anchor="nw", text="v1.1 · 博物图鉴版", fill="#0c1612", font=self.f_small
        )
        self.version_item = self.bg_canvas.create_text(
            P(26) + wordmark_pil.width + bird_pil.width, P(24),
            anchor="nw", text="v1.1 · 博物图鉴版", fill="#cbe4d2", font=self.f_small
        )

        families = set(tkfont.families(w))
        serif = next((f for f in ("Georgia", "Times New Roman") if f in families), self.family)
        sub_y = P(10) + wordmark_pil.height
        self.sub_shadow = self.bg_canvas.create_text(
            P(23), sub_y + 1, anchor="nw", text=self.subtitle.get(),
            fill="#0c1612", font=(serif, 10, "italic")
        )
        self.sub_item = self.bg_canvas.create_text(
            P(22), sub_y, anchor="nw", text=self.subtitle.get(),
            fill="#e4f2e6", font=(serif, 10, "italic")
        )
        self.hero_badge_item = self.bg_canvas.create_image(0, 0, anchor="ne")
        self._hero_badge_tk = None
        self.credit_shadow = self.bg_canvas.create_text(0, 0, anchor="se", text="", fill="#0c1612", font=(self.family, 8))
        self.credit_item = self.bg_canvas.create_text(0, 0, anchor="se", text="", fill="#e6efe6", font=(self.family, 8))

        self.bg_canvas.bind("<Configure>", self._on_window_configure)
        self.bg_canvas.bind("<Button-1>", self._on_hero_click)
        self.bg_canvas.bind("<Motion>", self._on_hero_motion)

        # 2) Floating Action Toolbar Card
        self.toolbar_card = self._make_card()
        s_pri = self.btn_styles["Primary"]
        s_pill = self.btn_styles["Pill"]
        s_stop = self.btn_styles["Danger"]
        s_sub = self.btn_styles["Subtle"]

        left_bar = tk.Frame(self.toolbar_card, bg=CARD_HEX)
        left_bar.pack(side="left", fill="y")
        self.add_button = ttk.Button(left_bar, text="＋ 添加照片", style=s_pill, command=self.choose_photos, takefocus=False)
        self.add_button.pack(side="left", padx=(0, P(7)))
        self.run_button = ttk.Button(left_bar, text="开始识别", style=s_pri, command=self.start_batch, takefocus=False)
        self.run_button.pack(side="left", padx=(0, P(7)))
        self.cancel_button = ttk.Button(left_bar, text="取消排队", style=s_stop, command=self.cancel_batch, state="disabled", takefocus=False)
        self.cancel_button.pack(side="left", padx=(0, P(12)))
        self.sample_button = ttk.Button(left_bar, text="示例照片", style=s_pill, command=self.open_example, takefocus=False)
        self.sample_button.pack(side="left", padx=(0, P(7)))
        self.clear_button = ttk.Button(left_bar, text="清空列表", style=s_pill, command=self.clear_jobs, takefocus=False)
        self.clear_button.pack(side="left")

        right_bar = tk.Frame(self.toolbar_card, bg=CARD_HEX)
        right_bar.pack(side="right", fill="y")
        self.toolbar_extra_slot = tk.Frame(right_bar, bg=CARD_HEX)
        self.toolbar_extra_slot.pack(side="left", padx=(0, P(6)))
        self.save_button = ttk.Button(right_bar, text="另存标框图", style=s_sub, command=self.save_annotated, state="disabled", takefocus=False)
        self.save_button.pack(side="left", padx=(0, P(6)))
        self.results_button = ttk.Button(right_bar, text="打开结果", style=s_sub, command=self.open_result_folder, state="disabled", takefocus=False)
        self.results_button.pack(side="left")

        # 3) Left Upper Card: 待识照片名册 (Photo Queue)
        self.queue_card = self._make_card()
        self.queue_card.columnconfigure(0, weight=1)
        self.queue_card.rowconfigure(1, weight=1)
        q_head = tk.Frame(self.queue_card, bg=CARD_HEX)
        q_head.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, P(5)))
        ttk.Label(q_head, text="待识名册", style="Head.TLabel").pack(side="left")
        ttk.Label(q_head, textvariable=self.queue_count_text, style="Muted.TLabel").pack(side="right")

        self.photo_tree = ttk.Treeview(
            self.queue_card, columns=("photo", "state", "birds"),
            show="headings", height=4, selectmode="browse", style=self.tree_style
        )
        self.photo_tree.heading("photo", text="照片")
        self.photo_tree.heading("state", text="进度")
        self.photo_tree.heading("birds", text="鸟数")
        self.photo_tree.column("photo", width=P(132), minwidth=P(70), stretch=True)
        self.photo_tree.column("state", width=P(64), minwidth=P(50), stretch=False, anchor="center")
        self.photo_tree.column("birds", width=P(46), minwidth=P(38), stretch=False, anchor="center")
        self.photo_tree.grid(row=1, column=0, sticky="nsew")
        qscroll = ttk.Scrollbar(self.queue_card, orient="vertical", command=self.photo_tree.yview)
        self.photo_tree.configure(yscrollcommand=qscroll.set)
        qscroll.grid(row=1, column=1, sticky="ns")
        self.photo_tree.bind("<<TreeviewSelect>>", self.select_photo)
        for tag, fg in (("已完成", ACCENT), ("识别中", GOLD_HEX), ("排队中", MUTED),
                        ("失败", RED_HEX), ("已取消", "#8c968e"), ("待识别", INK)):
            self.photo_tree.tag_configure(tag, foreground=fg)

        # 4) Left Lower Card: 识别设置 (Settings + Review Switches)
        self.settings_card = self._make_card()
        self.settings_card.columnconfigure(1, weight=1)
        s_head = tk.Frame(self.settings_card, bg=CARD_HEX)
        s_head.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, P(4)))
        ttk.Label(s_head, text="识别设置", style="Head.TLabel").pack(side="left")
        self.settings_badge_slot = tk.Frame(s_head, bg=CARD_HEX)
        self.settings_badge_slot.pack(side="right")

        ttk.Label(self.settings_card, text="检测方式", font=self.f_small).grid(row=1, column=0, sticky="w", pady=(0, P(4)))
        self.detection_combo = ttk.Combobox(
            self.settings_card, textvariable=self.detection_mode,
            values=list(DETECTION_MODES), state="readonly", width=18, font=self.f_small
        )
        self.detection_combo.grid(row=1, column=1, sticky="ew", padx=(P(8), 0), pady=(0, P(4)))

        ttk.Label(self.settings_card, text="鸟种识别", font=self.f_small).grid(row=2, column=0, sticky="w", pady=(0, P(4)))
        self.mode_combo = ttk.Combobox(
            self.settings_card, textvariable=self.mode,
            values=list(MODES), state="readonly", width=18, font=self.f_small
        )
        self.mode_combo.grid(row=2, column=1, sticky="ew", padx=(P(8), 0), pady=(0, P(4)))

        ttk.Label(self.settings_card, text="计算设备", font=self.f_small).grid(row=3, column=0, sticky="w", pady=(0, P(4)))
        self.device_combo = ttk.Combobox(
            self.settings_card, textvariable=self.device,
            values=list(DEVICES), state="readonly", width=18, font=self.f_small
        )
        self.device_combo.grid(row=3, column=1, sticky="ew", padx=(P(8), 0), pady=(0, P(4)))

        self.settings_toggle_slot = tk.Frame(self.settings_card, bg=CARD_HEX)
        self.settings_toggle_slot.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(P(1), P(2)))

        self.device_info_label = ttk.Label(
            self.settings_card, textvariable=self.device_text, style="Muted.TLabel", wraplength=P(245)
        )
        self.device_info_label.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(P(1), 0))

        # 5) Right Upper Card: 影像检视台 (Main Photo Preview Stage)
        self.preview_card = self._make_card()
        self.preview_card.columnconfigure(0, weight=1)
        self.preview_card.rowconfigure(2, weight=1)

        p_head = tk.Frame(self.preview_card, bg=CARD_HEX)
        p_head.grid(row=0, column=0, sticky="ew")
        p_head.columnconfigure(0, weight=1)
        ttk.Label(p_head, textvariable=self.count_text, style="Count.TLabel").grid(row=0, column=0, sticky="w")
        self.preview_note = ttk.Label(p_head, text="支持 JPG / PNG / WEBP / TIFF", style="Muted.TLabel")
        self.preview_note.grid(row=0, column=1, sticky="e", padx=(P(8), 0))

        self.detection_label = ttk.Label(
            self.preview_card, textvariable=self.detection_text, style="Muted.TLabel", wraplength=P(620)
        )
        self.detection_label.grid(row=1, column=0, sticky="ew", pady=(P(1), P(5)))

        self.preview = tk.Canvas(self.preview_card, bg=CARD_HEX, highlightthickness=0, bd=0, height=P(190))
        self.preview.grid(row=2, column=0, sticky="nsew")
        self.preview.bind("<Configure>", lambda event: self.redraw_preview())
        self.preview.bind("<Double-1>", self.open_preview_window)

        # 6) Right Lower Card: 逐鸟名录 & 标本鉴定卡 (Per-bird Table + Specimen Detail)
        self.specimen_card = self._make_card()
        self.specimen_card.columnconfigure(0, weight=47, uniform="spec")
        self.specimen_card.columnconfigure(1, weight=53, uniform="spec")
        self.specimen_card.rowconfigure(0, weight=1)

        # 6a) Left sub-panel: 逐鸟名录
        self.birds_panel = tk.Frame(self.specimen_card, bg=CARD_HEX)
        self.birds_panel.grid(row=0, column=0, sticky="nsew", padx=(0, P(10)))
        self.birds_panel.columnconfigure(0, weight=1)
        self.birds_panel.rowconfigure(2, weight=1)

        b_head = tk.Frame(self.birds_panel, bg=CARD_HEX)
        b_head.grid(row=0, column=0, sticky="ew", pady=(0, P(3)))
        ttk.Label(b_head, text="逐鸟名录", style="Head.TLabel").pack(side="left")
        ttk.Label(b_head, text="点选切换单鸟", style="Muted.TLabel").pack(side="right")

        self.birds_header_slot = tk.Frame(self.birds_panel, bg=CARD_HEX)
        self.birds_header_slot.grid(row=1, column=0, sticky="ew")

        bird_shell = tk.Frame(self.birds_panel, bg=CARD_HEX)
        bird_shell.grid(row=2, column=0, sticky="nsew")
        self.bird_tree = ttk.Treeview(
            bird_shell, columns=("bird", "score", "state"),
            show="headings", height=4, selectmode="browse", style=self.tree_style
        )
        for column, title, width in (("bird", "鸟种 / 第一候选", P(175)),
                                     ("score", "分数", P(58)),
                                     ("state", "状态", P(60))):
            self.bird_tree.heading(column, text=title)
            self.bird_tree.column(column, width=width, minwidth=P(42),
                                  stretch=column == "bird",
                                  anchor="w" if column == "bird" else "center")
        b_vscroll = ttk.Scrollbar(bird_shell, orient="vertical", command=self.bird_tree.yview)
        self.bird_tree.configure(yscrollcommand=b_vscroll.set)
        b_vscroll.pack(side="right", fill="y")
        self.bird_tree.pack(side="left", fill="both", expand=True)
        self.bird_tree.bind("<<TreeviewSelect>>", self.select_bird)
        self.bird_tree.bind("<Double-1>", self.open_crop_window)
        self.bird_tree.tag_configure("confirmed", foreground=ACCENT)
        self.bird_tree.tag_configure("uncertain", foreground=GOLD_HEX)

        # 6b) Right sub-panel: 标本裁切 + 候选详情 (scrollable)
        detail_panel = tk.Frame(self.specimen_card, bg=CARD_HEX)
        detail_panel.grid(row=0, column=1, sticky="nsew")
        detail_panel.columnconfigure(1, weight=1)
        detail_panel.rowconfigure(1, weight=1)

        d_head = tk.Frame(detail_panel, bg=CARD_HEX)
        d_head.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, P(4)))
        ttk.Label(d_head, text="单鸟鉴定卡", style="Head.TLabel").pack(side="left")
        ttk.Label(d_head, text="双击裁图放大数毛", style="Muted.TLabel").pack(side="right")

        self.crop_canvas = tk.Canvas(
            detail_panel, bg=CARD_HEX, highlightthickness=0, bd=0,
            width=P(126), height=P(126), cursor="hand2"
        )
        self.crop_canvas.grid(row=1, column=0, sticky="n", padx=(0, P(10)))
        self.crop_canvas.bind("<Configure>", lambda event: self.redraw_crop())
        self.crop_canvas.bind("<Button-1>", self.open_crop_window)

        self.result_scroll = tk.Canvas(detail_panel, bg=CARD_HEX, highlightthickness=0, bd=0, width=P(220))
        side_scrollbar = ttk.Scrollbar(detail_panel, orient="vertical", command=self.result_scroll.yview)
        self.result_scroll.configure(yscrollcommand=side_scrollbar.set)
        self.result_scroll.grid(row=1, column=1, sticky="nsew")
        side_scrollbar.grid(row=1, column=2, sticky="ns")

        self.result_frame = result_frame = ttk.Frame(self.result_scroll)
        side_window = self.result_scroll.create_window((0, 0), window=result_frame, anchor="nw")
        result_frame.bind(
            "<Configure>",
            lambda event: self.result_scroll.configure(scrollregion=self.result_scroll.bbox("all")),
        )

        def resize_results(event):
            w_inner = max(120, event.width - 8)
            self.result_scroll.itemconfigure(side_window, width=event.width)
            for attr in ("crop_caption_label", "candidate_label", "expansion_label", "review_label"):
                lbl = getattr(self, attr, None)
                if lbl is not None:
                    lbl.configure(wraplength=max(110, w_inner - 12))

        self.result_scroll.bind("<Configure>", resize_results)
        self.window.bind("<MouseWheel>", self.scroll_results, add=True)

        self.crop_caption_label = ttk.Label(
            result_frame, textvariable=self.crop_caption,
            foreground=ACCENT, font=self.f_bold, wraplength=P(240), justify="left"
        )
        self.crop_caption_label.pack(anchor="w", fill="x")

        self.candidate_label = ttk.Label(
            result_frame, textvariable=self.candidate_text,
            wraplength=P(240), justify="left", font=self.f_small
        )
        self.candidate_label.pack(anchor="w", fill="x", pady=(P(4), P(4)))

        # 7) Bottom Floating Status Pill Card
        self.footer_card = self._make_card()
        self.footer_card.columnconfigure(0, weight=1)
        self.footer_card.rowconfigure(0, weight=1)
        self.status_label = ttk.Label(
            self.footer_card, textvariable=self.status, font=self.f_small, wraplength=P(560)
        )
        self.status_label.grid(row=0, column=0, sticky="w")
        self.progress_bar = ttk.Progressbar(
            self.footer_card, mode="indeterminate", length=P(110),
            style=f"{self._style_prefix}.Horizontal.TProgressbar"
        )
        self.progress_bar.grid(row=0, column=1, sticky="e", padx=(P(8), P(10)))
        self.output_label = ttk.Label(
            self.footer_card, textvariable=self.output_text, style="Muted.TLabel",
            wraplength=P(260), justify="right"
        )
        self.output_label.grid(row=0, column=2, sticky="e", padx=(0, P(8)))
        self.output_button = ttk.Button(
            self.footer_card, text="保存位置…", style=s_sub, command=self.choose_output, takefocus=False
        )
        self.output_button.grid(row=0, column=3, sticky="e", padx=(0, P(6)))
        self.log_button = ttk.Button(
            self.footer_card, text="查看日志", style=s_sub,
            command=lambda: self.open_path(self.log_path), takefocus=False
        )
        self.log_button.grid(row=0, column=4, sticky="e")

        w.update_idletasks()
        self._apply_layout(max(P(960), w.winfo_width()), max(P(650), w.winfo_height()))
        self.redraw_preview()
        self.redraw_crop()

    # ---------------------------------------------------------------- layout & hero wallpaper
    def _refresh_subtitle_banner(self):
        if hasattr(self, "bg_canvas"):
            txt = self.subtitle.get()
            self.bg_canvas.itemconfigure(self.sub_shadow, text=txt)
            self.bg_canvas.itemconfigure(self.sub_item, text=txt)

    def _current_hero_photo(self) -> dict | None:
        if not self._hero_photos:
            return None
        return self._hero_photos[self._hero_index % len(self._hero_photos)]

    def _on_hero_click(self, event):
        x1, y1, x2, y2 = self._hero_click_box
        if self._hero_photos and x1 <= event.x <= x2 and y1 <= event.y <= y2:
            self._hero_index = (self._hero_index + 1) % len(self._hero_photos)
            self._wall_key = None
            w, h = self.bg_canvas.winfo_width(), self.bg_canvas.winfo_height()
            self._render_background(w, h)
            if not self.current_id:
                self.redraw_preview()

    def _on_hero_motion(self, event):
        x1, y1, x2, y2 = self._hero_click_box
        inside = bool(self._hero_photos) and x1 <= event.x <= x2 and y1 <= event.y <= y2
        self.bg_canvas.configure(cursor="hand2" if inside else "")

    def _rects(self, W: int, H: int) -> dict[str, tuple[int, int, int, int] | int]:
        P = self._px
        M, G = P(14), P(10)
        hero = max(P(88), min(P(134), int(H * 0.165)))
        toolbar = (M, hero, W - M, hero + P(48))
        footer = (M, H - P(54), W - M, H - P(8))
        top = toolbar[3] + G
        bottom = max(top + P(220), footer[1] - G)

        left_w = max(P(264), min(P(312), int(W * 0.265)))
        avail_h = bottom - top
        settings_h = min(P(198), max(P(168), int(avail_h * 0.46)))
        queue_bottom = max(top + P(90), bottom - settings_h - G)

        rx = M + left_w + G
        prev_h = max(P(150), int((avail_h - G) * 0.53))
        spec_top = top + prev_h + G
        return {
            "_hero": hero,
            "toolbar": toolbar,
            "queue": (M, top, M + left_w, queue_bottom),
            "settings": (M, queue_bottom + G, M + left_w, bottom),
            "preview": (rx, top, W - M, top + prev_h),
            "specimen": (rx, spec_top, W - M, bottom),
            "footer": footer,
        }

    def _apply_layout(self, W: int, H: int):
        if W < 60 or H < 60:
            return
        P = self._px
        rects = self._rects(W, H)
        self._current_rects = rects
        cards = {
            "toolbar": (self.toolbar_card, P(14), P(8)),
            "queue": (self.queue_card, P(11), P(10)),
            "settings": (self.settings_card, P(11), P(9)),
            "preview": (self.preview_card, P(13), P(10)),
            "specimen": (self.specimen_card, P(13), P(10)),
            "footer": (self.footer_card, P(14), P(6)),
        }
        for name, (frame, ix, iy) in cards.items():
            x1, y1, x2, y2 = rects[name]
            frame.place(x=x1 + ix, y=y1 + iy,
                        width=max(1, x2 - x1 - 2 * ix),
                        height=max(1, y2 - y1 - 2 * iy))

        hero = rects["_hero"]
        sharp_w = int(min(hero * 2.7, W * 0.52))
        sharp_x = W - sharp_w
        self._hero_click_box = (sharp_x, 0, W, hero)

        # Position hero text & credits cleanly
        wm_w, wm_h = self._wordmark_size
        wy = max(P(4), (hero - wm_h - P(22)) // 2)
        self.bg_canvas.coords(self.wordmark_item, P(20), wy)
        self.bg_canvas.coords(self.emblem_item, P(24) + wm_w, wy + P(4))
        vx = P(28) + wm_w + self._emblem_tk.width()
        vy = wy + max(P(8), wm_h // 3)
        self.bg_canvas.coords(self.version_shadow, vx + 1, vy + 1)
        self.bg_canvas.coords(self.version_item, vx, vy)
        sy = min(hero - P(18), wy + wm_h - P(2))
        self.bg_canvas.coords(self.sub_shadow, P(23), sy + 1)
        self.bg_canvas.coords(self.sub_item, P(22), sy)

        photo = self._current_hero_photo()
        if photo is not None and W >= P(860):
            sp_cn = photo.get("species_cn") or "示例鸟照"
            sp_sci = photo.get("scientific_name") or ""
            badge_pil = art.hero_badge(f"封面 · {sp_cn}（点图切换）", sp_sci, size=P(10))
            self._hero_badge_tk = ImageTk.PhotoImage(badge_pil, master=self.window)
            self.bg_canvas.itemconfigure(self.hero_badge_item, image=self._hero_badge_tk, state="normal")
            self.bg_canvas.coords(self.hero_badge_item, W - min(sharp_w // 2, P(175)), P(10))
            credit_txt = f"示例封面：{sp_cn} · {photo.get('license', 'CC0')} · 本机离线处理"
        else:
            self.bg_canvas.itemconfigure(self.hero_badge_item, state="hidden")
            credit_txt = "本机离线处理 · 照片不上传"
        self.bg_canvas.coords(self.credit_shadow, W - P(14) + 1, hero - P(5) + 1)
        self.bg_canvas.coords(self.credit_item, W - P(14), hero - P(5))
        self.bg_canvas.itemconfigure(self.credit_shadow, text=credit_txt)
        self.bg_canvas.itemconfigure(self.credit_item, text=credit_txt)

        # Wrap widths for dynamic labels
        prev_inner = rects["preview"][2] - rects["preview"][0] - P(26)
        self.detection_label.configure(wraplength=max(160, prev_inner))
        settings_inner = rects["settings"][2] - rects["settings"][0] - P(24)
        self.device_info_label.configure(wraplength=max(140, settings_inner))
        foot_inner = rects["footer"][2] - rects["footer"][0] - P(28)
        btn_reserved = P(300)
        if W < P(1160):
            self.output_label.grid_remove()
            self.status_label.configure(wraplength=max(180, foot_inner - btn_reserved))
        else:
            self.output_label.grid()
            avail_text = max(260, foot_inner - btn_reserved)
            self.status_label.configure(wraplength=max(180, int(avail_text * 0.62)))
            self.output_label.configure(wraplength=max(120, int(avail_text * 0.36)))

    def _on_window_configure(self, event):
        W, H = event.width, event.height
        self._apply_layout(W, H)
        if self._bg_size == (W, H) and self._bg_after_id is None:
            return
        if self._bg_size is None:
            self._render_background(W, H)
        else:
            if self._bg_after_id is not None:
                self.window.after_cancel(self._bg_after_id)
            self._bg_after_id = self.window.after(75, lambda: self._render_background(W, H))

    def _render_background(self, W: int, H: int):
        self._bg_after_id = None
        if self.closing or W < 60 or H < 60:
            return
        self._bg_size = (W, H)
        rects = self._rects(W, H)
        hero = rects["_hero"]
        sharp_w = int(min(hero * 2.7, W * 0.52))
        sharp_x = W - sharp_w
        photo = self._current_hero_photo()
        photo_id = str(photo["path"]) if photo else None
        card_boxes = tuple(rects[k] for k in ("toolbar", "queue", "settings", "preview", "specimen", "footer"))
        key = (W, H, photo_id, card_boxes)
        if key != self._wall_key:
            try:
                wall = art.hero_wallpaper(photo, W, H, hero, sharp_x, sharp_w)
                title_right = self._px(28) + self._wordmark_size[0] + self._emblem_tk.width()
                art.paint_botanicals(wall, hero, title_right, sharp_x, scale=self.ui_scale)
                composed = art.compose_cards(wall, list(card_boxes), radius=self._px(15), fill=art.CARD)
                self._wall_tk = ImageTk.PhotoImage(composed.convert("RGB"), master=self.window)
                self.bg_canvas.itemconfigure(self.bg_image_item, image=self._wall_tk)
                self._wall_key = key
            except Exception:
                self.logger.exception("Failed to render field-guide background")

    # ---------------------------------------------------------------- actions & rendering
    def _sync_queue_counter(self):
        total = len(self.jobs)
        done = sum(1 for j in self.jobs.values() if j["state"] == "已完成")
        self.queue_count_text.set(f"{done}/{total} 已审" if total else "0 张待审")

    def choose_photos(self):
        paths = filedialog.askopenfilenames(parent=self.window, title="选择鸟类照片（可多选）", filetypes=IMAGE_TYPES)
        self.add_paths(paths)

    def add_paths(self, paths):
        if self.busy or self.closing:
            return
        seen = {str(j["path"]).casefold() for j in self.jobs.values()}
        first = None
        for value in paths:
            path = Path(value).resolve()
            if str(path).casefold() in seen:
                continue
            key = "photo_" + str(len(self.jobs) + 1)
            self.jobs[key] = {"id": key, "path": str(path), "state": "待识别", "result": None}
            self.photo_tree.insert("", "end", iid=key, values=(path.name, "待识别", "—"), tags=("待识别",))
            seen.add(str(path).casefold())
            first = first or key
        self._sync_queue_counter()
        if first:
            self.photo_tree.selection_set(first)
            self.show_job(first)
            self.status.set(f"已添加 {len(self.jobs)} 张照片。点击「开始识别」逐鸟辨认。")

    def open_example(self):
        paths = sorted(p for p in (self.package_root / "examples").glob("*")
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if paths:
            self.add_paths(paths)
        else:
            messagebox.showinfo("示例照片", "此包没有附带示例照片，请点击「＋ 添加照片」选择自己的图片。", parent=self.window)

    def controls(self, busy):
        self.busy = busy
        for widget in (self.add_button, self.run_button, self.sample_button, self.clear_button, self.output_button):
            widget.configure(state="disabled" if busy or self.closing else "normal")
        for widget in (self.mode_combo, self.device_combo, self.detection_combo):
            widget.configure(state="disabled" if busy or self.closing else "readonly")
        self.cancel_button.configure(state="normal" if busy and not self.closing else "disabled")
        if busy:
            self.progress_bar.start(12)
        else:
            self.progress_bar.stop()

    def start_batch(self):
        if self.busy or self.closing:
            return
        jobs = [j for j in self.jobs.values() if j["state"] in ("待识别", "已取消", "失败")]
        if not jobs and self.current_id:
            jobs = [self.jobs[self.current_id]]
        if not jobs:
            self.choose_photos()
            return
        self.cancel.clear()
        for job in jobs:
            job["state"] = "排队中"
            self.photo_tree.set(job["id"], "state", "排队中")
            self.photo_tree.item(job["id"], tags=("排队中",))
        self.controls(True)
        self.status.set("正在准备识别…首次加载双路视觉模型可能需要几十秒，请稍候。")
        self.commands.put({"type": "run", "jobs": [{"id": j["id"], "path": j["path"]} for j in jobs],
                           "mode": MODES[self.mode.get()], "device": DEVICES[self.device.get()],
                           "detection_mode": DETECTION_MODES[self.detection_mode.get()],
                           "output_root": str(self.output_root)})

    def cancel_batch(self):
        self.cancel.set()
        self.cancel_button.configure(state="disabled")
        self.status.set("已取消等待中的照片；当前照片完成并保存后停止。")

    def clear_jobs(self):
        if self.busy:
            return
        self.photo_tree.delete(*self.photo_tree.get_children())
        self.jobs.clear()
        self.current_id = self.current_result = self.preview_source = None
        self._sync_queue_counter()
        self.preview_note.configure(text="支持 JPG / PNG / WEBP / TIFF")
        self.clear_birds()
        self.redraw_preview()
        self.status.set("名册已清空；已保存的识别结果与裁图仍在输出目录中。")

    def clear_birds(self):
        self.bird_tree.delete(*self.bird_tree.get_children())
        self.crop_source = None
        self.crop_caption.set("选择一只鸟，查看实际识别裁切")
        self.candidate_text.set("识别完成后，在此查看第一候选、Top-5 排序与分类确认状态。")
        self.count_text.set("等待识别" if self.current_id else "等待导入鸟类照片")
        self.detection_text.set("点击上方「开始识别」运行检测与双路特征融合" if self.current_id else "本机离线推理 · 照片不上传云端")
        self.save_button.configure(state="disabled")
        self.results_button.configure(state="disabled")
        self.redraw_crop()

    def select_photo(self, event=None):
        choice = self.photo_tree.selection()
        if choice:
            self.show_job(choice[0])

    def show_job(self, key):
        if key not in self.jobs:
            return
        job = self.jobs[key]
        self.current_id, self.current_result = key, job.get("result")
        self._sync_queue_counter()
        result = self.current_result
        image_path = result.get("annotated_path") if result else job["path"]
        try:
            self.preview_source = read_photo(image_path)
        except Exception:
            self.preview_source = None
            self.logger.exception("Cannot preview %s", image_path)
        self.preview_note.configure(text=Path(job["path"]).name)
        self.redraw_preview()
        self.clear_birds()
        if result is None:
            return
        boxes = result.get("boxes", [])
        timing = result.get("stage_timings_ms", {})
        detection_name = "分块补检" if result.get("detection_mode") == "tiled" else "普通整图"
        details = [detection_name]
        if result.get("detection_mode") == "tiled":
            details.append(f"检查 {int(result.get('tile_windows', 0))} 块 · 补充 {int(result.get('tile_added', 0))} 只鸟")
        if "initial_detection" in timing:
            details.append(f"初检 {float(timing['initial_detection']) / 1000:.2f} 秒")
        if "full_image_supplement" in timing:
            details.append(f"整图补检 {float(timing['full_image_supplement']) / 1000:.2f} 秒")
        if "tiled_supplement" in timing and result.get("detection_mode") == "tiled":
            details.append(f"补检 {float(timing['tiled_supplement']) / 1000:.2f} 秒")
        self.detection_text.set(" · ".join(details))
        confirmed = sum(bool(b["species_info"].get("accepted")) for b in boxes)
        self.count_text.set(f"找到 {len(boxes)} 只鸟  ·  确认 {confirmed}  ·  待确认 {len(boxes) - confirmed}")
        for index, box in enumerate(boxes):
            info = box["species_info"]
            name = info.get("common_name") or info.get("name") or "鸟"
            score = f"{float(info.get('confidence', 0)):.1%}"
            accepted = bool(info.get("accepted"))
            state = "已确认" if accepted else "待确认"
            tag = "confirmed" if accepted else "uncertain"
            self.bird_tree.insert("", "end", iid=str(index),
                                  values=(f"{index + 1}. {name}", score, state), tags=(tag,))
        if boxes:
            self.bird_tree.selection_set("0")
            self.select_bird()
        else:
            self.crop_caption.set("这张照片没有检出鸟框")
            self.candidate_text.set("可尝试切换为「分块补检（优先找小鸟）」或换用更清晰的照片。")
        self.save_button.configure(state="normal")
        self.results_button.configure(state="normal")

    def select_bird(self, event=None):
        choice = self.bird_tree.selection()
        if not choice or not self.current_result:
            return
        box = self.current_result["boxes"][int(choice[0])]
        info = box["species_info"]
        try:
            self.crop_source = read_photo(box["crop_path"])
        except Exception:
            self.crop_source = None
            self.logger.exception("Cannot load bird crop")
        self.redraw_crop()
        name = info.get("common_name") or info.get("name") or "鸟"
        self.crop_caption.set(f"第 {int(choice[0]) + 1} 只 · {name} · 双击列表可放大裁切")
        candidates = []
        for index, candidate in enumerate(info.get("top5", [])[:5], 1):
            label = candidate.get("common_name") or candidate.get("name") or "—"
            if candidate.get("name") == info.get("name"):
                label = name
            candidates.append(f"{index}. {label}  {float(candidate.get('confidence', 0)):.1%}")
        note = "已通过种名确认规则。" if info.get("accepted") else "种名待确认；第一候选仅供参考。"
        self.candidate_text.set(note + "\n" + "\n".join(candidates))

    def scroll_results(self, event):
        if not hasattr(self, "result_scroll") or event.widget in (self.bird_tree, self.photo_tree):
            return
        x, y = self.result_scroll.winfo_rootx(), self.result_scroll.winfo_rooty()
        if x <= event.x_root <= x + self.result_scroll.winfo_width() and y <= event.y_root <= y + self.result_scroll.winfo_height():
            delta = -1 if event.delta > 0 else 1
            self.result_scroll.yview_scroll(delta * 3, "units")
            return "break"

    def _open_zoom_modal(self, image: Image.Image, title: str):
        window = tk.Toplevel(self.window)
        window.title(title)
        w = min(int(760 * self.ui_scale), self.window.winfo_screenwidth() - 80)
        h = min(int(680 * self.ui_scale), self.window.winfo_screenheight() - 100)
        window.geometry(f"{w}x{h}")
        window.configure(bg=CARD_HEX)
        canvas = tk.Canvas(window, bg=CARD_HEX, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        source = image.copy()

        def redraw(event=None):
            cw, ch = max(40, canvas.winfo_width() - 32), max(40, canvas.winfo_height() - 32)
            preview = fit_image(source, cw, ch)
            canvas.photo_reference = ImageTk.PhotoImage(preview, master=window)
            canvas.delete("all")
            cx, cy = canvas.winfo_width() / 2, canvas.winfo_height() / 2
            hw, hh = preview.width / 2 + 6, preview.height / 2 + 6
            canvas.create_rectangle(cx - hw + 3, cy - hh + 4, cx + hw + 3, cy + hh + 4, fill="#dae2d6", outline="")
            canvas.create_rectangle(cx - hw, cy - hh, cx + hw, cy + hh, fill="#ffffff", outline="#c6d2c2")
            canvas.create_image(cx, cy, image=canvas.photo_reference)

        canvas.bind("<Configure>", redraw)
        self.modal_windows.append(window)

    def open_preview_window(self, event=None):
        if self.preview_source is not None:
            self._open_zoom_modal(self.preview_source, self.preview_note.cget("text") or "标框大图预览")

    def open_crop_window(self, event=None):
        if self.crop_source is not None:
            self._open_zoom_modal(self.crop_source, self.crop_caption.get())

    def redraw_preview(self):
        self.preview.delete("all")
        P = self._px
        w, h = max(1, self.preview.winfo_width()), max(1, self.preview.winfo_height())
        if self.preview_source is None:
            hero = self._current_hero_photo()
            if hero is not None and w > P(220) and h > P(135):
                ph = max(P(72), h - P(54))
                pw = min(int(ph * 1.42), w - P(48))
                try:
                    pol = art.polaroid_print(hero, pw, ph, tilt=-1.6)
                    self.placeholder_tk = ImageTk.PhotoImage(pol, master=self.window)
                    self.preview.create_image(w / 2, ph / 2 + P(6), image=self.placeholder_tk)
                    self.preview.create_text(
                        w / 2, h - P(14),
                        text="点左上角「＋ 添加照片」或「示例照片」体验逐鸟框选与辨认",
                        fill=MUTED, font=self.f_small
                    )
                    return
                except Exception:
                    self.logger.exception("Placeholder polaroid render failed")
            self.preview.create_text(w / 2, h / 2 - P(12), text="导入待辨认的鸟类照片",
                                     fill=ACCENT, font=(self.family, 15, "bold"))
            self.preview.create_text(w / 2, h / 2 + P(16),
                                     text="自动定位每只鸟、保留 1.2× 语境裁切并给出 1,343 种参考排序",
                                     fill=MUTED, font=self.f_small)
            return

        pad = P(8)
        fitted = fit_image(self.preview_source, max(20, w - pad * 2 - P(12)), max(20, h - pad * 2 - P(12)))
        self.preview_tk = ImageTk.PhotoImage(fitted, master=self.window)
        cx, cy = w / 2, h / 2
        hw, hh = fitted.width / 2 + P(6), fitted.height / 2 + P(6)
        self.preview.create_rectangle(cx - hw + 4, cy - hh + 5, cx + hw + 4, cy + hh + 5, fill="#dce3d6", outline="")
        self.preview.create_rectangle(cx - hw, cy - hh, cx + hw, cy + hh, fill="#ffffff", outline="#cbd6c4")
        self.preview.create_image(cx, cy, image=self.preview_tk)

    def redraw_crop(self):
        self.crop_canvas.delete("all")
        P = self._px
        w, h = max(1, self.crop_canvas.winfo_width()), max(1, self.crop_canvas.winfo_height())
        if self.crop_source is None:
            pad = P(6)
            self.crop_canvas.create_rectangle(pad, pad, w - pad, h - pad,
                                              fill=CARD_ALT_HEX, outline="#d5ded0", dash=(3, 3))
            self.crop_canvas.create_text(w / 2, h * 0.40, text="？", fill="#bdcabe", font=(self.family, 24, "bold"))
            self.crop_canvas.create_text(w / 2, h * 0.72, text="单鸟裁切\n待选定", fill=MUTED,
                                         font=self.f_small, justify="center")
            return
        frame = P(5)
        fitted = fit_image(self.crop_source, max(16, w - frame * 2 - P(8)), max(16, h - frame * 2 - P(8)))
        self.crop_tk = ImageTk.PhotoImage(fitted, master=self.window)
        cx, cy = w / 2, h / 2
        hw, hh = fitted.width / 2 + frame, fitted.height / 2 + frame
        self.crop_canvas.create_rectangle(cx - hw + 3, cy - hh + 4, cx + hw + 3, cy + hh + 4, fill="#dce3d6", outline="")
        self.crop_canvas.create_rectangle(cx - hw, cy - hh, cx + hw, cy + hh, fill="#ffffff", outline="#cbd6c4")
        self.crop_canvas.create_image(cx, cy, image=self.crop_tk)

    def choose_output(self):
        chosen = filedialog.askdirectory(parent=self.window, title="选择识别结果保存位置", initialdir=str(self.output_root.parent))
        if chosen:
            self.output_root = Path(chosen).resolve()
            self.output_text.set(f"保存目录：{self.output_root}")

    def open_path(self, path):
        try:
            open_local(path)
        except Exception as exc:
            messagebox.showerror("无法打开", str(exc), parent=self.window)

    def open_result_folder(self):
        if self.current_result:
            self.open_path(self.current_result["event_dir"])

    def save_annotated(self):
        if not self.current_result:
            return
        source = Path(self.current_result["annotated_path"])
        destination = filedialog.asksaveasfilename(
            parent=self.window, title="另存标框照片", defaultextension=".png",
            initialfile=Path(self.jobs[self.current_id]["path"]).stem + "_识别结果.png",
            filetypes=[("PNG 图片", "*.png")],
        )
        if destination:
            try:
                if Path(destination).resolve() != source.resolve():
                    shutil.copy2(source, destination)
                self.status.set("标框照片已保存。")
            except Exception as exc:
                messagebox.showerror("保存失败", str(exc), parent=self.window)

    def poll(self):
        try:
            while True:
                message = self.messages.get_nowait()
                kind = message["type"]
                if kind == "progress":
                    if not self.closing and not self.cancel.is_set():
                        self.status.set(message["text"])
                elif kind == "begin":
                    job = self.jobs[message["id"]]
                    job["state"] = "识别中"
                    self.photo_tree.set(message["id"], "state", "识别中")
                    self.photo_tree.item(message["id"], tags=("识别中",))
                    self.photo_tree.selection_set(message["id"])
                    self.photo_tree.see(message["id"])
                    self.show_job(message["id"])
                elif kind == "success":
                    job = self.jobs[message["id"]]
                    job.update(state="已完成", result=message["result"])
                    self.photo_tree.set(message["id"], "state", "已完成")
                    self.photo_tree.set(message["id"], "birds", (str(len(message['result'].get('candidates', [])))+' 候选') if message['result'].get('media_type')=='audio' else str(len(message["result"].get("boxes", []))))
                    self.photo_tree.item(message["id"], tags=("已完成",))
                    self._sync_queue_counter()
                    self.device_text.set(message["device_label"] or "设备已就绪")
                    if self.current_id == message["id"]:
                        self.show_job(message["id"])
                    warning = message.get("device_warning")
                    self.status.set(warning or ('识别结果已保存；档案写入失败，请查看日志。' if message['result'].get('archive_error') else
                        f"已完成 {Path(job['path']).name}，结果已保存并加入本地档案。"))
                elif kind == "failure":
                    job = self.jobs[message["id"]]
                    job.update(state="失败", error=message["text"])
                    self.photo_tree.set(message["id"], "state", "失败")
                    self.photo_tree.item(message["id"], tags=("失败",))
                    self.status.set(message["text"] + "；详细信息见「查看日志」。")
                elif kind == "cancelled":
                    for key in message["ids"]:
                        self.jobs[key]["state"] = "已取消"
                        self.photo_tree.set(key, "state", "已取消")
                        self.photo_tree.item(key, tags=("已取消",))
                elif kind == "finished":
                    self.controls(False)
                    if self.closing:
                        self.status.set("正在释放模型并安全关闭，请稍候…")
                    elif self.cancel.is_set() and not any(j["state"] == "失败" for j in self.jobs.values()):
                        self.status.set("队列已停止；已经完成的结果均已保存。")
                elif kind == "fatal":
                    self.controls(False)
                    self.status.set("识别进程已停止，请关闭后重新启动；详细信息见日志。")
                    self.run_button.configure(state="disabled")
                elif kind == "stopped":
                    self.stopped = True
                    if self.closing:
                        self.close_logger()
                        self.window.destroy()
                        return
        except queue.Empty:
            pass
        self.poll_id = self.window.after(80, self.poll)

    def request_close(self):
        if self.closing:
            return
        self.closing = True
        if self._bg_after_id is not None:
            try:
                self.window.after_cancel(self._bg_after_id)
            except Exception:
                pass
            self._bg_after_id = None
        self.controls(self.busy)
        self.status.set("当前照片完成后关闭，等待中的照片将取消…" if self.busy else "正在关闭…")
        self.worker.request_stop()
        if self.stopped:
            self.close_logger()
            self.window.destroy()

    def close_logger(self):
        for handler in tuple(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)

    def tk_exception(self, kind, value, tb):
        self.logger.error("GUI callback failed", exc_info=(kind, value, tb))
        self.status.set("界面操作未完成，详细信息见「查看日志」。")


class SyntheticEngine:
    device_label = "合成示例 · 未加载任何模型"
    def __init__(self, root, **kwargs):
        self.progress = kwargs.get("progress", lambda value: None)
    def predict(self, image, detection_mode="normal", initial_detection=None):
        self.progress("界面自检：正在生成合成结果，不调用模型…")
        boxes = []
        for i, coords in enumerate(((70, 90, 270, 270), (360, 160, 570, 350))):
            boxes.append({"xyxy": list(coords), "species_info": {"name": f"Synthetic_{i + 1}", "common_name": f"界面示例 {i + 1}", "display_name": "待确认（合成示例）", "accepted": False, "confidence": 0., "top5": [{"name": f"Synthetic_{i + 1}", "confidence": 0.}]}})
        return {"boxes": boxes, "synthetic_only": True, "device_label": self.device_label,
                "detection_mode": detection_mode, "tile_windows": 4 if detection_mode == "tiled" else 0,
                "tile_candidates": 0, "tile_added": 0,
                "stage_timings_ms": {"initial_detection": 0., "full_image_supplement": 0., "tiled_supplement": 0.}}
    def close(self):
        pass


def save_synthetic(image, result, source, output_root):
    folder = Path(output_root) / ("synthetic_" + str(time.time_ns()))
    folder.mkdir(parents=True)
    result = deepcopy(result)
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for i, box in enumerate(result["boxes"], 1):
        path = folder / f"bird_{i:03d}.png"
        image.crop(box["xyxy"]).save(path)
        box["crop_path"] = str(path)
        draw.rectangle(box["xyxy"], outline=(0, 120, 80), width=4)
    path = folder / "annotated.png"
    annotated.save(path)
    result.update(event_dir=str(folder), annotated_path=str(path), source=str(source))
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def smoke_test(report_path=None):
    with tempfile.TemporaryDirectory(prefix="bird_gui_smoke_") as temporary:
        folder = Path(temporary)
        photo = folder / "界面 合成示例.png"
        image = Image.new("RGB", (680, 440), (220, 231, 217))
        draw = ImageDraw.Draw(image)
        draw.ellipse((90, 120, 235, 230), fill=(120, 143, 152))
        draw.ellipse((400, 210, 535, 310), fill=(130, 111, 84))
        image.save(photo)
        window = tk.Tk()
        app = BirdApplication(window, package_root=folder, output_root=folder / "output",
                              engine_factory=SyntheticEngine, saver=save_synthetic, synthetic=True)
        assert set(DETECTION_MODES.values()) == {"normal", "tiled"}
        assert DETECTION_MODES[app.detection_mode.get()] == "tiled"
        assert tuple(app.detection_combo["values"]) == tuple(DETECTION_MODES)
        app.add_paths([photo])
        app.start_batch()
        assert "disabled" in app.detection_combo.state()
        app.detection_mode.set(next(label for label, value in DETECTION_MODES.items() if value == "normal"))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and (app.busy or not app.current_result):
            window.update()
            time.sleep(.02)
        window.update()
        assert app.current_result and app.current_result.get("synthetic_only")
        assert app.current_result["detection_mode"] == "tiled"
        tiled_saved = json.loads((Path(app.current_result["event_dir"]) / "result.json").read_text(encoding="utf-8"))
        assert tiled_saved["detection_mode"] == "tiled"
        assert "检查 4 块" in app.detection_text.get() and "补检 0.00 秒" in app.detection_text.get()
        engine_reference = app.worker.engine
        app.start_batch()
        assert "disabled" in app.detection_combo.state()
        while time.monotonic() < deadline and app.busy:
            window.update()
            time.sleep(.02)
        window.update()
        assert not app.busy and "readonly" in app.detection_combo.state()
        assert app.current_result["detection_mode"] == "normal"
        assert app.worker.engine is engine_reference
        normal_saved = json.loads((Path(app.current_result["event_dir"]) / "result.json").read_text(encoding="utf-8"))
        assert normal_saved["detection_mode"] == "normal"
        assert len(app.bird_tree.get_children()) == 2
        app.bird_tree.selection_set("1")
        app.select_bird()
        window.update()
        assert app.crop_source is not None
        assert app.preview.winfo_width() > 300 and app.preview.winfo_height() > 100
        assert app.photo_tree.winfo_height() > 40
        result = {"status": "passed", "synthetic_only": True, "models_loaded": False,
                  "torch_imported": "torch" in sys.modules, "bird_rows": 2,
                  "second_bird_crop_displayed": True, "background_worker_completed": True,
                  "detection_options": list(DETECTION_MODES.values()), "default_detection_mode": "tiled",
                  "detection_mode_snapshot_verified": True, "detection_selection_disabled_while_busy": True,
                  "same_engine_after_detection_switch": True, "saved_detection_modes": ["tiled", "normal"],
                  "window_size": [window.winfo_width(), window.winfo_height()],
                  "preview_size": [app.preview.winfo_width(), app.preview.winfo_height()]}
        result["layout_checks"] = []
        for width, height in ((1280, 900), (1100, 760), (960, 650)):
            width = min(int(width * app.ui_scale), window.winfo_screenwidth() - 40)
            height = min(int(height * app.ui_scale), window.winfo_screenheight() - 70)
            window.geometry(f"{width}x{height}")
            window.update()
            geometry = {"window": [window.winfo_width(), window.winfo_height()],
                        "preview": [app.preview.winfo_width(), app.preview.winfo_height()],
                        "status_bottom": app.status_label.winfo_rooty() - window.winfo_rooty() + app.status_label.winfo_height()}
            result["layout_checks"].append(geometry)
            assert geometry["status_bottom"] <= window.winfo_height(), geometry
            assert geometry["preview"][1] >= 80, geometry
        app.request_close()
        while app.worker.is_alive() and time.monotonic() < deadline:
            try:
                window.update()
            except tk.TclError:
                break
            time.sleep(.02)
        app.worker.join(2)
        app.close_logger()
        try:
            window.destroy()
        except tk.TclError:
            pass
        result["safe_shutdown"] = not app.worker.is_alive()
        assert result["safe_shutdown"] and not result["torch_imported"]
        if report_path:
            Path(report_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description="羽识 · 鸟类识别照片界面")
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-report", type=Path)
    args = parser.parse_args()
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    if args.smoke_test:
        smoke_test(args.smoke_report)
        return
    window = tk.Tk()
    app = BirdApplication(window)
    if args.images:
        app.add_paths(args.images)
    window.mainloop()


if __name__ == "__main__":
    main()
