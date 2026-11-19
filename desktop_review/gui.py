"""Per-bird GUI with approved consensus expansion and separate optional diagnostics."""
from __future__ import annotations

import importlib.util
import logging
import sys
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from .species_names import SpeciesNames, format_species, annotate_species, annotation_font_signature


def expansion_flow_text(package_root):
    """Explain the installed manifest; do not hard-code another experiment's result."""
    from .expansion import ASSET_FOLDER, default_enabled
    from .willow6 import read
    try:
        manifest = read(Path(package_root) / ASSET_FOLDER / "manifest.json")
        if not isinstance(manifest, dict):
            manifest = {}
    except (OSError, ValueError):
        manifest = {}
    approved = default_enabled(package_root)
    state = ("本版本已通过冻结测试，扩充层已直接接入每只鸟的识别流程。\n" if approved else
             "本地扩充版本尚未通过验收或文件不完整，请查看模块状态。\n")
    version = manifest.get("version")
    if version:
        state = "版本：" + str(version) + "\n" + state
    test = manifest.get("fresh_test")
    if isinstance(test, dict) and all(k in test for k in ("n", "gains", "losses")):
        state += f"本版本新图测试：{test['n']} 张，纠正 {test['gains']} 张，原对改错 {test['losses']} 张。\n"
    return ("中国相似鸟种扩充\n\n每只鸟分别裁切 → 原双 BioCLIP 特征 → 原判与扩充层 → 这只鸟的最终候选。\n"
            + state + "\n原判已经明确：保留原判。\n原判不确定：两路特征各自的小分类头和融合分类头必须一致，"
            "并达到冻结的验证门槛，才调整候选。意见不一致或证据不足时保留原判。\n"
            "三个小分类头复用同次双 BioCLIP 特征，不额外运行视觉骨干。\n"
            "每只鸟独立处理；不会增加、删除或合并鸟框，确认状态仍沿用原流程。\n"
            "扩充随识别自动运行，无需开启；结果目录同时保存原判和扩充结果供对照。"
            "分类分数不代表绝对正确率，测试通过也不保证每张新照片都不会改错。\n\n")


def load_base_gui(package_root):
    path = (Path(package_root) / "app" / "gui.py").resolve()
    cached = sys.modules.get("bird_base_gui")
    if cached is not None and Path(cached.__file__).resolve() == path:
        return cached
    spec = importlib.util.spec_from_file_location("bird_base_gui", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def image_file_signature(path):
    """A change-aware display-cache key, never a model-integrity check."""
    path = Path(path)
    stat = path.stat()
    return (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def matching_review_row(box, rows):
    """Require a unique, consistent identity; never bind by list position."""
    fi = box.get("species_info", {}).get("feature_index", box.get("feature_index"))
    bid = box.get("bird_id")
    matches = [r for r in rows if fi is not None and r.get("feature_index") == fi]
    if not matches:
        matches = [r for r in rows if bid and r.get("bird_id") == bid
                   and (fi is None or r.get("feature_index") is None)]
    if len(matches) != 1:
        return None
    row = matches[0]
    if bid and row.get("bird_id") and bid != row["bird_id"]:
        return None
    if row.get("xyxy") is not None and list(row["xyxy"]) != list(box.get("xyxy", [])):
        return None
    return row


def diagnostic_lines(box, row, review, catalog=None):
    """Present this crop's diagnostic without changing any original bird fields."""
    info = box.get("original_species_info", box.get("species_info", {}))
    name = format_species(info, catalog)
    state = "已确认" if info.get("accepted") else "种类未确认"
    lines = ["原第一候选：" + str(name) + "（" + state + "）"]
    if row is None:
        lines.append(review.get("message") or "未取得与这只鸟唯一对应的复核记录。")
    elif row.get("status") == "disabled":
        lines.append("本批专项诊断已关闭。")
    elif isinstance(row.get("diagnostic"), dict):
        value = row["diagnostic"]
        if value.get("rejected_as_OTHER") or value.get("global_id") == -1:
            lines.append("专项诊断：组外或无法确认（OTHER）")
        else:
            label = format_species(value, catalog)
            lines.append("专项诊断：" + str(label))
        mass, confidence = value.get("target_probability_mass"), value.get("conditional_confidence")
        if mass is not None:
            lines.append(f"六种目标总分：{float(mass):.3f}")
        if confidence is not None and not value.get("rejected_as_OTHER"):
            lines.append(f"专项组内分数：{float(confidence):.3f}（不是原模型置信度）")
    else:
        lines.append(str(row.get("reason") or review.get("message") or "专项诊断不可用，原结果保留。"))
    lines.append("独立实验诊断仅作参考；原种名、Top5和确认状态保留。")
    return lines


class ReviewApplication:
    """Bind the shipped BirdApplication at runtime, retaining its complete UI."""
    def __new__(cls, window, package_root, **kwargs):
        if cls is ReviewApplication:
            base = load_base_gui(package_root)
            bound = type("BoundReviewApplication", (cls, base.BirdApplication), {})
            return object.__new__(bound)
        return object.__new__(cls)

    def __init__(self, window, package_root, *, research_root, output_root,
                 engine_factory=None, saver=None, synthetic=False):
        self.research_root = Path(research_root).resolve()
        self.name_catalog = SpeciesNames(package_root)
        self.named_preview = None
        self._show_job_building = False
        self._named_cache = self._crop_cache = None
        from .expansion import default_enabled
        self.expansion_approved = default_enabled(package_root)
        self.expansion_text = tk.StringVar(master=window, value="中国相似鸟种扩充：逐鸟分类，原判保留在结果文件中。")
        self.review_enabled = tk.BooleanVar(master=window, value=False)
        self.review_text = tk.StringVar(master=window, value="六种柳莺专项诊断默认关闭；开启后原识别结果仍保留。")
        self.review_summary = tk.StringVar(master=window, value="六种专项：默认关闭，开启后独立显示诊断。")
        self.batch_review_enabled = False
        self.backend = None
        if engine_factory is None or saver is None:
            if __package__:
                from .expansion import ExpansionBackend as ReviewBackend
            else:
                from expansion import ExpansionBackend as ReviewBackend
            self.backend = ReviewBackend(package_root, self.research_root, output_root)
            engine_factory = engine_factory or self.backend.factory
            saver = saver or self.backend.save
        super().__init__(window, package_root, engine_factory=engine_factory, saver=saver,
                         output_root=output_root, synthetic=synthetic)
        window.title(window.title() + " · 中国相似鸟种扩充")

    def make_logger(self):
        folder = self.output_root / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ("review_gui_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".log")
        logger = logging.getLogger("bird_review." + str(id(self)))
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
        return path, logger

    def build_ui(self):
        super().build_ui()
        self.bird_tree.heading('bird', text='鸟种 / 第一候选（学名）')
        self.bird_tree.pack_forget()
        self.bird_horizontal_scroll = ttk.Scrollbar(self.bird_tree.master, orient='horizontal', command=self.bird_tree.xview)
        self.bird_horizontal_scroll.pack(side='bottom', fill='x')
        self.bird_tree.configure(xscrollcommand=self.bird_horizontal_scroll.set)
        self.bird_tree.pack(side='left', fill='both', expand=True)
        settings = self.mode_combo.master
        for widget in settings.winfo_children():
            if "textvariable" in widget.keys() and str(widget.cget("textvariable")) == str(self.device_text):
                widget.grid_configure(columnspan=2)
                widget.configure(wraplength=260)
        tools = ttk.Frame(settings)
        tools.grid(row=2, column=2, columnspan=3, sticky="w", pady=(3, 0))
        self.review_toggle = ttk.Checkbutton(tools, text="六种柳莺独立诊断（默认关闭）",
                                             variable=self.review_enabled)
        self.review_toggle.pack(side="left")
        ttk.Style(self.window).configure("Review.TButton", padding=(7, 0), font=("Microsoft YaHei UI", 9))
        self.review_flow_button = ttk.Button(tools, text="复核流程 / 模块状态", style="Review.TButton",
                                             command=self.show_review_flow)
        self.review_flow_button.pack(side="left", padx=(8, 0))
        expansion_tools = ttk.Frame(settings)
        for widget in settings.winfo_children():
            if "text" in widget.keys() and str(widget.cget("text")).startswith("分块会在整图检查后"):
                widget.grid_remove()
        expansion_tools.grid(row=0, column=2, columnspan=3, sticky="w", pady=(0, 6))
        expansion_title = "中国相似鸟种扩充：已接入识别流程" if self.expansion_approved else "中国相似鸟种扩充：请检查模块状态"
        self.expansion_status_label = ttk.Label(expansion_tools, text=expansion_title, foreground="#17654c")
        self.expansion_status_label.pack(side="left")
        self.review_summary_label = ttk.Label(self.bird_tree.master.master, textvariable=self.review_summary,
                                               wraplength=350, justify="left", foreground="#805500")
        self.review_summary_label.pack(before=self.bird_tree.master, fill="x", pady=(0, 5))
        self.review_summary_label.bind("<Configure>", lambda e: self.review_summary_label.configure(wraplength=max(120, e.width-8)))
        self.review_frame = ttk.LabelFrame(self.candidate_label.master, text="六种柳莺 · 独立复核", padding=(8, 5))
        self.review_frame.pack(before=self.candidate_label, fill="x", pady=(8, 7))
        self.review_label = ttk.Label(self.review_frame, textvariable=self.review_text,
                                      wraplength=350, justify="left", foreground="#805500")
        self.review_label.pack(fill="x", pady=(2, 4))
        self.review_label.bind("<Configure>", lambda e: self.review_label.configure(wraplength=max(120, e.width - 8)))
        self.review_report_button = ttk.Button(self.review_frame, text="打开逐鸟复核报告", style="Review.TButton",
                                               command=self.open_review_report)
        self.review_report_button.pack(anchor="w", pady=(2, 3))
        self.expansion_label = ttk.Label(self.candidate_label.master, textvariable=self.expansion_text, wraplength=350, justify="left", foreground="#17654c")
        self.expansion_label.pack(before=self.candidate_label, fill="x", pady=(4, 6))
        self.expansion_label.bind("<Configure>", lambda e: self.expansion_label.configure(wraplength=max(120, e.width-8)))

    def controls(self, busy):
        super().controls(busy)
        self.review_toggle.configure(state="disabled" if busy or self.closing else "normal")

    def start_batch(self):
        if self.busy or self.closing:
            return
        self.batch_review_enabled = bool(self.review_enabled.get())
        if self.backend is not None:
            self.backend.set_enabled(self.batch_review_enabled)
            self.backend.set_expansion_enabled(True)
        super().start_batch()

    def clear_birds(self):
        super().clear_birds()
        self.named_preview = None
        if not self._show_job_building:
            self._named_cache = self._crop_cache = None
        self.review_text.set("选择一只鸟查看六种柳莺独立诊断；原表格和前五候选保持。")
        self.review_summary.set("六种专项：等待识别；原结果保留。")
        self.expansion_text.set("选择一只鸟，查看扩充结果及原第一候选。")

    def show_job(self, key):
        self._show_job_building = True
        try:
            super().show_job(key)
        finally:
            self._show_job_building = False
        if self.current_result:
            self.expansion_text.set(self.current_result.get("species_expansion", {}).get("message", "历史结果：没有运行本轮扩充。"))
            from tkinter import font as tkfont
            style = ttk.Style(self.window)
            font_spec = style.lookup(self.bird_tree.cget('style') or 'Treeview', 'font') or 'TkDefaultFont'
            font = tkfont.Font(root=self.window, font=font_spec)
            widths = [220]
            for index, box in enumerate(self.current_result.get('boxes', [])):
                title = f'{index + 1}. {self.name_catalog.format(box["species_info"])}'
                self.bird_tree.set(str(index), 'bird', title)
                widths.append(font.measure(title) + 30)
            self.bird_tree.column('bird', width=max(widths), minwidth=max(widths), stretch=True)
            snapshot = self.current_result.get('snapshot')
            if snapshot and Path(snapshot).is_file():
                try:
                    from PIL import Image
                    boxes = self.current_result.get('boxes', [])
                    drawing = tuple((b.get('bird_id', ''), tuple(b['xyxy']),
                                     bool(b['species_info'].get('accepted')),
                                     float(b['species_info'].get('confidence', 0)),
                                     self.name_catalog.format(b['species_info'])) for b in boxes)
                    signature = (image_file_signature(snapshot), drawing, annotation_font_signature())
                    if self._named_cache is None or self._named_cache[0] != signature:
                        self._named_cache = None
                        with Image.open(snapshot) as image:
                            preview = annotate_species(image, boxes, self.name_catalog)
                        if image_file_signature(snapshot) != signature[0]:
                            raise OSError('Snapshot changed while generating its preview')
                        self._named_cache = (signature, preview)
                    self.named_preview = self._named_cache[1]
                    self.preview_source = self.named_preview
                except Exception:
                    self._named_cache = None
                    self.logger.exception('Cannot render scientific names on preview')
            if self.bird_tree.selection():
                self.select_bird()
        if self.current_result and not self.current_result.get("boxes"):
            self.review_text.set("没有最终鸟框可供复核；复核不会删除鸟框或把组外等同无鸟。")
            self.review_summary.set("没有最终鸟框可供专项诊断。")
        self.redraw_preview()

    def redraw_preview(self):
        # The inherited loader fills preview_source first; render only the
        # completed scientific-name overlay, not the intermediate old image.
        if not self._show_job_building:
            super().redraw_preview()

    def select_bird(self, event=None):
        if self._show_job_building:
            return
        chosen = self.bird_tree.selection()
        if not chosen or not self.current_result:
            return
        box = self.current_result["boxes"][int(chosen[0])]
        try:
            signature = image_file_signature(box['crop_path'])
            if self._crop_cache is None or self._crop_cache[0] != signature:
                self._crop_cache = None
                super().select_bird(event)
                if self.crop_source is not None and image_file_signature(box['crop_path']) == signature:
                    self._crop_cache = (signature, self.crop_source)
            elif self.crop_source is not self._crop_cache[1]:
                self.crop_source = self._crop_cache[1]
                self.redraw_crop()
        except (OSError, TypeError, ValueError, KeyError):
            self._crop_cache = None
            super().select_bird(event)
        expansion = self.current_result.get("species_expansion", {})
        original = box.get("original_species_info", box["species_info"])
        current = box["species_info"]
        name = self.name_catalog.format(current)
        self.crop_caption.set(f'第 {int(chosen[0]) + 1} 只 · {name} · 双击列表可放大裁切')
        candidates = [f'{i}. {self.name_catalog.format(candidate)}  {float(candidate.get("confidence", 0)):.1%}'
                      for i, candidate in enumerate(current.get('top5', [])[:5], 1)]
        note = '已通过种名确认规则。' if current.get('accepted') else '种名待确认；第一候选仅供参考。'
        taxonomy_note = self.name_catalog.note(current)
        if taxonomy_note:
            note += '\n名称提示：' + taxonomy_note
        self.candidate_text.set(note + '\n' + '\n'.join(candidates))
        self.expansion_text.set("本次候选：" + name + "\n原第一候选：" + self.name_catalog.format(original) + "\n" + expansion.get("message", "历史结果：没有运行本轮扩充。"))
        review = self.current_result.get("similar_species_review", {})
        row = matching_review_row(box, review.get("rows", []))
        lines = ["第 " + str(int(chosen[0]) + 1) + " 只鸟"] + diagnostic_lines(box, row, review, self.name_catalog)
        self.review_text.set("\n".join(lines))
        summary = next((line for line in lines if line.startswith("专项诊断：")), None)
        if summary:
            self.review_summary.set("第 " + str(int(chosen[0])+1) + " 只 · " + summary + "\n独立参考，原判保留。")
        else:
            self.review_summary.set("第 " + str(int(chosen[0])+1) + " 只 · " + lines[2])

    def save_annotated(self):
        if self.named_preview is None:
            return super().save_annotated()
        destination = filedialog.asksaveasfilename(parent=self.window, title='另存标框照片', defaultextension='.png',
            initialfile=Path(self.jobs[self.current_id]['path']).stem + '_识别结果.png', filetypes=[('PNG 图片', '*.png')])
        if destination:
            try:
                protected = {Path(self.current_result[k]).resolve() for k in
                             ('source', 'snapshot', 'annotated_path', 'original_annotated_path', 'result_json', 'original_result_json')
                             if self.current_result.get(k)}
                protected.update(Path(b[k]).resolve() for b in self.current_result.get('boxes', [])
                                 for k in ('crop_path', 'tight_crop_path') if b.get(k))
                if Path(destination).resolve() in protected:
                    raise ValueError('请选择新文件名，以保留原始识别记录。')
                self.named_preview.save(destination)
                self.status.set('已保存含中文名和学名的标框照片。')
            except Exception as exc:
                messagebox.showerror('保存失败', str(exc), parent=self.window)

    def open_review_report(self):
        path = (self.current_result or {}).get("review_html")
        if path and Path(path).is_file():
            self.open_path(path)
        else:
            self.status.set("完成一次识别后，可打开这张照片的逐鸟独立复核报告。")

    def show_review_flow(self):
        window = tk.Toplevel(self.window)
        window.title("复核流程 / 模块状态")
        window.geometry("730x610")
        text = tk.Text(window, wrap="word", padx=18, pady=16, font=("Microsoft YaHei UI", 11))
        text.pack(fill="both", expand=True)
        text.insert("1.0", expansion_flow_text(self.package_root) +
                    "原检测与独立诊断流程\n\n原图\n  ↓ 第四版 YOLO：普通整图 / 分块补检\n"
                    "每只鸟分别裁切\n  ↓ 原双 BioCLIP 识别鸟种\n"
                    "  ├─ 原结果：照常显示与保存\n"
                    "  └─ 开启六种专项诊断：逐鸟复用同次特征，给独立诊断\n\n"
                    "专项覆盖\n黄腰柳莺、黄眉柳莺、褐柳莺、冕柳莺、极北柳莺、淡脚柳莺。\n"
                    "输出为六种之一，或组外 / 无法确认（OTHER）。OTHER仍可能是鸟，不删除检测框。\n\n"
                    "如何查看\n• 在鸟列表中选择一只鸟，查看对应裁图、原第一候选与专项诊断。\n"
                    "• 两种结果并列；专项与原判不一致时，原判仍保留。\n"
                    "• 可打开逐鸟复核报告，查看这张照片的全部鸟框。\n\n"
                    "六种柳莺独立诊断不参与自动改判或相似组分流。专项仍可能把原来正确的图判错，"
                    "所以不覆盖原种名、Top5、分数或确认状态。\n\n"
                    "专项当前在 NVIDIA GPU 的高精度融合模式下验证。CPU或上一版N继续原识别，"
                    "专项显示不可用。模型文件缺失或校验失败时也保留原结果。\n\n"
                    "中国相似鸟种扩充已接入识别流程，自动运行。六种柳莺独立诊断仍默认关闭；该诊断开关在批次处理中不可更改。")
        text.configure(state="disabled")
        self.modal_windows.append(window)
