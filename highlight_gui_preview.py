import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from moviepy import VideoFileClip, concatenate_videoclips
from moviepy.video.io.ffmpeg_writer import ffmpeg_write_video
import numpy as np
import cv2
import pysrt
import os
from PIL import Image, ImageTk
import csv


# ================= 导出进度窗口 =================
class ExportProgressWindow:
    def __init__(self, root):
        self.top = tk.Toplevel(root)
        self.top.title("导出进度")
        self.top.geometry("400x120")
        self.cancelled = False

        self.label = tk.Label(self.top, text="正在导出视频...")
        self.label.pack(pady=10)

        self.progress = ttk.Progressbar(
            self.top, orient="horizontal", length=350, mode="determinate"
        )
        self.progress.pack(pady=5)

        self.cancel_button = tk.Button(self.top, text="取消", command=self.cancel)
        self.cancel_button.pack(pady=5)

    def update_progress(self, value):
        self.progress["value"] = value
        self.top.update_idletasks()

    def update_status(self, text):
        self.label.config(text=text)
        self.top.update_idletasks()

    def cancel(self):
        self.cancelled = True
        self.update_status("已取消，正在停止...")

    def close(self):
        self.top.destroy()


# ================= MoviePy 2.x 进度适配 =================
class TkProgressBar:
    def __init__(self, progress_window: ExportProgressWindow):
        self.progress_window = progress_window
        self.total = 1

    def callback(self, *args, **kwargs):
        if args and len(args) == 2:
            # MoviePy 2.x: args[0]是当前帧数，args[1]是总帧数
            progress = args[0] / args[1] * 100
            self.progress_window.update_progress(progress)
        elif "index" in kwargs and "total" in kwargs:
            # MoviePy 1.x
            progress = kwargs["index"] / kwargs["total"] * 100
            self.progress_window.update_progress(progress)
        else:
            # 其他情况，我们尝试从kwargs中获取n和total，或者直接使用args
            # 这里可以根据需要扩展
            pass


# ----------------- 核心处理类 -----------------
class HighlightExtractor:
    def __init__(
        self,
        video_path,
        subtitle_path,
        params,
        progress_callback=None,
        status_callback=None,
    ):
        self.video_path = video_path
        self.subtitle_path = subtitle_path
        self.params = params
        self.clip = VideoFileClip(video_path)
        self.events = []
        self.progress_callback = progress_callback
        self.status_callback = status_callback

    def analyze(self):
        fps_audio = 22050
        merge_gap = self.params["merge_gap"]
        min_length = self.params["min_length"]
        energy_factor = self.params["energy_factor"]
        max_length = self.params.get("max_length", None)
        frame_check = 10
        scene_threshold = self.params["scene_threshold"]
        keywords = self.params.get("keywords", [])

        # 音量分析
        if self.status_callback:
            self.status_callback("分析音量高峰...")
        audio = self.clip.audio.to_soundarray(fps=fps_audio)
        volume = np.abs(audio).mean(axis=1)
        threshold = volume.mean() + energy_factor * volume.std()
        high_energy = np.where(volume > threshold)[0]
        time_stamps = high_energy / fps_audio

        events = []
        if len(time_stamps) > 0:
            start = time_stamps[0]
            for i in range(1, len(time_stamps)):
                if time_stamps[i] - time_stamps[i - 1] > merge_gap:
                    if time_stamps[i - 1] - start >= min_length:
                        events.append((start, time_stamps[i - 1]))
                    start = time_stamps[i]
            events.append((start, time_stamps[-1]))
        if self.progress_callback:
            self.progress_callback(10)

        # 镜头切换
        if self.status_callback:
            self.status_callback("分析镜头切换...")
        cap = cv2.VideoCapture(self.video_path)
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        prev_hist = None
        frame_idx = 0
        scene_changes = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_check == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
                hist = cv2.normalize(hist, hist).flatten()
                if prev_hist is not None:
                    diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                    if diff > scene_threshold / 100:
                        t = frame_idx / fps_video
                        scene_changes.append((t - 1, t + 1))
                prev_hist = hist
            frame_idx += 1
            if self.progress_callback and frame_idx % 50 == 0:
                self.progress_callback(10 + frame_idx * 80 / total_frames)
        cap.release()
        events.extend(scene_changes)

        # 字幕关键词
        if self.status_callback:
            self.status_callback("分析字幕关键词...")
        if self.subtitle_path and os.path.exists(self.subtitle_path):
            subs = pysrt.open(self.subtitle_path, encoding="utf-8")
            for sub in subs:
                for kw in keywords:
                    kw = kw.strip()
                    if kw and kw in sub.text:
                        events.append(
                            (sub.start.ordinal / 1000, sub.end.ordinal / 1000)
                        )
        if self.progress_callback:
            self.progress_callback(95)

        # 合并区间
        events = sorted(events, key=lambda x: x[0])
        final_events = []
        for ev in events:
            if not final_events or ev[0] - final_events[-1][1] > merge_gap:
                final_events.append(ev)
            else:
                final_events[-1] = (
                    final_events[-1][0],
                    max(final_events[-1][1], ev[1]),
                )

        # 限制最短时长
        final_events = [(s, e) for s, e in final_events if e - s >= min_length]

        # 限制最长时长
        if max_length:
            cut_events = []
            for s, e in final_events:
                while e - s > max_length:
                    cut_events.append((s, s + max_length))
                    s += max_length
                cut_events.append((s, e))
            final_events = cut_events

        self.events = final_events
        if self.progress_callback:
            self.progress_callback(100)
        if self.status_callback:
            self.status_callback("分析完成")
        return self.events

    def get_thumbnail(self, t, size=(160, 90)):
        frame = self.clip.get_frame(t)
        img = Image.fromarray(frame)
        img.thumbnail(size)
        return ImageTk.PhotoImage(img)

    def export_video(self, selected_events, output_path, root):
        highlight_clips = []
        for s, e in selected_events:
            start = max(0, s - 1)
            end = min(e + 1, self.clip.duration)
            if hasattr(self.clip, "subclip"):  # MoviePy 1.x
                sub = self.clip.subclip(start, end)
            else:  # MoviePy 2.x
                sub = self.clip.subclipped(start, end)
            highlight_clips.append(sub)

        if highlight_clips:
            final_video = concatenate_videoclips(highlight_clips)

            # 创建进度窗口 + 进度条适配器
            progress_win = ExportProgressWindow(root)
            progress_bar = TkProgressBar(progress_win)

            try:
                import moviepy

                version = moviepy.__version__
                if version.startswith("2."):
                    final_video.write_videofile(
                        output_path,
                        codec="libx264",
                        audio_codec="aac",
                        progress_callback=progress_bar.callback,
                    )
                else:
                    final_video.write_videofile(
                        output_path,
                        codec="libx264",
                        audio_codec="aac",
                        progress_bar=progress_bar.callback,
                    )
            except Exception as e:
                if not progress_win.cancelled:
                    # 尝试不使用进度条
                    try:
                        final_video.write_videofile(
                            output_path, codec="libx264", audio_codec="aac"
                        )
                    except Exception as e:
                        messagebox.showwarning("导出失败", f"⚠️ 导出失败\n{str(e)}")
                else:
                    messagebox.showwarning("导出中断", f"⚠️ 导出被取消或失败\n{str(e)}")
            finally:
                progress_win.close()
        else:
            messagebox.showwarning("结果", "⚠️ 没有选择任何片段")

    def export_txt(self, selected_events, save_path):
        with open(save_path, "w", encoding="utf-8") as f:
            for idx, (s, e) in enumerate(selected_events, 1):
                f.write(f"片段 {idx}: {s:.2f} s - {e:.2f} s\n")

    def export_csv(self, selected_events, save_path):
        with open(save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["片段编号", "开始时间(s)", "结束时间(s)", "时长(s)"])
            for idx, (s, e) in enumerate(selected_events, 1):
                writer.writerow([idx, round(s, 2), round(e, 2), round(e - s, 2)])

    def export_srt(self, selected_events, save_path):
        def fmt_time(t):
            h = int(t // 3600)
            m = int((t % 3600) // 60)
            s = int(t % 60)
            ms = int((t - int(t)) * 1000)
            return f"{h:02}:{m:02}:{s:02},{ms:03}"

        with open(save_path, "w", encoding="utf-8") as f:
            for idx, (s, e) in enumerate(selected_events, 1):
                f.write(
                    f"{idx}\n{fmt_time(s)} --> {fmt_time(e)}\n片段 {idx}: {s:.2f}s - {e:.2f}s\n\n"
                )


# ----------------- GUI -----------------
class HighlightGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("高光提取器 增强版")
        self.extractor = None
        self.event_vars = []
        self.build_gui()
        self.root.mainloop()

    def build_gui(self):
        # 文件选择
        tk.Label(self.root, text="视频文件:").grid(row=0, column=0, sticky="w")
        self.video_entry = tk.Entry(self.root, width=50)
        self.video_entry.grid(row=0, column=1)
        tk.Button(self.root, text="浏览", command=self.load_video).grid(row=0, column=2)

        tk.Label(self.root, text="字幕文件(可选):").grid(row=1, column=0, sticky="w")
        self.sub_entry = tk.Entry(self.root, width=50)
        self.sub_entry.grid(row=1, column=1)
        tk.Button(self.root, text="浏览", command=self.load_sub).grid(row=1, column=2)

        tk.Label(self.root, text="输出视频:").grid(row=2, column=0, sticky="w")
        self.out_entry = tk.Entry(self.root, width=50)
        self.out_entry.grid(row=2, column=1)
        tk.Button(self.root, text="选择", command=self.set_output).grid(row=2, column=2)

        # 参数
        tk.Label(self.root, text="音量阈值因子(默认2)").grid(
            row=3, column=0, sticky="w"
        )
        self.energy_factor_entry = tk.Entry(self.root, width=10)
        self.energy_factor_entry.insert(0, "2")
        self.energy_factor_entry.grid(row=3, column=1, sticky="w")

        tk.Label(self.root, text="镜头切换敏感度(1-100, 默认30)").grid(
            row=4, column=0, sticky="w"
        )
        self.scene_threshold_entry = tk.Entry(self.root, width=10)
        self.scene_threshold_entry.insert(0, "30")
        self.scene_threshold_entry.grid(row=4, column=1, sticky="w")

        tk.Label(self.root, text="最短片段时长(秒, 默认5)").grid(
            row=5, column=0, sticky="w"
        )
        self.min_length_entry = tk.Entry(self.root, width=10)
        self.min_length_entry.insert(0, "5")
        self.min_length_entry.grid(row=5, column=1, sticky="w")

        tk.Label(self.root, text="合并间隔(秒, 默认3)").grid(
            row=6, column=0, sticky="w"
        )
        self.merge_gap_entry = tk.Entry(self.root, width=10)
        self.merge_gap_entry.insert(0, "3")
        self.merge_gap_entry.grid(row=6, column=1, sticky="w")

        tk.Label(self.root, text="最长片段时长(秒, 0=不限)").grid(
            row=7, column=0, sticky="w"
        )
        self.max_length_entry = tk.Entry(self.root, width=10)
        self.max_length_entry.insert(0, "0")
        self.max_length_entry.grid(row=7, column=1, sticky="w")

        tk.Label(self.root, text="字幕关键词(逗号分隔)").grid(
            row=8, column=0, sticky="w"
        )
        self.keyword_entry = tk.Entry(self.root, width=50)
        self.keyword_entry.insert(0, "爱,不要,真相,赢了,输了,救我,对不起")
        self.keyword_entry.grid(row=8, column=1, columnspan=2, sticky="w")

        # 进度条和状态
        self.status_label = tk.Label(self.root, text="")
        self.status_label.grid(row=9, column=0, columnspan=3)
        self.progress = ttk.Progressbar(
            self.root, orient="horizontal", length=400, mode="determinate"
        )
        self.progress.grid(row=10, column=0, columnspan=3, pady=5)

        # 分析按钮
        tk.Button(
            self.root, text="分析高光", command=self.preview, bg="blue", fg="white"
        ).grid(row=11, column=1, pady=10)

        # 片段滚动预览
        self.frame_preview_container = tk.Frame(self.root)
        self.frame_preview_container.grid(row=12, column=0, columnspan=3, sticky="nsew")
        self.canvas = tk.Canvas(self.frame_preview_container, width=800, height=400)
        self.scrollbar = tk.Scrollbar(
            self.frame_preview_container, orient="vertical", command=self.canvas.yview
        )
        self.scrollable_frame = tk.Frame(self.canvas)
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # 导出按钮
        btn_frame = tk.Frame(self.root)
        btn_frame.grid(row=13, column=0, columnspan=3, pady=10)
        tk.Button(
            btn_frame,
            text="导出视频",
            command=self.export_video,
            bg="green",
            fg="white",
        ).pack(side="left", padx=5)
        tk.Button(
            btn_frame, text="导出 TXT", command=self.export_txt, bg="orange", fg="white"
        ).pack(side="left", padx=5)
        tk.Button(
            btn_frame, text="导出 CSV", command=self.export_csv, bg="purple", fg="white"
        ).pack(side="left", padx=5)
        tk.Button(
            btn_frame, text="导出 SRT", command=self.export_srt, bg="cyan", fg="black"
        ).pack(side="left", padx=5)

    # ---------------- 文件选择 ----------------
    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("MP4文件", "*.mp4")])
        if path:
            self.video_entry.delete(0, tk.END)
            self.video_entry.insert(0, path)

    def load_sub(self):
        path = filedialog.askopenfilename(filetypes=[("SRT字幕", "*.srt")])
        if path:
            self.sub_entry.delete(0, tk.END)
            self.sub_entry.insert(0, path)

    def set_output(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".mp4", filetypes=[("MP4文件", "*.mp4")]
        )
        if path:
            self.out_entry.delete(0, tk.END)
            self.out_entry.insert(0, path)

    # ---------------- 分析预览 ----------------
    def preview(self):
        video_path = self.video_entry.get()
        if not video_path:
            messagebox.showwarning("警告", "请选择视频文件")
            return
        subtitle_path = self.sub_entry.get()
        params = {
            "energy_factor": float(self.energy_factor_entry.get()),
            "scene_threshold": float(self.scene_threshold_entry.get()),
            "min_length": int(self.min_length_entry.get()),
            "merge_gap": int(self.merge_gap_entry.get()),
            "max_length": int(self.max_length_entry.get()) or None,
            "keywords": self.keyword_entry.get().split(","),
        }
        self.progress["value"] = 0
        self.status_label.config(text="开始分析...")
        self.root.update_idletasks()
        self.extractor = HighlightExtractor(
            video_path,
            subtitle_path,
            params,
            progress_callback=self.update_progress,
            status_callback=self.update_status,
        )
        events = self.extractor.analyze()
        # 清空旧片段
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.event_vars = []
        if not events:
            tk.Label(self.scrollable_frame, text="⚠️ 没有检测到高光片段").pack()
            return
        for idx, (s, e) in enumerate(events):
            var = tk.BooleanVar(value=True)
            self.event_vars.append((var, (s, e)))
            thumb = self.extractor.get_thumbnail((s + e) / 2)
            frame = tk.Frame(
                self.scrollable_frame, relief="solid", bd=1, padx=5, pady=5
            )
            frame.pack(fill="x", pady=2)
            tk.Label(frame, image=thumb).pack(side="left")
            frame.image = thumb
            tk.Checkbutton(
                frame, text=f"片段 {idx+1}: {s:.1f}s - {e:.1f}s", variable=var
            ).pack(side="left")

    def update_progress(self, value):
        self.progress["value"] = value
        self.root.update_idletasks()

    def update_status(self, text):
        self.status_label.config(text=text)
        self.root.update_idletasks()

    # ---------------- 导出操作 ----------------
    def get_selected_events(self):
        return [ev for var, ev in self.event_vars if var.get()]

    def export_video(self):
        if not self.extractor:
            messagebox.showwarning("警告", "请先分析高光片段")
            return
        selected_events = self.get_selected_events()
        if not selected_events:
            messagebox.showwarning("警告", "请至少选择一个片段")
            return
        out_path = self.out_entry.get()
        if not out_path:
            messagebox.showwarning("警告", "请设置输出视频路径")
            return

        self.extractor.export_video(selected_events, out_path, self.root)

    def export_txt(self):
        selected_events = self.get_selected_events()
        if not selected_events:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".txt", filetypes=[("文本文件", "*.txt")]
        )
        if save_path:
            self.extractor.export_txt(selected_events, save_path)
            messagebox.showinfo("完成", f"✅ TXT 已导出：\n{save_path}")

    def export_csv(self):
        selected_events = self.get_selected_events()
        if not selected_events:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV文件", "*.csv")]
        )
        if save_path:
            self.extractor.export_csv(selected_events, save_path)
            messagebox.showinfo("完成", f"✅ CSV 已导出：\n{save_path}")

    def export_srt(self):
        selected_events = self.get_selected_events()
        if not selected_events:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".srt", filetypes=[("SRT文件", "*.srt")]
        )
        if save_path:
            self.extractor.export_srt(selected_events, save_path)
            messagebox.showinfo("完成", f"✅ SRT 已导出：\n{save_path}")


if __name__ == "__main__":
    HighlightGUI()
