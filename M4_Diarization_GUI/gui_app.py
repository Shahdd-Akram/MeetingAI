"""MeetingAI Integrated Desktop GUI (Member 4 Deliverable)."""

from __future__ import annotations

import json
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import soundfile as sf

# Ensure package import works regardless of working directory
PACKAGE_PARENT = Path(__file__).resolve().parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from meetingai.alignment import AlignedTranscriptEntry, format_timestamp
from meetingai.audio_utils import (
    InvalidAudioError,
    LoadedAudio,
    WindowsAudioPlayer,
    compute_mfcc,
    compute_spectrogram_db,
    load_and_normalize_audio,
)
from meetingai.config import (
    DiarizationConfig,
    M3_ADAPTER_DIR,
    M3_RESULTS_DIR,
    OUTPUTS_DIR,
    OVERLAPPING_SPEECH_LIMITATION,
    TEST_CLIPS_CSV,
    VADConfig,
)
from meetingai.evaluation import load_baseline_wer_summary, reconstruct_ami_meeting
from meetingai.pipeline import MeetingAIPipeline, MeetingPipelineOutput


SPEAKER_COLORS = {
    "Speaker 1": "#3b82f6",
    "Speaker 2": "#10b981",
    "Speaker 3": "#f59e0b",
    "Speaker 4": "#ef4444",
}


class MeetingAIGUI:
    """Tkinter + Matplotlib Desktop Application for MeetingAI."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MeetingAI — Intelligent Meeting Assistant (Member 4)")
        self.root.geometry("1280x820")
        self.root.minsize(1040, 700)

        self.pipeline = MeetingAIPipeline()
        self.player = WindowsAudioPlayer()

        self.current_audio_path: Optional[str] = None
        self.loaded_audio: Optional[LoadedAudio] = None
        self.pipeline_output: Optional[MeetingPipelineOutput] = None
        self._is_running = False
        self._playhead_line = None
        self._playhead_job = None

        self._build_variables()
        self._build_layout()
        self._load_evaluation_summary()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_variables(self) -> None:
        self.var_audio_path = tk.StringVar(value="No audio loaded")
        self.var_num_speakers = tk.IntVar(value=2)
        self.var_whisper_mode = tk.StringVar(value="baseline")
        self.var_finetuned_dir = tk.StringVar(value=str(M3_ADAPTER_DIR) if (M3_ADAPTER_DIR / "adapter_config.json").is_file() else "")
        self.var_vad_threshold = tk.DoubleVar(value=VADConfig().threshold)
        self.var_window_sec = tk.DoubleVar(value=1.5)
        self.var_hop_sec = tk.DoubleVar(value=0.75)
        self.var_merge_same = tk.BooleanVar(value=False)
        self.var_search = tk.StringVar(value="")
        self.var_speaker_filter = tk.StringVar(value="All Speakers")
        self.var_status = tk.StringVar(value="Ready. Load a WAV/MP3 recording or AMI test meeting.")
        self.var_play_time = tk.StringVar(value="00:00.00 / 00:00.00")
        self.var_ami_meeting = tk.StringVar(value="ES2004a")

        self.var_search.trace_add("write", lambda *_: self._refresh_transcript_table())
        self.var_speaker_filter.trace_add("write", lambda *_: self._refresh_transcript_table())

    def _build_layout(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Left sidebar: Controls
        left_frame = ttk.Frame(main_pane, width=330)
        main_pane.add(left_frame, weight=0)
        self._build_controls_panel(left_frame)

        # Right area: Playback + Visual Tabs + Searchable Transcript
        right_pane = ttk.PanedWindow(main_pane, orient=tk.VERTICAL)
        main_pane.add(right_pane, weight=1)

        top_frame = ttk.Frame(right_pane)
        bottom_frame = ttk.Frame(right_pane)
        right_pane.add(top_frame, weight=3)
        right_pane.add(bottom_frame, weight=2)

        self._build_visual_panel(top_frame)
        self._build_transcript_panel(bottom_frame)

        # Status bar
        status_bar = ttk.Frame(self.root)
        status_bar.pack(fill=tk.X, padx=8, pady=(0, 6))
        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Label(status_bar, textvariable=self.var_status, anchor="w").pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

    def _build_controls_panel(self, parent: ttk.Frame) -> None:
        # 1. Audio Input
        audio_box = ttk.LabelFrame(parent, text="1. Audio Input (WAV / MP3)", padding=8)
        audio_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(
            audio_box, text="Upload Audio File (WAV / MP3)...", command=self._browse_audio
        ).pack(fill=tk.X)
        ttk.Label(
            audio_box,
            textvariable=self.var_audio_path,
            wraplength=290,
            foreground="#334155",
            font=("Segoe UI", 8),
        ).pack(fill=tk.X, pady=(4, 6))

        ami_row = ttk.Frame(audio_box)
        ami_row.pack(fill=tk.X)
        ttk.Label(ami_row, text="AMI Test:").pack(side=tk.LEFT)
        ami_combo = ttk.Combobox(
            ami_row,
            textvariable=self.var_ami_meeting,
            values=[
                "ES2004a", "ES2004b", "ES2004c", "ES2004d",
                "ES2014a", "ES2014b", "ES2014c", "ES2014d",
            ],
            state="readonly",
            width=10,
        )
        ami_combo.pack(side=tk.LEFT, padx=4)
        ttk.Button(
            ami_row,
            text="Load Sample (60s)",
            command=lambda: self._load_ami_meeting_audio(max_seconds=60.0),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 2. Whisper Model Selection
        asr_box = ttk.LabelFrame(parent, text="2. Whisper ASR Model", padding=8)
        asr_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Radiobutton(
            asr_box,
            text="Baseline (openai/whisper-small.en)",
            variable=self.var_whisper_mode,
            value="baseline",
        ).pack(anchor="w")
        ttk.Radiobutton(
            asr_box,
            text="Fine-tuned Whisper Checkpoint",
            variable=self.var_whisper_mode,
            value="finetuned",
        ).pack(anchor="w", pady=(2, 4))

        ckpt_row = ttk.Frame(asr_box)
        ckpt_row.pack(fill=tk.X)
        ttk.Entry(ckpt_row, textvariable=self.var_finetuned_dir).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4)
        )
        ttk.Button(ckpt_row, text="Browse...", width=9, command=self._browse_finetuned).pack(
            side=tk.RIGHT
        )

        # 3. VAD & Speaker Diarization
        diar_box = ttk.LabelFrame(parent, text="3. VAD & Speaker Diarization (ECAPA + K-means)", padding=8)
        diar_box.pack(fill=tk.X, pady=(0, 8))

        spk_row = ttk.Frame(diar_box)
        spk_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(spk_row, text="Number of Speakers (2–4):").pack(side=tk.LEFT)
        for k in (2, 3, 4):
            ttk.Radiobutton(
                spk_row, text=str(k), variable=self.var_num_speakers, value=k
            ).pack(side=tk.LEFT, padx=4)

        vad_row = ttk.Frame(diar_box)
        vad_row.pack(fill=tk.X, pady=2)
        ttk.Label(vad_row, text="VAD RMS Threshold:").pack(side=tk.LEFT)
        ttk.Spinbox(
            vad_row,
            from_=0.001,
            to=0.1,
            increment=0.001,
            textvariable=self.var_vad_threshold,
            width=8,
        ).pack(side=tk.RIGHT)

        win_row = ttk.Frame(diar_box)
        win_row.pack(fill=tk.X, pady=2)
        ttk.Label(win_row, text="ECAPA Window / Hop (s):").pack(side=tk.LEFT)
        ttk.Entry(win_row, textvariable=self.var_hop_sec, width=5).pack(side=tk.RIGHT)
        ttk.Entry(win_row, textvariable=self.var_window_sec, width=5).pack(
            side=tk.RIGHT, padx=4
        )

        ttk.Checkbutton(
            diar_box,
            text="Merge consecutive same-speaker entries",
            variable=self.var_merge_same,
        ).pack(anchor="w", pady=(4, 0))

        # 4. Run & Export
        act_box = ttk.LabelFrame(parent, text="4. Run & Export", padding=8)
        act_box.pack(fill=tk.X, pady=(0, 8))

        self.btn_run = ttk.Button(
            act_box,
            text="Run MeetingAI Pipeline",
            command=self._run_pipeline_async,
        )
        self.btn_run.pack(fill=tk.X, pady=(0, 6))

        exp_row = ttk.Frame(act_box)
        exp_row.pack(fill=tk.X)
        ttk.Button(exp_row, text="Export TXT", command=self._export_txt).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4)
        )
        ttk.Button(exp_row, text="Export JSON", command=self._export_json).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        # 5. Limitation Note
        note_box = ttk.LabelFrame(parent, text="Overlapping Speech Note", padding=8)
        note_box.pack(fill=tk.BOTH, expand=True)
        ttk.Label(
            note_box,
            text=OVERLAPPING_SPEECH_LIMITATION,
            wraplength=290,
            font=("Segoe UI", 8),
            foreground="#475569",
            justify=tk.LEFT,
        ).pack(anchor="nw")

    def _build_visual_panel(self, parent: ttk.Frame) -> None:
        # Playback bar
        play_bar = ttk.Frame(parent, padding=(4, 2))
        play_bar.pack(fill=tk.X)

        ttk.Button(play_bar, text="▶ Play", width=8, command=self._play_audio).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(play_bar, text="⏸ Pause/Resume", width=14, command=self._pause_audio).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(play_bar, text="⏹ Stop", width=8, command=self._stop_audio).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Label(play_bar, textvariable=self.var_play_time, font=("Consolas", 9)).pack(
            side=tk.RIGHT
        )

        # Tabs: Waveform+Turns, Spectrogram+MFCC, Evaluation
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: Waveform
        wave_tab = ttk.Frame(self.notebook)
        self.notebook.add(wave_tab, text="Waveform & Speaker Turns")
        self.fig_wave = Figure(figsize=(8, 3.2), dpi=100)
        self.ax_wave = self.fig_wave.add_subplot(111)
        self.fig_wave.tight_layout()
        self.canvas_wave = FigureCanvasTkAgg(self.fig_wave, master=wave_tab)
        self.canvas_wave.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Tab 2: Spectrogram & MFCC
        spec_tab = ttk.Frame(self.notebook)
        self.notebook.add(spec_tab, text="Spectrogram & 13 MFCCs")
        self.fig_spec = Figure(figsize=(8, 3.4), dpi=100)
        self.ax_spec = self.fig_spec.add_subplot(211)
        self.ax_mfcc = self.fig_spec.add_subplot(212)
        self.fig_spec.tight_layout()
        self.canvas_spec = FigureCanvasTkAgg(self.fig_spec, master=spec_tab)
        self.canvas_spec.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Tab 3: Evaluation & WER Comparison
        eval_tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(eval_tab, text="Evaluation & WER Summary")
        eval_top = ttk.Frame(eval_tab)
        eval_top.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            eval_top,
            text="Refresh Summary",
            command=self._load_evaluation_summary,
        ).pack(side=tk.LEFT)
        ttk.Button(
            eval_top,
            text="Load Member 3 Fine-tuned JSON...",
            command=self._load_member3_summary,
        ).pack(side=tk.LEFT, padx=6)
        self.txt_eval = tk.Text(eval_tab, wrap=tk.WORD, font=("Consolas", 9), height=12)
        self.txt_eval.pack(fill=tk.BOTH, expand=True)

    def _build_transcript_panel(self, parent: ttk.Frame) -> None:
        search_bar = ttk.Frame(parent, padding=(4, 4))
        search_bar.pack(fill=tk.X)

        ttk.Label(search_bar, text="Search Transcript:").pack(side=tk.LEFT)
        ttk.Entry(search_bar, textvariable=self.var_search, width=32).pack(
            side=tk.LEFT, padx=(6, 12)
        )
        ttk.Label(search_bar, text="Speaker:").pack(side=tk.LEFT)
        self.speaker_filter_combo = ttk.Combobox(
            search_bar,
            textvariable=self.var_speaker_filter,
            values=["All Speakers"],
            state="readonly",
            width=14,
        )
        self.speaker_filter_combo.pack(side=tk.LEFT, padx=(6, 8))
        ttk.Button(
            search_bar,
            text="Clear",
            command=lambda: (self.var_search.set(""), self.var_speaker_filter.set("All Speakers")),
        ).pack(side=tk.LEFT)
        ttk.Label(
            search_bar,
            text="Tip: Double-click any row to play from its timestamp",
            foreground="#64748b",
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT)

        cols = ("start", "end", "speaker", "text")
        tree_wrap = ttk.Frame(parent)
        tree_wrap.pack(fill=tk.BOTH, expand=True)

        self.tree = ttk.Treeview(tree_wrap, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("start", text="Start")
        self.tree.heading("end", text="End")
        self.tree.heading("speaker", text="Speaker")
        self.tree.heading("text", text="Transcript")

        self.tree.column("start", width=85, anchor="center", stretch=False)
        self.tree.column("end", width=85, anchor="center", stretch=False)
        self.tree.column("speaker", width=110, anchor="center", stretch=False)
        self.tree.column("text", width=580, anchor="w", stretch=True)

        vsb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree.bind("<Double-1>", self._on_transcript_row_double_click)

    # ---------- File & Audio Loading ----------

    def _browse_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Meeting Audio (WAV / MP3)",
            filetypes=[
                ("Audio Files", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self._load_audio_file(path)

    def _browse_finetuned(self) -> None:
        path = filedialog.askdirectory(title="Select Fine-tuned Whisper Checkpoint Directory")
        if path:
            self.var_finetuned_dir.set(path)
            self.var_whisper_mode.set("finetuned")

    def _load_audio_file(self, path: str) -> None:
        self._stop_audio()
        try:
            loaded = load_and_normalize_audio(path)
        except InvalidAudioError as exc:
            messagebox.showerror("Invalid Audio File", str(exc))
            self.var_status.set(f"Error: {exc}")
            return
        except Exception as exc:
            messagebox.showerror("Audio Load Error", str(exc))
            self.var_status.set(f"Error loading audio: {exc}")
            return

        self.current_audio_path = path
        self.loaded_audio = loaded
        self.pipeline_output = None
        self.var_audio_path.set(f"{Path(path).name} ({loaded.duration_sec:.2f}s, 16kHz mono)")
        self.player.load(loaded.playback_wav_path)
        self.var_play_time.set(f"00:00.00 / {format_timestamp(loaded.duration_sec)}")
        self._plot_audio_visuals(loaded, turns=[])
        self._refresh_transcript_table()
        self.var_status.set(f"Loaded {Path(path).name}. Click 'Run MeetingAI Pipeline' to process.")

    def _load_ami_meeting_audio(self, max_seconds: float = 60.0) -> None:
        if not TEST_CLIPS_CSV.is_file():
            messagebox.showwarning(
                "AMI Dataset Not Found",
                f"Could not find {TEST_CLIPS_CSV}. Upload any WAV/MP3 file instead.",
            )
            return
        meeting_id = self.var_ami_meeting.get()
        try:
            self.var_status.set(f"Reconstructing {meeting_id} sample...")
            self.root.update_idletasks()
            audio, ref_turns, _, _ = reconstruct_ami_meeting(meeting_id)
            if max_seconds and len(audio) > int(max_seconds * 16000):
                # Find first clip cluster window up to max_seconds of active audio
                non_zero = np.flatnonzero(np.abs(audio) > 1e-5)
                start_idx = max(0, int(non_zero[0]) - 8000) if len(non_zero) else 0
                end_idx = min(len(audio), start_idx + int(max_seconds * 16000))
                audio = audio[start_idx:end_idx]
            out_wav = OUTPUTS_DIR / f"{meeting_id}_sample_{int(max_seconds)}s.wav"
            sf.write(str(out_wav), audio, 16000, subtype="PCM_16")
            self._load_audio_file(str(out_wav))
        except Exception as exc:
            messagebox.showerror("AMI Load Error", str(exc))
            self.var_status.set(f"Failed loading {meeting_id}: {exc}")

    # ---------- Plotting ----------

    def _plot_audio_visuals(self, loaded: LoadedAudio, turns: list) -> None:
        audio = loaded.samples
        sr = loaded.sample_rate
        # Downsample waveform display to ~8000 points for smooth rendering
        step = max(1, len(audio) // 8000)
        y_disp = audio[::step]
        t_disp = np.linspace(0.0, loaded.duration_sec, num=len(y_disp))

        self.ax_wave.clear()
        self.ax_wave.plot(t_disp, y_disp, color="#1e293b", linewidth=0.6)
        seen_labels = set()
        for turn in turns:
            color = SPEAKER_COLORS.get(turn.speaker, "#6366f1")
            label = turn.speaker if turn.speaker not in seen_labels else None
            seen_labels.add(turn.speaker)
            self.ax_wave.axvspan(turn.start, turn.end, color=color, alpha=0.25, label=label)

        self._playhead_line = self.ax_wave.axvline(0.0, color="#dc2626", linewidth=1.2, linestyle="--")
        self.ax_wave.set_xlim(0.0, max(0.1, loaded.duration_sec))
        self.ax_wave.set_ylim(-1.05, 1.05)
        self.ax_wave.set_xlabel("Time (s)")
        self.ax_wave.set_ylabel("Amplitude")
        self.ax_wave.set_title("Normalized Mono 16 kHz Waveform & Diarized Speaker Turns")
        if seen_labels:
            self.ax_wave.legend(loc="upper right", ncol=len(seen_labels), fontsize=8)
        self.fig_wave.tight_layout()
        self.canvas_wave.draw_idle()

        # Spectrogram & MFCC
        times_s, freqs_s, spec_db = compute_spectrogram_db(audio, sr=sr)
        times_m, mfccs = compute_mfcc(audio, sr=sr, n_mfcc=13)

        self.ax_spec.clear()
        if len(times_s) > 0:
            self.ax_spec.pcolormesh(times_s, freqs_s, spec_db, shading="auto", cmap="magma")
        self.ax_spec.set_ylabel("Freq (Hz)")
        self.ax_spec.set_title("STFT Spectrogram (dB)")

        self.ax_mfcc.clear()
        if len(times_m) > 0:
            self.ax_mfcc.imshow(
                mfccs,
                aspect="auto",
                origin="lower",
                extent=[0.0, loaded.duration_sec, 1, mfccs.shape[0]],
                cmap="viridis",
            )
        self.ax_mfcc.set_xlabel("Time (s)")
        self.ax_mfcc.set_ylabel("MFCC #")
        self.ax_mfcc.set_title("13 MFCC Coefficients")
        self.fig_spec.tight_layout()
        self.canvas_spec.draw_idle()

    # ---------- Pipeline Execution ----------

    def _run_pipeline_async(self) -> None:
        if self._is_running:
            return
        if not self.current_audio_path:
            messagebox.showwarning("No Audio", "Please upload a WAV/MP3 file or load an AMI sample first.")
            return
        mode = self.var_whisper_mode.get()
        ckpt = self.var_finetuned_dir.get().strip() or None
        if mode == "finetuned" and (not ckpt or not Path(ckpt).exists()):
            messagebox.showerror(
                "Missing Fine-tuned Checkpoint",
                "Fine-tuned Whisper mode is selected, but the checkpoint folder does not exist.",
            )
            return

        self._is_running = True
        self.btn_run.configure(state="disabled")
        self.progress.start(12)

        vad_cfg = VADConfig(threshold=float(self.var_vad_threshold.get()))
        diar_cfg = DiarizationConfig(
            num_speakers=int(self.var_num_speakers.get()),
            window_sec=float(self.var_window_sec.get()),
            hop_sec=float(self.var_hop_sec.get()),
        )
        audio_path = self.current_audio_path
        merge_same = bool(self.var_merge_same.get())

        def worker() -> None:
            try:
                out = self.pipeline.run(
                    audio_path=audio_path,
                    num_speakers=diar_cfg.num_speakers,
                    whisper_mode=mode,
                    finetuned_checkpoint=ckpt,
                    vad_config=vad_cfg,
                    diarization_config=diar_cfg,
                    merge_consecutive_same_speaker=merge_same,
                    status_cb=lambda m: self.root.after(0, lambda msg=m: self.var_status.set(msg)),
                )
                self.root.after(0, lambda: self._on_pipeline_success(out))
            except InvalidAudioError as exc:
                self.root.after(0, lambda e=str(exc): self._on_pipeline_error("Invalid Audio", e))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._on_pipeline_error("Pipeline Error", e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_pipeline_success(self, out: MeetingPipelineOutput) -> None:
        self._is_running = False
        self.progress.stop()
        self.btn_run.configure(state="normal")
        self.pipeline_output = out
        self.loaded_audio = out.loaded_audio

        speakers = sorted({e.speaker for e in out.aligned_entries})
        self.speaker_filter_combo.configure(values=["All Speakers"] + speakers)
        self.var_speaker_filter.set("All Speakers")

        self._plot_audio_visuals(out.loaded_audio, out.diarization.turns)
        self._refresh_transcript_table()

        if out.empty_speech:
            messagebox.showwarning(
                "Empty Speech",
                "No recognizable speech was detected in this audio (try lowering VAD threshold if audio is very quiet).",
            )
            self.var_status.set("Completed: Empty speech / no speech segments detected.")
        else:
            self.var_status.set(
                f"Done ({out.model_label}) | {len(out.aligned_entries)} transcript segments | "
                f"{out.diarization.effective_num_speakers} speaker(s) | ASR time: {out.asr_processing_time_sec:.2f}s"
            )

    def _on_pipeline_error(self, title: str, msg: str) -> None:
        self._is_running = False
        self.progress.stop()
        self.btn_run.configure(state="normal")
        self.var_status.set(f"{title}: {msg}")
        messagebox.showerror(title, msg)

    # ---------- Transcript Search & Export ----------

    def _filtered_entries(self) -> List[AlignedTranscriptEntry]:
        if not self.pipeline_output:
            return []
        query = self.var_search.get().strip().lower()
        spk_filter = self.var_speaker_filter.get()
        items = []
        for entry in self.pipeline_output.aligned_entries:
            if spk_filter != "All Speakers" and entry.speaker != spk_filter:
                continue
            if query and query not in entry.text.lower() and query not in entry.speaker.lower():
                continue
            items.append(entry)
        return items

    def _refresh_transcript_table(self) -> None:
        for row_id in self.tree.get_children():
            self.tree.delete(row_id)
        for entry in self._filtered_entries():
            self.tree.insert(
                "",
                tk.END,
                values=(
                    format_timestamp(entry.start),
                    format_timestamp(entry.end),
                    entry.speaker,
                    entry.text,
                ),
                tags=(str(entry.start),),
            )

    def _on_transcript_row_double_click(self, _event) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        tags = self.tree.item(sel[0], "tags")
        if tags:
            try:
                start_sec = float(tags[0])
                self._play_audio(start_sec=start_sec)
            except ValueError:
                pass

    def _export_txt(self) -> None:
        if not self.pipeline_output or not self.pipeline_output.aligned_entries:
            messagebox.showinfo("Nothing to Export", "Run the pipeline on an audio file first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Transcript as TXT",
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt")],
        )
        if path:
            Path(path).write_text(self.pipeline_output.to_txt(), encoding="utf-8")
            self.var_status.set(f"Exported TXT transcript to {Path(path).name}")

    def _export_json(self) -> None:
        if not self.pipeline_output:
            messagebox.showinfo("Nothing to Export", "Run the pipeline on an audio file first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Transcript as JSON",
            defaultextension=".json",
            filetypes=[("JSON Files", "*.json")],
        )
        if path:
            Path(path).write_text(
                json.dumps(self.pipeline_output.to_json_dict(), indent=2),
                encoding="utf-8",
            )
            self.var_status.set(f"Exported JSON transcript to {Path(path).name}")

    # ---------- Playback ----------

    def _play_audio(self, start_sec: float = 0.0) -> None:
        if not self.loaded_audio:
            return
        self.player.play(start_sec)
        self._schedule_playhead_update()

    def _pause_audio(self) -> None:
        if not self.loaded_audio:
            return
        active = self.player.pause_or_resume()
        if active:
            self._schedule_playhead_update()

    def _stop_audio(self) -> None:
        if self._playhead_job is not None:
            self.root.after_cancel(self._playhead_job)
            self._playhead_job = None
        self.player.stop()
        if self.loaded_audio:
            self.var_play_time.set(f"00:00.00 / {format_timestamp(self.loaded_audio.duration_sec)}")
        if self._playhead_line is not None:
            self._playhead_line.set_xdata([0.0, 0.0])
            self.canvas_wave.draw_idle()

    def _schedule_playhead_update(self) -> None:
        if self._playhead_job is not None:
            self.root.after_cancel(self._playhead_job)
        self._update_playhead()

    def _update_playhead(self) -> None:
        if not self.loaded_audio:
            return
        pos = self.player.get_position_sec()
        dur = self.loaded_audio.duration_sec
        self.var_play_time.set(f"{format_timestamp(pos)} / {format_timestamp(dur)}")
        if self._playhead_line is not None:
            self._playhead_line.set_xdata([pos, pos])
            self.canvas_wave.draw_idle()
        if self.player.is_active():
            self._playhead_job = self.root.after(150, self._update_playhead)

    # ---------- Evaluation Summary ----------

    def _load_evaluation_summary(self, member3_summary: dict | None = None) -> None:
        lines = ["=== MeetingAI Project Evaluation Summary ===", ""]

        comparison_base = M3_RESULTS_DIR / "whisper_baseline_retest_summary.json"
        has_retest = comparison_base.is_file()
        base_wer = load_baseline_wer_summary(comparison_base) if has_retest else load_baseline_wer_summary()
        if member3_summary is None:
            member3_summary = load_baseline_wer_summary(M3_RESULTS_DIR / "whisper_finetuned_summary.json")
        if base_wer:
            lines.append("[Whisper Baseline — M3 same-hardware retest]" if has_retest else "[Whisper Baseline — Member 2 historical result; not a matched timing comparison]")
            lines.append(
                f"  Test Clips: {base_wer.get('num_test_clips')} | "
                f"Mean WER: {base_wer.get('mean_WER', 0.0):.4f} | "
                f"Median WER: {base_wer.get('median_WER', 0.0):.4f} | "
                f"Total Time: {base_wer.get('total_processing_time_sec', 0.0):.2f}s"
            )
        else:
            lines.append("[Whisper Baseline] whisper_baseline_summary-1.json not found.")

        lines.append("")
        if member3_summary:
            lines.append("[Whisper Fine-tuned — Member 3]")
            lines.append(json.dumps(member3_summary, indent=2))
        else:
            lines.append(
                "[Whisper Fine-tuned — Member 3] Not loaded yet. "
                "Use 'Load Member 3 Fine-tuned JSON...' or select a checkpoint in the left panel."
            )

        lines.append("")
        diar_summary_path = OUTPUTS_DIR / "integrated_v2" / "diarization_evaluation_summary.json"
        if diar_summary_path.is_file():
            ds = json.loads(diar_summary_path.read_text(encoding="utf-8"))
            lines.append("[Speaker Diarization — Member 4 (Frozen ECAPA-TDNN + L2 + K-means)]")
            lines.append(f"  Protocol: {ds.get('evaluation_protocol', 'Not specified')}")
            lines.append(
                f"  Test Meetings Evaluated: {ds.get('num_meetings')} | "
                f"Total Clips: {ds.get('total_clips')} | "
                f"Mean Time-Weighted Agreement: {ds.get('mean_time_weighted_agreement', 0.0) * 100:.2f}% | "
                f"Mean Clip-Level Agreement: {ds.get('mean_clip_level_accuracy', 0.0) * 100:.2f}%"
            )
            if "mean_diarization_error_rate" in ds and "mean_ref_coverage_agreement" in ds:
                lines.append(
                    f"  Mean DER (non-overlap): {ds['mean_diarization_error_rate'] * 100:.2f}% | "
                    f"Reference Coverage Agreement: {ds['mean_ref_coverage_agreement'] * 100:.2f}%"
                )
                lines.append("  Time-weighted agreement measures label agreement on covered reference speech, not overall diarization accuracy.")
            if "per_meeting" in ds:
                lines.append("  Per-Meeting Breakdown:")
                for m in ds["per_meeting"]:
                    lines.append(
                        f"    {m['meeting_id']}: Time Agreement={m['time_weighted_agreement']*100:.1f}%, "
                        f"Clip Acc={m['clip_level_accuracy']*100:.1f}% "
                        f"({m['num_ref_clips']} clips, {m['num_ref_speakers']} spk)"
                    )
        else:
            lines.append(
                "[Speaker Diarization — Member 4] Run 'python run_evaluation.py' to compute "
                "real ECAPA-TDNN evaluation metrics across the 8 held-out AMI test meetings."
            )

        lines.append("")
        lines.append(f"[Overlapping Speech Handling] {OVERLAPPING_SPEECH_LIMITATION}")

        self.txt_eval.configure(state="normal")
        self.txt_eval.delete("1.0", tk.END)
        self.txt_eval.insert("1.0", "\n".join(lines))
        self.txt_eval.configure(state="disabled")

    def _load_member3_summary(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Member 3 Fine-tuned Evaluation JSON",
            filetypes=[("JSON Files", "*.json")],
        )
        if path:
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                self._load_evaluation_summary(member3_summary=data)
            except Exception as exc:
                messagebox.showerror("Invalid JSON", str(exc))

    def _on_close(self) -> None:
        self._stop_audio()
        self.player.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    MeetingAIGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

