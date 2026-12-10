import os
import threading
import random
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.io import wavfile
from datetime import datetime

from genetic import Genetic, DEFAULT_PARAMS
from audio import load_wav, synth, SR


# варианты эталонных композиций
STYLES = {
    "rock":     {"label": "Рок",          "file": "refs/rock.wav",     "preset": 30},
    "jazz":     {"label": "Джаз",         "file": "refs/jazz.wav",     "preset": 0},
    "march":    {"label": "Марш",         "file": "refs/march.wav",    "preset": 56},
    "symphony": {"label": "Симфония",     "file": "refs/symphony.wav", "preset": 48},
    "custom":   {"label": "Внешний файл", "file": None,           "preset": 0},
}

# названия параметров алгоритма
PARAM_LABELS = {
    "POP_SIZE":      "Размер популяции",
    "GENERATIONS":   "Число поколений",
    "TOURNAMENT":    "Размер турнира",
    "ELITE":         "Элитных особей",
    "P_CROSS":       "Вер. кроссовера",
    "P_MUT":         "Вер. мутации",
    "MUT_NOTES_MAX": "Макс. мутирующих нот",
}


class GeneticApp:
    def __init__(self, root):
        self.root = root
        root.title("Генератор мелодий - генетический алгоритм")
        root.geometry("1350x880")

        self.style_var  = tk.StringVar(value="rock")
        self.path_var   = tk.StringVar()
        self.seed_var   = tk.StringVar(value="42")
        self.preset_var = tk.IntVar(value=STYLES["rock"]["preset"])
        self.param_vars = {k: tk.StringVar(value=str(v)) for k, v in DEFAULT_PARAMS.items()}

        self.gen = None
        self.best = None
        self.audio = None

        self._build_ui()


    # построение интерфейса
    def _build_ui(self):
        left = ttk.Frame(self.root, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        # блок выбора композиции
        style_frame = ttk.LabelFrame(left, text="Стиль", padding=6)
        style_frame.pack(fill=tk.X, pady=(0, 6))

        # стили по умолчанию
        for i, (key, info) in enumerate(STYLES.items()):
            ttk.Radiobutton(style_frame, text=info["label"],
                            variable=self.style_var, value=key,
                            command=self._on_style_change).grid(
                row=i, column=0, sticky="w", pady=1)

        # внешний файл, по умолчанию скрыт
        self.custom_frame = ttk.Frame(style_frame)

        # загрузка внешнего эталона
        path_row = ttk.Frame(self.custom_frame)
        path_row.pack(fill=tk.X, pady=1)
        ttk.Label(path_row, text="Файл:", width=8).pack(side=tk.LEFT)
        ttk.Entry(path_row, textvariable=self.path_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(path_row, text="…", width=3,
                   command=self._browse).pack(side=tk.LEFT, padx=(4, 0))

        # выбор инструмента
        preset_row = ttk.Frame(self.custom_frame)
        preset_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(preset_row, text="Preset:", width=8).pack(side=tk.LEFT)
        ttk.Spinbox(preset_row, from_=0, to=127,
                    textvariable=self.preset_var, width=8).pack(side=tk.LEFT)
        ttk.Label(preset_row, text="(MIDI, 0–127)",
                  foreground="gray", font=("TkDefaultFont", 8)).pack(
            side=tk.LEFT, padx=(6, 0))

        # блок параметров алгоритма
        params_frame = ttk.LabelFrame(left, text="Параметры алгоритма", padding=6)
        params_frame.pack(fill=tk.X, pady=6)
        for k, label in PARAM_LABELS.items():
            row = ttk.Frame(params_frame)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=label, width=25).pack(side=tk.LEFT)
            ttk.Entry(row, textvariable=self.param_vars[k], width=10).pack(side=tk.LEFT)

        # прочее (в данном случае только сид)
        misc = ttk.LabelFrame(left, text="Прочее", padding=6)
        misc.pack(fill=tk.X, pady=4)
        seed_row = ttk.Frame(misc)
        seed_row.pack(fill=tk.X, pady=1)
        ttk.Label(seed_row, text="Случайный сид", width=25).pack(side=tk.LEFT)
        ttk.Entry(seed_row, textvariable=self.seed_var, width=10).pack(side=tk.LEFT)

        # кнопка
        self.run_btn = ttk.Button(left, text="Запустить", command=self._run)
        self.run_btn.pack(fill=tk.X, pady=(12, 4))

        # прогресс
        self.progress = ttk.Progressbar(left, mode="determinate")
        self.progress.pack(fill=tk.X)

        self.status_lbl = ttk.Label(left, text="Готов", foreground="gray")
        self.status_lbl.pack(anchor=tk.W, pady=2)

        self.size_lbl = ttk.Label(left, text="", foreground="gray",
                                  font=("TkDefaultFont", 8),
                                  wraplength=240, justify=tk.LEFT)
        self.size_lbl.pack(anchor=tk.W)

        # построение вкладок справа
        right = ttk.Frame(self.root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        nb = ttk.Notebook(right)
        nb.pack(fill=tk.BOTH, expand=True)

        # таблица результата
        self._build_result_tab(nb)

        # график целевой функции
        fig1 = Figure(figsize=(6, 4))
        self.ax1 = fig1.add_subplot(111)
        self._style_ax1()
        fig1.tight_layout()
        self.canvas1 = FigureCanvasTkAgg(fig1, master=nb)
        nb.add(self.canvas1.get_tk_widget(), text="Целевая функция")

        # график времени решения задачи
        fig2 = Figure(figsize=(6, 4))
        self.ax2 = fig2.add_subplot(111)
        self._style_ax2()
        fig2.tight_layout()
        self.canvas2 = FigureCanvasTkAgg(fig2, master=nb)
        nb.add(self.canvas2.get_tk_widget(), text="Время решения")


    # построение пустой таблицы понотового сравнения
    def _build_result_tab(self, nb):
        tab = ttk.Frame(nb, padding=6)

        # сводка
        self.summary_lbl = ttk.Label(
            tab, text="Результат появится здесь после запуска",
            justify=tk.LEFT, font=("TkDefaultFont", 10))
        self.summary_lbl.pack(anchor=tk.W, pady=(0, 6))

        # таблица
        table_frame = ttk.Frame(tab)
        table_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("idx", "pitch_ref", "pitch_out", "dpitch",
                   "dur_ref", "dur_out", "amp_ref", "amp_out")
        headers = {
            "idx":       ("№ ноты",              50),
            "pitch_ref": ("Полутон эталона",    110),
            "pitch_out": ("Полутон потомка",    110),
            "dpitch":    ("Разница полутонов",   90),
            "dur_ref":   ("Длит. эталона",      100),
            "dur_out":   ("Длит. потомка",      100),
            "amp_ref":   ("Амплитуда эталона",  100),
            "amp_out":   ("Амплитуда потомка",  100),
        }

        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        for col in columns:
            text, width = headers[col]
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="center")
        self.tree.tag_configure("odd", background="#f0f0f0")

        vsb = ttk.Scrollbar(table_frame, orient="vertical",
                            command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        nb.add(tab, text="Результат")

    # оси графика целевой функции
    def _style_ax1(self):
        self.ax1.set_xlabel("Поколение")
        self.ax1.set_ylabel("Значение целевой функции")
        self.ax1.set_title("Зависимость целевой функции от числа итераций")
        self.ax1.grid(True, alpha=0.3)

    # оси графика времени решения задачи
    def _style_ax2(self):
        self.ax2.set_xlabel("Поколение")
        self.ax2.set_ylabel("Накопленное время, с")
        self.ax2.set_title("Время решения задачи")
        self.ax2.grid(True, alpha=0.3)


    # обработчик при выборе "Внешний файл"
    def _on_style_change(self):
        style = self.style_var.get()
        if style == "custom":
            self.custom_frame.grid(row=len(STYLES), column=0,
                                   sticky="ew", pady=(4, 0))
            self.preset_var.set(0)
        else:
            self.custom_frame.grid_remove()
            self.preset_var.set(STYLES[style]["preset"])

    # обработчик загрузки внешнего файла
    def _browse(self):
        path = filedialog.askopenfilename(
            filetypes=[("WAV", "*.wav"), ("Все файлы", "*.*")])
        if path:
            self.path_var.set(path)

    # сбор параметров генетического алгоритма
    def _read_params(self):
        params = {}
        for k, v in self.param_vars.items():
            s = v.get().strip()
            try:
                params[k] = type(DEFAULT_PARAMS[k])(float(s))
            except ValueError:
                raise ValueError(f"Некорректное значение «{s}» для {PARAM_LABELS[k]}")
        return params


    # сбор стиля / внешнего файла и пресета при выборе custom
    def _resolve_inputs(self):
        style = self.style_var.get()
        info = STYLES[style]
        if style == "custom":
            path = self.path_var.get().strip()
            if not path or not os.path.exists(path):
                raise ValueError("Выберите существующий WAV-файл")
            preset = int(self.preset_var.get())
        else:
            path = info["file"]
            if not os.path.exists(path):
                raise ValueError(f"Файл эталона не найден: {path}")
            preset = info["preset"]
        return path, preset, style

    # очистка таблицы и графиков
    def _reset_plots_and_table(self):
        self.summary_lbl.config(text="Идёт расчёт…")
        self.tree.delete(*self.tree.get_children())

        self.ax1.clear(); self._style_ax1()
        self.canvas1.figure.tight_layout(); self.canvas1.draw_idle()
        self.ax2.clear(); self._style_ax2()
        self.canvas2.figure.tight_layout(); self.canvas2.draw_idle()

    # обработчик запуска программы
    def _run(self):
        try:
            path, preset, style = self._resolve_inputs()
            params = self._read_params()
            seed = int(self.seed_var.get())
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            return

        self.run_btn.config(state=tk.DISABLED)
        self.progress["value"] = 0
        self.status_lbl.config(text="Загрузка эталона…")
        self.size_lbl.config(text="")
        self._reset_plots_and_table()

        threading.Thread(
            target=self._worker, args=(path, params, seed, preset, style),
            daemon=True).start()


    # фоновое выполнение
    def _worker(self, path, params, seed, preset, style):
        try:
            # воспроизводимость результата
            random.seed(seed)
            np.random.seed(seed)

            # выгрузка звука и класс ГА
            y_ref = load_wav(path)
            self.gen = Genetic(y_ref, SR, params=params)

            # инициализация линии прогресса
            n_notes = len(self.gen.ref.notes)
            pop_size = int(params["POP_SIZE"])
            self.root.after(0, lambda: self.size_lbl.config(
                text=(f"Размерность: {n_notes} нот × {pop_size} особей "
                      f"= {n_notes * pop_size} генов")))

            # колбек-функция для регулярного обновления линии прогресса и графиков
            def cb(gen, fit, elapsed, total):
                if gen % 5 == 0 or gen == total - 1:
                    self.root.after(0, self._progress_update,
                                    gen, total, fit, elapsed)

            # выполнение генетического алгоритма
            best, fit = self.gen.evolve(progress_callback=cb)
            self.best = best

            # завершение прогресса и синтез аудио
            self.root.after(0, lambda: self.status_lbl.config(text="Синтез аудио…"))
            try:
                self.audio = synth(best, "MuseScore_General.sf3", preset=preset)
            except Exception as e:
                import traceback; traceback.print_exc()
                self.audio = None
                self.root.after(0, lambda e=e: messagebox.showwarning(
                    "Синтез", f"Синтез не удался: {e}"))

            # конечный вывод таблицы результата, синтез и сохранение файла
            self.root.after(0, self._on_done, best, fit)
        except Exception as e:
            import traceback; traceback.print_exc()
            self.root.after(0, self._on_error, e)

    # промежуточный вывод графиков по сформированным в ГА данным
    def _progress_update(self, gen, total, fit, elapsed):
        self.progress["value"] = (gen + 1) / total * 100
        self.status_lbl.config(
            text=f"Поколение {gen}: fitness = {fit:.4f}, время = {elapsed:.2f} с")

        h = self.gen.history
        if not h["gen"]:
            return
        self.ax1.clear(); self._style_ax1()
        self.ax1.plot(h["gen"], h["fitness"], color="tab:blue", linewidth=1.5)
        self.canvas1.figure.tight_layout(); self.canvas1.draw_idle()

        self.ax2.clear(); self._style_ax2()
        self.ax2.plot(h["gen"], h["time"], color="tab:orange", linewidth=1.5)
        self.canvas2.figure.tight_layout(); self.canvas2.draw_idle()

    # синтез и сохранение аудио и формирование таблицы результата
    def _on_done(self, best, fit):
        self.progress["value"] = 100
        self.run_btn.config(state=tk.NORMAL)
        self.status_lbl.config(text=f"Готово. Лучший fitness = {fit:.4f}")

        audio_path = None
        if self.audio is not None and len(self.audio) > 0:
            os.makedirs("results", exist_ok=True)
            audio_path = os.path.join(
                "results", f"synth_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav")
            wavfile.write(audio_path, SR,
                          (np.clip(self.audio, -1, 1) * 32767).astype(np.int16))
            audio_path = os.path.abspath(audio_path)

        summary = (f"Лучший результат: {fit:.4f}    "
                   f"Число нот: {len(self.gen.ref.notes)}    "
                   f"Лад: {sorted(self.gen.ref.allowed)}")
        if audio_path:
            summary += f"\nАудио сохранено: {audio_path}"
        self.summary_lbl.config(text=summary)

        self.tree.delete(*self.tree.get_children())
        for i, (rn, bn) in enumerate(zip(self.gen.ref.notes, best["notes"])):
            tags = ("odd",) if i % 2 else ()
            self.tree.insert(
                "", "end",
                values=(
                    i,
                    f"{rn['pitch']:+.2f}",
                    f"{bn['pitch']:+.2f}",
                    f"{bn['pitch'] - rn['pitch']:+.2f}",
                    f"{rn['dur']:.2f}",
                    f"{bn['dur']:.2f}",
                    f"{rn['amp']:.2f}",
                    f"{bn['amp']:.2f}",
                ),
                tags=tags)

    # обработчик ошибок вместо полного закрытия приложения
    def _on_error(self, e):
        self.run_btn.config(state=tk.NORMAL)
        self.status_lbl.config(text="Ошибка")
        self.summary_lbl.config(text=f"Ошибка: {e}")
        messagebox.showerror("Ошибка", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = GeneticApp(root)
    root.mainloop()