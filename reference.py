import numpy as np
import math
from collections import Counter

# класс эталона
class Reference:
    def __init__(self, y, sr):
        self.sr = sr
        self._notes = self._analyze_reference(y)
        self._allowed = self._detect_scale([n["pitch"] for n in self.notes])

    # геттер нот
    @property
    def notes(self):
        return self._notes

    # геттер ладов
    @property
    def allowed(self):
        return self._allowed


    # определение границ нот спектральным потоком
    def _onset_times(self, y, n_fft=1024, hop=256, thresh=0.15, min_dist=0.05):
        # если интервал меньше границ fft, то одна нота
        if len(y) < n_fft:
            return [0.0, len(y) / self.sr]

        # окно Ханна для сглаживания разрывов
        win = np.hanning(n_fft)

        # массивы окон и модулей их амплитудных спектров
        n_frames = 1 + (len(y) - n_fft) // hop
        S = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float32)
        for i in range(n_frames):
            frame = y[i * hop: i * hop + n_fft] * win
            S[i] = np.abs(np.fft.rfft(frame))

        # получаем поток как приросты амплитуд и нормируем в [0, 1]
        flux = np.zeros(n_frames)
        flux[1:] = np.sum(np.maximum(S[1:] - S[:-1], 0), axis=1)
        m = flux.max()
        if m > 0:
            flux /= m

        # создаем массив пиков - локальных минимумов на расстоянии не меньше min_dist и значением не меньше thresh
        min_frames = max(1, int(min_dist * self.sr / hop))
        peaks = []
        for i in range(1, n_frames - 1):
            if flux[i] <= thresh and flux[i] <= flux[i - 1] and flux[i] < flux[i + 1]:
                if not peaks or i - peaks[-1] >= min_frames:
                    peaks.append(i)

        # возвращаем отсортированный массив границ нот
        times = [0.0] + [i * hop / self.sr for i in peaks] + [len(y) / self.sr]
        times = sorted(set(round(t, 4) for t in times))
        return times

    # поиск автокорреляции в кадрах сегмента (seg(t) = seg(t + 1 / f0))
    def _f0_of_segment(self, seg, fmin=55.0, fmax=1000.0):
        # сдвигаем значения к среднему
        seg = seg.astype(np.float64)
        seg = seg - seg.mean()

        # при малом сегменте / малой разнице амплитуд автокорреляция не нужна
        if len(seg) < 256 or np.max(np.abs(seg)) < 1e-4:
            return None

        # запуск цикла для каждого кадра величиной до 2048
        win_len = min(2048, len(seg))
        hop = max(1, win_len // 2)
        f0s = []
        for st in range(0, len(seg) - win_len + 1, hop):
            # сдвигаем к среднему, пропускаем малую разницу амплитуд
            x = seg[st: st + win_len].copy()
            x -= x.mean()
            if np.max(np.abs(x)) < 1e-4:
                continue

            # оконное взвешивание для уменьшения растекания спектра, но без изменения пика
            x *= np.hanning(len(x))

            # автокорреляция стационарного случайного процесса:
            # ac = IFFT(|FFT(x)|²)
            N = 1 << int(np.ceil(np.log2(2 * len(x))))
            X = np.fft.rfft(x, N)
            ac = np.fft.irfft(np.abs(X) ** 2, N)[:len(x)]
            if ac[0] <= 0:
                continue

            # ограничение пика (сдвига данных во времени)
            min_lag = max(1, int(self.sr / fmax))
            max_lag = min(int(self.sr / fmin), len(x) - 1)
            if min_lag >= max_lag:
                continue

            # позиция лага (пика амплитуд)
            lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))

            # игнорируем, если пик слишком слаб
            if ac[lag] < 0.3 * ac[0]:
                continue

            # вычисляем пиковую частоту, дающую период x(t) = x(t + sr / lag)
            f0s.append(self.sr / lag)
        if not f0s:
            return None

        # выбираем медиану для учета октавных ошибок
        return float(np.median(f0s))


    # превращение композиции в список нот с параметрами
    def _analyze_reference(self, y):
        # определяем границы нот
        times = self._onset_times(y)

        # если слишком мало, генерируем фиктивную равномерную сетку
        if len(times) < 3:
            step = 0.25
            times = sorted(
                set([round(i * step, 4) for i in range(int(len(y) / self.sr / step) + 1)] + [round(len(y) / self.sr, 4)]))

        # готовим списки нот
        notes, rms_list = [], []
        for i in range(len(times) - 1):

            # выбираем ноту
            s, e = int(times[i] * self.sr), int(times[i + 1] * self.sr)
            seg = y[s:e]
            if len(seg) < 64:
                continue

            # стараемся получить автокорреляцию для нее
            f0 = self._f0_of_segment(seg)

            # для ноты вычисляем полутон при автокорреляции, иначе берем предыдущее значение
            pitch = 12.0 * math.log2(f0 / 220.0) if (f0 and f0 > 0) else (
                notes[-1]["pitch"] if notes else 0.0)

            # вычисляем амплитуду - громкость ноты (среднеквадратичное значение мощности)
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))

            # добавляем ноту в список
            notes.append(dict(
                pitch=pitch,  # полутон [-24б 36]
                dur=float(times[i + 1] - times[i]),  # длительность
                amp=0.0,  # амплитуда [0,05, 1] (получим позднее)
            ))
            rms_list.append(rms)

        # если список пуст, возвращаем параметры по умолчанию
        if not notes:
            return [dict(pitch=0.0, dur=0.25, amp=0.5)]

        # берем максимальную амплитуду и нормируем остальные amp [0,05, 1]
        amax = max(rms_list) + 1e-9
        for nd, r in zip(notes, rms_list):
            nd["amp"] = float(np.clip(r / amax, 0.05, 1.0))
        return notes

    # полутоны лада
    def _detect_scale(self, pitches):
        # определяем встречаемость полутонов разных октав
        cnt = Counter(int(round(p)) % 12 for p in pitches)
        allowed = set(cnt.keys())

        # минорная пентатоника, если мало полутонов
        if len(allowed) < 5:
            allowed |= {0, 3, 5, 7, 10}

        return allowed