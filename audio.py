import random
import numpy as np
from scipy.io import wavfile

import os
import fluidsynth

# настройки
SR              = 44100         # стандартная частота дискретизации
DURATION        = 10            # продолжительность сегмента эталона


# выгрузка и нормировка аудио
def load_wav(path):
    # загрузка файла и частоты дискретизации по заданному пути
    sr, data = wavfile.read(path)

    # приведение в диапазон [-1, 1]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)

    # перевод в моно-канал
    if data.ndim > 1:
        data = data.mean(axis=1)

    # ресемплинг на указанную частоту
    if sr != SR:
        n = int(len(data) * SR / sr)
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data).astype(np.float32)

    start = random.randint(0, len(data) - DURATION * SR - 1)
    print(f"Начало фрагмента: {start / SR}, длительность {DURATION}")
    return data[start:start + DURATION * SR]


# приведение синтезируемого звука к float32 моно
def _to_mono(raw, expected_n):
    # приведение к float32
    arr = np.asarray(raw)
    if arr.dtype != np.float32:
        try:
            arr = arr.astype(np.float32)
        except (ValueError, TypeError):
            arr = np.frombuffer(bytes(raw), dtype=np.float32)

    # усреднение при стерео звуке
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr.mean(axis=1).astype(np.float32)

    # распаковка массива
    arr = arr.ravel()

    # сопоставление размера и формирование соответствующего моно звука
    if arr.size == expected_n:
        return arr.astype(np.float32, copy=False)
    if arr.size == 2 * expected_n:
        return arr.reshape(-1, 2).mean(axis=1).astype(np.float32)
    if arr.size % 2 == 0 and arr.size >= 2:
        # неоднозначная ситуация все равно с тем же усреднением
        return arr.reshape(-1, 2).mean(axis=1).astype(np.float32)
    return arr.astype(np.float32, copy=False)

# синтез с использованием конкретного инструментала
def synth(genome, soundfont_path, preset=0, sr=SR, release_tail=0.1):
    # проверка существования банка инструментов
    if not os.path.exists(soundfont_path):
        raise FileNotFoundError(f"SoundFont не найден: {soundfont_path}")

    # старт и настройка синтезатора
    fs = fluidsynth.Synth(samplerate=float(sr))
    fs.setting("synth.gain", 0.8)

    # подгрузка файла с банком инструментов
    sfid = fs.sfload(soundfont_path)
    if sfid < 0:
        fs.delete()
        raise RuntimeError(
            f"sfload вернул -1 для {soundfont_path}. "
            "Вероятно, это .sf3 на старом FluidSynth. Попробуйте возьмите .sf2."
        )

    # загрузка на канал заданного инструмента
    fs.program_select(0, sfid, 0, preset)

    # защита от перегруза на электрогитаре
    max_amp = 90 if (preset == 30 or preset == 29) else 110

    # формирование композиции
    chunks = []
    for nd in genome["notes"]:
        # перестройка параметров под синтезатор
        midi_note = int(np.clip(round(nd["pitch"] + 57), 0, 127))
        velocity = int(np.clip(round(nd["amp"] * max_amp), 1, 127))
        n_samples = max(int(nd["dur"] * sr), 2)

        # нажатие ноты
        fs.noteon(0, midi_note, velocity)

        # нота должна однозначно попасть в массив композиции
        warm = fs.get_samples(1)
        chunks.append(_to_mono(warm, 1))

        # фиксация полной длительности ноты
        raw = fs.get_samples(n_samples)
        chunks.append(_to_mono(raw, n_samples))

        # отжатие ноты
        fs.noteoff(0, midi_note)

        # задержка до следующей ноты
        tail_n = int(release_tail * sr)
        if tail_n > 0:
            raw_tail = fs.get_samples(tail_n)
            chunks.append(_to_mono(raw_tail, tail_n))

    # удаление синтезатора
    fs.delete()

    # проверка на наличие чего-то в рендере
    if not chunks:
        print("[FluidSynth] Ни одного чанка - геном пуст")
        return np.zeros(0, dtype=np.float32)

    # распаковка звука в единый массив
    audio = np.concatenate(chunks).astype(np.float64)

    # ображение NaN и INF в значение 0
    n_nan = int(np.isnan(audio).sum())
    n_inf = int(np.isinf(audio).sum())
    if n_nan or n_inf:
        print(f"[FluidSynth] Отфильтровано NaN={n_nan}, Inf={n_inf}")
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    # возвращаем массив с немного нормированной амплитудой (для корректной конвертации)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return (audio / peak * 0.9).astype(np.float32)
