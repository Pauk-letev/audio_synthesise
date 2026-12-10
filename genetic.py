import math
import random
import time
import numpy as np
from reference import Reference

# параметры для алгоритма
DEFAULT_PARAMS = {
    "POP_SIZE"        : 50,            # число особей в популяции - определяет разнообразие и скорость
    "GENERATIONS"     : 1400,          # число поколений, должен бы зависеть от размера генома
    "TOURNAMENT"      : 3,             # размер турнира - число родительских особей в селекции
    "ELITE"           : 2,             # число элитарных особей для сохранения лучших
    "P_CROSS"         : 0.80,          # вероятность кроссовера
    "P_MUT"           : 0.70,          # вероятность мутации
    "MUT_NOTES_MAX"   : 40,            # максимальное число нот, затрагиваемых при мутации
}

# класс генетического алгоритма
class Genetic:
    def __init__(self, y, sr, params=None):
        self._ref = Reference(y, sr)
        self.params = dict(DEFAULT_PARAMS)
        if params:
            self.params.update(params)

        # история для графиков
        self.history = {"gen": [], "fitness": [], "time": []}

    # геттер для эталона
    @property
    def ref(self):
        return self._ref


    # ближайший полутон лада
    def _snap_to_scale(self, p):
        # целое значение полутона
        base = int(np.floor(p))

        # пройтись по спектру [base - 6, base + 6] и найти ближайший полутон лада
        best = None
        for k in range(-6, 7):
            c = base + k
            if c % 12 in self._ref.allowed:
                if best is None or abs(c - p) < abs(best - p):
                    best = c

        return float(best) if best is not None else p

    # глубокая копия
    def _clone(self, g):
        return {"notes": [dict(nd) for nd in g["notes"]]}


    # случайная, но ладовая мелодия
    def random_harmonious_genome(self):
        n = len(self._ref.notes)

        # выбор средней продолжительности образцовой популяции
        mean_dur = float(np.mean([r["dur"] for r in self._ref.notes]))
        notes = []

        # выбор полутона первой ноты эталона
        cur = self._ref.notes[0]["pitch"]
        for _ in range(n):
            # прибавляем случайное небольшое значение к полутону и берем ближайший допустимый
            cur += random.choice([-3, -2, -1, 1, 2, 3])
            cur = self._snap_to_scale(cur)

            # с малым шансом прибавляем квинту
            if random.random() < 0.1:
                cur = self._snap_to_scale(cur + random.choice([-5, 5]))

            # возвращаемся в стандартный диапазон
            cur = float(np.clip(cur, -24.0, 36.0))

            # выбираем полутон, нормально длительность, остальные характеристики равномерно
            notes.append(dict(
                pitch=float(cur),
                dur=float(np.clip(mean_dur * math.exp(random.gauss(0, 0.25)), 0.05, 4.0)),
                amp=float(np.random.uniform(0.05, 1.0)),
            ))
        return {"notes": notes}


    # двухточечный кроссовер и формирование потомка
    def crossover(self, p1, p2):
        # количество нот совпадает в хромосомах
        n = len(p1["notes"])

        # если нот мало, выбираем одного потомка
        if n < 3:
            return self._clone(p1) if random.random() < 0.5 else self._clone(p2)

        # выбор точек
        c1 = random.randint(1, n - 2)
        c2 = random.randint(c1 + 1, n - 1)

        # берем ноты второго родителя между точками и первого вне для потомка
        notes = ([dict(x) for x in p1["notes"][:c1]]
                 + [dict(x) for x in p2["notes"][c1:c2]]
                 + [dict(x) for x in p1["notes"][c2:]])
        return {"notes": notes}

    # малая мутация
    def mutate(self, g):
        # изымаем ноты
        g = self._clone(g)
        notes = g["notes"]
        n = len(notes)

        # выбираем случайное число мутирующих хромосом и случайные хромосомы
        k = random.randint(1, min(self.params["MUT_NOTES_MAX"], n))
        idxs = random.sample(range(n), k)

        # небольшие отклонения с шансом 50%
        for i in idxs:
            nd = notes[i]
            if random.random() < 0.5:
                nd["pitch"] = float(np.clip(nd["pitch"] + random.gauss(0, 0.15), -24.0, 36.0))
            if random.random() < 0.5:
                nd["dur"] = float(np.clip(nd["dur"] * math.exp(random.gauss(0, 0.05)), 0.05, 4.0))
            if random.random() < 0.5:
                nd["amp"] = float(np.clip(nd["amp"] + random.gauss(0, 0.02), 0.05, 1.0))

        # иногда подтягиваем случайную ноту к ладу
        for i in idxs:
            if random.random() < 0.3:
                notes[i]["pitch"] = float(np.clip(self._snap_to_scale(notes[i]["pitch"]), -24.0, 36.0))
        return g


    # целевая функция
    def fitness(self, g):
        # изъятие нот
        notes = g["notes"]
        n = len(notes)
        if n != len(self._ref.notes):
            return 1e6

        # расчет отклонения для каждой ноты, наибольший вес имеют полутон и длительность, далее громкость и тембр
        total = 0.0
        for nd, rn in zip(notes, self._ref.notes):
            dp = abs(nd["pitch"] - rn["pitch"]) / 12.0
            dd = abs(math.log(max(nd["dur"], 1e-3) / max(rn["dur"], 1e-3)))
            da = abs(nd["amp"] - rn["amp"])
            total += 1.0 * dp + 0.6 * dd + 0.4 * da

        # берем среднее отклонение
        total /= n

        # штраф за диссонанс (большие скачки и ноты вне лада)
        hp = 0.0
        for i in range(1, n):
            iv = abs(notes[i]["pitch"] - notes[i - 1]["pitch"])
            if iv > 7:
                hp += (iv - 7) * 0.5
        for nd in notes:
            if int(round(nd["pitch"])) % 12 not in self._ref.allowed:
                hp += 1
        hp /= max(1, n)

        # штраф за расхождение общей длительности
        sum_c = sum(nd["dur"] for nd in notes)
        sum_r = sum(rn["dur"] for rn in self._ref.notes)
        dur_pen = abs(math.log(max(sum_c, 1e-3) / max(sum_r, 1e-3))) * 0.2

        # значение фитнеса, получаемое как взвешенная сумма штрафов
        return total + 0.04 * hp + dur_pen


    # полный эволюционный алгоритм
    def evolve(self, progress_callback=None):
        # выгрузка параметров
        pop_size = int(self.params["POP_SIZE"])
        generations = int(self.params["GENERATIONS"])
        tournament = int(self.params["TOURNAMENT"])
        elite = int(self.params["ELITE"])
        p_cross = float(self.params["P_CROSS"])
        p_mut = float(self.params["P_MUT"])

        # сброс истории
        self.history = {"gen": [], "fitness": [], "time": []}

        # первоначальная популяция
        pop = []

        # случайные, но гармоничные мелодии в ладу эталона
        while len(pop) < pop_size:
            pop.append(self.random_harmonious_genome())

        # выбор лучшей особи и ее фитнеса
        best = self._clone(min(pop, key=self.fitness))
        best_fit = self.fitness(best)

        # фиксируем время
        t0 = time.time()
        for gen in range(generations):
            # сортируем популяцию и фиксируем лучшую особь
            scored = sorted(((self.fitness(g), g) for g in pop), key=lambda x: x[0])
            if scored[0][0] < best_fit:
                best_fit = scored[0][0]
                best = self._clone(scored[0][1])

            # выбираем элитарных особей в новое поколение
            new_pop = [self._clone(g) for _, g in scored[:elite]]

            while len(new_pop) < pop_size:
                # селекция: выбираем случайных особей и родителем становится лучший из выбранных
                t1 = min(random.sample(scored, tournament), key=lambda x: x[0])[1]
                t2 = min(random.sample(scored, tournament), key=lambda x: x[0])[1]

                # кроссовер: с некоторым шансом выполняем кроссовер, иначе берем родителя
                child = self.crossover(t1, t2) if random.random() < p_cross else self._clone(t1)

                # мутация: с некоторым шансом производим мутацию над несколькими нотами
                if random.random() < p_mut:
                    child = self.mutate(child)

                new_pop.append(child)

            # фиксируем новую популяцию
            pop = new_pop

            # фиксируем время и значение генов в кадом поколении
            elapsed = time.time() - t0
            self.history["gen"].append(gen)
            self.history["fitness"].append(scored[0][0])
            self.history["time"].append(elapsed)

            # вызов колбек-функции
            if progress_callback is not None:
                progress_callback(gen, scored[0][0], elapsed, generations)

        # возвращаем лучшую особь по результатам эволюции
        return best, best_fit
