"""Local-only manuscript tables for the fixed roster. Never export these tables to git."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .io import log, read, rows, save, sha256
from .ranking import order, validate_roster


def number(x, digits=3):
    return "—" if x is None else f"{float(x):.{digits}f}".replace(".", ",")


def ci(v, scale=1., digits=3):
    a, b = v["low"], v["high"]
    if a is None or b is None:
        return "—"
    return f"[{number(float(a)*scale, digits)} … {number(float(b)*scale, digits)}]"


def table(head, data):
    return "\n".join(["| "+" | ".join(map(str, row))+" |" for row in [head, ["---"]*len(head), *data]])


def csvfile(path, records):
    records = list(records)
    with path.open("x", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def plot(path, records):
    order_s = sorted(records, key=lambda x: -x["linked_accuracy"])
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="540" viewBox="0 0 1000 540">',
             '<rect width="1000" height="540" fill="#fff"/>',
             '<g font-family="Segoe UI, Arial, sans-serif" font-size="16" fill="#173749">',
             '<text x="32" y="42" font-size="25" font-weight="bold">Watkins · доля верных ответов</text>',
             '<text x="32" y="76">1 579 записей · 29 видов · 146 лент</text>',
             '<circle cx="550" cy="70" r="7" fill="#08665b"/><text x="566" y="76">Разбиение по лентам</text>',
             '<circle cx="790" cy="70" r="7" fill="#cf6022"/><text x="806" y="76">По клипам</text>']
    for i in range(11):
        x = 214+73*i
        parts.append(f'<path d="M{x} 115 V492" stroke="#dce4e7"/>')
        parts.append(f'<text text-anchor="middle" x="{x}" y="107" fill="#455b67">{i*10}%</text>')
    for i, r in enumerate(order_s):
        y = 142+47*i
        a, b = r["linked_accuracy"], r["clip_accuracy"]
        x, z = 214+730*a, 214+730*b
        parts.append(f'<text x="32" y="{y+5}">{escape(r["model"])}</text>')
        parts.append(f'<path d="M{x} {y} H{z}" stroke="#a8b8c3" stroke-width="3"/>')
        for k, value, color, shift in [(x,a,"#08665b",-13), (z,b,"#b9511b",13)]:
            anchor = "end" if shift < 0 else "start"
            parts.append(f'<circle cx="{k}" cy="{y}" r="7" fill="{color}"/>')
            parts.append(f'<text x="{k+shift}" y="{y+5}" text-anchor="{anchor}" fill="{color}">{number(100*value,1)}%</text>')
    parts.append('<text x="32" y="522" fill="#526975">Одни и те же клипы. Состав групп меняется до обучения и выбора слоя.</text></g></svg>')
    path.write_text("\n".join(parts)+"\n", encoding="utf-8", newline="\n")


def build(a):
    inputs = {}
    def register(p, expected=None):
        digest = sha256(p)
        if expected and digest != expected:
            raise ValueError("changed product "+p.name)
        inputs[str(p)] = digest
        return p

    meta = read(register(a.panel/"internal.json"))
    if not meta["internal_only"] or meta["primary_ranking"] is not None:
        raise ValueError("scope change")
    roster = meta["models"]
    validate_roster(roster)
    for k, digest in meta["files"].items():
        register(a.panel/(k+(".npz" if k == "paired" else ".jsonl")), digest)
    panel = list(rows(a.panel/"panel_A.jsonl"))
    variants = {r["variant"] for r in panel}
    lookup = {(r["model"], r["variant"]):r for r in panel}
    if len(lookup) != len(panel) or len(panel) != len(roster)*len(variants):
        raise ValueError("incomplete model matrix")
    base = [lookup[n, "base"] for n in roster]
    metrics = np.array([r["metrics"] for r in base])
    _, scores, places = order(metrics, True)
    np.testing.assert_allclose(scores, [r["score"] for r in base])
    np.testing.assert_allclose(places, [r["rank"] for r in base])
    species = {(r["model"], r["grouping"]):r for r in rows(a.panel/"species_sensitivity.jsonl")}
    cov = {r["model"]:r for r in rows(a.panel/"coverage.jsonl")}
    spread = {r["model"]:r for r in rows(a.panel/"uncertainty.jsonl")}
    audit = read(register(a.timing/"audit.json"))
    timing = {}
    for part in ("panel_B", "timing_central_token"):
        f = register(a.timing/(part+".csv"), audit["outputs"][part])
        for r in csv.DictReader(f.open(encoding="utf-8")):
            k = (r["model"], r["source"], r["probe"])
            if k in timing and timing[k] != r:
                raise ValueError("timing table disagreement")
            timing[k] = r
    reference, = list(csv.DictReader(register(a.perch/"watkins_species_reference.csv").open(encoding="utf-8")))
    home = a.out
    home.mkdir(exist_ok=True, parents=True)
    field = {k: read(register(root/f"internal_{k}.json")) for k,root in
             [("A",a.field), ("B",a.nested), ("C",a.nested)]}
    values, clicks, tapes, sensitivity, transfer, probes = [], [], [], [], [], []
    names = [r["model"] for r in sorted(base, key=lambda r:r["rank"])]
    for n in names:
        r = lookup[n, "base"]
        d, w, o, s, k = r["metrics"]
        if cov[n]["primary_D"] is not None or cov[n]["primary_W"] is not None:
            raise ValueError("annotation scope changed")
        np.testing.assert_allclose([field["A"][n]["O"], field["A"][n]["K"],species[n,"tapes"]["estimate"]], [o,k,s])
        values.append(dict(model=n, rank=r["rank"], score=r["score"], D_sensitivity=d,
                           W_sensitivity=w, O=o, S=s, K=k, **{q:v for q,v in spread[n].items() if q!="model"}))
        clips = species[n,"clips"]["estimate"]
        delta = species[n,"clips_minus_tapes"]
        tapes.append(dict(model=n, linked_accuracy=s, clip_accuracy=clips,
                          difference=delta["estimate"], low=delta["low"], high=delta["high"]))
        da, wa = lookup[n,"event_ap"]["metrics"][:2]
        clicks.append(dict(model=n, known_recall_DW=cov[n]["D_recall"], known_recall_WD=cov[n]["W_recall"],
                           conditional_f1_DW=d, conditional_f1_WD=w, conditional_ap_DW=da, conditional_ap_WD=wa))
        transfer.append(dict(model=n, **{f"{t}_{m}":field[t][n][m] for t in "ABC" for m in ("O","K","AP")}))
        for src in "DW":
            middle = timing[n,src,"middle_minus_last"]
            probes.append(dict(model=n, source=src, target=middle["target"], n=int(middle["n"]),
                               input=float(timing[n,src,"input"]["estimate"]) if (n,src,"input") in timing else None,
                               **{p:float(timing[n,src,p]["estimate"]) for p in
                                  ("quarter","middle","three_quarter","last","middle_minus_last")},
                               low=float(middle["low"]), high=float(middle["high"])))
    for variant, v in meta["comparisons"].items():
        sensitivity.append(dict(variant=variant, **v))
    for filename, data in [("internal_ranks",values),("species",tapes),("clicks",clicks),("variants",sensitivity),
                           ("field",transfer),("timing",probes)]:
        csvfile(home/(filename+".csv"), data)
    plot(home/"species.svg", tapes)
    best_s = max(values, key=lambda r:r["S"])
    shift = [100*t["difference"] for t in tapes]
    h = meta["comparisons"]["clips"]
    un = meta["undefined_bootstrap"]
    obs = meta["undefined_leaveout"]
    lines = [
        "# MarineMammalBench v3 · результаты готовых энкодеров",
        "**Внутренний материал команды. Не публиковать и не пересылать вне проекта.** "
        "Содержит показатели полевых данных с ограниченным доступом. Здесь собраны только результаты готовых моделей. "
        "Сравнение трёх обучаемых полос требует отдельных финальных весов.",
        "## Что показал эксперимент",
        f"На одних и тех же записях Watkins разбиение по клипам повышает оценку accuracy на {number(min(shift),1)}–{number(max(shift),1)} п. п. у всех {len(roster)} моделей. "
        f"При переносе на другие ленты лучший наблюдаемый результат у {best_s['model']} ({number(best_s['S'])}). "
        f"Замена разбиения меняет порядок {h['inversions']} из {h['pairs']} пар в условном общем зачёте. "
        "Более близкие условия записи в обучении и тесте могут облегчать задачу. Из этой разницы нельзя выделить вклад отдельного акустического фактора.",
        "## 1. Виды Watkins",
        "Внешняя проверка удерживает связанные ленты. Выбор слоя и регуляризации выполняется внутри обучения каждого фолда. "
        "Интервал показывает парную разность по тем же лентам. Значения accuracy даны от 0 до 1.",
        "![Точность при двух разбиениях](species.svg)",
        table(["Энкодер","Ленты","Клипы","Разность, п. п.","95% интервал, п. п."],
              [[t["model"],number(t["linked_accuracy"]),number(t["clip_accuracy"]),number(t["difference"]*100,1),ci(t,100,1)]
               for t in sorted(tapes,key=lambda t:-t["linked_accuracy"])]),
        f"Отдельный ориентир Perch 2.0 на тех же лентах даёт accuracy {number(reference['accuracy'])} и macro-F1 {number(reference['macro_f1'])}. "
        "Задачи BEANS использовались при выборе модели. Поэтому Perch исключён из общего зачёта.",
        "## 2. Щелчки кашалота",
        "D → W означает обучение в Dominica и проверку на 38 WAV Watkins. W → D означает обучение на Watkins и проверку на 8 WAV Dominica. "
        "Для W → D усреднены десять исходных разбиений. Для обоих направлений использованы три фиксированных seed головы. "
        "Допуск составляет ±20 мс. При калибровке учитывались только исходные записи.",
        "**Источник не подтвердил сплошное покрытие.** Полнота относится к известным меткам. "
        "По договорённости о доверии данным дополнительно рассчитаны F1 и AP при допущении, что вне меток других событий нет. "
        "Пропущенный разметчиком щелчок при таком расчёте может попасть в ложные срабатывания. "
        "Основные F1 и AP при строгом требовании подтверждённого покрытия остаются неопределёнными.",
        table(["Модель","Полнота D→W","Полнота W→D","F1* D→W","F1* W→D","AP* D→W","AP* W→D"],
              [[c["model"],*[number(x) for x in list(c.values())[1:]]] for c in clicks]),
        "Звёздочка отмечает условную оценку на полной длине WAV. Запись 19720806a включена только при широком допуске с нулевым сдвигом. "
        "Согласие экспертов по 200 точкам проверяется отдельно. Оно характеризует точность времени и не устанавливает полноту покрытия.",
        "## 3. Время внутри 160-мс ячейки",
        "Одна общая выборка для всех моделей. В каждой ячейке ровно одна известная отметка. "
        "Сбалансированная точность показывает, как часто правильно определена четверть ячейки с усреднением по четырём классам. "
        "Ориентир для равномерного угадывания равен 0,25. Последний столбец даёт 95% интервал разности среднего и последнего слоёв.",
        table(["Модель","Перенос","Ячеек","Вход","¼","½","¾","Последний","95% интервал Δ"],
              [[t["model"],t["source"]+"→"+t["target"],t["n"],
                *[number(t[k]) for k in ("input","quarter","middle","three_quarter","last")],ci(t)]
               for t in probes]),
        "Прочерк во входной пробе означает, что она предусмотрена только для трёх моделей с крупной сеткой. "
        "Анализ относится к положению известного щелчка. Для подстановки фонового контекста из того же WAV нет подтверждённых непрерывных участков фона. "
        "Причинный вывод о влиянии контекста по этим результатам сделать нельзя.",
        "## 4. Полевые записи · только для команды",
        "Оценка A переносит классификатор из каталога. В B использованы только полевые данные обучающих дней. "
        "В C обучение на этих днях начинается с каталожных весов. Внешний цикл B и C поочерёдно удерживает один из десяти дней. "
        "O показывает F1 присутствия по времени. K показывает macro-F1 типа на эталонных границах 11 классов.",
        table(["Модель","O A","K A","O B","K B","O C","K C"],
              [[t["model"],*[number(t[f"{z}_{m}"]) for z in "ABC" for m in ("O","K")]] for t in transfer]),
        "## 5. Условный сводный результат",
        "В расчёте использованы места по двум условным F1 щелчков, полевым O и K режима A и accuracy видов S по лентам. "
        "Веса мест D, W, O, S, K составляют 1/12, 1/12, 1/6, 1/3 и 1/3. Меньшая взвешенная сумма соответствует более высокому месту. "
        "Это анализ чувствительности с допущением полной разметки. Для основного рейтинга данных о покрытии недостаточно.",
        table(["Модель","Место*","Сумма*","95% интервал места K10","Доля первых мест K10"],
              [[r["model"],number(r["rank"],1),number(r["score"]),ci(r,1,1),number(r["first_share"])] for r in values]),
        f"Точечный результат использует 11 полевых классов. Из-за редкого класса неопределённость оценена отдельно для версии с 10 классами. "
        f"Из 10 000 совместных повторов бутстрэпа неопределены {un}. В анализе с исключением одной группы неопределены {obs} из {sum(meta['groups'].values())}. "
        "Неопределённые повторы сохранены без замены. Ранги и интервалы рассчитаны условно на обученных весах.",
        "### Изменения относительно основного варианта чувствительности",
        table(["Вариант","Пар","Инверсий","Связок","τ-b"],
              [[r["variant"],r["pairs"],r["inversions"],r["ties"],number(r["tau_b"])] for r in sensitivity]),
        "Здесь native означает собственную сетку, clips — разбиение по клипам, event_ap и time_ap — замену соответствующего F1 на AP, "
        "without_field — исключение обеих полевых компонент. Для сравнения допусков используйте strict_vs_control37 на общей выборке.",
        "### Парная разность OceanBEATs минус BEATs",
        table(["Показатель","Разность","95% интервал","Определено"],
              [[r["component"],number(r["difference"]),ci(r),r["defined"]]
               for r in rows(a.panel/"ocean_minus_beats.jsonl")]),
        "Знак разности относится к исходным метрикам. Преимущество на одной задаче не переносится автоматически на другие.",
        "## Файлы проверки",
        "Таблицы CSV сохраняют исходную точность. В manifest.json указаны версии и хеши использованных файлов. "
        "Решения о порогах, фолдах и исходных весах хранятся в каталогах прогонов. Для публикации требуется отдельная проверка доступа.",
    ]
    path = home/"REPORT.md"
    path.write_text("\n\n".join(lines)+"\n", encoding="utf-8", newline="\n")
    products = {p.name:sha256(p) for p in home.iterdir() if p.suffix in (".csv",".md",".svg")}
    if len(products) != 8:
        raise ValueError("missing private product")
    save(home/"manifest.json", dict(internal_only=True, inputs=inputs, outputs=products,
                                   routine=sha256(Path(__file__)), models=roster))
    log("private_tables", products=len(products), models=len(roster), sha256=sha256(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("panel", "timing", "perch", "field", "nested", "out"):
        parser.add_argument(key, type=Path)
    build(parser.parse_args())
