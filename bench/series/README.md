# Бенчмарк серий

Съёмки с Wikimedia Commons, размеченные по правилам серий ([docs/LABELING.md](../../docs/LABELING.md),
раздел 4). Снимков здесь нет — только их названия на Commons, время съёмки из EXIF и
номер серии каждого кадра. Превью скачивает `tools/series_bench.py fetch` в
`~/.cache/photoranker/bench` (или `$PHOTORANKER_BENCH_DIR`).

| Файл | Съёмка | Кадров | Серий | Автор, лицензия снимков |
|---|---|---|---|---|
| `nrw-2017-05-14.json` | Выборы в ландтаг NRW: штабы партий, телестудии (люди) | 150 | 78 | Olaf Kosinsky, CC BY-SA 3.0 de |
| `apolda-2017-06-13.json` | Landesgartenschau Apolda: парк, пруды, цветники | 117 | 100 | Olaf Kosinsky, CC BY-SA 3.0 de |

Формат: заголовок (название, автор, лицензия, источник, кто и когда размечал, оговорки,
спорные места — номера серий и причина) и список `frames` по времени съёмки — по кадру на
строку: `file` (название на Commons), `time` (EXIF с долями секунды), `series` (с 1, по
порядку появления). Тест `tests/test_series_bench.py` проверяет, что разметка следует
правилам: серия — непрерывный отрезок, номера по порядку, производных файлов
(«(cropped)») нет.

Оговорки: размечал один человек; на Commons лежат отобранные автором кадры, а не весь
поток камеры, поэтому серии короче, чем в настоящей съёмке. Пороги, подобранные здесь, —
предварительные: пересчитать на разметке команды.

Новая съёмка:

```bash
.venv/bin/python tools/series_bench.py init ИМЯ --prefix "начало названий файлов"
.venv/bin/python tools/series_bench.py fetch bench/series/ИМЯ.json
.venv/bin/python tools/series_bench.py sheets bench/series/ИМЯ.json   # листы по 36 кадров
# номера серий — в поле series каждого кадра; затем:
.venv/bin/python tools/series_bench.py eval bench/series/*.json
```
