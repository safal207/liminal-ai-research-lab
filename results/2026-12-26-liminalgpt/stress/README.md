# LIMINALGPT — Stress test feedback switcher (26.12.2026)

**Результат:** переключатель сохранён как исследовательский кандидат, а не новый стандарт. В условиях чистой немедленной обратной связи он прошёл поставленный критерий при 100% и 50% наблюдаемых результатов, но при 25% и 10% нарушил ограничение спокойного режима. Все 24 ненулевые комбинации улучшают среднюю MSE в целом и на повторных переходах, но только 8/24 проходят защитный порог. Все шесть без обратной связи дают точную базу. Данные не позволяют утверждать, что редкая обратная связь уже экономит вычисления: предикторы все ещё работают и получают истинную цель после каждого прогноза; ограничена только информация, доступная переключателю.

## Чистая обратная связь без задержки (Δ MSE относительно global_both)

| Частота | Полная | Повторные смены | Худший тихий режим | Решение |
|---|---:|---:|---:|---|
| 100% | −3,313% | −5,278% | +0,319% | PASS |
| 50% | −3,040% | −4,867% | +0,843% | PASS |
| 25% | −2,655% | −4,299% | +1,852% | FAIL (1/21) |
| 10% | −1,714% | −2,916% | +4,575% | FAIL (2/21) |
| 0% | 0 | 0 | 0 | Fallback, не выигрыш |

100% без шума, задержка 4: −2,406% полная, −3,782% повторные, worst quiet +0,575% (PASS). Задержка 16: −4,139%, −6,776%, +1,173% (FAIL). Наихудшее нарушение quiet у 10%, задержка 16, чистая ОС (+5,227%). При некоторых условиях 10% ошибок знака случайно ослабляют чрезмерную уверенность; это не рекомендация намеренно вносить ошибки. Варианты оцениваются на одних и тех же повторяющихся искусственных режимах.

## Доказательства

Порог α=.05, θ=.15 заморожен из предыдущего теста. 64 новых paired seed × 21 condition = 1344 уникальных траекторий; 30 стресс-вариантов и 4 baseline используют одинаковые траектории. Seed не превращаются в независимые наблюдения при повторном прогоне вариантов. 1000 парных bootstrap-выборок по целым seed. Предзаданный критерий является screening по среднему и худшему среднему quiet, а не гарантией на всех возможных выборках или приложения. Два запуска на одном точном наборе исходников и seed дали согласованные ключевые числа. Локальный replay сохранил NPZ: массивы results [21,3,64,34] и usage [21,3,64,30]; три окна full, repeat, quiet, 714 строк агрегатов по условиям. Для stable repeat NaN (окно отсутствует). NPZ содержит оконные потери по seed, а не каждый прогноз. Независимый пересчёт совпал с выводом log; zero-feedback equality verified; causal delivery smoke passed. Исходная ошибка NumPy advanced indexing обнаружена smoke-test до первого полного запуска, исправлены только два индексирования, спецификация не изменилась.

## Следующая гипотеза
Старый EMA-score замораживается при отсутствии новой обратной связи. Добавить **старение доверия**: по мере истечения времени с последней достоверной метки возвращать fast-gate к safe baseline, и/или учесть возраст полученной метки. Сравнить с текущим замороженным правилом и глобальной базой; калибровать на других seed и проверить на новых seed, при одинаковой частоте/задержке/шуме. Проверить безрезультатную обратную связь и ситуацию, когда быстрое состояние исчезает. Цель: вернуть worst quiet ≤1% при 10–25% feedback и сохранить выигрыш full/repeat; проверить объём дополнительной памяти и реальную latency. Отдельно нужен настоящий sparse-label тест всех предикторов и политика, при которой дорогой предиктор не вычисляется на каждом шаге.

## Reproduction
- `source/` snapshot dependency closure at exact Git commit `411bb49e75d824675915da659666f8af06644ea1`, all 42 frozen hash checks and u.load passed; weights SHA256 listed in PROTOCOL.md. Not a complete repository or publication.
- Python 3.12 plus NumPy 2.3.5. `python stress.py > run.log 2>&1`, then `python summarize.py > verification.log` generates summary.csv and per_condition.csv.
- `stress_raw.npz`: actual root replay arrays with config/seed/condition labels. `summary.csv`, `per_condition.csv`: derived results. `run.log`: original fresh root replay. `verification.log`: independent raw recomputation and compact results.
- No paid API/GPU, no changes to main, no training or inference acceleration claimed. Simulation evaluates historical predictor loss rather than language model quality.

Repository packaging: source snapshot duplication omitted because this PR is stacked directly on exact simulator commit `411bb49e75d824675915da659666f8af06644ea1`. The executable loader chooses `source/experiments` in standalone archives or repository `experiments/` in this checkout; experiment logic unchanged. The source loader verifies frozen hashes.
