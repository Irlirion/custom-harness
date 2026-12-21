# custom-harness

Экспериментальный агент для задач программирования на Python 3.12+ с управлением зависимостями через uv.

**Статус** — локальная google/gemma-4-e2b прошла проверку FC0b. Длинные задачи и сравнение A–I впереди.

1. [Требования и критерии приёмки](specs/001-agent/spec.md)
2. [Варианты решения и план эксперимента](specs/001-agent/plan.md)
3. [Очередь работ](specs/001-agent/tasks.md)
4. [Правила для агентов](AGENTS.md)

Для подготовки окружения выполните `uv sync --locked`. Проверить версию интерпретатора можно через `uv run --locked python -V`.

[Как устроены Codex CLI, Grok Build, OpenCode, Pi и Claude Code](specs/001-agent/references.md)

[Гипотезы H1–H10 и критерии успеха](specs/001-agent/metrics.md)

## Локальная проверка

- Без сети — `uv run --locked python -m unittest discover -s tests`.
- С запущенной Gemma в LM Studio на порту 1234 — `uv run --locked python -m benchmarks.function_calling`. Скрипт печатает по строке JSON на попытку и возвращает код 1 при любом провале. Допуск к пилоту оценивается по [FC0](specs/001-agent/spec.md) отдельно.

Для повторения FC0b добавьте `--concise`. Сохраните stdout каждой серии в отдельный JSONL. Для подсчёта допуска и токенов выполните `uv run --locked python -m benchmarks.report < runs/fc0.jsonl`, подставив путь к файлу своей серии.

[Результаты проверки Gemma](specs/001-agent/function-calling.md)
