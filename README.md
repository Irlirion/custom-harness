# custom-harness

Экспериментальный агент для задач программирования на Python 3.12+ с управлением зависимостями через uv.

**Статус** — локальная google/gemma-4-e2b прошла L1 (11/12). Длинные задачи и сравнение A–I впереди.

1. [Требования и критерии приёмки](specs/001-agent/spec.md)
2. [Варианты решения и план эксперимента](specs/001-agent/plan.md)
3. [Очередь работ](specs/001-agent/tasks.md)
4. [Правила для агентов](AGENTS.md)

Для подготовки окружения выполните `uv sync --locked`. Проверить версию интерпретатора можно через `uv run --locked python -V`.

[Как устроены Codex CLI, Grok Build, OpenCode, Pi и Claude Code](specs/001-agent/references.md)

[Гипотезы H1–H10 и критерии успеха](specs/001-agent/metrics.md)

## L1 · Каталог инструментов

[Ревью L0](specs/001-agent/review.md) · [Результаты L1 и воспроизведение](specs/001-agent/l1.md)

Проверить сохранённую серию без модели:

```sh
uv run --locked python -m benchmarks.l1.audit < specs/001-agent/data/l1.jsonl
```

Для живого запуска подставьте версию своей LM Studio:

```sh
uv run --locked python -m benchmarks.l1 runs/new.jsonl --server-version 0.4.32+3
```

[Настройки модели, лимиты и пороги](configs/local.toml), [каталог и инструкции](configs/catalog.toml), [исторические задания FC0](configs/protocol.toml) отделены от кода. Передайте другой TOML через `--config`. Пути к фикстурам задаются относительно него. Новый запуск использует случайный seed заданий, для повторения укажите `--seed`.

## L0 · Проверка протокола

- Без сети — `uv run --locked python -m unittest discover -s tests`.
- С запущенной Gemma в LM Studio на порту 1234 — `uv run --locked python -m benchmarks.function_calling`. Скрипт печатает по строке JSON на попытку и возвращает код 1 при недоборе порога [FC0](specs/001-agent/spec.md).

Для повторения FC0b добавьте `--concise`. Сохраните stdout каждой серии в отдельный JSONL. Для подсчёта допуска и токенов выполните `uv run --locked python -m benchmarks.report < runs/fc0.jsonl`, подставив путь к файлу своей серии.

[Результаты проверки Gemma](specs/001-agent/function-calling.md)

## Проверки Python

После `uv sync --locked` запустите `make check`. Команда проверяет lock-файл, линтинг, форматирование, офлайн-тесты и контрольный журнал L1. Для проверок не нужна запущенная модель.

- `make lint` проверяет код без автоисправлений.
- `make format` применяет безопасные исправления Ruff и форматирование. Просмотрите изменения через `git diff` и снова выполните `make check`.
- `make test` запускает тесты и аудит L1.

Настройки находятся в [pyproject.toml](pyproject.toml). Включены базовые проверки синтаксиса и имён, сортировка импортов, обновление конструкций Python, поиск типичных ошибок и лишних подавлений. [Практики для разработчиков](AGENTS.md#python-и-ruff) действуют и для тестов.

## Подготовка L2

[Измерения KV-кеша и ограничений телеметрии MLX](specs/001-agent/cache.md) доступны вместе с исходными счётчиками. Проверить опубликованные результаты можно без модели через `make check`.

Для генерации нового тестового проекта выполните `uv run --locked python -m benchmarks.refactor runs/refactor`. Генератор не перезаписывает существующую папку. Внутри только исходники, примеры и TASK.md. [Внешняя проверка](specs/001-agent/fixture.md) остаётся за пределами проекта.
