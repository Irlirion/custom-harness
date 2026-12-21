<h1 align="center">custom-harness</h1>
<p align="center">CLI-агент для программирования с подгрузкой инструментов по запросу и автоматическим сжатием контекста.</p>
<p align="center">
  <a href="docs/design.md">Как устроен</a> ·
  <a href="specs/002-cli/results.md">Результаты E2B</a> ·
  <a href="docs/experiments.md">Эксперименты</a> ·
  <a href="https://chatgpt.com/s/cx_6b2923f76aa48191bf29bd528b2327e8">Обсуждение в ChatGPT</a>
</p>

### Быстрый старт

Понадобятся Python 3.12+, [uv](https://docs.astral.sh/uv/), Bash и модель с поддержкой вызова функций. По умолчанию агент ожидает в LM Studio на `127.0.0.1:1234` модель `google/gemma-4-e2b` с окном 8192 токена.

```sh
git clone https://github.com/Irlirion/custom-harness.git
cd custom-harness
uv sync --locked
uv run --locked python -m harness --cwd . 'Загрузи python_refactor и предложи план рефакторинга harness/context.py'
```

Команды требуют подтверждения. `--cwd` задаёт рабочую папку. Для изоляции используйте контейнер. Включайте `--yes` только внутри доверенной изоляции.

### Возможности

- Четыре постоянные функции открывают доступ к [22 скиллам и 8 инструментам](configs/extensions.toml).
- Перед переполнением окна агент сохраняет задачу, факты и последние ходы.
- Сервер и модель можно поменять через `--base-url`, `--model` или [конфигурацию](configs/harness.toml).

### Разработка

`make check` запускает Ruff, pytest и офлайн-проверку измерений. `make evidence` выводит сводку результатов.

[Спецификация](specs/002-cli/spec.md) · [План](specs/002-cli/plan.md) · [Правила проекта](AGENTS.md)
