"""Local protocol probe. Tools are fixtures, never shell commands."""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

MODEL = 'google/gemma-4-e2b'
URL = 'http://127.0.0.1:1234/v1/chat/completions'


def tool(name, description, *keys):
    schema = dict(type='object', properties={k: {'type': 'string'} for k in keys},
                  required=list(keys), additionalProperties=False)
    return dict(type='function', function=dict(name=name, description=description, parameters=schema))


DIRECT = [tool('lookup', 'Получить код сборки по имени.', 'name'),
          tool('list_jobs', 'Список заданий проекта.', 'project')]
LAZY = [tool('search', 'Найти инструмент по ключевым словам.', 'query'),
        tool('load', 'Загрузить схему инструмента по ID.', 'id'),
        tool('invoke', 'Вызвать загруженный инструмент.', 'id', 'value')]
LOOKUP = ('lookup', {'name': 'alpha'}, 'Code: K91Q')
TASK = 'Получи код сборки alpha. Верни только сам код.'
CASES = {
    'direct': (TASK, DIRECT, [LOOKUP], 'K91Q'),
    'recovery': (TASK + ' При ошибке исправь запрос.', DIRECT, [
        ('lookup', {'name': 'alpha'}, 'Invalid name. Use project/name. Project is jade.'),
        ('lookup', {'name': 'jade/alpha'}, 'Code: K91Q')], 'K91Q'),
    'discovery': ('Найди инструмент получения кода сборки, загрузи его и вызови для alpha. '
                  'Верни только сам код.', LAZY, [
        ('search', None, 'Build code lookup. ID: ci_83'),
        ('load', {'id': 'ci_83'}, 'Use invoke with id ci_83 and value equal to the build name.'),
        ('invoke', {'id': 'ci_83', 'value': 'alpha'}, 'Code: K91Q')], 'K91Q'),
    'no_tool': ('Ответь только OK без обращения к инструментам.', DIRECT, [], 'OK'),
}


def request(messages, tools):
    payload = dict(model=MODEL, messages=messages, tools=tools, tool_choice='auto',
                   temperature=0.1, max_tokens=1024)
    req = urllib.request.Request(URL, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def concise_reply(reply):
    if reply.startswith('Code: '):
        return reply.removeprefix('Code: ')
    if reply.startswith('Invalid name.'):
        return ('Ошибка имени. Повтори lookup, добавив префикс jade/ к исходному имени. '
                'Пример: beta → jade/beta. Сохрани исходное имя после слеша.')
    return reply


def run_case(case, trial, send=request, *, concise=False):
    task, tools, expected, answer = CASES[case]
    messages = [dict(role='system', content='Для внешних данных используй инструменты. '
                     'Вызывай по одному инструменту за ход. Не выдумывай результаты.'),
                dict(role='user', content=task)]
    steps = []
    result = dict(variant="concise" if concise else "original", case=case, trial=trial, ok=False, steps=steps)
    for index in range(len(expected) + 1):
        start = time.monotonic()
        step = {}
        steps.append(step)
        try:
            data = send(messages, tools)
            choice = data['choices'][0]
            m = choice['message']
            finish = choice['finish_reason']
            step.update(usage=data.get('usage'), finish=finish)
            calls = m.get('tool_calls') or []
            if finish == 'length':
                raise ValueError('truncated')
            if index == len(expected):
                if calls or finish != 'stop' or (m.get('content') or '').strip() != answer:
                    raise ValueError('bad_final')
                result['ok'] = True
                break
            if len(calls) != 1 or finish not in ('tool_calls', 'stop'):
                raise ValueError('expected_one_call')
            call = calls[0]
            fn = call['function']
            if call['type'] != 'function' or not isinstance(call['id'], str) or not call['id']:
                raise ValueError('bad_call')
            name, args, reply = expected[index]
            if fn['name'] != name:
                raise ValueError('wrong_tool')
            step['tool'] = name
            actual = json.loads(fn['arguments'])
            if name == 'search':
                if not isinstance(actual, dict) or set(actual) != {'query'} or not isinstance(
                        actual['query'], str) or not actual['query'].strip():
                    raise ValueError('bad_search')
            elif actual != args:
                raise ValueError('wrong_arguments')
            if concise:
                reply = concise_reply(reply)
            messages.extend([dict(role='assistant', content=m.get('content'), tool_calls=calls),
                             dict(role='tool', tool_call_id=call['id'], content=reply)])
        except urllib.error.HTTPError as e:
            result['error'] = f'HTTP_{e.code}'
            break
        except (json.JSONDecodeError, KeyError, TypeError, IndexError, AttributeError, OSError) as e:
            result['error'] = type(e).__name__
            break
        except ValueError as e:
            result['error'] = str(e)
            break
        finally:
            step['seconds'] = round(time.monotonic() - start, 3)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--concise', action='store_true', help='Use FC0b tool responses')
    options = parser.parse_args()
    passed = True
    for trial in range(1, 4):
        for case in CASES:
            row = run_case(case, trial, concise=options.concise)
            print(json.dumps(row), flush=True)
            passed &= row['ok']
    sys.exit(0 if passed else 1)
