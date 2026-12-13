"""Интерактивный учебный классификатор вымышленных примеров DDXPlus."""
import argparse
import json
from pathlib import Path
from random import randrange

import pandas as pd
from integration import SyntheticClassifier, load_test

ROOT = Path(__file__).resolve().parent
COMMON = {
    'E_91': 'Повышенная температура',
    'E_201': 'Кашель',
    'E_66': 'Одышка или выраженное затруднение дыхания',
    'E_181': 'Заложенность носа или прозрачные выделения из носа',
    'E_97': 'Боль в горле',
    'E_53': 'Боль, связанная с причиной обращения',
    'E_89': 'Постоянная усталость или сон без ощущения отдыха',
    'E_144': 'Распространённая мышечная боль',
    'E_148': 'Тошнота или позывы к рвоте',
    'E_129': 'Кожные поражения, покраснение или другие связанные изменения кожи',
    'E_77': 'Кашель с окрашенной или более обильной мокротой',
    'E_214': 'Свистящий звук при выдохе',
}
EXTRA_RU = {
    'E_55': 'Локализация боли', 'E_57': 'Распространение боли',
    'E_54': 'Характер боли', 'E_56': 'Интенсивность боли',
    'E_58': 'Точность локализации боли', 'E_59': 'Скорость возникновения боли',
    'E_130': 'Цвет сыпи', 'E_131': 'Шелушение кожных поражений',
    'E_132': 'Степень припухлости сыпи', 'E_133': 'Локализация поражения',
    'E_134': 'Интенсивность боли от сыпи', 'E_135': 'Размер поражения больше 1 см',
    'E_136': 'Интенсивность зуда', 'E_152': 'Локализация отёка',
    'E_204': 'Поездки за пределы страны за последние 4 недели',
    'E_79': 'Курение сигарет', 'E_82': 'Головокружение или предобморочное состояние',
    'E_50': 'Значительное усиление потоотделения',
}
RU = {**COMMON, **EXTRA_RU}


def read_int(prompt, low, high):
    while True:
        try:
            value = int(input(prompt).strip())
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print(f'Введите целое число от {low} до {high}.')


class Questionnaire:
    """Новый демонстрационный кодировщик на основе схемы модели, не оригинальный pipeline."""
    def __init__(self, clf, root=ROOT):
        self.clf = clf
        with open(Path(root) / 'data/release_evidences.json', encoding='utf-8') as f:
            self.metadata = json.load(f)
        self.groups = {}
        for col in clf.columns:
            if col in ('AGE', 'SEX_M', 'n_symptoms'):
                continue
            code, sep, value = col.partition('_@_')
            self.groups.setdefault(code, {})[value if sep else None] = col
        if set(self.groups) != set(self.metadata):
            raise ValueError('Словарь вопросов не соответствует схеме модели')
        for code, group in self.groups.items():
            kind = self.metadata[code]['data_type']
            if kind == 'B' and set(group) != {None}:
                raise ValueError(f'Неправильный бинарный признак: {code}')
            if kind in ('C', 'M') and (None in group or not set(group) <= set(map(str, self.metadata[code]['possible-values']))):
                raise ValueError(f'Неправильные категории: {code}')
            if kind not in ('B', 'C', 'M'):
                raise ValueError(f'Неизвестный тип признака: {kind}')

    def title(self, code):
        return RU.get(code, self.metadata[code]['question_en'])

    def options(self, code):
        values = list(self.groups[code])
        if all(v is not None and v.isdigit() for v in values):
            values.sort(key=int)
        return values

    def value_label(self, code, value):
        info = self.metadata[code]['value_meaning'].get(value, {})
        label = info.get('en', str(value))
        return {'Y': 'Да', 'N': 'Нет', 'NA': 'Не применимо', 'nowhere': 'Нигде'}.get(label, label)

    def encode(self, age, sex_m, answers):
        if not isinstance(age, int) or not 0 <= age <= 109 or sex_m not in (0, 1):
            raise ValueError('Неверные параметры вымышленного объекта')
        row = dict.fromkeys(self.clf.columns, 0)
        row['AGE'], row['SEX_M'] = age, sex_m
        for code, values in answers.items():
            if code not in self.groups:
                raise ValueError(f'Неизвестный признак: {code}')
            kind = self.metadata[code]['data_type']
            vals = list(values)
            if len(set(vals)) != len(vals) or not set(vals) <= set(self.groups[code]):
                raise ValueError(f'Недопустимые значения: {code}')
            if kind != 'M' and len(vals) > 1:
                raise ValueError(f'Допустимо только одно значение: {code}')
            for value in vals:
                row[self.groups[code][value]] = 1
        # Для ручного примера считаем активные закодированные свидетельства.
        # Это не доказательство идентичности исходной предобработке DDXPlus.
        row['n_symptoms'] = sum(row[c] for group in self.groups.values() for c in group.values())
        return self.clf.validate(pd.DataFrame([row], columns=self.clf.columns))

    def ask(self, code, answers):
        kind = self.metadata[code]['data_type']
        print(f'\n[{code}] {self.title(code)}')
        if kind == 'B':
            while True:
                value = input('У вымышленного объекта: 1 — есть, 0 — нет, Enter — пропустить: ').strip()
                if value in ('0', '1', ''):
                    answers[code] = [None] if value == '1' else []
                    return
                print('Введите 0, 1 или Enter.')
        options = self.options(code)
        for i, v in enumerate(options, 1):
            print(f' {i}. {self.value_label(code, v)} [{v}]')
        prompt = ('Номера вариантов через запятую' if kind == 'M' else 'Номер варианта')
        while True:
            raw = input(prompt + ' (0 или Enter — пропустить): ').strip()
            if raw in ('', '0'):
                answers[code] = []
                return
            try:
                indices = [int(x.strip()) for x in raw.split(',')]
                if (not all(1 <= i <= len(options) for i in indices)
                    or (kind == 'C' and len(indices) != 1)
                    or len(indices) != len(set(indices))):
                    raise ValueError
                answers[code] = [options[i-1] for i in indices]
                return
            except ValueError:
                print('Некорректный выбор. Попробуйте ещё раз.')

    def search(self, term):
        term = term.casefold().strip()
        return [code for code in self.groups if term in code.casefold()
                or term in self.title(code).casefold()
                or term in self.metadata[code]['question_en'].casefold()]

    def select_question(self, answers, codes):
        if not codes:
            print('Ничего не найдено. Попробуйте английское название или код E_...')
            return
        for i, code in enumerate(codes, 1):
            mark = ' *' if answers.get(code) else ''
            print(f'{i:3}. [{code}] {self.title(code)}{mark}')
        idx = read_int('Номер вопроса (0 — назад): ', 0, len(codes))
        if idx:
            self.ask(codes[idx-1], answers)


def show_result(clf, X, y, index):
    ranking = clf.rank_prepared(X.iloc[[index]], k=3)
    reference = int(y.iloc[index])
    predicted = int(ranking.iloc[0].class_id)
    print('\n' + '=' * 64)
    print(f'Синтетический объект № {index}')
    print(f'Эталонный класс: {clf.labels[reference]}')
    print(f'Предсказание:    {clf.labels[predicted]}')
    print('Результат:       ' + ('Верно' if predicted == reference else 'Ошибка'))
    for item in ranking.itertuples(index=False):
        print(f'  {item.rank}. {item.class_name} — {item.model_score:.2%}')
    print('Оценки модели на синтетических данных, не медицинские вероятности.')


def manual_demo(clf):
    print('\nРучной ввод учебного ВЫМЫШЛЕННОГО примера.')
    print('Не вводите свои симптомы или сведения о реальных людях.')
    print('Модель обучена на синтетических данных и не предназначена для диагностики.')
    if input('Создать вымышленный пример? (1 — да, 0 — назад): ').strip() != '1':
        return
    q = Questionnaire(clf)
    age = read_int('Возраст вымышленного объекта (0–109): ', 0, 109)
    sex = read_int('Код пола вымышленного объекта (0 — F, 1 — M): ', 0, 1)
    answers = {}
    print('\nОсновные вопросы (Enter — пропустить):')
    for code in COMMON:
        q.ask(code, answers)
    while True:
        print('\n1 — Найти и добавить/изменить вопрос (русский, английский или E_...)')
        print('2 — Показать все 223 вопроса и выбрать один')
        print('3 — Показать введённые активные свидетельства')
        print('4 — Классифицировать вымышленный пример')
        print('0 — Отмена, назад в меню')
        choice = input('Действие: ').strip()
        if choice == '0':
            return
        if choice == '1':
            term = input('Поиск: ').strip()
            if term:
                q.select_question(answers, q.search(term))
        elif choice == '2':
            q.select_question(answers, list(q.groups))
        elif choice == '3':
            for code, values in answers.items():
                if values:
                    desc = ', '.join(q.value_label(code, v) if v is not None else 'Да' for v in values)
                    print(f'[{code}] {q.title(code)}: {desc}')
            print('Активных закодированных свидетельств:', sum(map(len, answers.values())))
        elif choice == '4':
            row = q.encode(age, sex, answers)
            if row.iloc[0]['n_symptoms'] == 0:
                print('Добавьте хотя бы одно свидетельство для учебного примера.')
                continue
            ranking = clf.rank_prepared(row, k=3)
            print('\n' + '=' * 64)
            print('ВЫМЫШЛЕННЫЙ ПРИМЕР — результат демонстрации классификатора')
            print(f'Предсказанный класс датасета: {ranking.iloc[0].class_name}')
            print('Три наиболее высоко ранжированных класса:')
            for item in ranking.itertuples(index=False):
                print(f'  {item.rank}. {item.class_name}')
            print('Эталонной метки у созданного вручную примера нет.')
            print('Не диагноз. Качество на произвольно заданных признаках неизвестно.')
            print('Неотмеченные признаки закодированы нулями; неизвестное не равно отсутствующему.')
            print('=' * 64)
            return
        else:
            print('Нет такого пункта.')


def interactive_menu(clf, X, y):
    while True:
        print('\n1 — Ввести признаки вымышленного примера вручную')
        print('2 — Выбрать готовый тестовый объект по номеру')
        print('3 — Выбрать случайный тестовый объект')
        print('4 — Рассчитать точность на тестовой подвыборке')
        print('0 — Выход')
        choice = input('Выберите действие: ').strip()
        if choice == '0':
            print('Работа завершена.')
            return
        if choice == '1':
            manual_demo(clf)
        elif choice == '2':
            index = read_int(f'Номер объекта (0–{len(X)-1}): ', 0, len(X)-1)
            show_result(clf, X, y, index)
        elif choice == '3':
            show_result(clf, X, y, randrange(len(X)))
        elif choice == '4':
            prediction = clf.classify_prepared(X).predicted_id.to_numpy()
            correct = int((prediction == y.to_numpy()).sum())
            print(f'Верных ответов: {correct} из {len(y)}; Accuracy: {correct/len(y):.2%}')
        else:
            print('Нет такого пункта меню.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--row', type=int, help='Номер готового синтетического объекта')
    args = parser.parse_args()
    print('DDXPlus / CatBoost — учебная демонстрация, не диагностика.')
    try:
        clf = SyntheticClassifier()
        X, y = load_test()
        print(f'Модель загружена: {len(X)} объектов, {len(clf.columns)} признаков, {len(clf.labels)} классов.')
        if args.row is not None:
            if not 0 <= args.row < len(X):
                parser.error(f'Номер должен быть от 0 до {len(X)-1}')
            show_result(clf, X, y, args.row)
        else:
            interactive_menu(clf, X, y)
    except (KeyboardInterrupt, EOFError):
        print('\nРабота завершена.')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Ошибка загрузки или обработки данных: {exc}\n')


if __name__ == '__main__':
    main()
