import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterator, Mapping, Sequence
import numpy as np
import pandas as pd
import pickle


# Вспомогательные элементы работы с датами
def add_months(month: tuple, k: int) -> tuple:
    """
    Функция добавления месяцев к заданному
    
    :param month: Кортеж описания месяца (год + номер месяца)
    :param k: Число месяцев, которые надо добавить
    
    :return: Кортеж описания нового месяца (после добавления)
    """
    
    idx = month[0] * 12 + month[1] - 1 + k
    return idx // 12, idx % 12 + 1

def month_span(month_first: tuple, month_last: tuple) -> list:
    """
    Функция получения полного списка месяцев, лежащих между двумя заданными
    
    :param month_first: Первый месяц
    :param month_last: Второй месяц
    
    :return: Список всех месяцов, лежащих между двумя переданными
    """
    
    out, cur = [], month_first
    while cur <= month_last:
        out.append(cur)
        cur = add_months(cur, 1)
        
    return out

def days_in_month(month: tuple) -> int:
    """
    Функция взятия числа дней в месяце
    
    :param month: Кортеж описания месяца (год + номер месяца)
    
    :return: Число дней в конкретном месяце
    """
    
    return calendar.monthrange(month[0], month[1])[1]

def first_full_week_monday(month: tuple) -> date:
    """
    Функция для получения первого понедельника месяца
    
    :param month: Кортеж описания месяца (год + номер месяца)
    
    :return: Дата первого понедельника
    """
    
    d = date(month[0], month[1], 1)
    return d + timedelta(days=(7 - d.weekday()) % 7)

def week_competitor_trp(comp: dict, monday: date) -> float:
    """
    Функция нахождения TRP конкурентов за конкретную неделю (при равномерном распределении TRP внутри 1 месяца)
    
    :param comp: Словарь вида: месяц -> число TRP у конкурента
    :param monday: Дата начала рассматриваемой недели
    
    :return: Суммарное число TRP у конкурента за эту неделю
    """
    
    total = 0.0
    for i in range(7):
        d = monday + timedelta(days=i)
        total += comp[(d.year, d.month)] / days_in_month((d.year, d.month))
        
    return total

# Класс с разложенной прогнозной сеткой
class RevenueCurve:
    """
    Вспомогательный класс для составления прогноза выручки месяца как функция TRP по сетке переданной сетке

    При инициализации передается прогнозная сетка для конкретного месяца (pandas-таблица)
    Основной функцией здесь является построение интерполяционного прогноза для конкретного уровня TRP по сетке
    """

    def __init__(self, table: pd.DataFrame) -> None:
        # Достаем нужные поля из таблицы и упорядочиваем их
        trp = np.asarray(table["TRP"], dtype=float)
        rev = np.asarray(table["revenue"], dtype=float)
        order = np.argsort(trp)
        trp, rev = trp[order], rev[order]
        
        # Докидываем нулевых прогнозов при TRP=0
        trp, rev = np.insert(trp, 0, 0.0), np.insert(rev, 0, 0.0)
        self.trp, self.rev = trp, rev

    @property
    def max_trp(self) -> float:
        "Атрибут для получения максимального значения TRP в сетке"
        return float(self.trp[-1])

    def __call__(self, x: float) -> float:
        "Прогноз при TRP = x"
        
        if x <= 0:
            return 0.0
        elif x <= self.max_trp + 1e-9:
            return float(np.interp(x, self.trp, self.rev))
        else:
            slope = (self.rev[-1] - self.rev[-2]) / (self.trp[-1] - self.trp[-2])
            return float(self.rev[-1] + slope * (x - self.trp[-1]))

# Класс с ограничениями
@dataclass(frozen=True)
class BreakRules:
    """
    Класс, хранящий в себе все активные ограничения по постановке перерывов внутри РК
    
    :param min_breaks: Минимальное кол-во перерывов
    :param max_breaks: Максимальное кол-во перерывов
    :param min_weeks_before: Минимальное число недель ДО перерыва
    :paran min_weeks_after: Минимальное число недель ПОСЛЕ перерыва
    :param min_trp_before: Минимальное число TRP ДО перерыва
    :param min_trp_after: Минимальное число TRP ПОСЛЕ перерыва
    :param min_break_weeks: Минимальная длительность перерыва (в неделях)
    :param max_break_weeks: Максимальная длительность перерыва (в неделях)
    """
    
    min_breaks: int = 0
    max_breaks: int = 0
    min_weeks_before: int = 1
    min_weeks_after: int = 1
    min_trp_before: float = 0.0
    min_trp_after: float = 0.0
    min_break_weeks: int = 1
    max_break_weeks: int = 1
    
    @property
    def weeks_between(self) -> list:
        "Атрибут для получениия минимального числа недель между перерывами"
        
        return max(self.min_weeks_before, self.min_weeks_after)

# Класс с вводными по РК
@dataclass
class CampaignInput:
    """
    Класс, аккумулирующий все вводные по РК
    
    :param start_month: Месяц старта РК
    :param end_month: Месяц окончания РК
    :param total_trp: Общее кол-во TRP
    :param revenue_grid: Сетка прогнозов выручки от РК по месяцам
    :param competitor_trp: Словарь с TRP конкурентов по месяцам
    :param price_per_trp: Словарь со стоимостями 1 TRP по месяца
    :param weekly_trp_profile: Словарь вида: длина РК в неделях -> распределение TRP по неделям (в долях от тотал)
    :param long_chrono_share: Словарь вида: длина РК в неделях -> распределение хроно по неделям (в долях от тотал)
    :param break_rules: Словарь вида: длина РК в неделях -> класс с правилами постановки перерывов
    :param base_sov_pp: Требуемый уровень SOV
    :param short_chrono_price_ratio: Доля "удешевления" стоимости TRP для короткого хроно
    :param max_start_shift_weeks: Максимальная величина сдвига базовой даты старта РК
    :param max_duration_shift_weeks: Максимальная величина роста длительности РК от базовой
    :param min_duration_weeks: Минимальная длительность РК
    :param sov_tolerance_pp: Маккимальная величина отклонения от базового SOV
    :param base_duration_mode: Подход к вычислению базовой длительности РК (число месяцев * 4 или точное число недель между началом и концом)
    :param base_start: Базовая дата старта РК (если отличается от первого понедельника)
    """
    
    start_month: tuple
    end_month: tuple
    total_trp: float
    revenue_grid: dict
    competitor_trp: dict
    price_per_trp: dict
    weekly_trp_profile: dict
    long_chrono_share: dict
    break_rules: dict
    base_sov_pp: float = None
    short_chrono_price_ratio: float = 0.58
    max_start_shift_weeks: int = 2
    max_duration_shift_weeks: int = 2
    min_duration_weeks: int = 3
    sov_tolerance_pp: float = 1.0
    base_duration_mode: str = "months_x4"
    base_start: date = None
            
    @property
    def months(self) -> list:
        "Атрибут для получениия полного списка месяцев РК"
        
        return month_span(self.start_month, self.end_month)

    @property
    def start_date(self) -> date:
        "Атрибут для получения базовой даты старта"
        
        return self.base_start or first_full_week_monday(self.start_month)

    @property
    def base_duration_weeks(self) -> int:
        "Атрибут для получения базовой длительности РК"
        
        # Простая модель: число месяцев * 4
        if self.base_duration_mode == "months_x4":
            return len(self.months) * 4
        
        # Более сложная модель: [конкретное число дней в месяцах РК / 7]
        nxt = first_full_week_monday(add_months(self.end_month, 1))
        return round((nxt - self.start_date).days / 7)

    def candidate_durations(self) -> list[int]:
        """
        Метод для получения полного списка допустимых длительностей РК (согласно переданным ограничениям)
        
        :return: Список допустимых длительностей
        """
        
        # Базовая длительность РК и максимально допустимое увеличение
        b, s = self.base_duration_weeks, self.max_duration_shift_weeks
        
        # Минимальная длительность
        lo = max(self.min_duration_weeks, b - s)
        
        return [L for L in range(lo, b + s + 1)]
    
# Класс с описанием недельного слота
@dataclass
class WeekSlot:
    """
    Класс, аккумулирующий информацию о конкретной неделе
    
    :param week_start: Дата начала недели (понедельника)
    :param is_break: Флаг того, является ли неделя перерывом
    :paran active_no: Номер недели среди активных (где есть размещение)
    :param trp_long: Объем TRP под длинное хроно
    :param trp_short: Объем TRP под короткое хроно
    :param price_per_trp: Стоимость за 1 TRP
    :param cost: Общая стоимость размещения за неделю
    :param competitor_trp: Объем TRP конкурентов за неделю
    """
    
    week_start: date
    is_break: bool
    active_no: int
    trp_long: float = 0.0
    trp_short: float = 0.0
    price_per_trp: float = 0.0
    cost: float = 0.0
    competitor_trp: float = 0.0

    @property
    def trp(self) -> float:
        "Атрибут для получения полного объема TRP за неделю"
        return self.trp_long + self.trp_short
    
    @property
    def month(self) -> tuple:
        "Атрибут для получения номера месяца у понедельника (для взятия прогноза по выручке)"
        return self.week_start.year, self.week_start.month
    
# Класс с описанием конкретного плана
@dataclass
class Plan:
    """
    Класс, описывающий конкретный план недельного размещения РК
    
    :param start: Дата начала РК
    :paran end: Дата окончания РК
    :param duration_weeks: Длительность РК в активных неделях
    :param calendar_weeks: Общая длительность РК в неделях (в том числе и перерывы)
    :param breaks: Описание перерывов РК
    :param cost: Общая стоимость плана РК
    :param revenue: Выручка от РК
    :param romi: ROMI от РК
    :param sov_pp: SOV от РК
    :param start_shift_weeks: Сдвиг даты старта от базовой
    :param duration_shift_weeks: Сдвиг длительности от базовой
    :param weeks: Список недель РК (с описанием каждой)
    :param binding: Список с пометками о соблюдении всех ограничений
    :param trp_by_month: Словарь распределения TRP по месяцам
    :param revenue_by_month: Словарь распределения выручки по месяцам
    """
    
    start: date
    end: date
    duration_weeks: int
    calendar_weeks: int
    breaks: tuple
    cost: float
    revenue: float
    romi: float
    sov_pp: float
    start_shift_weeks: int
    duration_shift_weeks: int
    weeks: list
    binding: tuple = None
    trp_by_month: dict = field(default_factory=dict)
    revenue_by_month: dict = field(default_factory=dict)

    @property
    def trp_long(self) -> float:
        "Атрибут для вычисления общего объема TRP по длинному хроно"
        return sum(w.trp_long for w in self.weeks)

    @property
    def trp_short(self) -> float:
        "Атрибут для вычисления общего объема TRP по короткому хроно"
        return sum(w.trp_short for w in self.weeks)

    def describe_breaks(self) -> str:
        """
        Метод для получения описания перерывов в РК
        
        :return: Строка с описанием перерывов (если их нет, то возвращается -)
        """
        if not self.breaks:
            return "-"
        
        return ", ".join(f"после {p} нед. на {ln}" for p, ln in self.breaks)
    
# Класс с итогами планирования
@dataclass
class PlanningResult:
    """
    Класс, аккумулирующий все возможные сценарии размещения РК по неделям
    
    :param plans: Список недельных планов, отсортированных по убыванию итогового ROMI
    :param base_plan: Базовый план (с которым хотим сравнивать)
    :param base_sov_pp: Базовый уровень SOV
    :param rejected: Список отвергнутых планов (не проходящих какое-то ограничение)
    :param candidates_total: Общее число планов
    """
    
    plans: list
    base_plan: Plan
    base_sov_pp: float
    rejected: list = field(default_factory=dict)
    candidates_total: float = 0

    def top(self, n=10) -> list:
        """
        Метод для получения определенного числа наилучших планов
        
        :param n: Число интересующих планов
        
        :return: Список из n лучших планов
        """
        
        return self.plans[:n]

    def savings_vs_base(self, plan: Plan) -> float:
        """
        Метод для вычисления выигрыша в стоимости у переданного плана относительного базового
        
        :param plan: План, который сравнивается с базовым
        
        :return: Выигрыш по стоимости
        """
        
        if not self.base_plan:
            return 0.0
        
        return self.base_plan.cost - plan.cost
    
    def romi_gain_vs_base(self, plan: Plan) -> float:
        """
        Метод для вычисления выигрыша в ROMI у переданного плана относительного базового
        
        :param plan: План, который сравнивается с базовым
        
        :return: Выигрыш по ROMI
        """
        
        if not self.base_plan:
            return 0.0
        
        return plan.romi - self.base_plan.romi
    
class WeeklyPlanner:
    """
    Основной класс, осуществляющий поиск оптимального плана недельного размещения РК
    """
    
    def __init__(self, inp: CampaignInput) -> None:
        # Записываем все вводные по планированию
        self.inp = inp
        
        # Записываем прогнозные сетки
        self._curves = {m: RevenueCurve(t) for m, t in inp.revenue_grid.items()}
        
        # Для каждой длительности РК сразу фиксируем объем накопленного TRP по неделям (согласно распределению)
        self._cum: dict[int, list[float]] = {}
        for L in inp.candidate_durations():
            acc, cur = [0.0], 0.0
            for x in inp.weekly_trp_profile[L]:
                cur += x * inp.total_trp
                acc.append(cur)
            self._cum[L] = acc
            
    def _revenue(self, trp_by_month: dict) -> dict:
        """
        Внутренняя функция для получения прогноза выручки по месяцам 
        
        :param trp_by_month: Распределения TRP по месяцам
        
        :return: Словарь с прогнозами выручки по месяцам
        """
        
        out = {}
        for m, trp in trp_by_month.items():
            # Если TRP нет, то прогноз 0
            if trp <= 0:
                out[m] = 0.0
                continue
           
            # Иначе достаем интеполяцию прогноза по сетке для текущего уровня
            curve = self._curves.get(m)
            value = curve(trp)
            out[m] = value
            
        return out

    def _break_configs(self, L) -> list:
        """
        Внутренняя функция для генерации всех конфигураций перерывов для РК заданной длительности
        В конфигурациях может быть как более 1 перерыва, так и ноль (если это допускается ограничениями)
        
        :param L: Длительность РК
        
        :return: Список конфигураций перерывов
        """
        
        # Достаем класс с ограничениями по постановке перерывов
        rules = self.inp.break_rules.get(L, BreakRules())
        configs = [()]
        
        # РК без перерывов совсем
        if rules.max_breaks <= 0:
            return configs

        # Генерируем все возможные перерывы для конкретной длины
        breaks = []
        # Ограничения на недели до/после перерыва
        for pos in range(rules.min_weeks_before, L - rules.min_weeks_after + 1):
            trp_before, trp_after = self._cum[L][pos], self.inp.total_trp - self._cum[L][pos]
            
            # Ограничения на TRP до/после перерыва
            if trp_before < rules.min_trp_before or trp_after < rules.min_trp_after:
                continue
            
            # Ограничения на длину перерыва
            for length in range(rules.min_break_weeks, rules.max_break_weeks + 1):
                breaks.append((pos, length))

        # Запоминаем все допустимые комбинации перерывов
        current = [(b,) for b in breaks]
        for size in range(1, rules.max_breaks + 1):
            if not current:
                break
                
            if size >= rules.min_breaks:
                configs.extend(current)
                
            if size == rules.max_breaks:
                break
                
            # Строим все возможные комбинации, где число перерывов на 1 больше
            current = [cfg + (b,) for cfg in current for b in breaks
                       if b[0] >= cfg[-1][0] + rules.weeks_between]
        return configs
    
    def _reject_reason(self, p: Plan) -> str:
        """
        Внутренняя функция для проверки соблюдения всех ограничений в конкретном плане
        
        :param p: Конкретный план, который надо проверить
        
        :return: Сообщение о первом невыполняющемся ограничении (None если все выполнено)
        """
        
        # Копируем вводные планирования
        inp = self.inp
        
        if abs(p.start_shift_weeks) > inp.max_start_shift_weeks:
            return "сдвиг даты старта"
        
        if abs(p.duration_shift_weeks) > inp.max_duration_shift_weeks:
            return "отклонение длительности"
        
        if p.duration_weeks < inp.min_duration_weeks:
            return "длительность меньше минимума"
        
        if p.sov_pp < self.base_sov_pp - inp.sov_tolerance_pp - 1e-9:
            return "SOV ниже границы допуска"
        
        return None

    def _binding(self, p: Plan) -> tuple:
        """
        Внутренняя функция для разметки жестких ограничений плана (какие микроограничения нельзя ослабить для него)
        
        :param p: Конкретный план, для которого выявляем жесткие ограничения
        
        :return: Кортеж из списка жестких ограничений для плана
        """
        
        inp, out = self.inp, []
        
        if abs(p.start_shift_weeks) == inp.max_start_shift_weeks:
            out.append("start_shift")
            
        if abs(p.duration_shift_weeks) == inp.max_duration_shift_weeks:
            out.append("duration_shift")
            
        if p.duration_weeks == inp.min_duration_weeks:
            out.append("min_duration")
            
        sov_floor = self.base_sov_pp - inp.sov_tolerance_pp
        if abs(p.sov_pp - sov_floor) < 0.05:
            out.append("sov")
            
        if p.breaks and len(p.breaks) == inp.break_rules[p.duration_weeks].max_breaks:
            out.append("max_breaks")
            
        return tuple(out)
    
    def _build(self, start, L, breaks, check = True) -> tuple:
        """
        Внутрення функция для построения одного плана заданной длины и начала
        
        :param start: Дата начала планирования
        :param L: Длина РК
        :param breaks: Используемая кофигурация перерывов
        :param check: Флаг необходимости проверки всех ограничений микро-уровня
        
        :return: Кортеж вида: составленный план (None если не получилось), сообщение об ошибке (None если все ок)
        """
        
        # Достаем нужные вводные
        inp = self.inp
        profile = inp.weekly_trp_profile[L]
        shares = inp.long_chrono_share[L]
        WEEK = timedelta(days=7)

        # Строим конфигурацию по неделям
        weeks = []
        cursor = start
        try:
            for j in range(L):
                # Проверяем, попадаем ли на перерыв (тогда там нет TRP)
                for pos, ln in breaks:
                    if pos == j:
                        for _ in range(ln):
                            weeks.append(WeekSlot(cursor, True, None))
                            cursor += WEEK
                
                # Находим значения для конфигурации конкретной недели
                trp = inp.total_trp * profile[j]
                long_trp = trp * shares[j]
                short_trp = trp - long_trp
                price = inp.price_per_trp[(cursor.year, cursor.month)]
                cost = price * (long_trp + short_trp * inp.short_chrono_price_ratio)
                weeks.append(WeekSlot(cursor, False, j + 1, long_trp, short_trp, price, cost,
                                      week_competitor_trp(inp.competitor_trp, cursor))
                            )
                
                # Сдивгаем текущий курсор даты
                cursor += WEEK
        except KeyError:
            return None, "нет цены/TRP конкурентов на нужный месяц"

        # Вычленяем активыне недели
        active = [w for w in weeks if not w.is_break]
        
        # Рассчитываем выручку
        trp_by_month: dict[Month, float] = {}
        for w in active:                           
            trp_by_month[w.month] = trp_by_month.get(w.month, 0.0) + w.trp 
        revenue_by_month = self._revenue(trp_by_month)
        revenue = sum(revenue_by_month.values())
        
        # Находим остальные значения для конфигурации всего плана
        cost = sum(w.cost for w in active)
        comp = sum(w.competitor_trp for w in active)
        sov = 100.0 * inp.total_trp / (inp.total_trp + comp) if comp >= 0 else 0.0
        romi = revenue / cost - 1.0 if cost > 0 else float("inf")
        start_shift = round((start - inp.start_date).days / 7)
        dur_shift = L - inp.base_duration_weeks

        # Создаем сам план и проверяем его при необходимости
        plan = Plan(start=start, end=active[-1].week_start + timedelta(days=6),
                    duration_weeks=L, calendar_weeks=len(weeks), breaks=breaks,
                    cost=cost, revenue=revenue, romi=romi, sov_pp=sov,
                    start_shift_weeks=start_shift, duration_shift_weeks=dur_shift,
                    weeks=weeks, trp_by_month=trp_by_month, revenue_by_month=revenue_by_month)
        
        if check:
            reason = self._reject_reason(plan)
            if reason:
                return None, reason
            # Также размечаем жесткие ограничения для плана
            plan.binding = self._binding(plan)
            
        return plan, None

    def run(self) -> PlanningResult:
        """
        Основной внешний хендлер для нахождения оптимального плана по неделям
        Создает все возможные планы, согласно заданным ограничениям
        
        :return: Отранжированный по ROMI список допустимых планов
        """
        
        # Задаем нужные вводные
        inp = self.inp
        plans = []
        rejected = {}
        total = 0
        shifts = range(-inp.max_start_shift_weeks, inp.max_start_shift_weeks + 1)
        WEEK = timedelta(days=7)
        
        # Строим базовый план
        base_plan, _ = self._build(inp.start_date, inp.base_duration_weeks, (),
                                   check=False)
        self.base_sov_pp = (inp.base_sov_pp
                            if inp.base_sov_pp is not None
                            else (base_plan.sov_pp if base_plan else 0.0))
        
        # Генерируем все возможные планы (манипулируя началом и длительность РК + конфигурациями перерывов)
        for s in shifts:
            start = inp.start_date + s * WEEK
            for L in inp.candidate_durations():
                for breaks in self._break_configs(L):
                    total += 1
                    plan, reason = self._build(start, L, breaks)
                    
                    # Запоминаем отдельно допустимые, отдельно недопустимые планы
                    if plan is None:
                        rejected[reason] = rejected.get(reason, 0) + 1
                    else:
                        plans.append(plan)
                        
        # Ранжируем допустимые планы по ROMI
        plans.sort(key=lambda p: (-p.romi, p.cost, p.start, p.duration_weeks))
        
        if base_plan:
            base_plan.binding = self._binding(base_plan)
            
        return PlanningResult(plans=plans, base_plan=base_plan,
                              base_sov_pp=self.base_sov_pp,
                              rejected=rejected, candidates_total=total)

# Вспомогательные функции для отображения результата
def _fmt_month(m: tuple) -> str:
    return f"{m[0]}-{m[1]:02d}"

def plan_weekly(inp: CampaignInput) -> PlanningResult:
    """Ранжированный по убыванию ROMI список допустимых недельных планов."""
    return WeeklyPlanner(inp).run()

def format_ranking(res: PlanningResult, n: int = 10) -> str:
    lines = [f"Базовый SOV: {res.base_sov_pp:.2f} п.п.; "
             f"проверено вариантов: {res.candidates_total}; "
             f"допустимых: {len(res.plans)}"]
    if res.base_plan:
        b = res.base_plan
        lines.append(f"Базовый план: старт {b.start}, {b.duration_weeks} нед., "
                     f"выручка {b.revenue:,.0f}, затраты {b.cost:,.0f}, "
                     f"ROMI {b.romi:.3f}")
    if res.rejected:
        lines.append("Отсечено: " + ", ".join(f"{k} — {v}"
                                              for k, v in sorted(res.rejected.items())))
        
    head = (f"{'#':>3} {'ROMI':>7} {'ΔROMI':>7} {'выручка':>14} {'затраты':>14} "
            f"{'SOV':>6} {'старт':>11} {'нед.':>5} {'кал.':>5} {'перерывы':<26} binding")
    lines += ["", head, "-" * len(head)]
    for i, p in enumerate(res.top(n), 1):
        lines.append(f"{i:>3} {p.romi:>7.3f} {res.romi_gain_vs_base(p):>+7.3f} "
                     f"{p.revenue:>14,.0f} {p.cost:>14,.0f} {p.sov_pp:>6.2f} "
                     f"{p.start.isoformat():>11} {p.duration_weeks:>5} "
                     f"{p.calendar_weeks:>5} {p.describe_breaks():<26} "
                     f"{','.join(p.binding) or '-'}")
    return "\n".join(lines)


def format_schedule(p: Plan) -> str:
    lines = [f"Недельная сетка: старт {p.start}, финиш {p.end}, "
             f"{p.duration_weeks} активных нед., перерывы: {p.describe_breaks()}",
             f"{'нед.':>5} {'дата':>11} {'TRP long':>10} {'TRP short':>10} "
             f"{'цена':>10} {'затраты':>14}"]
    for w in p.weeks:
        if w.is_break:
            lines.append(f"{'--':>5} {w.week_start.isoformat():>11} {'перерыв':>10}")
        else:
            lines.append(f"{w.active_no:>5} {w.week_start.isoformat():>11} "
                         f"{w.trp_long:>10.1f} {w.trp_short:>10.1f} "
                         f"{w.price_per_trp:>10,.0f} {w.cost:>14,.0f}")
    lines.append(f"Итого TRP: {p.trp_long:.1f} long + {p.trp_short:.1f} short = "
                 f"{p.trp_long + p.trp_short:.1f}; затраты {p.cost:,.0f}")
    lines.append("")
    lines.append(f"{'месяц':>8} {'TRP':>8} {'выручка':>14}")
    for m in sorted(p.trp_by_month):
        lines.append(f"{_fmt_month(m):>8} {p.trp_by_month[m]:>8.1f} "
                     f"{p.revenue_by_month.get(m, np.nan):>14,.0f}")
    lines.append(f"Итого выручка {p.revenue:,.0f}; ROMI {p.romi:.3f}")
    return "\n".join(lines)    
