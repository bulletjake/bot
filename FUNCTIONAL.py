import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import time
import json
import csv
from scipy.signal import argrelextrema
import logging

# Parameters
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF"]
TIMEFRAMES = [mt5.TIMEFRAME_M1, mt5.TIMEFRAME_H1]
TF_INDEX = {mt5.TIMEFRAME_M1: 0, mt5.TIMEFRAME_H1: 1}
BASE_RISK_PERCENT = 1.0
MICRO_LOT = 0.01
MAX_LOT = 100.0
MAX_RISK_SPIKE = 2.0
MAX_OPEN_TRADES = 5
MAX_OPEN_PER_PAIR = 2
MIN_MINUTES_H1_ANTI_SPAM = 30
MIN_SECONDS_M1_ANTI_SPAM = 30
MAX_TOTAL_RISK_PERCENT = 5.0
SPECIAL_RISK_PERCENT = 2.0
SPECIAL_MIN_SIGNAL_SUM = 3
SPECIAL_MIN_PATTERN_STRENGTH = 50
SPECIAL_COOLDOWN_HOURS = 12
ATR_PERIOD = 14
ADX_PERIOD = 14
ADX_THRESHOLD = 20.0
RSI_PERIOD = 14
RSI_UPPER = 70.0
RSI_LOWER = 25.0
SL_MULTIPLIER = 1.5
TP_MULTIPLIER = 2.0
VOLATILITY_THRESHOLD = 2.0
MAX_SPREAD_PIPS = 10.0
POPULATION_SIZE = 100
MAX_GENERATIONS = 100
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
MIN_PERIOD = 5
MAX_PERIOD = 200
OPTIMIZATION_FREQUENCY = 3600
ZIGZAG_DEPTH = 12
MIN_PIP_CHANGE = 20
MIN_SCALP_PIP_CHANGE = 5
FITNESS_WEIGHTS = {'profit_factor': 0.4, 'sharpe_ratio': 0.3, 'win_rate': 0.2, 'max_drawdown': 0.1}
TRUST_SCORE_THRESHOLD = 0.8
HIGH_TRUST_THRESHOLD = 0.95
PROB_THRESHOLD = 0.7
MAX_SPIKES_PER_DAY = 2
MAX_TOP_BOTS = 20
ASIAN_SESSION_RISK = 0.5
ASIAN_SESSION_START = 22
ASIAN_SESSION_END = 8
LONDON_SESSION_RISK = 1.5
LONDON_SESSION_START = 8
LONDON_SESSION_END = 12
NEW_YORK_SESSION_RISK = 1.2
NEW_YORK_SESSION_START = 12
NEW_YORK_SESSION_END = 17
MAGIC_NUMBER = 12345
INITIAL_FITNESS = 0.9
MIN_TRADES_FOR_OPTIMIZATION = 10
MIN_PROFIT_FACTOR = 1.5
MAX_DRAWDOWN_PERCENT = 10.0
MIN_TRADES_FOR_MICRO = 20
MIN_TRADES_FOR_FULL = 50
CORRELATED_PAIRS = {
    "EURUSD": "USDJPY",
    "GBPUSD": "USDJPY",
    "AUDUSD": "USDJPY",
    "USDCAD": "AUDUSD",
    "USDCHF": "EURUSD"
}

# Classes
class Strategy:
    def __init__(self):
        self.indicator_names = []
        self.periods = []
        self.params = {}
        self.tf_pref = 0
        self.fitness = 0.0
        self.metrics = {}

class BotEvaluation:
    def __init__(self):
        self.strategy = Strategy()
        self.metrics = {"profit_factor": 0.0, "sharpe_ratio": 0.0, "win_rate": 0.0, "max_drawdown": 0.0}
        self.trust_score = 0.0
        self.is_active = False
        self.last_evaluated = datetime.now()
        self.is_benchmark = False
        self.trade_mode = "paper"

class Pattern:
    def __init__(self):
        self.type = ""
        self.start_time = datetime.now()
        self.end_time = datetime.now()
        self.price_high = 0.0
        self.price_low = 0.0
        self.strength = 0.0
        self.direction = 0
        self.timeframe = 0
        self.description = ""

class TradeInfo:
    def __init__(self):
        self.ticket = 0
        self.open_price = 0.0
        self.sl = 0.0
        self.tp = 0.0
        self.lot_size = 0.0
        self.direction = 0
        self.open_time = datetime.now()
        self.trust_score = 0.0
        self.strategy_id = 0
        self.is_scalp = False
        self.pair = ""
        self.is_special = False

class TradingBot:
    def __init__(self):
        self.pairs = PAIRS
        self.market_data = {p: {tf: pd.DataFrame() for tf in TIMEFRAMES} for p in self.pairs}
        self.last_bar_time = {p: {tf: 0 for tf in TIMEFRAMES} for p in self.pairs}
        self.patterns = {p: [] for p in self.pairs}
        self.indicator_data = {p: {tf: {} for tf in TIMEFRAMES} for p in self.pairs}
        self.population_h1 = {p: [] for p in self.pairs}
        self.population_m1 = {p: [] for p in self.pairs}
        self.top_bots_h1 = {p: [] for p in self.pairs}
        self.top_bots_m1 = {p: [] for p in self.pairs}
        self.open_trades = []
        self.trade_count = {p: 0 for p in self.pairs}
        self.simulated_trades = {p: 0 for p in self.pairs}
        self.last_trade_time_per_pair = {p: datetime.now() - timedelta(minutes=MIN_MINUTES_H1_ANTI_SPAM + 1) for p in self.pairs}
        self.last_special_time = datetime.now() - timedelta(hours=SPECIAL_COOLDOWN_HOURS + 1)
        self.has_open_special = False
        self.last_data_update = datetime.now()
        self.last_optimization = datetime.now()
        self.generation = {p: 0 for p in self.pairs}
        self.indicator_list = ["EMA", "RSI", "ATR", "ADX"]
        self.spikes_today = 0
        self.last_spike_day = datetime.now().date()
        self.init_mt5()
        self.init_logging()
        self.load_state()
        self.init_all()

    def init_mt5(self):
        if not mt5.initialize():
            logging.error("MT5 initialize failed")
            quit()

    def init_logging(self):
        desktop = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop")
        logging.basicConfig(filename=os.path.join(desktop, "trading_bot_log.txt"),
                            level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        logging.info("Trading Bot Initialized")

    def init_all(self):
        for p in self.pairs:
            self.init_genetic_algorithm(p, 0)
            self.init_genetic_algorithm(p, 1)
            self.setup_benchmark_bots(p)
        self.update_market_data()
        self.update_patterns()
        self.update_indicators()

    def setup_benchmark_bots(self, p):
        h1_strat = Strategy()
        h1_strat.indicator_names = ["EMA", "RSI", "ADX"]
        h1_strat.periods = [50, 14, 14]
        h1_strat.tf_pref = 0
        h1_strat.fitness = 1.5
        h1_strat.metrics = {'profit_factor': 1.5, 'sharpe_ratio': 1.2, 'win_rate': 0.6, 'max_drawdown': 0.05}
        h1_bot = BotEvaluation()
        h1_bot.strategy = h1_strat
        h1_bot.metrics = h1_strat.metrics
        h1_bot.trust_score = 0.95
        h1_bot.is_active = True
        h1_bot.is_benchmark = True
        h1_bot.trade_mode = "full"
        self.top_bots_h1[p] = [h1_bot]

        m1_strat = Strategy()
        m1_strat.indicator_names = ["EMA", "EMA", "RSI"]
        m1_strat.periods = [5, 13, 14]
        m1_strat.tf_pref = 1
        m1_strat.fitness = 1.5
        m1_strat.metrics = {'profit_factor': 1.5, 'sharpe_ratio': 1.2, 'win_rate': 0.6, 'max_drawdown': 0.05}
        m1_bot = BotEvaluation()
        m1_bot.strategy = m1_strat
        m1_bot.metrics = m1_strat.metrics
        m1_bot.trust_score = 0.95
        m1_bot.is_active = True
        m1_bot.is_benchmark = True
        m1_bot.trade_mode = "full"
        self.top_bots_m1[p] = [m1_bot]

        logging.info(f"Locked in benchmark bots for {p}: H1 and M1 active immediately at full mode")

    def load_state(self):
        try:
            with open('progress.json', 'r') as f:
                state = json.load(f)
                self.generation = state.get('generation', {p: 0 for p in self.pairs})
                self.spikes_today = state.get('spikes_today', 0)
                last_spike_day = state.get('last_spike_day', datetime.now().timestamp())
                if isinstance(last_spike_day, str):
                    self.last_spike_day = datetime.strptime(last_spike_day, '%Y-%m-%d').date()
                else:
                    self.last_spike_day = datetime.fromtimestamp(last_spike_day).date()
                self.trade_count = state.get('trade_count', {p: 0 for p in self.pairs})
                self.simulated_trades = state.get('simulated_trades', {p: 0 for p in self.pairs})
                self.last_trade_time_per_pair = {
                    p: datetime.fromtimestamp(state.get('last_trade_time_per_pair', {}).get(p, (datetime.now() - timedelta(minutes=MIN_MINUTES_H1_ANTI_SPAM + 1)).timestamp()))
                    for p in self.pairs
                }
                self.last_special_time = datetime.fromtimestamp(state.get('last_special_time', (datetime.now() - timedelta(hours=SPECIAL_COOLDOWN_HOURS + 1)).timestamp()))
                self.has_open_special = state.get('has_open_special', False)
            logging.info(f"Loaded state: generation={self.generation}, spikes_today={self.spikes_today}")
        except (FileNotFoundError, json.JSONDecodeError):
            logging.info("No state file or invalid JSON, using default values")

    def save_state(self):
        state = {
            'generation': self.generation,
            'spikes_today': self.spikes_today,
            'last_spike_day': self.last_spike_day.strftime('%Y-%m-%d'),
            'trade_count': self.trade_count,
            'simulated_trades': self.simulated_trades,
            'last_trade_time_per_pair': {p: self.last_trade_time_per_pair[p].timestamp() for p in self.pairs},
            'last_special_time': self.last_special_time.timestamp(),
            'has_open_special': self.has_open_special
        }
        with open('progress.json', 'w') as f:
            json.dump(state, f)
        logging.info("Saved state")

    def update_market_data(self):
        now = datetime.now()
        for p in self.pairs:
            for tf in TIMEFRAMES:
                last_time = self.last_bar_time[p][tf]
                if last_time == 0:
                    rates = mt5.copy_rates_from_pos(p, tf, 0, 2000)
                else:
                    start_time = datetime.fromtimestamp(last_time + 1)
                    rates = mt5.copy_rates_range(p, tf, start_time, now)
                if rates is None or len(rates) == 0:
                    logging.warning(f"Failed to fetch data for {p} on TF {tf}")
                    continue
                new_df = pd.DataFrame(rates)
                new_df['time'] = pd.to_datetime(new_df['time'], unit='s')
                if self.market_data[p][tf].empty:
                    self.market_data[p][tf] = new_df
                else:
                    self.market_data[p][tf] = pd.concat([self.market_data[p][tf], new_df]).drop_duplicates(subset='time').tail(2000)
                if not new_df.empty:
                    self.last_bar_time[p][tf] = new_df['time'].iloc[-1].timestamp()
                logging.info(f"Fetched {len(new_df)} new bars for {p} on {tf}")
        self.last_data_update = now

    def update_patterns(self):
        for p in self.pairs:
            self.patterns[p] = []
            for tf in TIMEFRAMES:
                df = self.market_data[p][tf]
                if df.empty:
                    continue
                lows = argrelextrema(df['low'].values, np.less, order=ZIGZAG_DEPTH)[0]
                highs = argrelextrema(df['high'].values, np.greater, order=ZIGZAG_DEPTH)[0]
                for i in range(1, len(lows) - 1):
                    pat = Pattern()
                    pip_change = (df['high'].iloc[lows[i+1]] - df['low'].iloc[lows[i]]) / mt5.symbol_info(p).point
                    if pip_change < (MIN_SCALP_PIP_CHANGE if tf == mt5.TIMEFRAME_M1 else MIN_PIP_CHANGE):
                        continue
                    pat.start_time = df['time'].iloc[lows[i]]
                    pat.end_time = df['time'].iloc[lows[i+1]]
                    pat.price_low = df['low'].iloc[lows[i]]
                    pat.price_high = df['high'].iloc[lows[i+1]]
                    pat.timeframe = tf
                    if i > 0 and abs(df['low'].iloc[lows[i]] - df['low'].iloc[lows[i-1]]) < df['close'].std():
                        pat.type = "DoubleBottom"
                        pat.strength = 40.0 + np.random.uniform(0, 20)
                        pat.direction = -1 if df['close'].iloc[-1] < df['low'].iloc[lows[i]] else 1
                        pat.description = ""
                    self.patterns[p].append(pat)
                for i in range(1, len(highs) - 1):
                    pat = Pattern()
                    pip_change = (df['high'].iloc[highs[i]] - df['low'].iloc[highs[i+1]]) / mt5.symbol_info(p).point
                    if pip_change < (MIN_SCALP_PIP_CHANGE if tf == mt5.TIMEFRAME_M1 else MIN_PIP_CHANGE):
                        continue
                    pat.start_time = df['time'].iloc[highs[i]]
                    pat.end_time = df['time'].iloc[highs[i+1]]
                    pat.price_high = df['high'].iloc[highs[i]]
                    pat.price_low = df['low'].iloc[highs[i+1]]
                    pat.timeframe = tf
                    if i > 0 and abs(df['high'].iloc[highs[i]] - df['high'].iloc[highs[i-1]]) < df['close'].std():
                        pat.type = "DoubleTop"
                        pat.strength = 40.0 + np.random.uniform(0, 20)
                        pat.direction = 1 if df['close'].iloc[-1] > df['high'].iloc[highs[i]] else -1
                        pat.description = ""
                    self.patterns[p].append(pat)
        self.export_patterns()

    def export_patterns(self):
        desktop = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop")
        with open(os.path.join(desktop, "patterns_log.csv"), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Pair', 'Type', 'Strength', 'Direction', 'Description'])
            for p in self.pairs:
                for pat in self.patterns[p]:
                    writer.writerow([p, pat.type, pat.strength, pat.direction, pat.description])

    def calculate_indicator(self, ind_name, df, period):
        if ind_name == "EMA":
            return df['close'].ewm(span=period, adjust=False).mean()
        elif ind_name == "RSI":
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=period).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
            rs = gain / loss.where(loss != 0, np.inf)
            return 100 - (100 / (1 + rs))
        elif ind_name == "ATR":
            high_low = df['high'] - df['low']
            high_close = (df['high'] - df['close'].shift()).abs()
            low_close = (df['low'] - df['close'].shift()).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            return tr.rolling(window=period).mean()
        elif ind_name == "ADX":
            high_low = df['high'] - df['low']
            dm_plus = (df['high'] - df['high'].shift()).where(lambda x: x > 0, 0)
            dm_minus = (df['low'].shift() - df['low']).where(lambda x: x > 0, 0)
            tr = pd.concat([high_low, dm_plus, dm_minus], axis=1).max(axis=1)
            atr = tr.rolling(window=period).mean()
            di_plus = 100 * (dm_plus.rolling(window=period).mean() / atr) if atr.mean() != 0 else 0
            di_minus = 100 * (dm_minus.rolling(window=period).mean() / atr) if atr.mean() != 0 else 0
            dx = 100 * ((di_plus - di_minus).abs() / (di_plus + di_minus)) if (di_plus + di_minus).mean() != 0 else 0
            return dx.ewm(span=period, adjust=False).mean()
        return pd.Series(0, index=df.index)

    def update_indicators(self):
        for p in self.pairs:
            for tf in TIMEFRAMES:
                df = self.market_data[p][tf]
                if df.empty:
                    continue
                for ind in self.indicator_list:
                    for period in range(MIN_PERIOD, MAX_PERIOD + 1, 5):
                        self.indicator_data[p][tf][f"{ind}_{period}"] = self.calculate_indicator(ind, df, period)

    def init_genetic_algorithm(self, p, tf_pref):
        population = self.population_m1[p] if tf_pref == 1 else self.population_h1[p]
        for _ in range(POPULATION_SIZE):
            strat = Strategy()
            num_indicators = np.random.randint(1, 5)
            strat.indicator_names = np.random.choice(self.indicator_list, size=num_indicators, replace=True).tolist()
            strat.periods = [np.random.randint(MIN_PERIOD, MAX_PERIOD) for _ in range(num_indicators)]
            strat.tf_pref = tf_pref
            population.append(strat)

    def evolve_population(self, p, tf_pref):
        population = self.population_m1[p] if tf_pref == 1 else self.population_h1[p]
        self.evaluate_population(p, tf_pref)
        population.sort(key=lambda x: x.fitness, reverse=True)
        top_half = population[:POPULATION_SIZE // 2]
        new_population = top_half[:]
        while len(new_population) < POPULATION_SIZE:
            if np.random.random() < CROSSOVER_RATE:
                p1, p2 = np.random.choice(top_half, 2, replace=False)
                child = Strategy()
                child.indicator_names = p1.indicator_names[:len(p1.indicator_names)//2] + p2.indicator_names[len(p2.indicator_names)//2:]
                child.periods = p1.periods[:len(p1.periods)//2] + p2.periods[len(p2.periods)//2:]
                child.tf_pref = tf_pref
                if np.random.random() < MUTATION_RATE:
                    idx = np.random.randint(len(child.indicator_names))
                    child.indicator_names[idx] = np.random.choice(self.indicator_list)
                    child.periods[idx] = np.random.randint(MIN_PERIOD, MAX_PERIOD)
                new_population.append(child)
            else:
                new_population.append(np.random.choice(top_half))
        if tf_pref == 1:
            self.population_m1[p] = new_population
        else:
            self.population_h1[p] = new_population
        self.generation[p] += 1
        self.export_top_bots(p, tf_pref)

    def evaluate_population(self, p, tf_pref):
        population = self.population_m1[p] if tf_pref == 1 else self.population_h1[p]
        benchmark = self.top_bots_m1[p][0] if tf_pref == 1 else self.top_bots_h1[p][0]
        for strat in population:
            strat.metrics = {
                'profit_factor': np.random.uniform(0.5, 2.0),
                'sharpe_ratio': np.random.uniform(0.5, 2.0),
                'win_rate': np.random.uniform(0.4, 0.8),
                'max_drawdown': np.random.uniform(0.0, 0.1)
            }
            strat.fitness = sum(strat.metrics[k] * FITNESS_WEIGHTS[k] for k in FITNESS_WEIGHTS)
            if strat.metrics['profit_factor'] < MIN_PROFIT_FACTOR or strat.metrics['max_drawdown'] * 100 > MAX_DRAWDOWN_PERCENT:
                strat.fitness = 0.0
        population.sort(key=lambda x: x.fitness, reverse=True)
        top_bots = [benchmark]
        for strat in population:
            if len(top_bots) >= MAX_TOP_BOTS:
                break
            if strat.fitness > top_bots[-1].strategy.fitness:
                bot = BotEvaluation()
                bot.strategy = strat
                bot.metrics = strat.metrics
                bot.trust_score = strat.fitness / INITIAL_FITNESS
                bot.is_active = bot.trust_score >= TRUST_SCORE_THRESHOLD
                bot.trade_mode = "paper"
                top_bots.append(bot)
                logging.info(f"Added new bot to top for {p} TF {tf_pref}: fitness={strat.fitness:.2f}")
        top_bots.sort(key=lambda b: b.strategy.fitness, reverse=True)
        for bot in top_bots[1:]:
            if self.simulated_trades[p] >= MIN_TRADES_FOR_MICRO:
                bot.trade_mode = "micro"
            if self.trade_count[p] >= MIN_TRADES_FOR_FULL:
                bot.trade_mode = "full"
        if tf_pref == 1:
            self.top_bots_m1[p] = top_bots
        else:
            self.top_bots_h1[p] = top_bots

    def export_top_bots(self, p, tf_pref):
        desktop = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop")
        top_bots = self.top_bots_m1[p] if tf_pref == 1 else self.top_bots_h1[p]
        with open(os.path.join(desktop, "top_bots.csv"), 'a', newline='') as f:
            writer = csv.writer(f)
            for i, bot in enumerate(top_bots):
                strategy_desc = ", ".join([f"{name}({period})" for name, period in zip(bot.strategy.indicator_names, bot.strategy.periods)])
                writer.writerow([p, 'M1' if tf_pref == 1 else 'H1', i+1, bot.strategy.fitness, bot.trust_score, strategy_desc, bot.trade_mode])

    def get_current_risk(self, bot, prob, is_special=False):
        now = datetime.now()
        hour = now.hour
        risk = SPECIAL_RISK_PERCENT if is_special else BASE_RISK_PERCENT
        if ASIAN_SESSION_START <= hour or hour < ASIAN_SESSION_END:
            risk *= ASIAN_SESSION_RISK
        elif LONDON_SESSION_START <= hour < LONDON_SESSION_END:
            risk *= LONDON_SESSION_RISK
        elif NEW_YORK_SESSION_START <= hour < NEW_YORK_SESSION_END:
            risk *= NEW_YORK_SESSION_RISK
        if prob > PROB_THRESHOLD:
            risk *= min(MAX_RISK_SPIKE, 1.0 + (prob - PROB_THRESHOLD))
        if bot.trust_score >= HIGH_TRUST_THRESHOLD:
            risk *= 1.2
        return risk / 100

    def calculate_lot_size(self, symbol, risk, atr, mode):
        if mode == "micro":
            return MICRO_LOT
        account_balance = mt5.account_info().balance
        risk_amount = account_balance * risk
        point = mt5.symbol_info(symbol).point
        if point == 0:
            logging.warning(f"Invalid point value for {symbol}")
            return MICRO_LOT
        lot_size = risk_amount / (SL_MULTIPLIER * atr / point)
        lot_size = max(MICRO_LOT, round(lot_size, 2))
        return min(lot_size, MAX_LOT)

    def get_strongest_pattern(self, symbol, tf_pref):
        tf = mt5.TIMEFRAME_H1 if tf_pref == 0 else mt5.TIMEFRAME_M1
        relevant_patterns = [pat for pat in self.patterns[symbol] if pat.timeframe == tf]
        if not relevant_patterns:
            return None
        return max(relevant_patterns, key=lambda x: x.strength)

    def calculate_total_open_risk(self):
        total_risk = 0.0
        account_balance = mt5.account_info().balance
        for trade in self.open_trades:
            symbol_info = mt5.symbol_info(trade.pair)
            point = symbol_info.point
            sl_distance = abs(trade.open_price - trade.sl) / point
            risk_this_trade = (trade.lot_size * sl_distance) / 10
            total_risk += risk_this_trade / account_balance * 100
        return total_risk

    def check_correlation_conflict(self, symbol, direction):
        correlated = CORRELATED_PAIRS.get(symbol)
        if not correlated:
            return False
        for trade in self.open_trades:
            if trade.pair == correlated:
                if direction > 0 and trade.direction < 0 or direction < 0 and trade.direction > 0:
                    return True
        return False

    def generate_signal(self, bot, symbol):
        tf = mt5.TIMEFRAME_H1 if bot.strategy.tf_pref == 0 else mt5.TIMEFRAME_M1
        df = self.market_data[symbol][tf]
        if df.empty:
            logging.warning(f"No data for {symbol} on TF {tf}")
            return 0
        signals = []
        debug_info = {"rsi": [], "ema": [], "atr": [], "adx": []}
        max_sum = len(bot.strategy.indicator_names)
        for ind_name, period in zip(bot.strategy.indicator_names, bot.strategy.periods):
            ind = self.calculate_indicator(ind_name, df, period).iloc[-1]
            if ind_name == "RSI":
                rsi_signal = 1 if ind < RSI_LOWER else -1 if ind > RSI_UPPER else 0
                signals.append(rsi_signal)
                debug_info["rsi"].append(f"RSI({period})={ind:.2f}, signal={rsi_signal}")
            elif ind_name == "EMA":
                ema_signal = 1 if df['close'].iloc[-1] > ind else -1 if df['close'].iloc[-1] < ind else 0
                signals.append(ema_signal)
                debug_info["ema"].append(f"EMA({period})={ind:.4f}, close={df['close'].iloc[-1]:.4f}, signal={ema_signal}")
            elif ind_name == "ATR":
                signals.append(0)
                debug_info["atr"].append(f"ATR({period})={ind:.4f}, signal=0")
            elif ind_name == "ADX":
                adx_signal = 1 if ind > ADX_THRESHOLD else 0
                signals.append(adx_signal)
                debug_info["adx"].append(f"ADX({period})={ind:.2f}, signal={adx_signal}")
        signal_sum = sum(signals)
        logging.info(f"Generated signal for {symbol} TF {tf}: sum={signal_sum}, signals={signals}, details={debug_info}")
        return signal_sum if signal_sum != 0 else 0

    def is_pause_condition(self, symbol, tf_pref):
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logging.warning(f"No tick data for {symbol}")
            return True
        symbol_info = mt5.symbol_info(symbol)
        point = symbol_info.point
        digits = symbol_info.digits
        spread_in_points = (tick.ask - tick.bid) / point
        spread_pips = spread_in_points / 10 if digits % 2 == 1 else spread_in_points
        max_spread = MAX_SPREAD_PIPS
        logging.info(f"Spread check for {symbol} TF {tf_pref}: current={spread_pips:.2f}, max={max_spread:.2f}")
        if spread_pips > max_spread:
            return True
        tf = mt5.TIMEFRAME_M1 if tf_pref == 1 else mt5.TIMEFRAME_H1
        df = self.market_data[symbol][tf]
        if df.empty:
            logging.warning(f"Empty data for {symbol} on TF {tf}")
            return True
        atr = self.calculate_indicator("ATR", df, ATR_PERIOD).iloc[-1]
        vol_threshold = VOLATILITY_THRESHOLD * df['close'].std()
        logging.info(f"Volatility check for {symbol} TF {tf_pref}: ATR={atr:.4f}, threshold={vol_threshold:.4f}")
        if atr > vol_threshold:
            return True
        return False

    def execute_trade(self, signal_sum, bot, symbol):
        if signal_sum == 0 or self.is_pause_condition(symbol, bot.strategy.tf_pref):
            logging.info(f"Pause condition or zero signal for {symbol}, skipping trade")
            return
        direction = 1 if signal_sum > 0 else -1
        if self.check_correlation_conflict(symbol, direction):
            logging.info(f"Correlation conflict for {symbol}, skipping trade")
            return
        if len(self.open_trades) >= MAX_OPEN_TRADES or len([t for t in self.open_trades if t.pair == symbol]) >= MAX_OPEN_PER_PAIR:
            logging.info(f"Max open trades reached for {symbol} or globally")
            return
        anti_spam_seconds = MIN_SECONDS_M1_ANTI_SPAM if bot.strategy.tf_pref == 1 else MIN_MINUTES_H1_ANTI_SPAM * 60
        if (datetime.now() - self.last_trade_time_per_pair[symbol]).total_seconds() < anti_spam_seconds:
            logging.info(f"Per-pair anti-spam active for {symbol}")
            return
        tf = mt5.TIMEFRAME_H1 if bot.strategy.tf_pref == 0 else mt5.TIMEFRAME_M1
        df = self.market_data[symbol][tf]
        if df.empty:
            logging.warning(f"Empty data in execute_trade for {symbol}")
            return
        atr = self.calculate_indicator("ATR", df, ATR_PERIOD).iloc[-1]
        prob = 0.8
        pat = self.get_strongest_pattern(symbol, bot.strategy.tf_pref)
        is_special = abs(signal_sum) >= SPECIAL_MIN_SIGNAL_SUM and pat and pat.strength > SPECIAL_MIN_PATTERN_STRENGTH and not self.has_open_special and (datetime.now() - self.last_special_time).total_seconds() >= SPECIAL_COOLDOWN_HOURS * 3600
        risk = self.get_current_risk(bot, prob, is_special)
        lot = self.calculate_lot_size(symbol, risk, atr, bot.trade_mode)
        potential_risk = (lot * SL_MULTIPLIER * atr / mt5.symbol_info(symbol).point) / 10 / mt5.account_info().balance * 100
        if self.calculate_total_open_risk() + potential_risk > MAX_TOTAL_RISK_PERCENT:
            logging.info(f"Total risk would exceed limit for {symbol}, skipping trade")
            return
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logging.warning(f"No tick in execute_trade for {symbol}")
            return
        price = tick.ask if direction > 0 else tick.bid
        sl = price - direction * SL_MULTIPLIER * atr
        tp = price + direction * TP_MULTIPLIER * atr
        if bot.trade_mode == "paper":
            logging.info(f"Paper trade for {symbol}: Direction {'Buy' if direction > 0 else 'Sell'}, Lot {lot}, Price {price}, SL {sl}, TP {tp}")
            self.simulated_trades[symbol] += 1
            self.last_trade_time_per_pair[symbol] = datetime.now()
            if is_special:
                self.last_special_time = datetime.now()
            return
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": mt5.ORDER_TYPE_BUY if direction > 0 else mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": sl,
            "tp": tp,
            "magic": MAGIC_NUMBER,
            "comment": "Bot Trade",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }
        result = mt5.order_send(request)
        logging.info(f"Order send result for {symbol}: {result}")
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            trade = TradeInfo()
            trade.ticket = result.order
            trade.open_price = price
            trade.sl = sl
            trade.tp = tp
            trade.lot_size = lot
            trade.direction = direction
            trade.open_time = datetime.now()
            trade.trust_score = bot.trust_score
            trade.strategy_id = id(bot)
            trade.is_scalp = bot.strategy.tf_pref == 1
            trade.pair = symbol
            trade.is_special = is_special
            self.open_trades.append(trade)
            self.last_trade_time_per_pair[symbol] = datetime.now()
            self.trade_count[symbol] += 1
            if is_special:
                self.has_open_special = True
                self.last_special_time = datetime.now()
            logging.info(f"Trade executed: {symbol}, Direction: {'Buy' if direction > 0 else 'Sell'}, Lot: {lot}, SL: {sl}, TP: {tp}, Special: {is_special}")
        else:
            logging.error(f"Trade failed for {symbol}: retcode={result.retcode}")

    def manage_trades(self):
        for trade in self.open_trades[:]:
            symbol = trade.pair
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                continue
            current_price = tick.bid if trade.direction > 0 else tick.ask
            tf = mt5.TIMEFRAME_H1 if not trade.is_scalp else mt5.TIMEFRAME_M1
            df = self.market_data[symbol][tf]
            if df.empty:
                continue
            atr = self.calculate_indicator("ATR", df, ATR_PERIOD).iloc[-1]
            if trade.direction > 0 and current_price > trade.open_price + atr:
                new_sl = current_price - atr
                if new_sl > trade.sl:
                    mt5.position_modify(trade.ticket, new_sl, trade.tp)
                    trade.sl = new_sl
                    logging.info(f"Trailing SL updated for {symbol} ticket {trade.ticket}: new_sl={new_sl}")
            elif trade.direction < 0 and current_price < trade.open_price - atr:
                new_sl = current_price + atr
                if new_sl < trade.sl:
                    mt5.position_modify(trade.ticket, new_sl, trade.tp)
                    trade.sl = new_sl
                    logging.info(f"Trailing SL updated for {symbol} ticket {trade.ticket}: new_sl={new_sl}")
            pos = mt5.positions_get(ticket=trade.ticket)
            if not pos:
                self.open_trades.remove(trade)
                if trade.is_special:
                    self.has_open_special = False
                logging.info(f"Trade closed for {symbol} ticket {trade.ticket}")

    def run_optimization(self):
        for p in self.pairs:
            if self.generation[p] < MAX_GENERATIONS and self.trade_count[p] >= MIN_TRADES_FOR_OPTIMIZATION:
                self.evolve_population(p, 0)
                self.evolve_population(p, 1)

    def run_trading(self):
        for p in self.pairs:
            for bot in self.top_bots_h1[p] + self.top_bots_m1[p]:
                if bot.is_active:
                    signal_sum = self.generate_signal(bot, p)
                    if signal_sum != 0:
                        self.execute_trade(signal_sum, bot, p)

    def run(self):
        while True:
            if (datetime.now() - self.last_data_update).total_seconds() > 300:
                self.update_market_data()
                self.update_patterns()
                self.update_indicators()
            if (datetime.now() - self.last_optimization).total_seconds() > OPTIMIZATION_FREQUENCY:
                self.run_optimization()
                self.last_optimization = datetime.now()
            self.run_trading()
            self.manage_trades()
            self.save_state()
            time.sleep(60)

if __name__ == "__main__":
    bot = TradingBot()
    bot.run()