import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
FEATURES = ['year', 'latitude', 'longitude', 'attached_garage_mentioned']
SEED = 42
USD_SCALE = 100_000


class RBFNetwork:

    def __init__(self, neurons, width_factor):
        self.neurons = neurons
        self.width_factor = width_factor

    def fit(self, inputs, targets):
        self.centers = KMeans(n_clusters=self.neurons, n_init=5, random_state=SEED).fit(inputs).cluster_centers_
        distances = euclidean_distances(self.centers)
        self.width = self.width_factor * np.median(distances[np.triu_indices(len(distances), k=1)])
        self.output = Ridge(alpha=0.1).fit(self.activations(inputs), targets)

    def activations(self, inputs):
        distances_squared = euclidean_distances(inputs, self.centers, squared=True)
        return np.exp(-distances_squared / (2 * self.width ** 2))

    def predict(self, inputs):
        return self.output.predict(self.activations(inputs))


def metrics(actual, forecast):
    return {'MAE': float(mean_absolute_error(actual, forecast)),
            'RMSE': float(root_mean_squared_error(actual, forecast))}


def to_dollars(model, features):
    return np.maximum(0, model.predict(features) * USD_SCALE)


def save_figures(test_rows, scenario, winner, output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                        'axes.spines.right': False, 'axes.axisbelow': True})
    examples = test_rows.sample(14, random_state=SEED).reset_index(drop=True)
    ticks = np.arange(1, len(examples) + 1)
    fig, ax = plt.subplots(figsize=(7.1, 2.45), layout='constrained')
    ax.bar(ticks - .18, examples['cost_usd'] / 1000, width=.36, color='#365a77', label='Оценка в разрешении')
    ax.bar(ticks + .18, examples[winner] / 1000, width=.36, color='#bd7534', label='Прогноз сети')
    ax.set(xlabel='Номер примера', ylabel='Стоимость, тыс. долл. США', xticks=ticks)
    ax.grid(axis='y', color='#dbe0e6', linewidth=.7)
    ax.legend(loc='upper left', frameon=False, ncol=2)
    fig.savefig(output / 'примеры_прогнозов.png', dpi=230)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 2.42), layout='constrained')
    for garage, rows in scenario.groupby('attached_garage_mentioned'):
        ax.plot(rows['year'], rows['prediction_usd'] / 1000,
                marker='o' if garage else 's', linestyle='-' if garage else '--', linewidth=1.6,
                color='#365a77' if garage else '#bd7534', markersize=3.5,
                label='Гараж указан' if garage else 'Гараж не указан')
    ax.set(xlabel='Год подачи заявки', ylabel='Прогноз, тыс. долл. США', xticks=range(2006, 2018, 2))
    ax.grid(axis='y', color='#dbe0e6', linewidth=.7)
    ax.legend(loc='upper left', frameon=False, ncol=2)
    ax.margins(y=.16)
    fig.savefig(output / 'сценарный_прогноз.png', dpi=230)
    plt.close(fig)


def run():
    data = pd.read_csv(ROOT / 'data' / 'дома_сиэтла.csv')
    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    cells = data.groupby(['latitude', 'longitude']).ngroup()
    train_idx, holdout_idx = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED)
                                .split(data, groups=cells))
    val_relative, test_relative = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=SEED)
                                        .split(data.iloc[holdout_idx], groups=cells.iloc[holdout_idx]))
    train = data.iloc[train_idx].copy()
    val = data.iloc[holdout_idx[val_relative]].copy()
    test = data.iloc[holdout_idx[test_relative]].copy()
    assert not(set(cells.loc[train.index]) & set(cells.loc[val.index]))
    assert not(set(cells.loc[train.index]) & set(cells.loc[test.index]))
    assert not(set(cells.loc[val.index]) & set(cells.loc[test.index]))

    q1, q3 = train['cost_usd'].quantile([.25, .75])
    lower, upper = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
    fit = train.loc[train['cost_usd'].between(lower, upper)]
    scale = StandardScaler().fit(fit[FEATURES])
    x_fit = scale.transform(fit[FEATURES])
    y_fit = fit['cost_usd'].to_numpy() / USD_SCALE
    x_val = scale.transform(val[FEATURES])

    candidates = {'MLP': [], 'RBF': []}
    for width in (8, 16, 32):
        model = MLPRegressor(hidden_layer_sizes=(width,), activation='tanh', solver='adam',
                            max_iter=500, learning_rate_init=0.003, alpha=0.01,
                            random_state=SEED, n_iter_no_change=25, tol=0.00005)
        candidates['MLP'].append(({'neurons': width}, model))
    for width in (12, 24, 48):
        for factor in (.4, .8):
            candidates['RBF'].append(({'neurons': width, 'width_factor': factor}, RBFNetwork(width, factor)))

    validation_trials = []
    best = {}
    for family, options in candidates.items():
        best_error = float('inf')
        for settings, model in options:
            model.fit(x_fit, y_fit)
            result = metrics(val['cost_usd'], to_dollars(model, x_val))
            validation_trials.append({'architecture': family, **settings, **result})
            if result['MAE'] < best_error:
                best[family] = (settings, model, result)
                best_error = result['MAE']
    winner = min(best, key=lambda family: best[family][2]['MAE'])

    x_test = scale.transform(test[FEATURES])
    errors = {}
    for family, (settings, model, val_result) in best.items():
        test[family] = to_dollars(model, x_test)
        errors[family] = {'settings': settings, 'validation': val_result,
                        'test': metrics(test['cost_usd'], test[family])}
    median = float(fit['cost_usd'].median())
    errors['baseline'] = {'median_usd': median,
                        'validation': metrics(val['cost_usd'], np.full(len(val), median)),
                        'test': metrics(test['cost_usd'], np.full(len(test), median))}
    test.to_csv(output / 'прогнозы_на_тесте.csv', index=False)
    pd.DataFrame(validation_trials).to_csv(output / 'валидация_моделей.csv', index=False)

    location = fit.groupby(['latitude', 'longitude']).size().idxmax()
    scenario = pd.DataFrame([(year, *location, garage) for garage in (0, 1) for year in range(2006, 2018)],
                            columns=FEATURES)
    scenario['prediction_usd'] = to_dollars(best[winner][1], scale.transform(scenario[FEATURES]))
    scenario.to_csv(output / 'сценарный_прогноз.csv', index=False)
    save_figures(test, scenario, winner, output)

    summary = {'rows': {'train': len(train), 'fit_after_outliers': len(fit), 'validation': len(val),
                        'test': len(test)}, 'cells': int(cells.nunique()),
            'training_outliers_removed': len(train) - len(fit), 'training_upper_limit_usd': float(upper),
            'selected_by_validation': winner, 'errors': errors, 'frozen_location': location,
            'exploratory_cost_quartiles': data['cost_usd'].quantile([.25, .5, .75]).tolist()}
    (output / 'итоги_эксперимента.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
