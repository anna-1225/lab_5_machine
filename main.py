from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
from time import perf_counter
import hashlib
import json
import platform
import importlib.metadata
from itertools import combinations
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

def main():
    def display(value):
        if isinstance(value, pd.DataFrame):
            print(value.to_string(index=True))
        else:
            print(value)

    BASE = Path(__file__).resolve().parent
    DATA = BASE / 'data' / 'TV_Shows.csv'
    OUT = BASE / 'results'
    OUT.mkdir(parents=True, exist_ok=True)
    SUPPORT, CONFIDENCE = 0.02, 0.3
    SOURCE = 'https://www.kaggle.com/datasets/cyberphile/ott-tvshows'
    DOWNLOAD = 'https://www.kaggle.com/api/v1/datasets/download/cyberphile/ott-tvshows'
    plt.rcParams.update({'figure.figsize': (10, 5), 'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False})
    pd.set_option('display.max_rows', 180)
    pd.set_option('display.max_colwidth', 90)

    def figure(name):
        plt.tight_layout()
        plt.savefig(OUT / (name + '.png'), dpi=160, bbox_inches='tight')
        plt.close('all')

    def items_text(items):
        return ' + '.join(sorted(items))

    def export(frame, name):
        result = frame.copy()
        for column in ('itemsets', 'antecedents', 'consequents'):
            if column in result and result[column].map(
                    lambda value: isinstance(value, (set, frozenset))).all():
                result[column] = result[column].map(items_text)
        result.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')
        return result

    versions = {'Python': platform.python_version()}
    for package in ['numpy', 'pandas', 'matplotlib', 'mlxtend', 'networkx']:
        versions[package] = importlib.metadata.version(package)
    print('Версии:', versions)

    print("\nЭтап 1/9: Загрузка и подготовка данных", flush=True)
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DOWNLOAD, timeout=90) as response:
            archive = ZipFile(BytesIO(response.read()))
        DATA.write_bytes(archive.read('TV_Shows.csv'))
    raw = pd.read_csv(DATA, header=None)
    transactions = []
    duplicate_items = 0
    for row in raw.itertuples(index=False, name=None):
        values = [str(value).strip() for value in row
                  if pd.notna(value) and str(value).strip()]
        duplicate_items += len(values) - len(set(values))
        transactions.append(sorted(set(values)))
    empty_count = sum(not row for row in transactions)
    transactions = [row for row in transactions if row]
    N = len(transactions)
    lengths = pd.Series([len(row) for row in transactions], name='length')
    encoder = TransactionEncoder()
    basket = pd.DataFrame(encoder.fit_transform(transactions), columns=encoder.columns_)
    assert basket.shape[0] == N and basket.dtypes.eq(bool).all()
    assert (basket.sum(axis=1).to_numpy() == lengths.to_numpy()).all()
    overview = {'raw_rows': len(raw), 'raw_columns': raw.shape[1], 'transactions': N,
                'unique_items': basket.shape[1], 'empty_rows_removed': empty_count,
                'duplicates_within_rows_removed': duplicate_items,
                'repeated_baskets_retained': N - len(set(map(tuple, transactions))),
                'missing_cells': int(raw.isna().sum().sum()),
                'mean_length': float(lengths.mean()), 'median_length': float(lengths.median()),
                'max_length': int(lengths.max()), 'min_length': int(lengths.min()),
                'density': float(basket.to_numpy().mean()),
                'sha256': hashlib.sha256(DATA.read_bytes()).hexdigest()}
    print('Описание данных:', json.dumps(overview, ensure_ascii=False, indent=2))
    display(raw.head(8))
    display(basket.iloc[:8, :12].astype(int))
    print('Все уникальные объекты:')
    print('; '.join(encoder.columns_))
    popularity = pd.DataFrame({'item': basket.columns,
        'count': basket.sum().to_numpy(), 'support': basket.mean().to_numpy()})
    popularity = popularity.sort_values(['count', 'item'], ascending=[False, True])
    export(popularity, 'unique_items')
    export(lengths.value_counts().sort_index().rename_axis('length').reset_index(name='count'),
           'transaction_lengths')
    with open(OUT / 'transactions.json', 'w', encoding='utf-8') as file:
        json.dump(transactions, file, ensure_ascii=False)
    display(popularity.head(15).round(5))

    print("\nЭтап 2/9: Графики транзакций и популярности", flush=True)
    plt.figure(figsize=(10, 4.4))
    plt.hist(lengths, bins=np.arange(0.5, lengths.max() + 1.5), color='#387fa5', rwidth=.9)
    plt.xticks(range(1, lengths.max()+1, 2))
    plt.xlabel('Число уникальных сериалов в транзакции')
    plt.ylabel('Число транзакций')
    plt.title('Распределение длин транзакций OTT TVshows')
    figure('01_transaction_lengths')
    top = popularity.head(15).iloc[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(top['item'], top['support'], color='#387fa5')
    plt.xlabel('Поддержка: доля транзакций')
    plt.title('15 наиболее частых сериалов')
    figure('02_popularity')

    print("\nЭтап 3/9: Алгоритм Apriori", flush=True)
    def generate_rules(itemsets, confidence=CONFIDENCE):
        if itemsets.empty or itemsets.itemsets.map(len).max() < 2:
            return pd.DataFrame(columns=['antecedents','consequents','support',
                'confidence','lift','leverage','conviction','length','rule'])
        result = association_rules(itemsets, metric='confidence', min_threshold=confidence)
        result['length'] = [len(a | b) for a,b in zip(result.antecedents,result.consequents)]
        result['rule'] = [items_text(a) + ' -> ' + items_text(b)
                          for a,b in zip(result.antecedents,result.consequents)]
        return result.sort_values(['lift', 'confidence', 'rule'], ascending=[False, False, True]).reset_index(drop=True)

    frequent_apriori = apriori(basket, min_support=SUPPORT, use_colnames=True)
    rules_apriori = generate_rules(frequent_apriori)
    export(frequent_apriori, 'apriori_itemsets')
    export(rules_apriori, 'apriori_rules')
    print('Apriori: частых наборов', len(frequent_apriori), ', правил', len(rules_apriori))
    display(frequent_apriori.groupby(frequent_apriori.itemsets.map(len)).size().to_frame('count'))
    display(rules_apriori[['rule', 'support','confidence','lift','leverage','conviction']].round(5))

    print("\nЭтап 4/9: FP-Growth и сравнение алгоритмов", flush=True)
    frequent_fp = fpgrowth(basket, min_support=SUPPORT, use_colnames=True)
    rules_fp = generate_rules(frequent_fp)
    export(frequent_fp, 'fpgrowth_itemsets')
    export(rules_fp, 'fpgrowth_rules')
    def canonical_itemsets(frame):
        return {tuple(sorted(row.itemsets)): row.support for row in frame.itertuples()}
    assert canonical_itemsets(frequent_apriori).keys() == canonical_itemsets(frequent_fp).keys()
    for key, value in canonical_itemsets(frequent_apriori).items():
        assert np.isclose(value, canonical_itemsets(frequent_fp)[key], atol=1e-12)
    assert rules_apriori.rule.tolist() == rules_fp.rule.tolist()
    np.testing.assert_allclose(rules_apriori[['support','confidence','lift']],
                               rules_fp[['support','confidence','lift']], atol=1e-12)
    print('Apriori и FP-Growth: состав наборов, правила и метрики совпадают.')
    display(rules_fp[['rule','support','confidence','lift','conviction']].round(5))

    for row in rules_apriori.itertuples():
        sa = basket[list(row.antecedents)].all(axis=1).mean()
        sb = basket[list(row.consequents)].all(axis=1).mean()
        sab = basket[list(row.antecedents | row.consequents)].all(axis=1).mean()
        np.testing.assert_allclose([row.support, row.confidence, row.lift],
                                   [sab, sab/sa, sab/(sa*sb)], atol=1e-12)
    benchmarks = []
    for name, algorithm in [('Apriori', apriori), ('FP-Growth', fpgrowth)]:
        algorithm(basket, min_support=SUPPORT, use_colnames=True)
        seconds = []
        for _ in range(5):
            start = perf_counter()
            found = algorithm(basket, min_support=SUPPORT, use_colnames=True)
            seconds.append(perf_counter()-start)
        benchmarks.append({'algorithm': name, 'itemsets': len(found),
            'median_seconds': float(np.median(seconds)),
            'min_seconds': min(seconds), 'max_seconds': max(seconds)})
    benchmarks = pd.DataFrame(benchmarks)
    export(benchmarks, 'benchmark')
    display(benchmarks.round(5))

    print("\nЭтап 5/9: Эксперименты с параметрами", flush=True)
    support_grid = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
    confidence_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
    experiments = []
    rules_cache = {}
    for support in support_grid:
        itemsets = apriori(basket, min_support=support, use_colnames=True)
        all_rules = generate_rules(itemsets, confidence=0.0)
        for confidence in confidence_grid:
            selected = all_rules[all_rules.confidence >= confidence].copy()
            rules_cache[(support, confidence)] = selected
            export(selected, f'rules_s{support:g}_c{confidence:g}')
            experiments.append({'min_support':support, 'min_confidence':confidence,
                'itemsets':len(itemsets), 'rules':len(selected),
                'mean_support':selected.support.mean(),
                'mean_confidence':selected.confidence.mean(),
                'mean_lift':selected.lift.mean(), 'max_lift':selected.lift.max(),
                'positive_rules':int((selected.lift > 1).sum()),
                'near_independent_rules':int(selected.lift.between(.9, 1.1).sum())})
    experiments = pd.DataFrame(experiments)
    export(experiments, 'parameter_experiments')
    counts = experiments.pivot(index='min_support',columns='min_confidence',values='rules')
    display(counts)
    display(experiments[(experiments.min_confidence == .3) |
                        (experiments.min_support == .02)].round(5))

    assert (np.diff(counts.to_numpy(), axis=0) <= 0).all()
    assert (np.diff(counts.to_numpy(), axis=1) <= 0).all()
    plt.figure(figsize=(10, 5))
    plt.imshow(counts, cmap='Blues', aspect='auto')
    plt.xticks(range(len(counts.columns)), counts.columns)
    plt.yticks(range(len(counts.index)), counts.index)
    for y in range(len(counts.index)):
        for x in range(len(counts.columns)):
            plt.text(x, y, str(counts.iloc[y,x]), ha='center', va='center',
                     color='white' if counts.iloc[y,x] > counts.to_numpy().max()*.55 else 'black')
    plt.xlabel('Минимальная достоверность'); plt.ylabel('Минимальная поддержка')
    plt.title('Количество правил Apriori при изменении порогов')
    plt.colorbar(label='Число правил')
    figure('03_parameter_grid')
    fig, axes = plt.subplots(1, 2, figsize=(11,4))
    slice_s = experiments[experiments.min_confidence == .3]
    slice_c = experiments[experiments.min_support == .02]
    axes[0].plot(slice_s.min_support, slice_s.mean_lift, 'o-', label='Средний lift')
    axes[0].plot(slice_s.min_support, slice_s.mean_confidence, 's-', label='Средняя confidence')
    axes[0].set(xlabel='min_support при confidence >= 0.3', ylabel='Средняя метрика')
    axes[1].plot(slice_c.min_confidence, slice_c.mean_lift, 'o-', label='Средний lift')
    axes[1].plot(slice_c.min_confidence, slice_c.mean_confidence, 's-', label='Средняя confidence')
    axes[1].set(xlabel='min_confidence при support >= 0.02', ylabel='Средняя метрика')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    figure('04_parameter_metrics')
    trivial = rules_cache[(.02,.1)].copy()
    trivial['distance_to_independence'] = (trivial.lift - 1).abs()
    trivial = trivial.sort_values(['distance_to_independence', 'rule']).head(6)
    display(trivial[['rule','support','confidence','lift','conviction']].round(5))
    export(trivial, 'near_independent_examples')

    print("\nЭтап 6/9: Минимальные поддержки и границы появления", flush=True)

    vertical = {item: 0 for item in encoder.columns_}
    for transaction_id, transaction in enumerate(transactions):
        for item in transaction:
            vertical[item] |= 1 << transaction_id

    def minimum_observed_support(k):
        if k == 1:
            item = min(vertical, key=lambda value: (vertical[value].bit_count(), value))
            return vertical[item].bit_count(), item
        best, witness = N+1, None
        seen = set()
        for transaction in sorted(transactions, key=len, reverse=True):
            for candidate in combinations(transaction, k):
                if candidate in seen:
                    continue
                seen.add(candidate)
                bits = vertical[candidate[0]]
                for item in candidate[1:]:
                    bits &= vertical[item]
                count = bits.bit_count()
                if count < best:
                    best, witness = count, items_text(candidate)

                if best == 1:
                    return best, witness
        return (best, witness) if witness is not None else (0, None)

    def boundary_for_length(k, confidence=None):
        low, high = 1, N
        best_count, witness = 0, None
        while low <= high:
            count = (low + high) // 2

            threshold = (count - .25) / N
            found = fpgrowth(basket, min_support=threshold,
                             use_colnames=True, max_len=k)
            candidates = found[found.itemsets.map(len) == k]
            if confidence is None:
                exists = not candidates.empty
                sample = items_text(candidates.iloc[0].itemsets) if exists else None
            else:
                generated = generate_rules(found, confidence=confidence)
                generated = generated[generated.length == k]
                exists = not generated.empty
                sample = generated.iloc[0].rule if exists else None
            if exists:
                best_count, witness, low = count, sample, count+1
            else:
                high = count-1
        return best_count, witness

    boundaries = []
    for k in range(1, 7):
        min_count, min_example = minimum_observed_support(k)
        count, itemset = boundary_for_length(k)
        rule_count, rule = boundary_for_length(k, CONFIDENCE) if k >= 2 else (0, None)
        boundaries.append({'k':k, 'min_observed_count':min_count,
            'min_observed_support':min_count/N, 'min_example':min_example,
            'max_itemset_count':count,
            'max_itemset_support':count/N, 'itemset_example':itemset,
            'max_rule_count_c03':rule_count,
            'max_rule_support_c03':rule_count/N if k >= 2 else np.nan,
            'rule_example':rule})
        print('k =', k, 'граница набора:', count, '/', N,
              'граница правила:', rule_count if k >= 2 else 'нет правила')
    boundaries = pd.DataFrame(boundaries)
    export(boundaries, 'support_boundaries')
    print('Минимальная положительная эмпирическая поддержка:', 1/N)
    display(boundaries.round(7))
    plt.figure(figsize=(9,4.5))
    plt.plot(boundaries.k, boundaries.max_itemset_support, 'o-', label='Хотя бы один набор длины k')
    plt.plot(boundaries.k, boundaries.max_rule_support_c03, 's--', label='Хотя бы одно правило, confidence >= 0.3')
    plt.axhline(.02, color='#b34b3f', linestyle=':', label='Исходная поддержка 0.02')
    plt.xticks(boundaries.k); plt.xlabel('k = число объектов в объединении частей правила')
    plt.ylabel('Максимальный допустимый порог поддержки')
    plt.title('Границы появления наборов и правил'); plt.legend()
    figure('05_support_boundaries')

    print("\nЭтап 7/9: Направленный граф правил", flush=True)

    graph_rules = rules_apriori[rules_apriori.consequents.map(len)==1].head(15)
    G = nx.DiGraph()
    for row in graph_rules.itertuples():
        G.add_edge(items_text(row.antecedents), items_text(row.consequents),
                   confidence=row.confidence, lift=row.lift, support=row.support)
    targets = ['Ozark', 'Sex Education', 'Mr. Robot']
    sources = sorted(node for node in G if node not in targets)
    pos = {node: (0, i) for i,node in enumerate(sources)}
    pos.update({'Ozark': (3, 8.5), 'Sex Education': (3, 2), 'Mr. Robot': (1.7, 10.5)})
    plt.figure(figsize=(12,10))
    nx.draw_networkx_nodes(G, pos, node_size=2200, node_color='#d9e8ef', edgecolors='#387fa5')
    labels = {node: textwrap.fill(node, 18) for node in G}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=9)
    edge_list = list(G.edges())
    nx.draw_networkx_edges(G, pos, edgelist=edge_list, arrows=True, arrowsize=20,
        node_size=2200, width=[G[u][v]['lift'] for u,v in edge_list],
        edge_color='#557584', connectionstyle='arc3,rad=0.04')
    nx.draw_networkx_edge_labels(G, pos,
        edge_labels={(u,v):f"{G[u][v]['confidence']:.2f}" for u,v in edge_list},
        font_size=8, rotate=False, label_pos=.75)
    plt.title('15 правил с наибольшим lift: направление стрелки A → B\n'
              'Подпись ребра — confidence; толщина — lift; составной узел означает И')
    plt.axis('off'); figure('06_rules_graph')
    graph_summary = {'nodes':G.number_of_nodes(), 'edges':G.number_of_edges(),
        'weak_components':nx.number_weakly_connected_components(G),
        'in_degree':dict(sorted(G.in_degree(), key=lambda p:(-p[1],p[0])))}
    print('Характеристики отображённого подграфа:', graph_summary)

    print("\nЭтап 8/9: Собственная визуализация", flush=True)

    visual = rules_apriori.sort_values(['confidence','rule']).copy()
    fig, ax = plt.subplots(figsize=(13,13))
    points = ax.scatter(visual.confidence, range(len(visual)),
        s=visual.support*9000, c=visual.lift, cmap='viridis', alpha=.9,
        edgecolors='white', linewidths=.7)
    ax.set_yticks(range(len(visual)), visual.rule, fontsize=8)
    ax.set(xlabel='Достоверность (confidence)', ylabel='',
           title='Карта ассоциативных правил: три метрики одновременно')
    ax.axvline(.3, color='#b34b3f', linestyle='--', linewidth=1)
    ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
    fig.colorbar(points, ax=ax, label='Лифт (lift)', fraction=.035, pad=.025)
    for support in [.02,.05,.075]:
        ax.scatter([], [], s=support*9000, c='gray', alpha=.6, label=f'support = {support:g}')
    ax.legend(loc='lower right', fontsize=8, labelspacing=1.4)
    figure('07_bubble_rules')

    visual['id'] = ['R' + str(index+1).zfill(2) for index in visual.index]
    fig, ax = plt.subplots(figsize=(8,8))
    points = ax.scatter(visual.confidence, range(len(visual)),
        s=visual.support*5000, c=visual.lift, cmap='viridis', edgecolors='white')
    ax.set_yticks(range(len(visual)), visual.id, fontsize=9)
    ax.set_xlabel('Достоверность (confidence)')
    ax.set_title('Карта 39 правил: X — confidence, цвет — lift,\nплощадь круга — support', fontsize=12)
    ax.axvline(.3, color='#b34b3f', linestyle='--', linewidth=1)
    ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
    fig.colorbar(points,ax=ax,label='Лифт',fraction=.05)
    for support in [.02,.05,.075]:
        ax.scatter([],[],s=support*5000,c='gray',label=f'support = {support:g}')
    ax.legend(loc='lower right',fontsize=8,labelspacing=1.3)
    figure('07b_bubble_compact')

    print("\nЭтап 9/9: Сохранение итоговой сводки", flush=True)
    summary = {'source': SOURCE, 'download_url': DOWNLOAD, 'versions':versions,
        'overview':overview, 'baseline_itemsets':len(frequent_apriori),
        'baseline_rules':len(rules_apriori),
        'baseline_lengths':{str(k):int(v) for k,v in
            frequent_apriori.groupby(frequent_apriori.itemsets.map(len)).size().items()},
        'graph':graph_summary}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Расчёты выполнены. Все таблицы и рисунки сохранены в', OUT.name)

if __name__ == "__main__":
    main()
