"""Runs the full analysis: python -m analysis.run  ->  outputs/results.json, outputs/*.csv, docs/*.png"""
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from analysis.abtest import balance, holm, mean_difference, minimum_detectable_lift, srm_check, two_proportions

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw' / 'hillstrom.csv'
OUT, DOCS = ROOT / 'outputs', ROOT / 'docs'
CONTROL = 'No E-Mail'
ARMS = ['Mens E-Mail', 'Womens E-Mail']
LABEL = {'Mens E-Mail': "Men's email", 'Womens E-Mail': "Women's email"}
COVARIATES = ['recency', 'history', 'mens', 'womens', 'newbie']


def load():
    d = pd.read_csv(RAW)
    assert len(d) == 64_000 and d.isna().sum().sum() == 0, 'unexpected raw file'
    # what the customer bought in the past 12 months, before the campaign
    d['prior'] = np.select([(d.mens == 1) & (d.womens == 1), d.mens == 1], ['Both', 'Mens only'], 'Womens only')
    return d


def effects(d):
    c = d[d.segment == CONTROL]
    rows = []
    for arm in ARMS:
        t = d[d.segment == arm]
        for metric in ['visit', 'conversion']:
            r = two_proportions(t[metric].sum(), len(t), c[metric].sum(), len(c))
            rows.append({'arm': arm, 'metric': metric, **r})
        rows.append({'arm': arm, 'metric': 'spend', **mean_difference(t.spend, c.spend)})
    e = pd.DataFrame(rows)
    e['p_holm'] = np.nan
    for metric, g in e.groupby('metric'):  # two arms vs one control, per metric
        e.loc[g.index, 'p_holm'] = holm(g.p_value)
    return e


def by_prior(d):
    """Conversion lift of each email within each past-purchase group."""
    rows = []
    for prior, g in d.groupby('prior'):
        c = g[g.segment == CONTROL]
        for arm in ARMS:
            t = g[g.segment == arm]
            r = two_proportions(t.conversion.sum(), len(t), c.conversion.sum(), len(c))
            rows.append({'prior': prior, 'arm': arm, 'n_treated': len(t), 'n_control': len(c), **r})
    return pd.DataFrame(rows)


def interaction_test(d):
    """Likelihood-ratio test: does the email's effect on conversion depend on past purchases?"""
    full = smf.logit('conversion ~ C(segment) * C(prior)', d).fit(disp=0)
    base = smf.logit('conversion ~ C(segment) + C(prior)', d).fit(disp=0)
    lr = 2 * (full.llf - base.llf)
    df = full.df_model - base.df_model
    return {'lr_stat': lr, 'df': df, 'p_value': stats.chi2.sf(lr, df)}


def chart_conversion(e):
    conv = e[e.metric == 'conversion']
    labels = ['No email'] + [LABEL[a] for a in ARMS]
    rates = [conv.control.iloc[0]] + list(conv.treatment)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    bars = ax.bar(labels, [r * 100 for r in rates], color=['#9aa4b2', '#2f6fde', '#7aa5ee'])
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, r * 100 + 0.03, f'{r:.2%}', ha='center', fontsize=10)
    ax.set_ylabel('Purchase rate (%)')
    ax.set_title('Share of customers who bought within 2 weeks', loc='left', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS / 'conversion_by_arm.png')
    plt.close(fig)


def chart_by_prior(p):
    groups = ['Mens only', 'Womens only', 'Both']
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    x = np.arange(len(groups))
    for k, (arm, color) in enumerate(zip(ARMS, ['#2f6fde', '#7aa5ee'])):
        g = p[p.arm == arm].set_index('prior').loc[groups]
        y = g['diff'] * 100
        err = np.vstack([y - g.ci_low * 100, g.ci_high * 100 - y])
        ax.bar(x + (k - 0.5) * 0.38, y, 0.38, yerr=err, capsize=3, color=color,
               label=LABEL[arm])
    ax.axhline(0, color='#333', lw=0.8)
    ax.set_xticks(x, ['Bought men\'s only', 'Bought women\'s only', 'Bought both'])
    ax.set_ylabel('Extra purchase rate vs no email (pts)')
    ax.set_title('Lift by past purchases, with 95% intervals', loc='left', fontsize=11)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS / 'lift_by_past_purchase.png')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    d = load()
    sizes = d.segment.value_counts()
    bal = balance(d, 'segment', CONTROL, COVARIATES)
    e = effects(d)
    p = by_prior(d)
    inter = interaction_test(d)
    p_c = d[d.segment == CONTROL].conversion.mean()
    spend = e[e.metric == 'spend'].set_index('arm')
    results = {
        'arm_sizes': sizes.to_dict(),
        'srm_p_value': srm_check(sizes.values),
        'max_abs_smd': float(bal.smd.abs().max()),
        'minimum_detectable_conversion_lift': minimum_detectable_lift(p_c, int(sizes.min())),
        'interaction_test': inter,
        # incremental revenue from sending 1,000 emails, with its 95% bootstrap interval
        'revenue_per_1000_emails': {arm: {k: spend.loc[arm, k] * 1000 for k in ['diff', 'ci_low', 'ci_high']}
                                    for arm in ARMS},
        # which email to send, when sending one: men's vs women's directly, all customers
        'mens_vs_womens_conversion': two_proportions(
            d[d.segment == ARMS[0]].conversion.sum(), int(sizes[ARMS[0]]),
            d[d.segment == ARMS[1]].conversion.sum(), int(sizes[ARMS[1]])),
        # does an email change how much a buyer spends, or only how many buy?
        'buyers_spend_p_value_mens_vs_none': stats.ttest_ind(
            d[(d.segment == ARMS[0]) & (d.spend > 0)].spend, d[(d.segment == CONTROL) & (d.spend > 0)].spend,
            equal_var=False).pvalue,
        'buyers_avg_order': d[d.spend > 0].groupby('segment').spend.mean().to_dict(),
    }
    e.to_csv(OUT / 'effects.csv', index=False)
    p.to_csv(OUT / 'effects_by_past_purchase.csv', index=False)
    bal.to_csv(OUT / 'balance.csv', index=False)
    (OUT / 'results.json').write_text(json.dumps(results, indent=2, default=float))
    chart_conversion(e)
    chart_by_prior(p)
    pd.set_option('display.width', 160)
    print(e.round(4).to_string(index=False))
    print(p[['prior', 'arm', 'treatment', 'control', 'diff', 'ci_low', 'ci_high', 'p_value']].round(4).to_string(index=False))
    print(json.dumps(results, indent=2, default=float))


if __name__ == '__main__':
    main()
