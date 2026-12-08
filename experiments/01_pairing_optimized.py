"""Experiment 1 extension: optimal scalar penalties for commuting Hessians.

Reuse Design B spectra and permutation ordering, quantify residual pairing
sensitivity after exact scalar tuning, and validate the common-interval
criterion for attaining a convergence factor strictly below one half.
Run from the project root: python -m experiments.01_pairing_optimized
"""

import argparse
import hashlib
import json
import platform
from itertools import permutations
from pathlib import Path

import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.spectral import commuting_convergence_factor, optimal_penalty_commuting

# ============================================================
# Experimental configuration
# ============================================================
ATOL = 1e-12
RTOL = 1e-10
ERROR_REDUCTION = 1e-6
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / 'data' / '01_pairing'
OUTPUT_DIR = INPUT_DIR / 'optimized'
FIGURE_DIR = PROJECT_ROOT / 'figures' / '01_pairing' / 'optimized'


# ============================================================
# Load and verify original experiment inputs
# ============================================================
def load_pairing_results(input_dir):
    """Load original data, preserve permutation order, and check completeness."""
    data, hashes = {}, {}
    # Read exact input bytes and record their hashes for reproducibility.
    for name in ('metadata', 'instances', 'pairing_results', 'summary'):
        raw = (input_dir / f'{name}.json').read_bytes()
        data[name] = json.loads(raw)
        hashes[f'{name}.json'] = hashlib.sha256(raw).hexdigest()

    # Validate the stored permutation ordering without reordering it.
    meta = data['metadata']
    n = meta['dimension']
    perm_list = [tuple(p) for p in meta['permutations']]
    expected = set(permutations(range(n)))
    if len(perm_list) != len(expected) or set(perm_list) != expected:
        raise ValueError('Incomplete or duplicated permutation list')
    perms = np.array(perm_list, dtype=int)
    gammas = meta['penalty_multipliers']
    if (len(set(gammas)) != len(gammas) or not all(np.isfinite(g) and g > 0 for g in gammas)
            or meta['baseline_multiplier'] != 1.0 or 1.0 not in gammas):
        raise ValueError('Invalid penalty multipliers or baseline')

    # Join saved records by instance ID and multiplier, never by file order.
    instances = {r['instance_id']: r for r in data['instances']}
    raw_results = {(r['instance_id'], r['gamma']): r for r in data['pairing_results']}
    keys = {(i, g) for i in instances for g in gammas}
    if len(instances) != len(data['instances']) or len(instances) != meta['n_instances']:
        raise ValueError('Invalid instance count or duplicate IDs')
    if len(raw_results) != len(data['pairing_results']) or set(raw_results) != keys:
        raise ValueError('Missing or duplicated pairing results')
    representative_ids = data['summary']['representative_ids']
    if not set(representative_ids.values()) <= set(instances):
        raise ValueError('Unknown representative instance ID')
    return meta, instances, raw_results, perms, representative_ids, hashes


def compute_penalty_interval(a, b):
    """Return L, U such that q(rho) < 0.5 exactly when L < rho < U."""
    # Intersect the open intervals between paired eigenvalues.
    return float(np.max(np.minimum(a, b))), float(np.min(np.maximum(a, b)))


def optimize_pairings(instance, raw_results, perms, gammas):
    """Optimize all pairings independently and retain numerical diagnostics."""
    # Restore spectra and the original common reference penalty.
    i = instance['instance_id']
    a, b = (np.asarray(instance[key], dtype=float) for key in ('a', 'b'))
    rho0 = float(instance['rho0'])
    n = perms.shape[1]
    if (a.shape != (n,) or b.shape != (n,) or not np.all(np.isfinite(np.r_[a,b,rho0]))
            or np.any(a <= 0) or np.any(b <= 0) or rho0 <= 0
            or np.any(np.diff(a) < 0) or np.any(np.diff(b) < 0)):
        raise ValueError(f'Invalid spectra or penalty for instance {i}')
    # Verify the geometric mean rule independently.
    rho_reference = np.exp(np.mean(np.log(np.r_[a,b])))
    if not np.isclose(rho0, rho_reference, atol=ATOL, rtol=RTOL):
        raise ValueError(f'Invalid baseline penalty for instance {i}')

    # Load all five saved penalty conditions in their original permutation order.
    saved = {}
    for gamma in gammas:
        record = raw_results[i, gamma]
        factors = np.asarray(record['factors'], dtype=float)
        if (factors.shape != (len(perms),) or not np.all((factors > 0) & (factors < 1))
                or not np.isclose(record['rho'], gamma*rho0, atol=ATOL, rtol=RTOL)):
            raise ValueError(f'Invalid saved condition: instance {i}, gamma {gamma}')
        saved[gamma] = factors

    # Optimize each pairing and verify the result against independent formulas.
    results = []
    for j, pi in enumerate(perms):
        paired_b = b[pi]
        fixed = float(saved[1.0][j])
        rho_opt, q_opt = optimal_penalty_commuting(a, paired_b)
        rho_opt, q_opt = float(rho_opt), float(q_opt)
        if not np.isfinite(rho_opt) or rho_opt <= 0 or not 0 < q_opt < 1:
            raise ValueError(f'Invalid optimizer result: instance {i}, permutation {j}')

        # Recompute the saved factors at every common penalty using the public API.
        recomputed = np.array([commuting_convergence_factor(a, paired_b, g*rho0) for g in gammas])
        original = np.array([saved[g][j] for g in gammas])
        # Independently evaluate the optimum using transformed eigenvalue products.
        alpha = (a-rho_opt)/(a+rho_opt)
        beta = (paired_b-rho_opt)/(paired_b+rho_opt)
        q_check = float(0.5*(1+np.max(alpha*beta)))
        lower, upper = compute_penalty_interval(a, paired_b)
        # Treat numerical proximity to the threshold separately from strict classification.
        interval_ambiguous = bool(np.isclose(lower, upper, atol=0, rtol=RTOL))
        factor_ambiguous = bool(abs(q_opt-0.5) <= ATOL)
        ambiguous = interval_ambiguous or factor_ambiguous
        predicts_fast = lower < upper
        observed_fast = q_opt < 0.5
        # A nonempty interval must contain any optimal penalty with q_opt < 0.5.
        interval_location = (not observed_fast or ambiguous or lower < rho_opt < upper)
        checks = {
            'saved_factors': bool(np.allclose(recomputed, original, atol=ATOL, rtol=RTOL)),
            'optimal_factor': bool(np.isclose(q_opt, q_check, atol=ATOL, rtol=RTOL)),
            'no_worse_than_saved': bool(np.all(q_opt <= original + ATOL + RTOL*np.abs(original))),
            'interval_prediction': bool(ambiguous or predicts_fast == observed_fast),
            'interval_location': bool(interval_location),
        }
        # Save signed improvements without clipping away numerical discrepancies.
        k_fixed = int(np.ceil(np.log(ERROR_REDUCTION)/np.log(fixed)))
        k_opt = int(np.ceil(np.log(ERROR_REDUCTION)/np.log(q_opt)))
        results.append({
            'instance_id': i, 'permutation_index': j, 'permutation': pi,
            'rho0': rho0, 'q_fixed': fixed, 'rho_opt': rho_opt, 'q_opt': q_opt,
            'tuning_benefit': fixed-q_opt, 'gamma_opt': rho_opt/rho0,
            'log_gamma_opt': np.log10(rho_opt/rho0),
            'lower_bound': lower, 'upper_bound': upper,
            'interval_predicts_fast': bool(predicts_fast), 'threshold_ambiguous': ambiguous,
            'fixed_fast': bool(fixed < 0.5-ATOL), 'optimized_fast': bool(q_opt < 0.5-ATOL),
            'fixed_threshold_ambiguous': bool(abs(fixed-0.5) <= ATOL),
            'optimized_threshold_ambiguous': factor_ambiguous,
            'ideal_iterations_fixed': k_fixed, 'ideal_iterations_opt': k_opt,
            'ideal_iteration_speedup': k_fixed/k_opt,
            'max_saved_discrepancy': float(np.max(np.abs(recomputed-original))),
            'optimal_factor_discrepancy': abs(q_opt-q_check),
            'checks': checks, 'passed': all(checks.values()),
        })
    return results


def describe(values):
    """Summarize a nonempty numerical population without assuming normality."""
    x = np.asarray(values, dtype=float)
    return {'min': float(x.min()), 'mean': float(x.mean()), 'median': float(np.median(x)),
            'p10': float(np.quantile(x,.1)), 'p90': float(np.quantile(x,.9)), 'max': float(x.max())}


def summarize_instance(records, perms, tie_atol):
    """Compare fixed and tuned extrema, retaining all tied permutation indices."""
    # Preserve corresponding permutation order when comparing the two regimes.
    fixed = np.array([r['q_fixed'] for r in records])
    opt = np.array([r['q_opt'] for r in records])
    benefit = fixed-opt
    logs = np.array([r['log_gamma_opt'] for r in records])
    def ties(x, target):
        return np.flatnonzero(np.isclose(x, target, atol=tie_atol, rtol=0)).tolist()
    fixed_best, fixed_worst = ties(fixed,fixed.min()), ties(fixed,fixed.max())
    opt_best, opt_worst = ties(opt,opt.min()), ties(opt,opt.max())
    aligned = int(np.flatnonzero(np.all(perms == np.arange(perms.shape[1]),axis=1))[0])
    reversed_idx = int(np.flatnonzero(np.all(perms == np.arange(perms.shape[1])[::-1],axis=1))[0])
    # Compare the extrema of each regime, rather than assuming rankings persist.
    gap_fixed, gap_opt = float(np.ptp(fixed)), float(np.ptp(opt))
    reduction = gap_fixed-gap_opt
    return {
        'instance_id': records[0]['instance_id'], 'fixed_gap': gap_fixed, 'optimized_gap': gap_opt,
        'gap_reduction': reduction, 'relative_gap_reduction': reduction/gap_fixed if gap_fixed > ATOL else None,
        'gap_status': 'reduced' if reduction > tie_atol else 'increased' if reduction < -tie_atol else 'unchanged',
        'fixed_min': fixed.min(), 'fixed_max': fixed.max(), 'optimized_min': opt.min(), 'optimized_max': opt.max(),
        'best_envelope_improvement': fixed.min()-opt.min(), 'worst_envelope_improvement': fixed.max()-opt.max(),
        'tuning_benefit': describe(benefit), 'aligned_benefit': benefit[aligned], 'reversed_benefit': benefit[reversed_idx],
        # Report the range of benefits for all baseline-worst ties, not an arbitrary one.
        'baseline_worst_benefit': describe(benefit[fixed_worst]),
        'fixed_best_indices': fixed_best, 'fixed_worst_indices': fixed_worst,
        'optimized_best_indices': opt_best, 'optimized_worst_indices': opt_worst,
        'best_extrema_overlap': bool(set(fixed_best)&set(opt_best)),
        'worst_extrema_overlap': bool(set(fixed_worst)&set(opt_worst)),
        'aligned_is_optimized_worst': aligned in opt_worst,
        'reversed_is_optimized_best': reversed_idx in opt_best,
        'log_penalty_spread': float(np.ptp(logs)), 'penalty_ratio': float(10**np.ptp(logs)),
        'fixed_fast_count': sum(r['fixed_fast'] for r in records),
        'optimized_fast_count': sum(r['optimized_fast'] for r in records),
        'passed': all(r['passed'] for r in records),
    }


def validate_grid(records, instances, count=30):
    """Check a predetermined subset against a dense log grid (not an optimizer)."""
    # Select evenly spaced record indices, independently of measured outcomes.
    indices = np.unique(np.linspace(0,len(records)-1,min(count,len(records)),dtype=int))
    checks = []
    for index in indices:
        r = records[index]
        instance = instances[r['instance_id']]
        a = np.asarray(instance['a']); b = np.asarray(instance['b'])[r['permutation']]
        # All coordinate stationary points lie between these endpoints; the
        # maximum curve decreases before the smallest and increases after the largest.
        stationary = np.sqrt(a*b)
        rho = np.geomspace(stationary.min(), stationary.max(), 4097)[:,None]
        factors = np.max((rho**2+a*b)/((rho+a)*(rho+b)),axis=1)
        grid_min = float(factors.min())
        checks.append({'instance_id':r['instance_id'],'permutation_index':r['permutation_index'],
                       'grid_min':grid_min,'grid_minus_analytic':grid_min-r['q_opt'],
                       'passed':bool(r['q_opt'] <= grid_min+ATOL+RTOL*abs(grid_min))})
    return checks


def summarize_results(records, summaries, grid_checks):
    """Aggregate paired comparisons across independent spectral instances."""
    # Instance-level gaps are the main statistical observations.
    result = {key: describe([s[key] for s in summaries]) for key in
              ('fixed_gap','optimized_gap','gap_reduction','log_penalty_spread','penalty_ratio',
               'fixed_min','fixed_max','optimized_min','optimized_max','best_envelope_improvement','worst_envelope_improvement')}
    result.update({
        'n_instances': len(summaries), 'n_optimizations': len(records),
        'gap_status_counts': {key:sum(s['gap_status']==key for s in summaries) for key in ('reduced','unchanged','increased')},
        'tuning_benefit': describe([r['tuning_benefit'] for r in records]),
        'instance_mean_tuning_benefit': describe([s['tuning_benefit']['mean'] for s in summaries]),
        'baseline_worst_mean_benefit': describe([s['baseline_worst_benefit']['mean'] for s in summaries]),
        'ideal_iteration_speedup': describe([r['ideal_iteration_speedup'] for r in records]),
        'fixed_fast_count': sum(r['fixed_fast'] for r in records),
        'optimized_fast_count': sum(r['optimized_fast'] for r in records),
        'new_fast_count': sum(r['q_fixed'] > .5+ATOL and r['optimized_fast'] for r in records),
        'fixed_threshold_ambiguous_count': sum(r['fixed_threshold_ambiguous'] for r in records),
        'optimized_threshold_ambiguous_count': sum(r['optimized_threshold_ambiguous'] for r in records),
        'interval_ambiguous_count': sum(r['threshold_ambiguous'] for r in records),
        'interval_predicts_fast_count': sum(r['interval_predicts_fast'] for r in records),
        'interval_checks_passed': sum(r['checks']['interval_prediction'] and not r['threshold_ambiguous'] for r in records),
        'best_extrema_overlap_count': sum(s['best_extrema_overlap'] for s in summaries),
        'worst_extrema_overlap_count': sum(s['worst_extrema_overlap'] for s in summaries),
        'aligned_optimized_worst_count': sum(s['aligned_is_optimized_worst'] for s in summaries),
        'reversed_optimized_best_count': sum(s['reversed_is_optimized_best'] for s in summaries),
        'max_saved_discrepancy': max(r['max_saved_discrepancy'] for r in records),
        'max_optimal_factor_discrepancy': max(r['optimal_factor_discrepancy'] for r in records),
        'failed_pairings': [[r['instance_id'],r['permutation_index']] for r in records if not r['passed']],
        'grid_checks': grid_checks,
        'all_passed': all(r['passed'] for r in records) and all(r['passed'] for r in grid_checks),
    })
    return result


# ============================================================
# Serialization and figures
# ============================================================
def _json_converter(obj):
    """Convert NumPy objects recursively to strict JSON-compatible values."""
    if isinstance(obj, dict): return {k:_json_converter(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)): return [_json_converter(v) for v in obj]
    if isinstance(obj,np.ndarray): return _json_converter(obj.tolist())
    if isinstance(obj,np.generic): return _json_converter(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj): raise ValueError('Nonfinite JSON value')
    return obj


def save_results(metadata, records, summaries, summary, output_dir):
    """Save all new results separately from the original experiment."""
    output_dir.mkdir(parents=True,exist_ok=True)
    for name, data in [('metadata',metadata),('optimization_results',records),('instance_summary',summaries),('summary',summary)]:
        # Write each complete JSON file through a temporary sibling file.
        path = output_dir/f'{name}.json'
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(_json_converter(data),indent=2,allow_nan=False)+'\n',encoding='utf-8')
        tmp.replace(path)


def generate_figures(records, summaries, representative_ids, figure_dir):
    """Generate six comparative figures using the same original instances."""
    figure_dir.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ('pdf','png'):
            fig.savefig(figure_dir/f'{name}.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    # 1. Compare within-instance pairing gaps to the equality diagonal.
    fixed = np.array([s['fixed_gap'] for s in summaries]); opt = np.array([s['optimized_gap'] for s in summaries])
    fig,ax=plt.subplots(figsize=(6,6)); ax.scatter(fixed,opt,s=16,alpha=.55)
    lim=max(fixed.max(),opt.max())*1.05
    ax.plot([0,lim],[0,lim],'--',label='Equal gaps'); ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Fixed pairing gap',ylabel='Optimized pairing gap',title='Residual pairing sensitivity'); ax.set_aspect('equal'); ax.legend()
    save(fig,'fixed_vs_optimized_gap')
    # 2. Compare population distributions of best and worst envelopes.
    fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([[s[k] for s in summaries] for k in ('fixed_min','optimized_min','fixed_max','optimized_max')]); ax.set_xticks([1,2,3,4],['Best\nfixed','Best\noptimized','Worst\nfixed','Worst\noptimized']); ax.set(ylabel='Convergence factor',ylim=(0,1),title='Convergence envelopes before and after tuning'); save(fig,'convergence_factor_comparison')
    # 3. Quantify the spread of selected optimal penalties on a logarithmic scale.
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist([s['log_penalty_spread'] for s in summaries],bins=25); ax.set(xlabel='log10(max optimal penalty / min optimal penalty)',ylabel='Spectral pairs',title='Within-instance optimal penalty spread'); save(fig,'optimal_penalty_spread')
    # 4. Preserve fixed-penalty rank when plotting optimized factors, so each
    # horizontal position refers to the same permutation in both curves.
    fig,axes=plt.subplots(1,len(representative_ids),figsize=(4.5*len(representative_ids),4),squeeze=False,sharey=True)
    for ax,(label,i) in zip(axes[0],representative_ids.items()):
        group=[r for r in records if r['instance_id']==i]; group.sort(key=lambda r:(r['q_fixed'],r['permutation_index']))
        rank=np.arange(1,len(group)+1)
        ax.plot(rank,[r['q_fixed'] for r in group],'o-',ms=3,label='Fixed'); ax.plot(rank,[r['q_opt'] for r in group],'o-',ms=3,label='Optimized'); ax.set(title=f'{label.title()} gap (ID {i})',xlabel='Fixed permutation rank',ylim=(0,1)); ax.legend()
    axes[0,0].set_ylabel('Convergence factor'); save(fig,'representative_profiles')
    # 5. Report definite below-threshold, ambiguous, and remaining pairings.
    fig,ax=plt.subplots(figsize=(6,4)); total=len(records)
    fast=np.array([sum(r[k] for r in records) for k in ('fixed_fast','optimized_fast')])*100/total
    amb=np.array([sum(r[k] for r in records) for k in ('fixed_threshold_ambiguous','optimized_threshold_ambiguous')])*100/total
    ax.bar([0,1],fast,label='Definitely below 0.5'); ax.bar([0,1],amb,bottom=fast,label='Near threshold'); ax.bar([0,1],100-fast-amb,bottom=fast+amb,label='Above threshold'); ax.set_xticks([0,1],['Fixed','Optimized']); ax.set(ylabel='Pairings (%)',ylim=(0,100),title='Achievability of convergence factors below 0.5'); ax.legend(); save(fig,'threshold_achievability')
    # 6. Display individual tuning improvements descriptively; permutations
    # within a spectral instance are not independent statistical samples.
    fig,ax=plt.subplots(figsize=(7,4)); ax.scatter([r['q_fixed'] for r in records],[r['tuning_benefit'] for r in records],s=8,alpha=.15); ax.axhline(0,ls='--',lw=1); ax.set(xlabel='Original convergence factor',ylabel='Tuning benefit (fixed − optimized)',title='Benefit of optimal scalar penalty selection'); save(fig,'tuning_benefit')


def print_summary(s):
    """Report the main research comparisons and numerical validation status."""
    print('\nEXPERIMENT 1 EXTENSION: OPTIMAL SCALAR PENALTY')
    print(f"Independent spectral pairs: {s['n_instances']}; optimizations: {s['n_optimizations']}")
    for key in ('fixed_gap','optimized_gap','gap_reduction','tuning_benefit','baseline_worst_mean_benefit','log_penalty_spread','ideal_iteration_speedup'):
        d=s[key]; print(f"{key:32s} mean={d['mean']:.6f} median={d['median']:.6f} p90={d['p90']:.6f}")
    print('Gap status:',s['gap_status_counts'])
    print(f"Definitely below 0.5: fixed {s['fixed_fast_count']}, optimized {s['optimized_fast_count']} / {s['n_optimizations']}")
    print(f"Interval checks passed: {s['interval_checks_passed']}; ambiguous: {s['interval_ambiguous_count']}")
    print(f"Maximum saved-factor discrepancy: {s['max_saved_discrepancy']:.3e}")
    print(f"Maximum optimal-factor discrepancy: {s['max_optimal_factor_discrepancy']:.3e}")
    print('Dense grid checks:',sum(g['passed'] for g in s['grid_checks']),'/',len(s['grid_checks']))
    print('Validation:', 'PASSED' if s['all_passed'] else 'FAILED')


def main():
    """Load, optimize, validate, summarize, save, and visualize the extension."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=INPUT_DIR)
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--figure-dir',type=Path,default=FIGURE_DIR)
    args=parser.parse_args()
    output_dir=args.output_dir or args.input_dir/'optimized'
    # 1. Load original experimental population and verify its structure.
    meta,instances,raw,perms,representative_ids,hashes=load_pairing_results(args.input_dir)
    # 2. Optimize every permutation of every original instance without resampling.
    records=[]; summaries=[]
    for i in sorted(instances):
        group=optimize_pairings(instances[i],raw,perms,meta['penalty_multipliers'])
        records.extend(group)
        summaries.append(summarize_instance(group,perms,meta.get('tie_atol',ATOL)))
    # 3. Independently check a predetermined subset with a dense penalty grid.
    grid_checks=validate_grid(records,instances)
    # 4. Aggregate comparisons and record reproducibility information.
    summary=summarize_results(records,summaries,grid_checks)
    metadata={'experiment':'01_pairing_optimized','source_seed':meta['seed'],'n_instances':len(instances),
              'dimension':meta['dimension'],'permutations':perms,'penalty_multipliers':meta['penalty_multipliers'],
              'representative_ids':representative_ids,'input_sha256':hashes,'atol':ATOL,'rtol':RTOL,
              'tie_atol':meta.get('tie_atol',ATOL),'error_reduction':ERROR_REDUCTION,
              'grid_selection':'30 evenly spaced record indices; 4097 log-spaced penalties between extreme stationary points',
              'python_version':platform.python_version(),'numpy_version':np.__version__,
              'scipy_version':scipy.__version__,'matplotlib_version':matplotlib.__version__}
    # 5. Save diagnostics before enforcing numerical validation.
    save_results(metadata,records,summaries,summary,output_dir)
    print_summary(summary)
    if not summary['all_passed']:
        raise RuntimeError(f'Validation failed; inspect {output_dir}')
    # 6. Generate figures only once numerical checks have passed.
    generate_figures(records,summaries,representative_ids,args.figure_dir)
    print(f'Data: {output_dir}\nFigures: {args.figure_dir}')


if __name__ == '__main__':
    main()
