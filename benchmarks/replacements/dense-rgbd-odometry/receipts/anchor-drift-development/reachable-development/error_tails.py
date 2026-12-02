"""Describe intermediate and persistent errors on every issued development pose."""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def episodes(rows, field, threshold):
    series = []
    current = []
    for f in rows:
        if f.get(field, 0) <= threshold or (current and f['frame'] != current[-1]+1):
            if current:
                series.append(current)
                current = []
        if f.get(field, 0) > threshold:
            current.append(f['frame'])
    if current:
        series.append(current)
    return series


def run():
    data = json.loads(gzip.decompress((HERE/'frame-errors.json.gz').read_bytes()))
    rows = json.loads((HERE/'dex.json').read_bytes())['rows']
    summary = {}
    for arm, label in [('sdk','candidate'), ('native','native_t4')]:
        published = sum(r[label]['published'] for r in rows)
        frames = sum(r[label]['denominator'] for r in rows)
        result = dict(published=published, labeled=frames, thresholds=[])
        for field, thresholds in [('angle_deg',(15,30,45,60,90)), ('add_mm',(10,25,50,75,100))]:
            for cutoff in thresholds:
                count, longest, persistent = 0, 0, []
                for t in data['tracks']:
                    measurements = [f[arm] for f in t['frames']]
                    for span in episodes(measurements, field, cutoff):
                        count += len(span)
                        longest = max(longest, len(span))
                        if len(span) >= 5:
                            persistent.append(dict(stream=t['stream'],start=span[0],end=span[-1],frames=len(span)))
                result['thresholds'].append(dict(field=field,greater_than=cutoff,frames=count,
                    fraction_published=count/published, fraction_labeled=count/frames,
                    longest_run=longest, runs_at_least_five=persistent))
                if field=='angle_deg' and cutoff==90 and count!=sum(r[label]['over90'] for r in rows):
                    raise ValueError('severe error count differs from the frozen baseline')
        summary[arm]=result
    (HERE/'error-tails.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
