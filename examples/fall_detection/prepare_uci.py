# Converts the UCI "Simulated Falls and Daily Living Activities" dataset
# (see README) into the recordings file crossval.c and replay.c read: the
# chest sensor's accelerometer only, in g, with its axes turned so that
# standing upright reads +1 g on z. The Xsens chest sensor's x axis is
# vertical, so the file's (x, y, z) is the sensor's (y, z, x), which keeps
# the axes right-handed. Trials the dataset marks as failed ("Test_3Fail")
# are left out.
#
#   python3 prepare_uci.py <dataset-dir>/Tests uci_chest.txt
import glob
import os
import sys

CHEST_SENSOR = '340527'
G = 9.80665

if len(sys.argv) != 3:
    sys.exit('Usage: python3 prepare_uci.py <dataset-dir>/Tests <out-file>')
root, out = sys.argv[1], sys.argv[2]
count = 0
with open(out, 'w') as o:
    for path in sorted(glob.glob(os.path.join(root, '*', 'Testler Export', '*', 'Test_*', CHEST_SENSOR + '.txt'))):
        parts = os.path.normpath(path).split(os.sep)
        subject, activity, trial = parts[-5], int(parts[-3][:3]), parts[-2].split('_', 1)[1]
        if not trial.isdigit():
            continue
        rows = []
        for line in open(path, errors='replace'):
            if line.startswith(('//', 'Counter')):
                continue
            columns = line.rstrip('\n').split('\t')
            try:  # Acc_X, Acc_Y, Acc_Z, in m/s^2
                ax, ay, az = (float(columns[i]) / G for i in (9, 10, 11))
            except (ValueError, IndexError):
                continue  # a missing sample: the dataset notes they're rare
            rows.append((ay, az, ax))
        if len(rows) < 50:
            continue
        o.write(f'recording {subject} {activity} {trial} {len(rows)}\n')
        for row in rows:
            o.write('%.4f %.4f %.4f\n' % row)
        count += 1
if count == 0:
    sys.exit(f'No recordings found under {root}: give the dataset\'s Tests directory')
print(f'{count} recordings -> {out}')
