"""Pre-flight check for DNANet data. Reads files only; nothing leaves this machine.
Usage: python check_dataset.py dataset/CUSTOM --split_method 50_50 --suffix .png --base_size 256"""
import argparse, collections, os
import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('dataset_dir'); p.add_argument('--split_method', default='50_50')
p.add_argument('--suffix', default='.png'); p.add_argument('--base_size', type=int, default=256)
a = p.parse_args()

for split in ('train', 'test'):
    ids = [l.rstrip('\r\n') for l in open(os.path.join(a.dataset_dir, a.split_method, split + '.txt'))]
    c, sizes, before, after, bad = collections.Counter(), collections.Counter(), [], [], []
    for k in ids:
        ip = os.path.join(a.dataset_dir, 'images', k + a.suffix)
        mp = os.path.join(a.dataset_dir, 'masks', k + a.suffix)
        if not (os.path.isfile(ip) and os.path.isfile(mp)):
            c['missing file'] += 1; bad.append(k); continue
        img, mask = Image.open(ip), Image.open(mp)
        sizes[img.size] += 1; c['image mode ' + img.mode] += 1; c['mask mode ' + mask.mode] += 1
        if img.size != mask.size: c['SIZE MISMATCH'] += 1; bad.append(k)
        rgb = np.asarray(img.convert('RGB'))                     # exactly what the loader feeds
        if rgb.min() == rgb.max(): c['IMAGE IS FLAT AFTER convert(RGB)'] += 1; bad.append(k)
        m = np.asarray(mask)
        if m.ndim != 2: c['MASK IS NOT SINGLE CHANNEL'] += 1; bad.append(k); continue
        if not set(np.unique(m).tolist()) <= {0, 255}: c['MASK VALUES NOT 0/255'] += 1; bad.append(k)
        n = int((m > 0).sum()); before.append(n)
        r = np.asarray(mask.resize((a.base_size, a.base_size), Image.NEAREST))   # as TestSetLoader
        after.append(int((r > 0).sum()))
        if n == 0: c['empty mask'] += 1
        elif after[-1] == 0: c['TARGET LOST BY RESIZE'] += 1; bad.append(k)
    print('\n== %s: %d ids ==' % (split, len(ids)))
    for k, v in sorted(c.items()): print('  %-36s %d' % (k, v))
    print('  sizes (top 5):', sizes.most_common(5))
    if before:
        print('  target px per image, median: %.0f original -> %.0f at %dx%d'
              % (np.median(before), np.median(after), a.base_size, a.base_size))
    if bad: print('  check these:', sorted(set(bad))[:10])
