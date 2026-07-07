from PIL import Image
import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
prds = ['car', 'bottle', 'box']
dmg = ['minor', 'severe', 'completely_damaged']
n = 5

for split in ['train', 'val']:
    for p in prds:
        for d in dmg:
            dn = os.path.join(root, 'dataset', split, p + '_' + d)
            os.makedirs(dn, exist_ok=True)
            for i in range(n):
                img = Image.new('RGB', (224, 224), color=(i*40, i*20, i*10))
                img.save(os.path.join(dn, f'{p}_{d}_{i}.jpg'))

print('done')
