import os
import sys
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, Concatenate, Embedding, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dat = os.path.join(root, 'dataset')
tr = os.path.join(dat, 'train')
vl = os.path.join(dat, 'val')
sz = 224
bs = 4
ep = 5
lr = 0.0001

prd_map = {'car': 0, 'bottle': 1, 'box': 2, 'phone': 3, 'laptop': 4, 'chair': 5, 'table': 6, 'tv': 7, 'crate': 8, 'vase': 9}
cls_names = ['minor', 'severe', 'completely_damaged']
nc = len(cls_names)

def load_pairs(root_dir):
    imgs = []
    prd_lab = []
    dmg_lab = []
    for d in os.listdir(root_dir):
        dp = os.path.join(root_dir, d)
        if not os.path.isdir(dp):
            continue
        parts = d.rsplit('_', 1)
        if len(parts) != 2:
            continue
        pn, dm = parts[0], parts[1]
        if pn not in prd_map or dm not in cls_names:
            continue
        for f in os.listdir(dp):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                imgs.append(os.path.join(dp, f))
                prd_lab.append(prd_map[pn])
                dmg_lab.append(cls_names.index(dm))
    return imgs, prd_lab, dmg_lab

tr_imgs, tr_prd, tr_dmg = load_pairs(tr)
vl_imgs, vl_prd, vl_dmg = load_pairs(vl)

print('train samples:', len(tr_imgs))
print('val samples:', len(vl_imgs))

if len(tr_imgs) == 0:
    print('no training data found')
    sys.exit(1)

def load_all(imgs, prd_lab, dmg_lab):
    bx = []
    bp = []
    by = []
    for i in range(len(imgs)):
        img = load_img(imgs[i], target_size=(sz, sz))
        x = img_to_array(img) / 255.0
        bx.append(x)
        bp.append([prd_lab[i]])
        by.append(dmg_lab[i])
    return [np.array(bx), np.array(bp)], to_categorical(by, nc)

print('loading training data...')
tr_x, tr_y = load_all(tr_imgs, tr_prd, tr_dmg)
print('loading validation data...')
vl_x, vl_y = load_all(vl_imgs, vl_prd, vl_dmg)

img_in = Input(shape=(sz, sz, 3), name='image')
base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=img_in)
base.trainable = False
x = GlobalAveragePooling2D()(base.output)
x = Dense(128, activation='relu')(x)

prd_in = Input(shape=(1,), dtype='int32', name='product_idx')
prd_emb = Embedding(input_dim=len(prd_map), output_dim=16)(prd_in)
prd_vec = Flatten()(prd_emb)

cat = Concatenate()([x, prd_vec])
out = Dense(64, activation='relu')(cat)
out = Dropout(0.5)(out)
out = Dense(nc, activation='softmax')(out)

mod = Model(inputs=[img_in, prd_in], outputs=out)
mod.compile(optimizer=Adam(lr), loss='categorical_crossentropy', metrics=['accuracy'])

mod.fit(tr_x, tr_y, validation_data=(vl_x, vl_y), batch_size=bs, epochs=ep)

base.trainable = True
mod.compile(optimizer=Adam(lr/10), loss='categorical_crossentropy', metrics=['accuracy'])
mod.fit(tr_x, tr_y, validation_data=(vl_x, vl_y), batch_size=bs, epochs=ep)

mod_save = os.path.join(root, 'model', 'damage_model.keras')
mod.save(mod_save)
print('saved to', mod_save)
