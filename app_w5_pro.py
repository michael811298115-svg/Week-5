# app_w5_pro.py
# Week 5 — Advanced Interactive Generative Poster (Streamlit "Premier" Edition)
# Built from your original notebook logic (CSV palette + ipywidgets) but upgraded
# to a full-featured Streamlit app with: gradient backgrounds, CSV palette editor,
# live regenerate, gallery, PNG/PDF/SVG export, and JSON param import/export.

import io
import json
import time
import random
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import streamlit as st

# ---------------------------- Utilities ----------------------------
def set_seed(seed=None):
    if seed is None:
        seed = int(time.time() * 1000) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    return seed

def hex_to_rgb01(hex_str):
    hex_str = hex_str.lstrip('#')
    r = int(hex_str[0:2], 16) / 255.0
    g = int(hex_str[2:4], 16) / 255.0
    b = int(hex_str[4:6], 16) / 255.0
    return (r, g, b)

def linear_gradient(width, height, c1=(1,1,1), c2=(0.96,0.96,0.98), horizontal=False):
    if horizontal:
        t = np.tile(np.linspace(0, 1, width), (height, 1))
    else:
        t = np.tile(np.linspace(0, 1, height)[:, None], (1, width))
    c1 = np.array(c1).reshape(1,1,3)
    c2 = np.array(c2).reshape(1,1,3)
    img = (1 - t[..., None]) * c1 + t[..., None] * c2
    return np.clip(img, 0, 1)

def radial_gradient(width, height, c_center=(1,1,1), c_edge=(0.94,0.94,0.98)):
    y, x = np.ogrid[:height, :width]
    cx, cy = width/2, height/2
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    r = r / r.max()
    r = np.clip(r, 0, 1)
    c_center = np.array(c_center).reshape(1,1,3)
    c_edge = np.array(c_edge).reshape(1,1,3)
    img = (1 - r[..., None]) * c_center + r[..., None] * c_edge
    return np.clip(img, 0, 1)

# ---------------------------- Core art (from your W5 code) ----------------------------
def blob(center=(0.5, 0.5), r=0.3, points=200, wobble=0.15):
    angles = np.linspace(0, 2*math.pi, points, endpoint=False)
    radii  = r * (1 + wobble*(np.random.rand(points)-0.5))
    x = center[0] + radii * np.cos(angles)
    y = center[1] + radii * np.sin(angles)
    return x, y

def make_palette(k=6, mode='pastel', base_h=0.60, csv_rows=None):
    cols = []
    if mode == 'csv' and csv_rows is not None and len(csv_rows) > 0:
        # Expect rows with r,g,b in [0,1]
        for row in csv_rows:
            try:
                r,g,b = float(row['r']), float(row['g']), float(row['b'])
                cols.append((max(0,min(1,r)), max(0,min(1,g)), max(0,min(1,b))))
            except Exception:
                continue
        return cols if cols else [(0.2,0.2,0.2)]
    for _ in range(k):
        if mode == 'pastel':
            h = random.random(); s = random.uniform(0.15,0.35); v = random.uniform(0.9,1.0)
        elif mode == 'vivid':
            h = random.random(); s = random.uniform(0.8,1.0);  v = random.uniform(0.8,1.0)
        elif mode == 'mono':
            h = base_h;         s = random.uniform(0.2,0.6);   v = random.uniform(0.5,1.0)
        else: # random
            h = random.random(); s = random.uniform(0.3,1.0); v = random.uniform(0.5,1.0)
        cols.append(tuple(hsv_to_rgb([h,s,v])))
    return cols

def draw_poster(n_layers=20, wobble=0.6, palette_mode='pastel', seed=10,
                points=200, r_min=0.15, r_max=0.45, a_min=0.30, a_max=0.60,
                figsize=(6,8), dpi=320, bg_mode='solid', bg_gray=0.97,
                grad_dir='vertical', grad_c1=(1,1,1), grad_c2=(0.97,0.97,0.98),
                csv_rows=None, title='Wang Boyang Interactive Poster'):
    # seed
    random.seed(seed); np.random.seed(seed)

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = plt.gca()
    ax.set_axis_off()

    # background
    if bg_mode == 'solid':
        ax.set_facecolor((bg_gray, bg_gray, bg_gray))
    else:
        W = int(figsize[0] * dpi)
        H = int(figsize[1] * dpi)
        if bg_mode == 'linear':
            img = linear_gradient(W, H, grad_c1, grad_c2, horizontal=(grad_dir=='horizontal'))
        else:
            img = radial_gradient(W, H, grad_c1, grad_c2)
        ax.imshow(img, extent=[0,1,0,1], origin='lower')

    # palette & layers
    palette = make_palette(8, mode=palette_mode, csv_rows=csv_rows)
    for _ in range(n_layers):
        cx, cy = random.random(), random.random()
        rr = random.uniform(r_min, r_max)
        x, y = blob((cx,cy), r=rr, wobble=wobble, points=points)
        color = random.choice(palette) if palette else (0.3,0.3,0.3)
        alpha = random.uniform(a_min, a_max)
        ax.fill(x, y, color=color, alpha=alpha, edgecolor=(0,0,0,0))

    ax.text(0.05, 0.95, f"{title} • {palette_mode}", transform=ax.transAxes,
            fontsize=12, weight='bold')
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    return fig, palette

def palette_bar(palette_cols, height=50, pad=3):
    n = len(palette_cols)
    if n == 0:
        return np.ones((height+2*pad, 200, 3), dtype=float)
    sw = 80
    w = n * sw + (n+1)*pad
    h = height + 2*pad
    img = np.ones((h, w, 3), dtype=float)
    img *= 1.0
    x = pad
    for c in palette_cols:
        color = np.array(c).reshape(1,1,3)
        block = np.ones((height, sw, 3), dtype=float) * color
        img[pad:pad+height, x:x+sw, :] = block
        x += sw + pad
    return img

# ---------------------------- Streamlit UI ----------------------------
st.set_page_config(page_title='Week 5 • Advanced Generative Poster (Premier)', layout='wide')
st.title('Advanced Generative Poster — Premier Edition')
st.caption('CSV Palette • Gradient BG • Live Regenerate • Gallery • PNG/PDF/SVG • JSON Params')

# session
if 'seed' not in st.session_state:
    st.session_state.seed = set_seed()
if 'csv_palette_df' not in st.session_state:
    # default CSV palette (same as your notebook)
    st.session_state.csv_palette_df = pd.DataFrame([
        {'name':'sky', 'r':0.4, 'g':0.7, 'b':1.0},
        {'name':'sun', 'r':1.0, 'g':0.8, 'b':0.2},
        {'name':'forest', 'r':0.2, 'g':0.6, 'b':0.3},
    ])
if 'gallery' not in st.session_state:
    st.session_state.gallery = []

with st.sidebar:
    st.header('Global')
    colg1, colg2 = st.columns(2)
    with colg1:
        freeze = st.toggle('Freeze seed', value=False)
    with colg2:
        if st.button('🎲 Regenerate'):
            if not freeze:
                st.session_state.seed = set_seed(None)
    st.write(f'Seed: `{st.session_state.seed}`')

    st.header('Canvas')
    colc1, colc2 = st.columns(2)
    with colc1:
        fig_w = st.slider('Width (in)', 4.0, 16.0, 6.0)
        n_layers = st.slider('Layers', 3, 40, 20)
        points = st.slider('Outline points', 50, 1000, 200, 10)
        a_min = st.slider('Alpha min', 0.05, 1.00, 0.30, 0.01)
        r_min = st.slider('Radius min', 0.05, 0.80, 0.15)
    with colc2:
        fig_h = st.slider('Height (in)', 4.0, 20.0, 8.0)
        wobble = st.slider('Wobble', 0.01, 1.00, 0.60, 0.01)
        dpi = st.slider('DPI', 72, 600, 320)
        a_max = st.slider('Alpha max', 0.05, 1.00, 0.60, 0.01)
        r_max = st.slider('Radius max', 0.06, 0.90, 0.45)

    st.header('Background')
    bg_mode = st.selectbox('Mode', ['solid','linear','radial'], index=0)
    bg_gray = st.slider('Solid gray', 0.90, 1.00, 0.97)
    grad_dir = st.selectbox('Linear direction', ['vertical','horizontal'], index=0)
    c1 = st.color_picker('Color 1', '#FFFFFF')
    c2 = st.color_picker('Color 2', '#F8F8FA')

    st.header('Palette')
    palette_mode = st.selectbox('Palette mode', ['pastel','vivid','mono','random','csv'], index=0)
    palette_k = st.slider('Palette size (non-CSV)', 2, 32, 8)
    mono_base_h = st.slider('Mono base hue', 0.0, 1.0, 0.60)
    title = st.text_input('Title', 'Wang Boyang Interactive Poster')

# CSV palette editor
st.subheader('CSV Palette Editor')
st.write('Edit rows (r,g,b in 0–1). You can upload or download the CSV.')
colu1, colu2, colu3 = st.columns([1,1,2])
with colu1:
    uploaded = st.file_uploader('Upload palette.csv', type=['csv'])
    if uploaded is not None:
        try:
            df_new = pd.read_csv(uploaded)
            # basic validation
            if all(x in df_new.columns for x in ['name','r','g','b']):
                st.session_state.csv_palette_df = df_new.copy()
                st.success('Loaded CSV palette.')
            else:
                st.error('CSV must contain columns: name, r, g, b')
        except Exception as e:
            st.error(f'Failed to read CSV: {e}')
with colu2:
    csv_bytes = st.session_state.csv_palette_df.to_csv(index=False).encode('utf-8')
    st.download_button('Download palette.csv', data=csv_bytes, file_name='palette.csv', mime='text/csv')
with colu3:
    st.info('Tip: Use the editor below to tweak colors, then re-download for sharing.')

edited_df = st.data_editor(st.session_state.csv_palette_df, use_container_width=True, num_rows='dynamic')
# persist edits
st.session_state.csv_palette_df = edited_df.copy()

# Apply seed
set_seed(st.session_state.seed if freeze else None)

# Draw figure
fig, cols = draw_poster(
    n_layers=n_layers, wobble=wobble, palette_mode=palette_mode,
    seed=st.session_state.seed, points=points,
    r_min=r_min, r_max=r_max, a_min=a_min, a_max=a_max,
    figsize=(fig_w, fig_h), dpi=dpi,
    bg_mode=bg_mode, bg_gray=bg_gray, grad_dir=grad_dir,
    grad_c1=hex_to_rgb01(c1), grad_c2=hex_to_rgb01(c2),
    csv_rows=st.session_state.csv_palette_df.to_dict(orient='records'),
    title=title
)

col_main, col_side = st.columns([3,1])
with col_main:
    st.pyplot(fig, use_container_width=True)

    # downloads
    png_buf = io.BytesIO()
    fig.savefig(png_buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    st.download_button('⬇️ Download PNG', data=png_buf.getvalue(), file_name='w5_poster.png', mime='image/png')

    pdf_buf = io.BytesIO()
    fig.savefig(pdf_buf, format='pdf', bbox_inches='tight', pad_inches=0.1)
    st.download_button('⬇️ Download PDF', data=pdf_buf.getvalue(), file_name='w5_poster.pdf', mime='application/pdf')

    svg_buf = io.BytesIO()
    fig.savefig(svg_buf, format='svg', bbox_inches='tight', pad_inches=0.1)
    st.download_button('⬇️ Download SVG', data=svg_buf.getvalue(), file_name='w5_poster.svg', mime='image/svg+xml')

with col_side:
    st.subheader('Palette Preview')
    bar = palette_bar(cols, height=40, pad=3)
    st.image(bar, use_container_width=True, caption='Current palette')

    st.subheader('Gallery (last 5)')
    if st.button('📌 Save to gallery'):
        st.session_state.gallery.insert(0, (png_buf.getvalue(), f'{palette_mode} • {n_layers} layers'))
        st.session_state.gallery = st.session_state.gallery[:5]
    for i, (img_bytes, cap) in enumerate(st.session_state.gallery):
        st.image(img_bytes, caption=cap, use_container_width=True)

# JSON export/import (params)
st.divider()
st.subheader('Parameters JSON')
params = {
    'fig_w':fig_w, 'fig_h':fig_h, 'dpi':dpi,
    'bg_mode':bg_mode, 'bg_gray':bg_gray, 'grad_dir':grad_dir, 'c1':c1, 'c2':c2,
    'n_layers':n_layers, 'wobble':wobble, 'points':points,
    'r_min':r_min, 'r_max':r_max, 'a_min':a_min, 'a_max':a_max,
    'palette_mode':palette_mode, 'palette_k':palette_k, 'mono_base_h':mono_base_h,
    'title':title,
    'csv_palette': st.session_state.csv_palette_df.to_dict(orient='records'),
}
json_str = json.dumps(params, indent=2)
st.code(json_str, language='json')
st.download_button('Download params.json', data=json_str.encode('utf-8'),
                   file_name='w5_params.json', mime='application/json')

uploaded_params = st.file_uploader('Load params.json', type=['json'], key='params_uploader')
if uploaded_params is not None:
    try:
        loaded = json.loads(uploaded_params.read().decode('utf-8'))
        st.success('Params loaded. Please apply them manually by adjusting controls (for safety).')
        st.json(loaded)
    except Exception as e:
        st.error(f'Failed to parse JSON: {e}')
