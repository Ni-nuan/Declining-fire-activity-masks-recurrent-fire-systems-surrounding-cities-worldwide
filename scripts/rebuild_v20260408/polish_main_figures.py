"""Refine the main plates and put each one directly after its Results section."""

from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import pymupdf as fitz
from PIL import Image, ImageChops
from shapely.geometry import box as bounds_box

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'outputs/manuscript_assets'


FIGURES = ASSETS / 'polished_main_figures_20261127'
W = 510.236  # 180 mm
FONT_DIR = Path(__import__('os').environ.get('CITY_FIRE_FONTS', 'fonts'))
INK = '#25343D'
BLUE, TEAL, ORANGE = '#347DA2', '#438C79', '#C97048'
GRAY, LIGHT = '#667985', '#D8E1E5'
REF_TOOL = Path(__import__("os").environ.get("CITY_FIRE_FIGURE_QA_DIR", ""))
sys.path.insert(0, str(REF_TOOL))


def use_style():
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.0, 'axes.labelsize': 7.1,
                         'xtick.labelsize': 6.7, 'ytick.labelsize': 6.7,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .60, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
                         'pdf.fonttype': 42, 'legend.frameon': False})


def as_pdf(fig):
    stream = BytesIO()
    fig.savefig(stream, format='pdf', facecolor='white', dpi=450)
    plt.close(fig)
    return fitz.open(stream=stream.getvalue(), filetype='pdf')


def axes_style(ax):
    ax.grid(axis='y', color=LIGHT, linewidth=.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.6, width=.55, pad=2.8)


def near_edge(path=None):
    path = path or ASSETS/'result1/figure1/source_data/fig1B/fire_extent_wui_concordance.csv'
    values = pd.read_csv(path)[['formal_wui_extent_captured', 'band_extent_from_formal_wui']].to_numpy() * 100
    np.testing.assert_allclose(values[1, :], [48.6, 20.3], atol=.055, rtol=0)
    fig = plt.figure(figsize=(3.52, 2.44))
    ax = fig.add_axes((.15, .27, .82, .69))
    bins = np.arange(3)
    width = .34
    keys = ('WUI-origin area\ncaptured by band', 'Band area originating\nin WUI')
    for j, color in enumerate((BLUE, TEAL)):
        bs = ax.bar(bins+(j-.5)*width, values[:, j], width, color=color, label=keys[j])
        np.testing.assert_array_equal([b.get_height() for b in bs], values[:, j])
        ax.bar_label(bs, fmt='%.1f%%', padding=2.5, fontsize=6.7)
    axes_style(ax)
    ax.grid(False)
    ax.set(ylim=(0, 113), yticks=[0, 20, 40, 60, 80, 100], ylabel='Event area (%)',
           xticks=bins, xticklabels=['0–2.4', '0–4.8', '0–10'], xlabel='Distance from urban-center boundary (km)')
    ax.tick_params(axis='x', length=0)
    fig.legend(loc='lower center', bbox_to_anchor=(.5, .0), ncol=2, handlelength=1.35,
               fontsize=6.6, columnspacing=1.0, borderaxespad=0)
    return as_pdf(fig)


def fig2_top(public_source=None):
    """Redraw the three compact panels from their published display tables."""
    source = ASSETS/'result2/figure2/source_data'
    if public_source is not None:
        a, b, c = (pd.read_csv(public_source/f'Fig2{label}/plot_source_values.csv') for label in 'ABC')
    else:
        a, b, c = (pd.read_csv(source/f'fig2{label}/plot_source_values.csv') for label in 'ABC')
    b = b[b.panel.eq('indexed_physical')]
    assert len(a) == 6 and len(b) == 120 and len(c) == 5
    fig = plt.figure(figsize=(W/72, 154/72))
    col = W/3
    margin, width = 36, col-47
    layout = fig.add_gridspec(1, 3, left=margin/W, right=(2*col+margin+width)/W,
                             bottom=43/154, top=143/154, wspace=(col-width)/width)
    axes = [fig.add_subplot(layout[0, j]) for j in range(3)]
    ax = axes[0]
    keys = [('Observed', 'D', BLUE), ('Paired-city', 'o', ORANGE), ('Unit-wise', 's', GRAY)]
    measures = {'recurrent_units': 0, 'recurrent_mfad_share': 1}
    for row in a.itertuples(index=False):
        i = [k[0] for k in keys].index(row.series)
        _, marker, color = keys[i]
        x = measures[row.metric] + (i-1)*.24
        if row.series != 'Observed':
            ax.errorbar(x,row.value,yerr=[[row.value-row.lower],[row.upper-row.value]],
                        color=color,fmt='none',capsize=2.0,lw=.95)
        ax.plot(x,row.value,marker=marker,color=color,ms=3.8 if i==0 else 3.0,
                mfc='white' if i==2 else color, linestyle='none')
    axes_style(ax)
    ax.set(xlim=(-.44,1.44),ylim=(0,100),yticks=[0,25,50,75,100],ylabel='Share (%)',
           xticks=[0,1],xticklabels=['Recurrent\nunits','MFAD in\nrecurrent units'])
    ax.tick_params(axis='x',length=0)
    handles = [Line2D([], [], marker=m, color=color, mfc='white' if j==2 else color, linestyle='none', ms=3.8, label=key)
               for j,(key,m,color) in enumerate(keys)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(1/6, .015),ncol=3,
               fontsize=6.5,handlelength=.9,columnspacing=.78,handletextpad=.3,borderaxespad=0)

    ax = axes[1]
    metrics = [('extent','Area',BLUE,'o'),('persistence','Duration',ORANGE,'s'),('activity','Activity',TEAL,'^')]
    assert set(b.metric) == {m[0] for m in metrics}, b.metric.unique()
    for j,(metric,label,color,marker) in enumerate(metrics):
        for group, line_style in [('Early recurrent','-'),('Other',(0,(4,2)))]:
            rows=b[b.metric.eq(metric)&b.group.eq(group)].sort_values('year')
            assert list(rows.year) == list(range(2003, 2023))
            series, = ax.plot(rows.year,rows.plot_value,color=color,linestyle=line_style,marker=marker,
                              markevery=(j,3),ms=2.3,lw=.96)
            np.testing.assert_array_equal(series.get_ydata(),rows.plot_value)
    axes_style(ax)
    ax.axvline(2012.5,color='#9DAAB3',linestyle=':',lw=.7,zorder=0)
    ax.set(xlim=(2002.5,2022.5),xticks=[2003,2012,2022],ylim=(0,400),
           yticks=[0,100,200,300,400],ylabel='Density index')
    handles = [Line2D([], [], color=color,marker=m,ms=2.8,lw=.9,label=lab) for _,lab,color,m in metrics]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.090),ncol=3,fontsize=6.5,
               handlelength=1.55,columnspacing=.8,handletextpad=.35,borderaxespad=0)
    groups = [Line2D([], [], color=INK,linestyle=style,lw=.85,label=lab)
              for lab,style in [('Early recurrent','-'),('Other',(0,(4,2)))]]
    fig.legend(handles=groups,loc='lower center',bbox_to_anchor=(.5,.014),ncol=2,fontsize=6.5,
               handlelength=1.6,columnspacing=1.05,handletextpad=.4,borderaxespad=0)

    ax = axes[2]
    ax.spines['left'].set_visible(False)
    ax.axvline(.5,color='#A0ADB5',linestyle='--',lw=.65,zorder=0)
    for row in c.itertuples(index=False):
        color = BLUE if row.score=='R' else GRAY
        line, = ax.plot([row.lower95,row.upper95],[row.y,row.y],c=color,lw=1.2)
        np.testing.assert_array_equal(line.get_xdata(),[row.lower95,row.upper95])
        ax.plot(row.estimate,row.y,marker='D' if row.score=='R' else 's',ms=3.5,c=color,linestyle='none')
        ax.text(.025,row.y,row.label,va='center',ha='left',fontsize=6.7,color=INK)
    ax.set(xlim=(0,1),ylim=(-.57,4.57),xticks=[0,.25,.5,.75,1],
           xticklabels=['0','0.25','0.5','0.75','1'],yticks=[],xlabel='Discrimination (AUC)')
    ax.tick_params(length=2.6,width=.55,pad=2.8)
    fig.canvas.draw()
    if public_source is None:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, json_out=FIGURES/'Fig2_top_alignment.json',
                                           tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    else:
        positions = [axis.get_position() for axis in axes]
        widths = [p.width for p in positions]
        bottoms = [p.y0 for p in positions]
        gutters = [right.x0-left.x1 for left, right in zip(positions, positions[1:])]
        assert np.allclose(widths, widths[0]) and np.allclose(bottoms, bottoms[0])
        assert np.allclose(gutters, gutters[0]) and gutters[0] > 0
    return as_pdf(fig)


def fig2_maps():
    """Use the archived 524-city observations and Natural Earth boundaries."""
    source = ASSETS/'result2/figure2/source_data/fig2DE'
    cities = pd.read_csv(source/'local_results.csv')
    countries = gpd.read_file(ROOT/'data/external/world_map/ne_50m_admin0_v5_1_1/extracted/ne_50m_admin_0_countries.shp')
    global_test = pd.read_csv(source/'global_results.csv')
    moran = global_test.loc[global_test.k.eq(8)&global_test.metric.eq('log_recurrent_mfad'),'observed_i'].item()
    detail = (66,83,24,36)
    positions = {'Multan':(67.8,28.4,'left'), 'Faisalabad':(67.0,32.3,'left'),
                 'Lahore':(70.7,34.5,'left'), 'Amritsar':(75.2,34.5,'left'),
                 'Jalandhar':(78.6,33.2,'left'), 'Ludhiana':(71.5,27.0,'left'),
                 'Chandigarh':(75.2,25.5,'left'), 'Saharanpur':(82.4,27.23,'right'),
                 'Dehradun':(82.4,30.5,'right')}
    values = []
    for bounds, regional in [((-180,180,-58,82),False),(detail,True)]:
        left,right,bottom,top = bounds
        data = cities[cities.lon.between(left,right)&cities.lat.between(bottom,top)] if regional else cities
        assert len(data)==(34 if regional else 524)
        assert data.map_class.eq('HH').sum()==(9 if regional else 10)
        fig = plt.figure(figsize=(3.5,2.32))
        ax = fig.add_axes((.11,.22,.86,.77))
        ax.set_facecolor('#EEF4F6')
        backdrop = gpd.clip(countries,bounds_box(left,bottom,right,top))
        colors = [({'India':'#E6EEE8','Pakistan':'#EFE4CD'}.get(name,'#F4F1E8') if regional else '#F4F1E8') for name in backdrop.ADMIN]
        backdrop.plot(ax=ax,color=colors,edgecolor='#B6C0C3',linewidth=.4 if regional else .18,zorder=0)
        ax.collections[0].set_rasterized(True)
        handles = []
        for kind,mark,color in [('Not retained','o','#93A5B0'),('HH','D',BLUE)]:
            rows=data[data.map_class.eq(kind)]
            points=ax.scatter(rows.lon,rows.lat,s=8,marker=mark,c=color,alpha=.72 if kind=='Not retained' else 1,
                              linewidth=.27,edgecolor='white',zorder=3)
            np.testing.assert_array_equal(points.get_offsets(),rows[['lon','lat']].to_numpy())
            label='High–high cities' if kind=='HH' else 'Other cities'
            handles.insert(0,Line2D([],[],marker=mark,color=color,ls='none',ms=3.7,label=f'{label} ({len(rows)})'))
        ax.set(xlim=(left,right),ylim=(bottom,top),aspect='equal',xlabel='Longitude (°)',ylabel='Latitude (°)',
               xticks=[67,72,77,82] if regional else [-120,-60,0,60,120],yticks=[25,30,35] if regional else [-40,0,40,80])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.5)
        if regional:
            for x,y,label,color in [(68.1,26.6,'PAKISTAN','#8C7958'),(80.5,24.9,'INDIA','#718B79'),(70.0,24.30,'Arabian Sea','#6A8FA1')]:
                ax.text(x,y,label,ha='center',fontsize=6.7,color=color)
            mapped=data[data.map_class.eq('HH')]
        else:
            ax.add_patch(Rectangle((detail[0],detail[2]),detail[1]-detail[0],detail[3]-detail[2],fill=False,ec=BLUE,lw=.72,zorder=5))
            mapped=data[data.city_name.eq('Havana')]
        for row in mapped.itertuples(index=False):
            x,y,ha=positions[row.city_name] if regional else (-139,-10,'left')
            ax.annotate(row.city_name,xy=(row.lon,row.lat),xytext=(x,y),ha=ha,fontsize=6.9,color=INK,zorder=6,
                        bbox={'facecolor':'white','alpha':.78,'edgecolor':'none','pad':.60},
                        arrowprops={'arrowstyle':'-','color':'#6F8996','lw':.45,'shrinkA':3.1})
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.016),ncol=2,fontsize=6.6,
                   handlelength=.9,columnspacing=1.15,handletextpad=.45,borderaxespad=0)
        header=['Northern India–Pakistan','Country boundaries and all sampled cities in view'] if regional else [
            'Spatial clustering of recurrent activity',f'2003–2022 · Moran’s I = {moran:.3f} · BY q ≤ 0.05']
        values.append((as_pdf(fig),header))
    return values


def archived_panel(number, letter, remove_count):
    folder = ASSETS/f'result{number}'/(f'figure{number}'+('_v3' if number==4 else ''))
    pdf = fitz.open(folder/f'fig{number}{letter}.pdf')
    page = pdf[0]
    lines = sorted((line for b in page.get_text('dict')['blocks'] for line in b.get('lines', [])
                    if line['dir'][0]>.9 and line['bbox'][1]<33), key=lambda l:l['bbox'][1])
    header, tags = [], []
    for line in lines:
        value = ' '.join(s['text'].strip() for s in line['spans']).strip()
        if value == letter.lower() and number==1:
            tags.append(fitz.Rect(line['bbox']))
        elif len(header)<remove_count:
            header.append((value,fitz.Rect(line['bbox'])))
    assert len(header) == remove_count, (number,letter,header)
    for box in tags+[rect for _,rect in header]:
        page.add_redact_annot(box,fill=False,cross_out=False)
    page.apply_redactions(images=0,graphics=0)
    return pdf, [caption for caption,_ in header]


def content_rect(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(2,2), colorspace=fitz.csRGB, alpha=False)
    sample = Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    diff = ImageChops.difference(sample,Image.new('RGB',sample.size,'white')).convert('L')
    left, top, right, bottom = diff.point(lambda x: 255 if x>12 else 0).getbbox()
    return fitz.Rect(max(0,left/2-1),max(0,top/2-1),min(page.rect.width,right/2+1),min(page.rect.height,bottom/2+1))


def fonts(page):
    result=[]
    for resource, name in [('PlateBold','arialbd.ttf'),('PlateRegular','arial.ttf')]:
        path=FONT_DIR/name
        page.insert_font(fontname=resource,fontfile=path)
        font=fitz.Font(fontfile=str(path))
        result.append((resource,font))
    return result


def heading(page,letter,lines,left,top,width,font_pair):
    bold,regular=font_pair
    page.insert_text((left+5,top+11),letter,fontsize=9,fontname=bold[0],color=(.13,.19,.23))
    for i,line in enumerate(lines):
        resource,font=bold if i==0 else regular
        size=8.3 if i==0 else 6.8
        assert font.text_length(line,fontsize=size)<width-25,(letter,line)
        page.insert_text((left+width/2-font.text_length(line,fontsize=size)/2,top+12+i*11),line,
                         fontsize=size,fontname=resource,color=(.14,.20,.24) if i==0 else (.34,.40,.44))


def draw_plate(number):
    labels = {1:'ABCD', 2:'ABCDE', 3:'ABCD', 4:'AB'}[number]
    with ExitStack() as stack:
        entries={}
        if number==2:
            entries={letter:(stack.enter_context(panel),header) for letter,(panel,header) in zip('DE',fig2_maps(),strict=True)}
        for letter in labels:
            if number==2:
                continue
            if (number,letter)==(1,'B'):
                entries[letter]=(stack.enter_context(near_edge()),['Near-edge distance and mapped WUI','2003–2022 · 524 cities'])
                continue
            counts={1:[1,2,2,2],2:[0,0,0,2,2],3:[1,1,1,1],4:[3,1]}
            pdf,headers=archived_panel(number,letter,counts[number][ord(letter)-65])
            entries[letter]=(stack.enter_context(pdf),headers)
        pdf=stack.enter_context(fitz.open())
        height={1:416,2:391,3:415,4:213}[number]
        page=pdf.new_page(width=W,height=height)
        design_fonts=fonts(page)
        if number==2:
            with fig2_top() as top:
                page.show_pdf_page(fitz.Rect(0,28,W,182),top,0)
            for j,(letter,title,subtitle) in enumerate([('A','Recurrence exceeds chance','Observed and randomized shares'),('B','Fire activity across decades','2003 cohort mean = 100'),('C','Identifying later recurrence','2003–2012 scores → 2013–2022')]):
                heading(page,letter,[title,subtitle],j*W/3,0,W/3,design_fonts)
        for letter,(panel,lines) in entries.items():
            index=labels.index(letter)
            row,column=divmod(index if number!=2 else index-3,2)
            top=194 if number==2 else row*(height/2 if number in (1,3) else height)
            width=W/2
            left=column*width
            heading(page,letter,lines,left,top,width,design_fonts)
            clip=content_rect(panel[0])
            slot_top = top + (36 if number==4 else 29)
            slot_bottom = {1:top+204,2:height-5,3:top+204.5,4:height-3}[number]
            target=fitz.Rect(left+6,slot_top,left+width-6,slot_bottom)
            factor=min(target.width/clip.width,target.height/clip.height,1.06)
            w,h=clip.width*factor,clip.height*factor
            cx=(target.x0+target.x1)/2
            cy=target.y1-h/2 if number==2 else (target.y0+target.y1)/2
            box=fitz.Rect(cx-w/2,cy-h/2,cx+w/2,cy+h/2)
            assert target.contains(box) or abs(target.height-box.height)<.001 or abs(target.width-box.width)<.001
            page.show_pdf_page(box,panel,0,clip=clip)
        path=FIGURES/f'Fig{number}.pdf'
        pdf.set_metadata({'title':f'Fig. {number}', 'subject':'Main manuscript figure, refined layout'})
        pdf.save(path,garbage=4,deflate=True)
    return path


if __name__ == '__main__':
    FIGURES.mkdir(parents=True, exist_ok=True)
    use_style()
    for number in range(1, 5):
        print(draw_plate(number))
