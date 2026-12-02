"""Center legend groups independently of their panel's plot and labels."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageChops
import pymupdf as fitz

ASSETS = Path(__file__).resolve().parents[2] / 'outputs/manuscript_assets'


SOURCE_FIGURES = ASSETS/'polished_main_figures_20261127'
OUTPUT_FIGURES = ASSETS/'centered_main_legends_20261127'

# Each band only contains a legend, with extents measured in points on the archived plates.
BANDS = {
    1: [('A',.25,192.4,203.0), ('B',.75,184.8,203.2),
        ('C category',.25,363.2,374.2), ('C size',.25,385.4,403.7),
        ('D',.75,395.4,406.5)],
    2: [('A',1/6,168.0,178.9), ('B metric',.5,157.0,166.9),
        ('B group',.5,168.4,178.8), ('D',.25,375.6,386.4), ('E',.75,377.28,386.4)],
    3: [('D',.75,234.6,245.5)],
    4: [('B',.75,36.8,48.7)],
}


def ink_box(page, limit):
    """Return a padded visible-ink bound, including legend symbols as well as text."""
    scale = 8
    p = page.get_pixmap(matrix=fitz.Matrix(scale,scale), clip=limit, colorspace=fitz.csRGB, alpha=False)
    im = Image.frombytes('RGB',(p.width,p.height),p.samples)
    delta = ImageChops.difference(im,Image.new('RGB',im.size,'white')).convert('L')
    x0,y0,x1,y1 = delta.point(lambda i: 255 if i > 10 else 0).getbbox()
    return fitz.Rect((p.x+x0)/scale-.5,(p.y+y0)/scale-.5,
                     (p.x+x1)/scale+.5,(p.y+y1)/scale+.5) & limit


def lines(page):
    return [' '.join(s['text'].strip() for s in line['spans']).strip()
            for block in page.get_text('dict')['blocks'] for line in block.get('lines',[])]


def compose_four_a(page):
    # Keep the five existing symbols and their labels, and redistribute them into two rows.
    original_items = {
        'leading': (15,182.75,129,192.0), 'other': (15,192.0,109.3,200.75),
        'landscapes': (15,200.75,100,210.5), 'core': (128.5,182.75,195.5,192.0),
        'center': (128.5,192.0,186.6,200.75),
    }
    mid = page.rect.width/4
    positions = []
    for group, y in [(('leading','other'),185.0),(('landscapes','core','center'),197.0)]:
        boxes = [ink_box(page,fitz.Rect(original_items[name])) for name in group]
        gap = 9
        length = sum(b.width for b in boxes)+gap*(len(boxes)-1)
        x = mid-length/2
        for clip in boxes:
            dest=fitz.Rect(x,y,x+clip.width,y+clip.height)
            positions.append((clip,dest))
            x += clip.width+gap
    return fitz.Rect(5,182.7,page.rect.width/2-2,211),positions


def paste_piece(page, source_data, clip, dest):
    # Prune invisible marks before embedding the clip so PDF inspection sees only the moved piece.
    with fitz.open(stream=source_data,filetype='pdf') as piece:
        part=piece[0]
        keep=fitz.Rect(clip.x0-1,clip.y0-1,clip.x1+1,clip.y1+1)&part.rect
        outside=[fitz.Rect(0,0,part.rect.width,keep.y0),
                 fitz.Rect(0,keep.y1,part.rect.width,part.rect.height),
                 fitz.Rect(0,keep.y0,keep.x0,keep.y1),
                 fitz.Rect(keep.x1,keep.y0,part.rect.width,keep.y1)]
        for area in outside:
            if area.get_area()>0:
                part.add_redact_annot(area,fill=False,cross_out=False)
        part.apply_redactions(images=1,graphics=2,text=0)
        page.show_pdf_page(dest,piece,0,clip=clip)


def center_figure(number):
    original = SOURCE_FIGURES/f'Fig{number}.pdf'
    output = OUTPUT_FIGURES/original.name
    with fitz.open(original) as source, fitz.open() as result:
        old = source[0]
        page = result.new_page(width=old.rect.width,height=old.rect.height)
        placements = []
        removal = []
        diamonds = []
        for label,mid_fraction,y0,y1 in BANDS[number]:
            half_band = old.rect.width/6 if number==2 and label[0] in 'AB' else old.rect.width/4
            mid = old.rect.width*mid_fraction
            clip = ink_box(old,fitz.Rect(mid-half_band+1,y0,mid+half_band-1,y1))
            shift = mid-(clip.x0+clip.x1)/2
            placed = fitz.Rect(clip.x0+shift,clip.y0,clip.x1+shift,clip.y1)
            removal.append(clip)
            placements.append((clip,placed))
            if number==2 and label in ('D','E'):
                # The legend diamond's PDF stroke extends beyond its visible mark.
                # Remove it separately and restore the same marker at the new position.
                x,y,r = (66.163,381.086,2.59) if label=='D' else (323.723,381.026,2.62)
                diamonds.append((x,y,r,shift))
            print(f'Fig{number} {label}: {shift:+.2f} pt')
        if number==4:
            panel_region, rows = compose_four_a(old)
            removal.append(panel_region)
            placements.extend(rows)
            # The archived left-aligned legend skewed the earlier whole-panel centering.
            # Center the map frame on the same axis as its title and the new legend rows.
            map_clip = ink_box(old,fitz.Rect(5,36.6,old.rect.width/2-2,182.6))
            shift = old.rect.width/4-(map_clip.x0+map_clip.x1)/2
            removal.append(map_clip)
            placements.append((map_clip,fitz.Rect(map_clip.x0+shift,map_clip.y0,map_clip.x1+shift,map_clip.y1)))
        source_data=source.tobytes()
        with fitz.open(stream=source_data,filetype='pdf') as clean:
            for clip in removal:
                clean[0].add_redact_annot(clip,fill=False,cross_out=False)
            clean[0].apply_redactions(images=0,graphics=1,text=0)
            for x,y,r,_ in diamonds:
                clean[0].add_redact_annot(fitz.Rect(x-r,y-r,x+r,y+r),fill=False,cross_out=False)
            if diamonds:
                clean[0].apply_redactions(images=0,graphics=2,text=1)
            page.show_pdf_page(page.rect,clean,0)
        for clip, destination in placements:
            paste_piece(page,source_data,clip,destination)
        for x,y,r,shift in diamonds:
            x+=shift
            page.draw_polyline([(x-r,y),(x,y-r),(x+r,y),(x,y+r),(x-r,y)],
                               color=None,fill=(52/255,125/255,162/255),closePath=True)
        assert Counter(lines(old))==Counter(lines(page)), (number,Counter(lines(old))-Counter(lines(page)),Counter(lines(page))-Counter(lines(old)))
        result.set_metadata({'title':f'Fig. {number}', 'subject':'Main figure with centered legends'})
        result.save(output,garbage=4,deflate=True)
    return output


if __name__ == '__main__':
    OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
    for number in range(1, 5):
        print(center_figure(number))
