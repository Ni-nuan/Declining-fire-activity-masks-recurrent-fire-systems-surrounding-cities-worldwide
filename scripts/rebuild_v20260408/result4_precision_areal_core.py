"""Explicit fixed-precision operators, with two algebraic allocation paths."""
from itertools import combinations
import math
import shapely

LEVELS=['ADM0','ADM1','ADM2']
EMPTY=shapely.Polygon()


class Operators:
    def __init__(self,grid,trace):
        assert grid>0
        self.grid=grid
        self.trace=trace

    def areal(self,geom,operation,stage):
        if geom.is_empty:
            return EMPTY
        if geom.geom_type in ['Polygon','MultiPolygon']:
            return geom
        polygons=[]
        def collect(g):
            if g.is_empty:
                return
            if g.geom_type=='Polygon':
                polygons.append(g)
            elif hasattr(g,'geoms'):
                for part in g.geoms:
                    collect(part)
            else:
                assert g.area==0
                self.trace.append(dict(operation=operation,stage=stage,geom_type=g.geom_type,area_m2=0.,wkb=g.wkb))
        collect(geom)
        if not polygons:
            return EMPTY
        result=shapely.union_all(polygons,grid_size=self.grid)
        assert not result.is_empty,'Areal projection must not erase positive polygons'
        return result

    def intersection(self,a,b):
        a,b=self.areal(a,'intersection','input'),self.areal(b,'intersection','input')
        result=EMPTY if a.is_empty or b.is_empty else shapely.intersection(a,b,grid_size=self.grid)
        return self.areal(result,'intersection','output')

    def difference(self,a,b):
        a,b=self.areal(a,'difference','input'),self.areal(b,'difference','input')
        result=a if a.is_empty or b.is_empty else shapely.difference(a,b,grid_size=self.grid)
        return self.areal(result,'difference','output')

    def union(self,parts):
        parts=[self.areal(p,'union','input') for p in parts]
        result=shapely.union_all(parts,grid_size=self.grid) if len(parts) else EMPTY
        return self.areal(result,'union','output')


def allocate(event,layers,grid,alternate=False):
    trace=[]
    op=Operators(grid,trace)
    raw,multiple,uncovered,unique={},{},{},{}
    for level in LEVELS:
        raw[level]={}
        for key,iso,geom in layers[level]:
            if not geom.intersects(event):
                continue
            part=event if geom.covers(event) else op.intersection(event,geom)
            # Preserve zero-area contact candidate IDs; their amounts remain zero.
            raw[level][key]=(iso,part)
        parts=[g for iso,g in raw[level].values() if g.area>0]
        uncovered[level]=op.difference(event,op.union(parts))
        multiple[level]=op.union([op.intersection(a,b) for a,b in combinations(parts,2)])
        if not alternate:
            unique[level]={key:op.difference(g,op.union([p for other,(iso,p) in raw[level].items() if other!=key and p.area>0]))
                           for key,(iso,g) in raw[level].items()}
    cross=[]
    for a,b in combinations(LEVELS,2):
        if alternate:
            mask=op.union([multiple[a],multiple[b]])
            for iso_a,pa in raw[a].values():
                for iso_b,pb in raw[b].values():
                    if iso_a!=iso_b:
                        cross.append(op.difference(op.intersection(pa,pb),mask))
        else:
            for ka,pa in unique[a].items():
                for kb,pb in unique[b].items():
                    if raw[a][ka][0]!=raw[b][kb][0]:
                        cross.append(op.intersection(pa,pb))
    conflict=op.union(cross)
    areas,geometries={},{}
    for level in LEVELS:
        if alternate:
            remove=op.union([multiple[level],conflict])
            known={key:op.difference(g,remove) for key,(iso,g) in raw[level].items()}
        else:
            known={key:op.difference(g,conflict) for key,g in unique[level].items()}
        known.update(UNCOVERED=op.difference(uncovered[level],conflict),
                     MULTIPLE=op.difference(multiple[level],conflict),CROSS_ISO=conflict)
        for key,geom in known.items():
            assert geom.is_valid
            geometries[level,key]=geom
            areas[level,key]=float(geom.area)
    partitions={level:math.fsum(area for (lev,key),area in areas.items() if lev==level) for level in LEVELS}
    return areas,geometries,partitions,trace
