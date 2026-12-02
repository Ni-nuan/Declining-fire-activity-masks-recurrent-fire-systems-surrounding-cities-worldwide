"""Explicit fixed-precision operators, with two algebraic allocation paths."""
from itertools import combinations
import math
import shapely

LEVELS=['ADM0','ADM1','ADM2']
EMPTY=shapely.Polygon()


class Operators:
    def __init__(self,grid):
        assert grid>0
        self.grid=grid

    def intersection(self,a,b):
        return EMPTY if a.is_empty or b.is_empty else shapely.intersection(a,b,grid_size=self.grid)

    def difference(self,a,b):
        return a if a.is_empty or b.is_empty else shapely.difference(a,b,grid_size=self.grid)

    def union(self,parts):
        return shapely.union_all(parts,grid_size=self.grid) if len(parts) else EMPTY


def allocate(event,layers,grid,alternate=False):
    op=Operators(grid)
    raw,multiple,uncovered,unique={},{},{},{}
    for level in LEVELS:
        raw[level]={}
        for key,iso,geom in layers[level]:
            part=event if geom.covers(event) else op.intersection(event,geom)
            if not part.is_empty:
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
    return areas,geometries,partitions
