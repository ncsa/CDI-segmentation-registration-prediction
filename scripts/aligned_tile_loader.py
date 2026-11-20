"""Render a manifest row using the same virtual transformation as spot checks.

Use one AlignedTileReader per process/worker. It keeps only the current pair open.
No image files are written, normalization applied, or transforms re-estimated.
"""
import json
from contextlib import ExitStack
import numpy as np
from prepare_common_crops import Slide, oriented_tile
from spotcheck_global_alignment import warp_window, source_corners


class AlignedTileReader:
    def __init__(self):
        self.stack=ExitStack();self.key=None

    def __enter__(self):return self

    def close(self):
        self.stack.close();self.key=None

    def __exit__(self,*exc):self.close()

    def read(self,row):
        key=(row['qpi_file'],row['he_file'])
        if key!=self.key:
            self.close()
            try:
                self.q=self.stack.enter_context(Slide(key[0]))
                self.h=self.stack.enter_context(Slide(key[1]))
            except Exception:
                self.close();raise
            self.key=key
        x,y,n=int(row['x']),int(row['y']),int(row['tile_size'])
        if min(x,y)<0 or n<1:raise ValueError('Invalid tile coordinates')
        inverse=np.linalg.inv(np.asarray(json.loads(row['HE_to_oriented_QPI']),dtype=float))
        corners=source_corners(inverse,x,y,n)
        if np.any(corners<0) or np.any(corners[:,0]>self.h.width-1) or np.any(corners[:,1]>self.h.height-1):
            raise ValueError('Tile exceeds H&E coverage')
        width,height=self.q.width,self.q.height
        if row['qpi_transform'] in ('transpose','rotate_cw90'):width,height=height,width
        if x+n>width or y+n>height:raise ValueError('Tile exceeds QPI bounds')
        qpi=oriented_tile(self.q,row['qpi_transform'],x,y,n,n)
        if not np.isfinite(qpi).all():raise ValueError('Nonfinite QPI tile')
        he=warp_window(self.h,inverse,x,y,n)
        return qpi,he
