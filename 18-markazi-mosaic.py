"""Make a display RGB mosaic from two Landsat 9 Collection 2 scenes."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.merge import merge


def normalize(band, mask):
    """Stretch valid data only. Reserve zero for nodata in all three channels."""
    out = np.zeros(band.shape, dtype='uint8')
    low, high = np.percentile(band[mask], (2, 98))
    if high <= low:
        out[mask] = 128
    else:
        scaled = (band[mask].astype('float32') - low) / (high - low)
        out[mask] = 1 + np.rint(np.clip(scaled, 0, 1) * 254).astype('uint8')
    return out


def make_rgb(folder, prefix, target):
    with ExitStack() as stack:
        srcs = [stack.enter_context(rasterio.open(folder / f'{prefix}_SR_B{i}.TIF'))
                for i in (4, 3, 2)]
        red = srcs[0]
        if not red.crs or any((s.shape, s.transform, s.crs) !=
                              (red.shape, red.transform, red.crs) for s in srcs):
            raise ValueError(f'Check the band grids and CRS for {prefix}')
        valid = np.ones(red.shape, dtype=bool)
        for src in srcs:
            valid &= (src.read_masks(1) != 0) & (src.read(1) != 0)
        if not valid.any():
            raise ValueError(f'No valid RGB pixels for {prefix}')
        with rasterio.open(target, 'w', driver='GTiff', count=3, dtype='uint8',
                           width=red.width, height=red.height, nodata=0,
                           transform=red.transform, crs=red.crs, photometric='RGB') as dst:
            for i, src in enumerate(srcs, start=1):
                dst.write(normalize(src.read(1), valid), i)


def mosaic(folder, prefixes, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output path: {output}')
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        scenes = []
        for i, prefix in enumerate(prefixes):
            path = Path(tmp) / f'scene{i}.tif'
            make_rgb(folder, prefix, path)
            scenes.append(stack.enter_context(rasterio.open(path)))
        if scenes[0].crs != scenes[1].crs:
            raise ValueError('Reproject scenes to the same CRS before merging.')
        merge(scenes, method='first', nodata=0, dst_path=str(output),
              dst_kwds={'compress': 'deflate', 'photometric': 'RGB'})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path, help='Folder containing the six SR band files')
    cli.add_argument('--prefixes', nargs=2, default=[
        'LC09_L2SP_165036_20260428_20260429_02_T1',
        'LC09_L2SP_165037_20260428_20260429_02_T1'])
    cli.add_argument('--output', type=Path, default=Path('markazi_mosaic_rgb.tif'))
    args = cli.parse_args()
    mosaic(args.folder, args.prefixes, args.output)
    print(f'Wrote {args.output}')
