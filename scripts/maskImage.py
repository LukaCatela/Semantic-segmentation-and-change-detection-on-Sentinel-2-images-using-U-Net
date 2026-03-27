import os
import rasterio
import numpy as np
import geopandas as gpd
from rasterio.mask import mask
from rasterio.enums import Resampling
from pathlib import Path


#---config---
SAFE_FOLDER = 'S2B_MSIL2A_20200729T100029_N0500_R122_T33TVK_20230504T010327.SAFE'
AOI_SHAPEFILE = 'aoi_juznaIstra.shp'
OUTPUT_DIR = 'processed/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

BANDS = {
    'B02': 'R10m',
    'B03': 'R10m',
    'B04': 'R10m',
    'B08': 'R10m',
    'B11': 'R20m',
    'B12': 'R20m',
    'SCL': 'R20m',
}
#--------------------------------

# Automatski pronadi .jp2 file za pojedini BAND
def find_band_path(safe_folder, band_name, resolution_folder):
    search_dir = Path(safe_folder) / 'GRANULE'
    for jp2_file in search_dir.rglob(f'*_{band_name}_*.jp2'):
        if resolution_folder in str(jp2_file):
            return str(jp2_file)
    raise FileNotFoundError(f"Band {band_name} not found in {safe_folder}") # raise je nesto ko catch u JS

# Funkcija za load band-a, onda ga cropa na pdreden AOI, te vraca to podrucje sa metadatom
# AOI - Area of Interest
def load_and_crop_band(band_path, aoi_geometry, target_shape=None):
    with rasterio.open(band_path) as src:

        # Provjera ako su isti CRS-ovi
        # CRS - Coordinate reference system
        aoi_crs = aoi_geometry.crs
        if aoi_crs != src.crs:
            aoi_geometry = aoi_geometry.to_crs(src.crs)

        # Crop -> AOI
        out_image, out_transform = mask(
            src,
            aoi_geometry.geometry,
            crop=True,
            nodata=0
        )
        out_meta = src.meta.copy()
        out_meta.update({
            'transform': out_transform,
            'width': out_image.shape[2],
            'height': out_image.shape[1],
            'nodata': 0
        })

        # ako je potrebno promijeniti 0blik za pojaseve od 20m -> 10m
        if target_shape is not None:
            target_h, target_w = target_shape
            out_image = src.read(
                out_shape=(src.count, target_h, target_w),
                resampling=Resampling.bilinear
            )
            # Re-crop after resample
            with rasterio.open(band_path) as src2:
                out_image, out_transform = mask(
                    src2,
                    aoi_geometry.geometry,
                    crop=True,
                    nodata=0,
                    out_shape=(src2.count, target_h, target_w)
                )

    return out_image[0], out_meta  # return 2D array
