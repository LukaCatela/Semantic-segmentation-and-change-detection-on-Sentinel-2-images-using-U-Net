import os
import rasterio
import numpy as np
import geopandas as gpd
from rasterio.mask import mask
from rasterio.enums import Resampling
from pathlib import Path


#---config---
BASE_DIR = Path(__file__).parent.parent
print(BASE_DIR)

#prvi datum 04.05.2023
#SAFE_FOLDER = BASE_DIR / 'data' / 'raw' / 'S2B_MSIL2A_20200729T100029_N0500_R122_T33TVK_20230504T010327.SAFE'

#drugi datum 30.07.2025
SAFE_FOLDER = BASE_DIR / 'data' / 'raw' / 'S2A_MSIL2A_20250730T100051_N0511_R122_T33TVK_20250730T153414.SAFE'
AOI_SHAPEFILE = BASE_DIR / 'data' / 'raw' / 'shapefile' /'aoi_juznaIstra.shp'
OUTPUT_DIR = BASE_DIR / 'data' / 'processed'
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


# ucitavanje AOI shp
aoi = gpd.read_file(AOI_SHAPEFILE)
print(f"AOI ucitan: {AOI_SHAPEFILE}")

b04_path = find_band_path(SAFE_FOLDER, 'B04', 'R10m')
with rasterio.open(b04_path) as ref:
    ref_bounds = ref.bounds
    aoi_reproj = aoi.to_crs(ref.crs)
    b04_cropped, _ = mask(ref, aoi_reproj.geometry, crop=True)
    ref_shape = (b04_cropped.shape[1], b04_cropped.shape[2])

print(f"Referentni oblik (H x W): {ref_shape[0]} x {ref_shape[1]}")

# loop kroz BAND-ove
band_arrays = {}
band_meta = None

for band_name, res_folder in BANDS.items():

    band_path = find_band_path(SAFE_FOLDER, band_name, res_folder)

    with rasterio.open(band_path) as src:
        aoi_reproj = aoi.to_crs(src.crs)
        cropped, transform = mask(src, aoi_reproj.geometry, crop=True, nodata=0)

        meta = src.meta.copy()
        meta.update({
            'transform': transform,
            'width': cropped.shape[2],
            'height': cropped.shape[1],
        })

        data = cropped[0].astype('float32')

        #resample 2m band -> 10m band
        if res_folder == 'R20m' and data.shape != ref_shape:
            from skimage.transform import resize
            data = resize(
                data,
                ref_shape,
                order=1,
                preserve_range=True,
                anti_aliasing=True
            ).astype('float32')
            print(f"{band_name}: {data.shape} → {ref_shape}")

        band_arrays[band_name] = data
        print(f"  Shape: {data.shape}, Min: {data.min():.0f}, Max: {data.max():.0f}")

        if band_name == 'B04':
            band_meta = meta

# ─── Maska za oblake  ─────────────────────────────────────
# Mala provjera za oblake i pokrivenost podrucja

scl = band_arrays.pop('SCL')

bad_classes = [0, 1, 2, 3, 8, 9, 10]
cloud_mask = np.isin(scl, bad_classes)

cloud_pct = cloud_mask.sum() / cloud_mask.size * 100
print(f"\nOblaci/losi pixeli: {cloud_pct:.1f}%")

if cloud_pct > 30:
    print("OPREZ:Vise od 30% je prekriveno oblacima — uzmi drugi datum!")


for band_name in band_arrays:
    band_arrays[band_name][cloud_mask] = np.nan

# ─── Reflektivnost ─────────────────────────────

print("\nReflektiranje svijetlosti pixela...")
for band_name in band_arrays:
    band_arrays[band_name] = np.clip(
        band_arrays[band_name] / 10000.0,
        0.0, 1.0
    )

# ─── Stackaj i spremi ───────────────────────────────────────

band_order = ['B02', 'B03', 'B04', 'B08', 'B11', 'B12']
stacked = np.stack([band_arrays[b] for b in band_order], axis=0)

print(f"\nFinalni stackani oblik: {stacked.shape}")  # (6, H, W)

# Update metadata for output
band_meta.update({
    'driver':'GTiff',
    'count': 6,
    'dtype': 'float32',
    'nodata': np.nan
})

output_path = os.path.join(OUTPUT_DIR, '30072025_processed.tif')
with rasterio.open(output_path, 'w', **band_meta) as dst:
    dst.write(stacked)

print(f"\nSaved: {output_path}")