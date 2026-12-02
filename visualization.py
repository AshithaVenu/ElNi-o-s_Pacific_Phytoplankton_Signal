from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import cartopy.crs as ccrs
import cartopy.feature as cfeature

try:   # use the ffmpeg bundled with imageio-ffmpeg if system ffmpeg is missing
    import imageio_ffmpeg
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass

# ---------------- SETTINGS ----------------
OUT = Path(r"D:\Mini-projects\Oceanbiomass")
MONTH_TXT = "Jul-Aug"
STATIC_FILE = OUT / "chl_anomaly_2015_vs_2026_projected.png"
VIDEO_FILE = OUT / "pacific_chlorophyll_2015_vs_2026_projected.mp4"
BG, SEA, LANDC = "#08121c", "#101a28", "#2a3444"
CMAP, VMIN, VMAX = "BrBG", -0.5, 0.5
FPS, SECONDS = 30, 12
TICKS = [-0.5, -0.3, 0, 0.3, 0.5]
TICK_TXT = ["3× lower", "2× lower", "normal", "2× higher", "3× higher"]

# ---------------- LOAD ----------------
def load(name):
    a = xr.open_dataarray(OUT / name).load()
    a = a.assign_coords(longitude=a.longitude % 360)
    return a.sortby("longitude").sortby("latitude")   # west->east, south->north

a15, a26 = load("anom_2015.nc"), load("anom_2026.nc")
assert a15.shape == a26.shape, "The two files must have the same grid"
d15, d26 = a15.values, a26.values
lonv = a15.longitude.values
lon0, lon1 = float(lonv.min()), float(lonv.max())
lat0, lat1 = float(a15.latitude.min()), float(a15.latitude.max())
print(f"Grid {d15.shape}  lon {lon0:.1f}-{lon1:.1f}  lat {lat0:.1f}-{lat1:.1f}")

# Pacific-centred projection: plotted x = longitude - 180 (no dateline problems)
CRS = ccrs.PlateCarree(central_longitude=180)
EXT = [lon0 - 180, lon1 - 180, lat0, lat1]

def setup_ax(ax):
    ax.set_extent(EXT, crs=CRS)
    ax.set_facecolor(SEA)
    ax.add_feature(cfeature.LAND, facecolor=LANDC, edgecolor="black", linewidth=0.3, zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="black", zorder=4)
    ax.spines["geo"].set_edgecolor("none")

def show(ax, data):
    return ax.imshow(data, origin="lower", extent=EXT, transform=CRS, cmap=CMAP,
                     vmin=VMIN, vmax=VMAX, interpolation="nearest", zorder=2)

def colorbar(fig, im, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(TICKS); cb.set_ticklabels(TICK_TXT)
    cb.ax.tick_params(colors="white", labelsize=12)
    cb.outline.set_edgecolor("none")
    cb.set_label("Phytoplankton (chlorophyll) compared with normal", color="white", fontsize=13)

# ---------------- STATIC PNG (2015 top / 2026 bottom) ----------------
fig = plt.figure(figsize=(16, 12.5), facecolor=BG)
for i, (data, title) in enumerate([(d15, f"2015 Super El Niño  |  {MONTH_TXT}"),
                                   (d26, f"2026  |  {MONTH_TXT}")], start=1):
    ax = fig.add_subplot(2, 1, i, projection=CRS)
    setup_ax(ax); im = show(ax, data)
    ax.set_title(title, color="white", fontsize=21, fontweight="bold", pad=10)
fig.suptitle("Pacific Phytoplankton During El Niño", color="white", fontsize=27,
             fontweight="bold", y=0.975)
colorbar(fig, im, [0.28, 0.06, 0.44, 0.016])
fig.text(0.5, 0.015, "Green = more phytoplankton than normal  |  Brown = less  |  Grey = land",
         ha="center", color="#aab8cc", fontsize=12)
fig.savefig(STATIC_FILE, dpi=200, facecolor=BG, bbox_inches="tight")
plt.close(fig)
print("Saved", STATIC_FILE)

# ---------------- VIDEO (2015 left / 2026 right wipe) ----------------
fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
ax = fig.add_axes([0.03, 0.17, 0.94, 0.68], projection=CRS)
setup_ax(ax)
im = show(ax, d15)
divider, = ax.plot([0, 0], [lat0, lat1], transform=CRS, color="white", lw=3, zorder=6)

fig.text(0.5, 0.945, "Phytoplankton in the Pacific: 2015 vs 2026 El Niño",
         ha="center", color="white", fontsize=30, fontweight="bold")
fig.text(0.5, 0.905, f"Chlorophyll compared with normal  |  {MONTH_TXT}",
         ha="center", color="#aab8cc", fontsize=17)
fig.text(0.16, 0.855, "2015  SUPER EL NIÑO", ha="center", color="white", fontsize=21, fontweight="bold")
fig.text(0.84, 0.855, "2026", ha="center", color="white", fontsize=21, fontweight="bold")
colorbar(fig, im, [0.30, 0.09, 0.40, 0.018])
fig.text(0.5, 0.025, "Data: NOAA CoastWatch VIIRS  |  Baseline 2012-2022 (excl. 2015)  |  Grey = land",
         ha="center", color="#7d8da3", fontsize=12)

N = FPS * SECONDS
def update(f):
    p = 0.5 + 0.5 * np.sin(2 * np.pi * f / N)       # start centre -> right -> left -> centre
    s = lon0 + p * (lon1 - lon0)
    im.set_data(np.where(lonv[None, :] >= s, d26, d15))   # right of divider = 2026
    divider.set_data([s - 180, s - 180], [lat0, lat1])
    return im, divider

anim = FuncAnimation(fig, update, frames=N, interval=1000 / FPS, blit=False)
print("Rendering video (a few minutes)...")
anim.save(str(VIDEO_FILE),
          writer=FFMpegWriter(fps=FPS, bitrate=8000, extra_args=["-pix_fmt", "yuv420p"]),
          dpi=100)
plt.close(fig)
print("Saved", VIDEO_FILE)