# مسیرها نسبت به پوشه اجرای نوت‌بوک تعریف می‌شوند.
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Rectangle
from IPython.display import display
import csv
base = Path.cwd()
image_path = base / 'Urban_Building_256x256.png'
noise_path = base / 'Gaussian_noise_256x256_8bit.png'
root = base / 'outputs' / 'Item1'
root.mkdir(parents=True, exist_ok=True)
# نمایش شکل در همان سلول و جلوگیری از نمایش تکراری
def show(fig):
    display(fig)
    plt.close(fig)

# %%
def spatial_convolution(f, h):
    """کانوولوشن ۳×۳ با شرایط مرزی انعکاسی و دقت محاسباتی float64."""
    p = np.pad(f, ((1, 1), (1, 1)), mode='reflect')
    m, n = f.shape
    g = np.zeros_like(f, dtype=np.float64)
    # دوران هسته برای کانوولوشن، نه همبستگی.
    hf = h[::-1, ::-1]
    for i in range(3):
        for j in range(3):
            g += hf[i, j] * p[i:i+m, j:j+n]
    return g, p


def frequency_response(h, shape):
    """صفرگذاری هسته و انتقال مرکز آن به مبدأ مختصات برای محاسبه پاسخ فرکانسی."""
    hp = np.zeros(shape, dtype=np.float64)
    hp[:3, :3] = h
    hp = np.roll(hp, shift=(-1, -1), axis=(0, 1))
    return np.fft.fft2(hp)

# %%
# مجموع ضرایب هسته، اختلاف دو روش، میانگین روشنایی و انرژی فرکانس‌های بالا برای اثبات عملکرد پایین‌گذر بررسی می‌شوند.
# پارامترهای ورودی و مسیر ذخیره برای این مرحله تنظیم می‌شوند.
args = SimpleNamespace(image=image_path, out=root / 'Q1')
args.out.mkdir(parents=True, exist_ok=True)
# تصویر ورودی به خاکستری تبدیل می‌شود و شدت روشنایی در واحد اصلی حفظ می‌شود.
f = np.asarray(Image.open(args.image).convert('L'), dtype=np.float64)
m, n = f.shape
h = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64)/16

# ۱. فیلترکردن مکانی با کانوولوشن صریح، بدون تابع آماده محوسازی.
g, p = spatial_convolution(f, h)

# ۲. محاسبه تبدیل فوریه هسته روی شبکه هم‌اندازه تصویر اصلی.
H = frequency_response(h, f.shape)
wx = 2*np.pi*np.fft.fftfreq(m)
wy = 2*np.pi*np.fft.fftfreq(n)
H_theory = np.cos(wx[:, None]/2)**2 * np.cos(wy[None, :]/2)**2
response_error = np.max(np.abs(H-H_theory))

# ۳. صحت‌سنجی فرکانسی روی همان تصویر گسترش‌یافته انعکاسی.
# اثر مرز تناوبی فقط می‌تواند پیکسل‌های بیرونی تصویر گسترش‌یافته را تغییر دهد؛
# با حذف حاشیه یک‌پیکسلی، دو خروجی معادل می‌شوند.
Hp = frequency_response(h, p.shape)
Gp = np.fft.fft2(p)*Hp
g_freq = np.fft.ifft2(Gp).real[1:-1, 1:-1]
error = np.max(np.abs(g-g_freq))
# با تلرانس عددی تعیین‌شده، سازگاری دو نتیجه بررسی می‌شود.
assert np.allclose(H, H_theory, atol=1e-12)
# با تلرانس عددی تعیین‌شده، سازگاری دو نتیجه بررسی می‌شود.
assert np.allclose(g, g_freq, atol=1e-10)

# ۴. محاسبه طیف مرکز‌یافته ورودی و خروجی برش‌خورده.
# مطابق جزوه، تبدیل مستقیم بر تعداد کل پیکسل‌ها تقسیم می‌شود.
F = np.fft.fftshift(np.fft.fft2(f)/(m*n))
G = np.fft.fftshift(np.fft.fft2(g)/(m*n))
spec_f = np.log1p(np.abs(F))
spec_g = np.log1p(np.abs(G))
vmax = max(spec_f.max(), spec_g.max())
# برای تحلیل انرژی، فرکانس‌های با شعاع حداقل ۰٫۲۵ سیکل بر پیکسل انتخاب می‌شوند.
# این آستانه صرفاً برای تحلیل است و فرکانس قطع فیلتر نیست.
fx = np.fft.fftshift(np.fft.fftfreq(m))[:, None]
fy = np.fft.fftshift(np.fft.fftfreq(n))[None, :]
high = np.hypot(fx, fy) >= 0.25
e_in = np.sum(np.abs(F[high])**2)
e_out = np.sum(np.abs(G[high])**2)
reduction = 100*(1-e_out/e_in) if e_in else float('nan')
print(f'Image size: {m} x {n}')
print(f'Kernel sum: {h.sum():.8f}; H(0,0): {H[0,0].real:.8f}')
print(f'Maximum analytic/numeric H error: {response_error:.3e}')
print(f'Maximum spatial/frequency output error: {error:.3e}')
print(f'Mean intensity: {f.mean():.6f} -> {g.mean():.6f}')
print(f'High-frequency energy (r >= 0.25 cycles/pixel): {e_in:.6f} -> {e_out:.6f}')
print(f'High-frequency energy reduction: {reduction:.2f}%')

# تصویر نمایشی هشت‌بیتی بدون اتلاف فشرده‌سازی و آرایه اعشاری جداگانه ذخیره می‌شوند.
Image.fromarray(np.rint(np.clip(g, 0, 255)).astype(np.uint8)).save(args.out/'urban_filtered.png')
# آرایه عددی بدون گردکردن در فایل ذخیره می‌شود.
np.save(args.out/'urban_filtered_float.npy', g)

# %%
# ردیف اول تصویر اصلی، خروجی و اختلاف قدرمطلق را نشان می‌دهد؛ ردیف دوم طیف‌ها و بهره هسته را مقایسه می‌کند.
# ۵. مقایسه تصاویر و طیف‌ها با مقیاس یکسان برای هر جفت.
fig, ax = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
for a, data, title in [(ax[0,0], f, 'Original image'), (ax[0,1], g, 'Weighted low-pass (3 x 3)')]:
    a.imshow(data, cmap='gray', vmin=0, vmax=255); a.set_title(title); a.axis('off')
d = ax[0,2].imshow(np.abs(f-g), cmap='gray', vmin=0)
ax[0,2].set_title('Absolute difference |f - g|'); ax[0,2].axis('off')
# نوار رنگی برای تفسیر مقدار عددی شدت یا پاسخ اضافه می‌شود.
fig.colorbar(d, ax=ax[0,2], shrink=.75, label='Intensity')
extent = [-.5, .5, -.5, .5]
for a, data, title in [(ax[1,0], spec_f, 'Original log spectrum'), (ax[1,1], spec_g, 'Filtered log spectrum')]:
    a.imshow(data, cmap='gray', vmin=0, vmax=vmax, extent=extent, origin='lower'); a.set_title(title)
    a.set_xlabel('fy (cycles/pixel)'); a.set_ylabel('fx (cycles/pixel)')
z = ax[1,2].imshow(np.fft.fftshift(np.abs(H)), cmap='gray', vmin=0, vmax=1, extent=extent, origin='lower')
ax[1,2].set_title('Filter frequency response |H|'); ax[1,2].set_xlabel('fy (cycles/pixel)'); ax[1,2].set_ylabel('fx (cycles/pixel)')
# نوار رنگی برای تفسیر مقدار عددی شدت یا پاسخ اضافه می‌شود.
fig.colorbar(z, ax=ax[1,2], shrink=.75, label='Gain')
# شکل با وضوح تعیین‌شده در پوشه خروجی ذخیره می‌شود.
fig.savefig(args.out/'urban_comparison.png', dpi=180)
# نمودار نهایی زیر سلول نمایش داده می‌شود.
show(fig)

# %%
# دو برش در فرکانس عرضی صفر و نصف پی رسم می‌شوند تا کاهش بهره با افزایش فرکانس مشخص شود.
# ۶. رسم برش پاسخ فرکانسی تحلیلی.
w = np.linspace(-np.pi, np.pi, 501)
fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax.plot(w/np.pi, np.cos(w/2)**2, label='wy = 0')
ax.plot(w/np.pi, .5*np.cos(w/2)**2, label='wy = pi/2', linestyle='--')
ax.set(xlabel='wx / pi', ylabel='Magnitude |H|', title='Low-pass frequency response', ylim=(-.02, 1.05), xlim=(-1,1))
ax.grid(alpha=.3); ax.legend()
# شکل با وضوح تعیین‌شده در پوشه خروجی ذخیره می‌شود.
fig.savefig(args.out/'frequency_response.png', dpi=180)
# نمودار نهایی زیر سلول نمایش داده می‌شود.
show(fig)

# %%
args = SimpleNamespace(image=image_path, out=root / 'Q2')
args.out.mkdir(parents=True, exist_ok=True)
# سؤال ۲: خواندن تصویر فقط برای تعیین ابعاد شبکه فرکانسی
with Image.open(args.image) as image:
    N, M = image.size
if min(M, N) < 3:
    raise ValueError('Image dimensions must be at least 3 x 3.')

# سؤال ۲: تعریف فیلتر و صفرگذاری تا ابعاد تصویر
h = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16
hp = np.zeros((M, N), dtype=np.float64)
hp[:3, :3] = h

# انتقال مرکز هسته به مبدأ و محاسبه تبدیل فوریه دوبعدی
# پاسخ فیلتر بدون ضریب نرمال‌سازی محاسبه می‌شود تا بهره DC برابر یک باشد.
hp = np.roll(hp, (-1, -1), axis=(0, 1))
H = np.fft.fft2(hp)
Hc = np.fft.fftshift(H)

# سؤال ۲: مختصات فرکانسی مرکز‌یافته و پاسخ تحلیلی
u = np.arange(M) - M // 2
v = np.arange(N) - N // 2
V, U = np.meshgrid(v, u)
Ha = np.cos(np.pi * U / M)**2 * np.cos(np.pi * V / N)**2
error = np.max(np.abs(Hc - Ha))
assert np.allclose(Hc, Ha, atol=1e-12, rtol=0)

# سؤال ۲ - الف: بهره فرکانس صفر
# سؤال ۲ - ب: بهره نزدیک یک در فرکانس پایین
# سؤال ۲ - ج: کاهش بهره در فرکانس بالا و صفر شدن در نایکوئیست ابعاد زوج
lines = [f'Image shape: {M} x {N}', f'H(0,0): {H[0,0]}',
         f'H(1,1): {H[1,1].real:.8f}',
         f'H({M//2},0): {H[M//2,0].real:.8f}',
         f'H(0,{N//2}): {H[0,N//2].real:.8f}',
         f'H({M//2},{N//2}): {H[M//2,N//2].real:.8f}',
         f'Maximum analytical error: {error:.6e}']
print('\n'.join(lines))
(args.out / 'Q2_metrics.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
np.save(args.out / 'Q2_H.npy', H)

# %%
# رسم پاسخ دوبعدی، سه‌بعدی و برش یک‌بعدی در v=0
fig = plt.figure(figsize=(15, 5), constrained_layout=True)
ax = fig.add_subplot(131)
im = ax.imshow(np.abs(Hc), cmap='gray', origin='lower', vmin=0, vmax=1,
               extent=[v[0]-.5, v[-1]+.5, u[0]-.5, u[-1]+.5])
ax.set(title='2D Frequency Response', xlabel='v', ylabel='u')
fig.colorbar(im, ax=ax, shrink=.75, label='Gain')
ax = fig.add_subplot(132, projection='3d')
ax.plot_surface(U, V, Ha, cmap='viridis')
ax.set(title='3D Frequency Response', xlabel='u', ylabel='v', zlabel='H', zlim=(0,1))
ax = fig.add_subplot(133)
ax.plot(u, np.abs(Hc[:, N//2]))
ax.set(title='Response at v=0', xlabel='u', ylabel='|H(u,0)|', ylim=(0,1.05))
ax.grid(alpha=.3)

# ذخیره نمودار و نمایش آن؛ هیچ کانوولوشنی در سؤال ۲ انجام نمی‌شود.
fig.savefig(args.out / 'Q2_frequency_response.png', dpi=300)
show(fig)

# %%
# پنجره سه در سه برای هر پیکسل در هسته دوران‌یافته ضرب و جمع می‌شود؛ خروجی اعشاری مبنای تبدیل فوریه است.
base = root / 'Q3'
base.mkdir(exist_ok=True)
f = np.asarray(Image.open(image_path).convert('L'), dtype=np.float64)
M, N = f.shape

# ۲. تعریف فیلتر میانگین وزن‌دار داده‌شده در صورت سؤال.
h = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16

# ۳. کانوولوشن مکانی با گسترش انعکاسی مرزها.
f_padded = np.pad(f, 1, mode='reflect')
h_flip = h[::-1, ::-1]
g = np.zeros((M, N), dtype=np.float64)
for i in range(M):
    for j in range(N):
        window = f_padded[i:i+3, j:j+3]
        g[i, j] = np.sum(window * h_flip)

# ۴. تبدیل فوریه دوبعدی نرمال‌شده تصویر فیلترشده مطابق جزوه.
G = np.fft.fft2(g) / (M * N)
G_shift = np.fft.fftshift(G)

# ۵. محاسبه دامنه لگاریتمی صرفاً برای نمایش.
# ضرب در تعداد پیکسل‌ها مقیاس دامنه را برای نمایش مؤلفه‌های ضعیف تغییر می‌دهد.
spectrum = np.log1p(M * N * np.abs(G_shift))

# ۶. ذخیره تصویر و ضرایب مختلط فوریه.
Image.fromarray(np.clip(np.rint(g), 0, 255).astype(np.uint8)).save(base / 'Q3_Urban_filtered.png')
# آرایه عددی بدون گردکردن در فایل ذخیره می‌شود.
np.save(base / 'Q3_G.npy', G)
print('Image shape:', g.shape)
print('Mean of filtered image:', g.mean())
print('G(0,0):', G[0, 0])

# %%
# تصویر فیلترشده و دامنه لگاریتمی طیف آن با محورهای فرکانسی نمایش داده می‌شوند.
# ۷. نمایش نتیجه مکانی و طیف فرکانسی مرکز‌یافته آن.
fig, ax = plt.subplots(1, 2, figsize=(10, 4.8), layout='constrained')
ax[0].imshow(g, cmap='gray', vmin=0, vmax=255)
ax[0].set_title('Filtered image g(x,y)')
ax[0].axis('off')
u = np.arange(M) - M//2
v = np.arange(N) - N//2
im = ax[1].imshow(spectrum, cmap='gray', origin='lower', extent=[v[0]-.5, v[-1]+.5, u[0]-.5, u[-1]+.5])
ax[1].set_title('Centered Fourier magnitude of g')
ax[1].set_xlabel('v (frequency index)')
ax[1].set_ylabel('u (frequency index)')
# نوار رنگی برای تفسیر مقدار عددی شدت یا پاسخ اضافه می‌شود.
fig.colorbar(im, ax=ax[1], shrink=.8, label='log(1 + MN |G|)')
# شکل با وضوح تعیین‌شده در پوشه خروجی ذخیره می‌شود.
fig.savefig(base / 'Q3_spatial_and_frequency.png', dpi=200)
# نمودار نهایی زیر سلول نمایش داده می‌شود.
show(fig)

# %%
# دو مسیر مستقل محاسبه می‌شوند؛ اختلاف پیکسلی، خطای طیف مختلط و باقیمانده موهومی برای بررسی قضیه گزارش می‌شوند.
base = root / 'Q4'
base.mkdir(exist_ok=True)
f = np.asarray(Image.open(image_path).convert('L'), dtype=np.float64)
M, N = f.shape
h = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16

# مسیر اول: کانوولوشن مستقیم مکانی با مرز انعکاسی مانند سؤال ۳.
p = np.pad(f, 1, mode='reflect')
g_spatial = np.zeros_like(f)
h_flip = h[::-1, ::-1]
for i in range(M):
    for j in range(N):
        g_spatial[i, j] = np.sum(p[i:i+3, j:j+3] * h_flip)

# مسیر دوم: فیلترکردن فرکانسی روی تصویر گسترش‌یافته انعکاسی.
# کانوولوشن دوری روی این شبکه در ناحیه داخلی معتبر است.
P, Q = p.shape
hp = np.zeros((P, Q))
hp[:3, :3] = h
hp = np.roll(hp, (-1, -1), axis=(0, 1))
F = np.fft.fft2(p) / (P * Q)
H = np.fft.fft2(hp)  # پاسخ هسته بدون نرمال‌سازی، با بهره واحد در فرکانس صفر
G_product = F * H
z = np.fft.ifft2(G_product) * (P * Q)
g_frequency = z.real[1:1+M, 1:1+N]

# مقایسه مستقل طیف‌ها روی کل شبکه گسترش‌یافته.
g_extended = np.zeros_like(p)
for m in range(-1, 2):
    for n in range(-1, 2):
        g_extended += h[m+1, n+1] * np.roll(p, (m, n), axis=(0, 1))
G_direct_extended = np.fft.fft2(g_extended) / (P * Q)

# مقایسه دو خروجی ۲۵۶ در ۲۵۶ و طیف‌های مختلط آن‌ها.
diff = g_spatial - g_frequency
G_spatial = np.fft.fft2(g_spatial) / (M * N)
G_frequency = np.fft.fft2(g_frequency) / (M * N)
print('Image shape:', f.shape)
print('Extended FFT shape:', p.shape)
print('Max absolute pixel error:', np.max(np.abs(diff)))
print('MSE:', np.mean(diff**2))
print('RMSE:', np.sqrt(np.mean(diff**2)))
print('Max complex spectrum error (extended):', np.max(np.abs(G_direct_extended-G_product)))
print('Max complex spectrum error (cropped):', np.max(np.abs(G_spatial-G_frequency)))
print('Max imaginary residual:', np.max(np.abs(z.imag)))
print('Allclose:', np.allclose(g_spatial, g_frequency, rtol=0, atol=1e-10))

# آزمون تشخیصی: بدون گسترش، تبدیل فوریه مرز تناوبی ایجاد می‌کند.
h0 = np.zeros_like(f); h0[:3, :3] = h
h0 = np.roll(h0, (-1, -1), axis=(0, 1))
g_wrap = np.fft.ifft2(np.fft.fft2(f) * np.fft.fft2(h0)).real
print('Without padding: max error against reflect:', np.max(np.abs(g_spatial-g_wrap)))
print('Without padding: interior max error:', np.max(np.abs((g_spatial-g_wrap)[1:-1,1:-1])))

# %%
# نقشه اختلاف با مقیاس بسیار کوچک نمایش داده می‌شود تا خطاهای گردکردن عددی قابل بررسی باشند.
# ذخیره شکل مقایسه با مقیاس یکسان برای هر جفت تصویر و طیف.
S1 = np.log1p(M*N*np.abs(np.fft.fftshift(G_spatial)))
S2 = np.log1p(M*N*np.abs(np.fft.fftshift(G_frequency)))
fig, ax = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
for a, img, title in zip(ax[0], [f, g_spatial, g_frequency], ['Original image', 'Spatial convolution', 'Frequency-domain filtering']):
    a.imshow(img, cmap='gray', vmin=0, vmax=255); a.set_title(title); a.axis('off')
for a, spec, title in zip(ax[1,:2], [S1,S2], ['Spectrum: spatial result', 'Spectrum: frequency result']):
    a.imshow(spec, cmap='gray', vmin=0, vmax=max(S1.max(),S2.max())); a.set_title(title); a.axis('off')
im = ax[1,2].imshow(np.abs(diff), cmap='gray', vmin=0, vmax=1e-10)
ax[1,2].set_title('Absolute difference (DN)'); ax[1,2].axis('off')
# نوار رنگی برای تفسیر مقدار عددی شدت یا پاسخ اضافه می‌شود.
fig.colorbar(im, ax=ax[1,2], fraction=.046, pad=.04)
# شکل با وضوح تعیین‌شده در پوشه خروجی ذخیره می‌شود.
fig.savefig(base / 'Q4_comparison.png', dpi=200)
for name, arr in [('Q4_spatial.png',g_spatial),('Q4_frequency.png',g_frequency)]:
    # گردکردن یکسان برای نمایش؛ معیارهای خطا از مقادیر اعشاری گردنشده محاسبه می‌شوند.
    Image.fromarray(np.clip(np.rint(np.round(arr, 10)), 0, 255).astype(np.uint8)).save(base / name)
# نمودار نهایی زیر سلول نمایش داده می‌شود.
show(fig)

# %%
# سؤال ۵: محاسبه شدت تغییرات مکانی بین پیکسل‌های مجاور
def rms_gradient(image):
    # تفاضل شدت روشنایی در راستای افقی و عمودی
    dx = np.diff(image, axis=1)
    dy = np.diff(image, axis=0)

    # جذر میانگین مربعات تمام تفاضل‌های معتبر
    return np.sqrt((np.sum(dx**2) + np.sum(dy**2)) /
                   (dx.size + dy.size))

args = SimpleNamespace(image=image_path, out=root / 'Q5')
args.out.mkdir(parents=True, exist_ok=True)
# سؤال ۵ ـ بخش اول: خواندن تصویر خاکستری
f = np.asarray(Image.open(args.image).convert('L'), dtype=np.float64)
M, N = f.shape
# مختصات نواحی برای تصویر اصلی ۲۵۶ در ۲۵۶ تعریف شده‌اند.
if (M, N) != (256, 256):
    raise ValueError('Expected a 256 x 256 image.')

# سؤال ۵ ـ بخش دوم: اعمال همان فیلتر پایین‌گذر سؤال‌های قبلی
h = np.array([[1, 2, 1],
              [2, 4, 2],
              [1, 2, 1]], dtype=np.float64) / 16

# گسترش انعکاسی تصویر برای پردازش مرزها
padded = np.pad(f, 1, mode='reflect')
g = np.zeros_like(f)
# دوران ۱۸۰ درجه فیلتر برای انجام کانوولوشن
h_flip = h[::-1, ::-1]
# فیلترکردن کل تصویر پیش از استخراج نواحی
for i in range(M):
    for j in range(N):
        g[i, j] = np.sum(padded[i:i+3, j:j+3] * h_flip)

# سؤال ۵ ـ بخش سوم: انتخاب سه ناحیه هم‌اندازه
# ترتیب: برچسب، نام ناحیه، سطر شروع، ستون شروع، جهت پروفیل
# اندیس‌ها از صفر شروع می‌شوند.
regions = [
    ('A', 'Nearly uniform asphalt', 232, 111, 'horizontal'),
    ('B', 'Gradual shading on bin', 172, 103, 'horizontal'),
    ('C', 'Crosswalk edge', 210, 160, 'vertical')
]
k = 13
mid = k // 2

# سؤال ۵ ـ بخش چهارم: مشخص کردن موقعیت نواحی روی تصویر اصلی
fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(f, cmap='gray', vmin=0, vmax=255)
for label, _, r, c, _ in regions:
    ax.add_patch(Rectangle((c-.5, r-.5), k, k, fill=False,
                           edgecolor='yellow', linewidth=1.8))
    ax.text(c+k+1, r+3, label, color='black', weight='bold',
            bbox=dict(facecolor='yellow', edgecolor='none', pad=2))
ax.set_title('Selected 13 x 13 regions (original Urban image)')
ax.set_xlabel('Column (pixel)')
ax.set_ylabel('Row (pixel)')
fig.tight_layout()
fig.savefig(args.out / 'Q5_regions.png', dpi=300)
show(fig)

# %%
# سؤال ۵ ـ بخش پنجم: استخراج نواحی، تحلیل کمی و رسم پروفیل‌ها
fig2, axes = plt.subplots(3, 3, figsize=(11, 10),
                          gridspec_kw={'width_ratios': [1, 1, 2.1]})
results = []

for idx, (label, name, r, c, direction) in enumerate(regions):
    # استخراج ناحیه از تصویر اصلی و تصویر فیلترشده
    a = f[r:r+k, c:c+k]
    b = g[r:r+k, c:c+k]

    # استخراج پروفیل مرکزی افقی یا عمودی برای عبور از تغییرات روشنایی
    if direction == 'horizontal':
        pa, pb = a[mid, :], b[mid, :]
    else:
        pa, pb = a[:, mid], b[:, mid]

    # محاسبه میانگین، انحراف معیار و متوسط قدرمطلق اختلاف
    mae = np.mean(np.abs(a-b))
    # محاسبه شدت تغییرات مکانی قبل و بعد از فیلترکردن
    ra, rb = rms_gradient(a), rms_gradient(b)
    # بیشترین اختلاف شدت روشنایی بین پیکسل‌های مجاور پروفیل
    max_a = np.max(np.abs(np.diff(pa)))
    max_b = np.max(np.abs(np.diff(pb)))

    # ثبت نتایج عددی هر ناحیه با دقت شش رقم اعشار
    results.append(
        f'Region {label}: {name}\n'
        f'Mean before/after: {a.mean():.6f} / {b.mean():.6f}\n'
        f'STD before/after: {a.std():.6f} / {b.std():.6f}\n'
        f'MAE: {mae:.6f}\n'
        f'RMS spatial variation before/after: {ra:.6f} / {rb:.6f}\n'
        f'Maximum profile step before/after: {max_a:.6f} / {max_b:.6f}\n'
        f'Original profile: {pa.tolist()}\n'
        f'Filtered profile: {pb.tolist()}\n'
    )

    # نمایش نواحی قبل و بعد از فیلتر با مقیاس روشنایی یکسان
    for j, patch in enumerate((a, b)):
        ax = axes[idx, j]
        ax.imshow(patch, cmap='gray', vmin=0, vmax=255,
                  interpolation='nearest')
        # خط زرد محل استخراج پروفیل را نشان می‌دهد.
        if direction == 'horizontal':
            ax.axhline(mid, color='yellow', linestyle='--', linewidth=.8)
        else:
            ax.axvline(mid, color='yellow', linestyle='--', linewidth=.8)
        ax.set_title(f'{label}: ' + ('Original' if j == 0 else 'Filtered'))
        ax.axis('off')

    # رسم پروفیل شدت روشنایی قبل و بعد از فیلترکردن
    ax = axes[idx, 2]
    ax.plot(np.arange(k), pa, 'o-', label='Original', markersize=3)
    ax.plot(np.arange(k), pb, 's--', label='Filtered', markersize=3)
    ax.set_ylim(0, 255)
    ax.set_xlim(0, k-1)
    ax.set_title(f'{label}: {name}')
    ax.set_xlabel(f'{direction.capitalize()} profile (pixel)')
    ax.set_ylabel('Gray level')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)

# سؤال ۵ ـ بخش ششم: ذخیره نتایج و نمایش نمودارها
fig2.suptitle('Local spatial variations before and after low-pass filtering')
fig2.tight_layout(rect=(0, 0, 1, .96))
fig2.savefig(args.out / 'Q5_local_comparison.png', dpi=300)

# ذخیره نتایج عددی در فایل متنی و چاپ آن‌ها در ترمینال
text = '\n'.join(results)
(args.out / 'Q5_metrics.txt').write_text(text, encoding='utf-8')
print(text)
print('Output directory:', args.out)
show(fig2)
