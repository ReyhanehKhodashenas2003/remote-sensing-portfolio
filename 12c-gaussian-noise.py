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
root = base / 'outputs' / 'Item3'
root.mkdir(parents=True, exist_ok=True)
# نمایش شکل در همان سلول و جلوگیری از نمایش تکراری
def show(fig):
    display(fig)
    plt.close(fig)

# %%
# بخش ۲ و ۳: تابع کانوولوشن مستقیم با شرایط مرزی انعکاسی
def convolution(image, kernel):
    m, n = image.shape
    r, c = kernel.shape[0] // 2, kernel.shape[1] // 2
    # گسترش تصویر و دوران ۱۸۰ درجه فیلتر
    padded = np.pad(image, ((r, r), (c, c)), mode='reflect')
    flipped = kernel[::-1, ::-1]
    result = np.zeros_like(image, dtype=np.float64)
    # جمع حاصل‌ضرب ضرایب فیلتر در پیکسل‌های متناظر
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            result += flipped[i, j] * padded[i:i+m, j:j+n]
    return result


# بخش ۴: محاسبه معیارهای ارزیابی نسبت به تصویر اصلی
def scores(original, estimate):
    mse = np.mean((original - estimate)**2)
    rmse = np.sqrt(mse)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else np.inf
    return float(mse), float(rmse), float(psnr)


# بخش عمومی: ذخیره تصویر نمایشی ۸ بیتی بدون تغییر ماتریس اعشاری
def save_gray(path, image):
    Image.fromarray(np.clip(np.rint(image), 0, 255).astype(np.uint8)).save(path)

# %%
args = SimpleNamespace(image=image_path, noise=noise_path, sigma=5.0)
out = root
# ==================================================
# آیتم ۳ - بخش ۱: خواندن تصویر و افزودن نویز گوسی
# ==================================================
# نوع داده اعشاری برای حفظ مقادیر منفی نویز و جلوگیری از سرریز
f = np.asarray(Image.open(args.image).convert('L'), dtype=np.float64)
n8 = np.asarray(Image.open(args.noise).convert('L'), dtype=np.float64)
if f.shape != n8.shape:
    raise ValueError('Image and noise dimensions must match.')
# مرکززدایی نویز ذخیره‌شده ۸ بیتی برای جلوگیری از افزایش روشنایی
eta = n8 - n8.mean()
if eta.std() == 0:
    raise ValueError('Noise image must not be constant.')
# تنظیم اختیاری شدت نویز، بدون تولید نویز تصادفی جدید
if args.sigma is not None:
    if not np.isfinite(args.sigma) or args.sigma <= 0:
        raise ValueError('Sigma must be positive and finite.')
    eta *= args.sigma / eta.std()
# افزودن پیکسل‌به‌پیکسل نویز و محدود کردن شدت روشنایی
g_raw = f + eta
g = np.clip(g_raw, 0, 255)
print("Noise mean/std:", eta.mean(), eta.std())
fig, ax = plt.subplots(1,2,figsize=(8,4))
for a, im, title in zip(ax,[f,g],["Original","Noisy"]):
    a.imshow(im,cmap="gray",vmin=0,vmax=255); a.set_title(title); a.axis("off")
show(fig)

# %%
# ==================================================
# آیتم ۳ - بخش ۲: بازیابی با فیلتر میانگین ۳×۳
# ==================================================
h_mean = np.ones((3, 3), dtype=np.float64) / 9
restored_mean = convolution(g, h_mean)
fig, ax = plt.subplots(); ax.imshow(restored_mean,cmap="gray",vmin=0,vmax=255); ax.axis("off"); show(fig)

# %%
# ==================================================
# آیتم ۳ - بخش ۳: بازیابی با فیلتر گوسی ۳×۳
# ==================================================
h_gauss = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                   dtype=np.float64) / 16
restored_gauss = convolution(g, h_gauss)
fig, ax = plt.subplots(); ax.imshow(restored_gauss,cmap="gray",vmin=0,vmax=255); ax.axis("off"); show(fig)

# %%
# ==================================================
# آیتم ۳ - بخش ۴: ارزیابی کمی و مقایسه کیفیت بازیابی
# ==================================================
# محاسبه اثر هموارسازی روی تصویر تمیز برای تفکیک آن از نویز باقی‌مانده
clean_mean = convolution(f, h_mean)
clean_gauss = convolution(f, h_gauss)
rows = []
for name, image in [('Noisy', g), ('Mean 3x3', restored_mean),
                    ('Gaussian 3x3', restored_gauss)]:
    mse, rmse, psnr = scores(f, image)
    rows.append((name, mse, rmse, psnr, float(image.mean()), float(image.std())))
# ثبت معیارهای ارزیابی در فایل CSV
with (out / 'metrics.csv').open('w', newline='', encoding='utf-8') as fp:
    writer = csv.writer(fp)
    writer.writerow(['image', 'MSE', 'RMSE', 'PSNR_dB', 'mean', 'std'])
    writer.writerows(rows)
# ثبت مشخصات نویز و نتایج عددی در فایل متنی
lines = [f'Input shape: {f.shape}',
         f'Encoded noise min/max/mean/std: {n8.min()}, {n8.max()}, {n8.mean():.8f}, {n8.std():.8f}',
         f'Centered noise mean/std: {eta.mean():.8f}, {eta.std():.8f}',
         f'Out-of-range pixels before clipping: {np.count_nonzero((g_raw < 0) | (g_raw > 255))} of {f.size}',
         f'Effective noise mean/std after clipping: {(g-f).mean():.8f}, {(g-f).std():.8f}',
         f'Mean kernel sum: {h_mean.sum()}', f'Gaussian kernel sum: {h_gauss.sum()}']
for name, mse, rmse, psnr, mean, std in rows:
    lines.append(f'{name}: MSE={mse:.8f}, RMSE={rmse:.8f}, PSNR={psnr:.8f} dB, mean={mean:.8f}, std={std:.8f}')
for name, restored, clean in [('Mean', restored_mean, clean_mean),
                              ('Gaussian', restored_gauss, clean_gauss)]:
    lines.append(f'{name} residual noise std: {(restored-clean).std():.8f}; clean smoothing MSE: {scores(f, clean)[0]:.8f}')
(out / 'metrics.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))

# %%
# ==================================================
# آیتم ۳ - بخش ۵: ذخیره تصاویر و ماتریس‌های عددی
# ==================================================
for name, image in [('original', f), ('noise_encoded', n8), ('noisy', g),
                    ('mean_restored', restored_mean), ('gaussian_restored', restored_gauss)]:
    save_gray(out / (name + '.png'), image)
np.savez_compressed(out / 'arrays.npz', original=f, encoded_noise=n8,
                    noise_signed=eta, noisy_unclipped=g_raw, noisy=g,
                    mean_restored=restored_mean, gaussian_restored=restored_gauss)
print(out)

# %%
# ==================================================
# آیتم ۳ - بخش ۶: نمایش مقایسه‌ای چهار تصویر
# ==================================================
fig, axes = plt.subplots(2, 2, figsize=(9, 9), constrained_layout=True)
titles = ['Original', 'Noisy', 'Mean filter 3x3', 'Gaussian filter 3x3']
for ax, title, image in zip(axes.flat, titles, [f, g, restored_mean, restored_gauss]):
    # مقیاس روشنایی یکسان برای مقایسه منصفانه
    ax.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    ax.set_title(title)
    ax.axis('off')
fig.savefig(out / 'comparison.png', dpi=300)
show(fig)

# %%
# ==================================================
# آیتم ۳ - بخش ۷: نمایش نویز و هیستوگرام آن
# ==================================================
fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
axes[0].imshow(n8, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Encoded 8-bit noise')
axes[0].axis('off')
# نمایش نویز علامت‌دار با مقیاس متقارن حول صفر
lim = np.max(np.abs(eta))
im = axes[1].imshow(eta, cmap='gray', vmin=-lim, vmax=lim)
axes[1].set_title('Centered signed noise')
axes[1].axis('off')
fig.colorbar(im, ax=axes[1], shrink=.7)
# رسم هیستوگرام و منحنی نرمال برازش‌شده به نویز
axes[2].hist(eta.ravel(), bins=60, density=True, alpha=.65, label='Observed noise')
x = np.linspace(eta.min(), eta.max(), 500)
s = eta.std()
axes[2].plot(x, np.exp(-x*x/(2*s*s))/(np.sqrt(2*np.pi)*s), label='Fitted normal')
axes[2].set(xlabel='Noise value (DN)', ylabel='Density', title='Noise distribution')
axes[2].legend()
fig.savefig(out / 'noise_analysis.png', dpi=300)
show(fig)

# %%
# ==================================================
# آیتم ۳ - بخش ۸: مقایسه نقشه خطای تصاویر نسبت به مرجع
# ==================================================
errors = [g-f, restored_mean-f, restored_gauss-f]
lim = max(np.max(np.abs(e)) for e in errors)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
for ax, title, error in zip(axes, ['Noisy error', 'Mean filter error', 'Gaussian filter error'], errors):
    im = ax.imshow(error, cmap='gray', vmin=-lim, vmax=lim)
    ax.set_title(title)
    ax.axis('off')
fig.colorbar(im, ax=axes, shrink=.7, label='Signed error (DN)')
fig.savefig(out / 'error_maps.png', dpi=300)
show(fig)
