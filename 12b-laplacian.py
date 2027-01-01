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
root = base / 'outputs' / 'Item2'
root.mkdir(parents=True, exist_ok=True)
# نمایش شکل در همان سلول و جلوگیری از نمایش تکراری
def show(fig):
    display(fig)
    plt.close(fig)

# %%
out = root
args = SimpleNamespace(image=image_path)
# خواندن تصویر خاکستری با دقت اعشاری برای حفظ پاسخ‌های منفی
f = np.asarray(Image.open(args.image).convert('L'), dtype=np.float64)
M, N = f.shape
if (M, N) != (256, 256):
    raise ValueError("Expected a 256 x 256 Urban image for the selected regions.")
# سؤال ۱: تعریف هسته منفی لاپلاس؛ مجموع ضرایب صفر است.
h = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float64)

# سؤال ۲ و ۴: محاسبه پاسخ فرکانسی هسته در شبکه موردنظر
def kernel_response(shape):
    # صفرگذاری و انتقال مرکز هسته به اندیس صفر برای جلوگیری از جابه‌جایی فازی.
    hp = np.zeros(shape, dtype=np.float64)
    hp[:3,:3] = h
    hp = np.roll(hp, (-1,-1), axis=(0,1))
    return np.fft.fft2(hp)

# بخش عمومی: ذخیره نمودارها بدون بستن پنجره‌های نمایش
def save_fig(fig, name):
    fig.savefig(out / name, dpi=180, bbox_inches='tight')

# %%
# سؤال ۱ و بخش a آیتم ۲: بررسی بالاگذر بودن و آشکارسازی لبه
# پاسخ ناحیه ثابت و تغییر خطی صفر است؛ پاسخ لبه تیز بزرگ است.
# برای اثبات کامل بالاگذر بودن، پاسخ فرکانسی سؤال ۲ را بررسی می‌کنیم.
# ==================================================
for patch, expected in [(np.full((3,3),100),0), (np.array([[90,95,100],[95,100,105],[100,105,110]]),0), (np.array([[0,200,200]]*3),200)]:
    # بررسی پاسخ پیکسل مرکزی با استفاده از هسته متقارن
    response = np.sum(patch*h)
    assert response == expected
    print(f"Test response: {response:.0f} (expected {expected})")
print("Kernel sum:", h.sum())

# %%
# سؤال ۲ و بخش b آیتم ۲: محاسبه پاسخ فرکانسی عددی و تحلیلی
# H(0,0)=0؛ بهره در نایکوئیست یک راستا ۴ و در دو راستا ۸ است.
# ==================================================
H = kernel_response((M,N))
# انتقال مؤلفه فرکانس صفر به مرکز و تعریف اندیس‌های فرکانسی
Hs = np.fft.fftshift(H)
u = np.arange(M)-M//2
v = np.arange(N)-N//2
V,U = np.meshgrid(v,u)
# پاسخ تحلیلی حاصل از جمع ضرایب تبدیل فوریه هسته
Ha = 4-2*np.cos(2*np.pi*U/M)-2*np.cos(2*np.pi*V/N)
# مقایسه پاسخ تحلیلی و عددی پیش از رسم نمودارها
h_error = np.max(np.abs(Hs-Ha))
assert np.allclose(Hs,Ha,rtol=0,atol=1e-12)
# نمایش دوبعدی، سطح سه‌بعدی و برش یک‌بعدی پاسخ فرکانسی
fig = plt.figure(figsize=(14,4.2), layout='constrained')
a = fig.add_subplot(131)
im=a.imshow(np.abs(Hs),origin='lower',extent=[v[0]-.5,v[-1]+.5,u[0]-.5,u[-1]+.5],cmap='gray',vmin=0,vmax=8)
a.set(title='2D response |H|',xlabel='v',ylabel='u'); fig.colorbar(im,ax=a,shrink=.8)
a=fig.add_subplot(132,projection='3d'); a.plot_surface(U,V,Ha,cmap='viridis',rstride=5,cstride=5); a.set(title='3D response',xlabel='u',ylabel='v',zlabel='H',zlim=(0,8))
a=fig.add_subplot(133); a.plot(u,np.abs(Hs[:,N//2]),label='v = 0'); a.set(title='Frequency cross-section',xlabel='u',ylabel='|H(u,0)|',ylim=(0,4.2)); a.grid(alpha=.3); a.legend()
save_fig(fig,'Q2_frequency_response.png')
print("DC:", H[0,0], "Nyquist:", H[M//2,N//2], "Error:", h_error)
show(fig)

# %%
# سؤال ۳: کانوولوشن مستقیم و تبدیل فوریه پاسخ علامت‌دار
# شرایط مرزی انعکاسی مشابه آیتم ۱، بدون تبدیل به uint8 در محاسبات
# ==================================================
fp = np.pad(f,1,mode='reflect')
g = np.zeros_like(f)
for i in range(M):
    for j in range(N):
        g[i,j] = np.sum(fp[i:i+3,j:j+3]*h[::-1,::-1])
# نرمال‌سازی تبدیل فوریه تصویر مطابق قرارداد جزوه
G = np.fft.fft2(g)/(M*N)
# نمایش لگاریتمی دامنه طیف مرکز‌یافته
S = np.log1p(np.abs(np.fft.fftshift(G))*M*N)
F0 = np.fft.fft2(f)/(M*N)
S0 = np.log1p(np.abs(np.fft.fftshift(F0))*M*N)
np.save(out/'laplacian_signed.npy',g)
np.save(out/'Q3_G_complex.npy',G)
L = float(np.max(np.abs(g))) or 1.0
# تصویر نمایشی علامت‌دار: صفر خاکستری متوسط است؛ مقادیر دقیق در NPY باقی می‌مانند.
Image.fromarray(np.rint(np.clip((g/L+1)*127.5,0,255)).astype(np.uint8)).save(out/'Q3_signed_display.png')
Image.fromarray(np.rint(np.abs(g)/L*255).astype(np.uint8)).save(out/'Q3_edges_magnitude.png')
fig,ax=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
ax[0].imshow(f,cmap='gray',vmin=0,vmax=255); ax[0].set_title('Original image')
im=ax[1].imshow(g,cmap='gray',vmin=-L,vmax=L); ax[1].set_title('Signed Laplacian'); fig.colorbar(im,ax=ax[1],shrink=.75,label='Response (DN)')
im=ax[2].imshow(S,cmap='gray',vmin=0,vmax=max(S.max(),S0.max())); ax[2].set_title('Spectrum of Laplacian output'); fig.colorbar(im,ax=ax[2],shrink=.75,label='Log magnitude')
for a in ax: a.axis('off')
save_fig(fig,'Q3_spatial_spectrum.png')
print("Min/max/mean:", g.min(), g.max(), g.mean())
show(fig)

# %%
# سؤال ۴: بررسی قضیه کانوولوشن در شرایط مرزی یکسان
# ضرب طیف تصویر گسترش‌یافته در پاسخ هسته و برش ناحیه معتبر
# ==================================================
P,Q=fp.shape
# تبدیل فوریه نرمال‌شده تصویر و پاسخ بدون نرمال‌سازی هسته
Fp=np.fft.fft2(fp)/(P*Q)
Hp=kernel_response((P,Q))
Gp=Fp*Hp
# تبدیل معکوس با جبران ضریب نرمال‌سازی و حذف حاشیه
raw=np.fft.ifft2(Gp)*(P*Q)
g_freq=raw.real[1:M+1,1:N+1]
# کانوولوشن دوری مستقل روی شبکه گسترش‌یافته برای آزمون مستقیم قضیه
gp_direct=np.zeros_like(fp)
for i in range(3):
    for j in range(3):
        gp_direct += h[i,j]*np.roll(fp,(i-1,j-1),axis=(0,1))
theorem_error=np.max(np.abs(np.fft.fft2(gp_direct)/(P*Q)-Gp))
# محاسبه اختلاف پیکسل‌ها و معیارهای MSE و RMSE
d=g-g_freq
max_error=np.max(np.abs(d)); mse=np.mean(d*d); rmse=np.sqrt(mse)
# مقایسه ضرایب مختلط تبدیل فوریه خروجی‌ها
G_freq=np.fft.fft2(g_freq)/(M*N)
freq_error=np.max(np.abs(G-G_freq))
assert np.allclose(g,g_freq,rtol=0,atol=1e-10)
assert theorem_error<1e-10
np.save(out/'Q4_frequency_signed.npy',g_freq)
fig,ax=plt.subplots(2,3,figsize=(12,8),layout='constrained')
for a,data,title,lo,hi in [(ax[0,0],f,'Original',0,255),(ax[0,1],g,'Spatial convolution',-L,L),(ax[0,2],g_freq,'Frequency multiplication',-L,L),(ax[1,0],S,'Spectrum: spatial',0,S.max()),(ax[1,1],np.log1p(M*N*np.abs(np.fft.fftshift(G_freq))),'Spectrum: frequency',0,S.max()),(ax[1,2],np.abs(d),'Absolute difference',0,1e-10)]:
    im=a.imshow(data,cmap='gray',vmin=lo,vmax=hi); a.set_title(title); a.axis('off')
fig.colorbar(im,ax=ax[1,2],shrink=.75,label='Absolute error')
save_fig(fig,'Q4_comparison.png')
print("Max error:", max_error, "MSE:", mse, "RMSE:", rmse, "Theorem error:", theorem_error)
show(fig)

# %%
# سؤال ۵: تحلیل سه ناحیه یکنواخت، تغییرات آرام و لبه تیز
# مختصات مطابق آیتم ۱؛ استخراج پنجره پس از فیلترکردن کل تصویر
# ==================================================
regions=[('A - Uniform asphalt',232,111,'horizontal'),('B - Slow variation',172,103,'horizontal'),('C - Sharp edge',210,160,'vertical')]
size=13  # اندازه یکسان پنجره‌ها برای مقایسه
fig,ax=plt.subplots(figsize=(6,6),layout='constrained'); ax.imshow(f,cmap='gray',vmin=0,vmax=255)
for label,r,c,direction in regions:
    ax.add_patch(Rectangle((c-.5,r-.5),size,size,fill=False,edgecolor='yellow',linewidth=1.6)); ax.text(c+size+1,r+4,label[0],color='yellow',weight='bold')
ax.set_title('Regions of interest (13 x 13 pixels)'); ax.axis('off'); save_fig(fig,'Q5_regions.png')
show(fig)

# %%
fig,ax=plt.subplots(3,3,figsize=(12,10),layout='constrained')
lines=[]
for i,(label,r,c,direction) in enumerate(regions):
    if r+size>M or c+size>N: raise ValueError('ROI coordinates require Urban 256x256')
    # استخراج پنجره‌های اصلی و پاسخ علامت‌دار لاپلاسی
    a=f[r:r+size,c:c+size]; b=g[r:r+size,c:c+size]
    # استخراج پروفیل مرکزی افقی یا عمودی
    ap=a[size//2,:] if direction=='horizontal' else a[:,size//2]
    bp=b[size//2,:] if direction=='horizontal' else b[:,size//2]
    # میانگین، انحراف معیار، میانگین قدرمطلق، RMS و بیشینه پاسخ
    stats=(a.mean(),a.std(),np.mean(np.abs(b)),np.sqrt(np.mean(b*b)),np.max(np.abs(b)),np.max(np.abs(np.diff(ap))),np.max(np.abs(bp)))
    lines.append(f'{label}: mean input={stats[0]:.6f}, std input={stats[1]:.6f}, mean abs response={stats[2]:.6f}, RMS response={stats[3]:.6f}, max abs response={stats[4]:.6f}, max input profile step={stats[5]:.6f}, max abs output profile={stats[6]:.6f}')
    ax[i,0].imshow(a,cmap='gray',vmin=0,vmax=255,interpolation='nearest'); ax[i,0].set_title(label+' | input'); ax[i,0].axis('off')
    im=ax[i,1].imshow(b,cmap='gray',vmin=-L,vmax=L,interpolation='nearest'); ax[i,1].set_title('Signed Laplacian'); ax[i,1].axis('off')
    for a0 in ax[i,:2]:
        if direction=='horizontal': a0.axhline(size//2,color='yellow',lw=.8)
        else: a0.axvline(size//2,color='yellow',lw=.8)
    ax[i,2].plot(ap,'o-',label='Input DN'); ax[i,2].plot(bp,'s--',label='Signed response'); ax[i,2].axhline(0,color='gray',lw=.6); ax[i,2].set(title='Profile',xlabel='Pixel position',ylabel='DN / response',ylim=(min(-L,-10),max(255,L))); ax[i,2].grid(alpha=.25); ax[i,2].legend(fontsize=8)
fig.colorbar(im,ax=ax[:,1],shrink=.7,label='Signed response'); save_fig(fig,'Q5_local_comparison.png')

# بخش عمومی: ثبت نتایج عددی سؤال‌های ۱ تا ۵ در فایل متنی
metrics = [f'Image shape: {f.shape}', f'Kernel sum: {h.sum()}', f'H(0,0): {H[0,0]}',f'H(M/2,0): {H[M//2,0]}',f'H(M/2,N/2): {H[M//2,N//2]}', f'FFT vs analytical max error: {h_error:.16g}',f'Output min/max: {g.min()}, {g.max()}', f'Output mean / G(0,0): {g.mean():.16g} / {G[0,0]}', f'Max spatial error: {max_error:.16g}',f'MSE: {mse:.16g}',f'RMSE: {rmse:.16g}',f'Frequency error: {freq_error:.16g}',f'Theorem error (extended grid): {theorem_error:.16g}', f'Max imaginary residual: {np.max(np.abs(raw.imag)):.16g}',f'Equal within 1e-10: {np.allclose(g,g_freq,atol=1e-10,rtol=0)}',*lines]
(out/'metrics.txt').write_text('\n'.join(metrics)+'\n',encoding='utf-8')
print('\n'.join(metrics))
show(fig)

# %%
out = root / 'AB'
out.mkdir(exist_ok=True)
# ==================================================
# بخش a: دلیل استفاده از لاپلاسی برای آشکارسازی لبه‌ها
# ==================================================

# ایجاد لبه مصنوعی با تغییر شدت روشنایی از ۵۰ به ۲۰۰
x = np.arange(100)
signal = np.full(100, 50.0)
signal[50:] = 200

# محاسبه مشتق مرتبه اول با تفاضل نمونه‌های مجاور
first_derivative = np.diff(signal)

# گسترش انعکاسی سیگنال برای پردازش نقاط مرزی
padded = np.pad(signal, 1, mode='reflect')

# محاسبه منفی مشتق مرتبه دوم گسسته
# برای تصویر ثابت در راستای دوم، این رابطه معادل لاپلاسی چهارهمسایگی است.
laplacian = 2 * padded[1:-1] - padded[:-2] - padded[2:]

# محاسبه قدرمطلق پاسخ برای نمایش شدت لبه
edge_magnitude = np.abs(laplacian)

# نمایش نتایج عددی بخش a
print('\n========== Item 2 - Part A ==========')
print('Maximum positive response:', np.max(laplacian))
print('Minimum negative response:', np.min(laplacian))
print('Maximum absolute response:', np.max(edge_magnitude))

# رسم سیگنال اصلی، مشتق اول، پاسخ لاپلاسی و قدرمطلق آن
fig_a, ax_a = plt.subplots(4, 1, figsize=(10, 11))
ax_a[0].plot(x, signal, color='blue')
ax_a[0].set_title('Original Intensity Profile')
ax_a[0].set_ylabel('Intensity')
ax_a[0].set_ylim(0, 255)

ax_a[1].plot(x[:-1] + 0.5, first_derivative, color='green')
ax_a[1].set_title('First Derivative')
ax_a[1].set_ylabel('Response')

ax_a[2].plot(x, laplacian, color='red')
ax_a[2].axhline(0, color='black', linestyle='--')
ax_a[2].set_title('Signed Laplacian Response')
ax_a[2].set_ylabel('Response')

ax_a[3].plot(x, edge_magnitude, color='purple')
ax_a[3].set_title('Absolute Laplacian Response')
ax_a[3].set_ylabel('Edge Magnitude')
ax_a[3].set_xlabel('Pixel Position')

# مشخص کردن موقعیت لبه در تمام نمودارها
for ax in ax_a:
    ax.axvline(49.5, color='gray', linestyle='--', label='Edge Location')
    ax.grid(alpha=0.3)
    ax.legend()

# ذخیره نمودار بخش a
fig_a.tight_layout()
fig_a.savefig(out / 'Part_A_Edge_Detection.png', dpi=300, bbox_inches='tight')
show(fig_a)

# %%
# ==================================================
# بخش b: دلیل اهمیت بیشتر فرکانس‌های بالا در لاپلاسی
# ==================================================

# تعیین تعداد نمونه‌ها و سه اندیس فرکانسی متفاوت
N = 256
x_b = np.arange(N)
frequencies = [8, 32, 96]
names = ['Low Frequency', 'Medium Frequency', 'High Frequency']
amplitude = 1.0

# ایجاد شکل برای مقایسه سیگنال‌های ورودی و خروجی
fig_b, ax_b = plt.subplots(3, 2, figsize=(13, 9))
gains = []

print('\n========== Item 2 - Part B ==========')

for i, k in enumerate(frequencies):
    # تبدیل اندیس فرکانسی به سیکل بر پیکسل
    frequency = k / N

    # ایجاد سیگنال سینوسی با دامنه یکسان برای هر سه فرکانس
    signal_b = amplitude * np.cos(2 * np.pi * frequency * x_b)

    # اعمال منفی مشتق دوم با شرایط مرزی تناوبی
    # تعداد دوره‌های سیگنال صحیح است؛ بنابراین مرز تناوبی مناسب است.
    response_b = 2 * signal_b - np.roll(signal_b, 1) - np.roll(signal_b, -1)

    # محاسبه بهره تحلیلی لاپلاسی در حالت v=0
    # H(u,0) = 4 sin^2(pi*u/N)
    theoretical_gain = 4 * np.sin(np.pi * frequency)**2

    # محاسبه بهره عددی از نسبت دامنه خروجی به ورودی
    input_amplitude = np.max(np.abs(signal_b))
    output_amplitude = np.max(np.abs(response_b))
    numerical_gain = output_amplitude / input_amplitude
    gains.append(numerical_gain)

    # صحت‌سنجی برابری بهره تحلیلی و عددی
    assert np.isclose(theoretical_gain, numerical_gain, atol=1e-10, rtol=0)

    # نمایش نتایج عددی هر فرکانس
    print(f'\n{names[i]}')
    print('Frequency index:', k)
    print('Spatial frequency:', frequency)
    print('Input amplitude:', input_amplitude)
    print('Output amplitude:', output_amplitude)
    print('Theoretical gain:', theoretical_gain)
    print('Numerical gain:', numerical_gain)

    # رسم سیگنال اولیه و پاسخ لاپلاسی
    ax_b[i, 0].plot(x_b, signal_b, color='blue')
    ax_b[i, 0].set_title(names[i] + ' - Input')
    ax_b[i, 0].set_ylim(-1.1, 1.1)

    ax_b[i, 1].plot(x_b, response_b, color='red')
    ax_b[i, 1].set_title(f'Laplacian Output - Gain = {numerical_gain:.4f}')
    ax_b[i, 1].set_ylim(-4.1, 4.1)

    # نمایش ۶۴ نمونه اول با مقیاس مشترک در هر ستون
    for ax in ax_b[i]:
        ax.set_xlim(0, 63)
        ax.set_xlabel('Pixel Position')
        ax.set_ylabel('Amplitude')
        ax.grid(alpha=0.3)

# ذخیره نمودار مقایسه سه فرکانس
fig_b.suptitle('Laplacian Response to Different Spatial Frequencies')
fig_b.tight_layout(rect=(0, 0, 1, 0.96))
fig_b.savefig(out / 'Part_B_Frequency_Analysis.png', dpi=300, bbox_inches='tight')
show(fig_b)

# %%
# رسم نمودار ستونی بهره‌های فرکانسی
fig_gain, ax_gain = plt.subplots(figsize=(8, 5))
bars = ax_gain.bar(names, gains, color=['steelblue', 'orange', 'firebrick'])
ax_gain.bar_label(bars, fmt='%.4f', padding=3)
ax_gain.set_title('Laplacian Gain at Different Frequencies')
ax_gain.set_ylabel('Filter Gain')
ax_gain.set_ylim(0, 4)
ax_gain.grid(axis='y', alpha=0.3)
fig_gain.tight_layout()
fig_gain.savefig(out / 'Part_B_Gain_Comparison.png', dpi=300, bbox_inches='tight')

# نمایش مسیر خروجی و تمام نمودارها
print('\nOutput directory:', out)
show(fig_gain)
