# Path برای مدیریت فایل‌های خروجی
from pathlib import Path
# NumPy برای محاسبات عددی، بردارها و ماتریس‌ها
import numpy as np
# Matplotlib برای رسم ماتریس تصاویر پایه
import matplotlib.pyplot as plt

# ساخت پوشه خروجی آیتم ۵
out = Path('outputs/Item5')
out.mkdir(parents=True,exist_ok=True)

def show_saved_png(path, width=800):
    # در محیط نوت‌بوک، تصویر ذخیره‌شده را مستقیماً زیر سلول نمایش می‌دهیم.
    # این روش حتی با backend غیرتعاملی Matplotlib کار می‌کند.
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        shell = None
    if shell is not None:
        from IPython.display import Image, display
        display(Image(filename=str(path), width=width))
    # در اجرای فایل py، تصویر در پوشه خروجی ذخیره شده است و نمایش inline لازم نیست.

# %%
# تابع ساخت شش ماتریس پایه یک‌بعدی با سطرهای واحد و متعامد
def matrices(N):
    # اندیس k برای سطر پایه و n برای شماره نمونه مکانی
    k = np.arange(N)[:,None]
    n = np.arange(N)[None,:]
    # پایه فوریه مختلط واحدی با علامت مثبت
    F = np.exp(2j*np.pi*k*n/N)/np.sqrt(N)
    # هارتلی یک‌بعدی از مجموع سینوس و کسینوس
    phase = 2*np.pi*k*n/N
    D = (np.cos(phase)+np.sin(phase))/np.sqrt(N)
    # کسینوسی نوع دوم؛ ابتدا نرمال‌سازی سطرهای غیرصفر
    C = np.sqrt(2/N)*np.cos(np.pi*k*(n+.5)/N)
    # سطر ثابت k=0 ضریب نرمال‌سازی متفاوت دارد.
    C[0] /= np.sqrt(2)
    # سینوسی نوع اول با نرمال‌سازی متعامد
    S = np.sqrt(2/(N+1))*np.sin(np.pi*(k+1)*(n+1)/(N+1))

    # تولید ماتریس هادامارد با ساخت بازگشتی سیلوستر
    W = np.ones((1,1))
    # با هر تکرار، ابعاد ماتریس دو برابر می‌شود.
    while len(W)<N:
        W = np.block([[W,W],[W,-W]])
    # شمارش تغییر علامت بین نمونه‌های مجاور هر سطر
    changes = np.sum(W[:,1:]!=W[:,:-1],axis=1)
    # مرتب‌سازی از کمترین به بیشترین تعداد تغییر علامت
    order = np.argsort(changes)
    # نرمال‌سازی انرژی هر سطر به یک
    W = W[order]/np.sqrt(N)

    # شروع هار با بردار ثابت مقیاس
    rows = [np.ones(N)/np.sqrt(N)]
    # شروع از پهنای کامل بردار و حرکت به مقیاس ریزتر
    width = N
    while width>=2:
        # پیمایش تکیه‌گاه‌های بدون همپوشانی در مقیاس فعلی
        for start in range(0,N,width):
            # صفر کردن نمونه‌های خارج از تکیه‌گاه
            v = np.zeros(N)
            # نصف پهنای تکیه‌گاه
            half = width//2
            # نیمه اول مثبت و نیمه دوم منفی با انرژی واحد
            v[start:start+half] = 1/np.sqrt(width)
            v[start+half:start+width] = -1/np.sqrt(width)
            # افزودن موجک به مجموعه پایه‌ها
            rows.append(v)
        # کاهش پهنا برای ساخت موجک‌های ریزتر
        width //= 2
    # بازگرداندن ماتریس پایه‌های هر شش خانواده
    return {'Fourier':F,'Cosine':C,'Sine':S,'Walsh-Hadamard':W,'Haar':np.array(rows),'Hartley':D}

# بررسی عددی متعامد بودن ماتریس‌های یک‌بعدی در هر سه اندازه
for N in (4,8,16):
    for name,T in matrices(N).items():
        # محاسبه بیشینه اختلاف ماتریس گرام با همانی
        err1 = np.max(np.abs(T@T.conj().T-np.eye(N)))
        assert T.shape == (N,N) and err1 < 1e-10
    print(f'N={N}: all six 1D basis matrices passed.')

# %%
# ایجاد آرایه چهاراندیسی برای تمام پایه‌های دوبعدی
def bases(N):
    # einsum حاصل‌ضرب خارجی دو سطر پایه را برای همه u و v تشکیل می‌دهد.
    return {name:np.einsum('ux,vy->uvxy',T,T) for name,T in matrices(N).items()}

# هارتلی دوبعدی مستقیم برای مقایسه با نسخه قبلی (غیرجدایی‌پذیر)
def direct_hartley(N):
    # ایجاد چهار شبکه اندیس پایه و پیکسل
    u,v,x,y = np.indices((N,N,N,N))
    # زاویه مشترک دو جهت در تعریف مستقیم هارتلی
    phase = 2*np.pi*(u*x+v*y)/N
    # تابع cas با نرمال‌سازی دو بعدی
    return (np.cos(phase)+np.sin(phase))/N

# %%
# تعریف تابع آزمون متعامد بودن و بازسازی یک مجموعه پایه
def check_basis(B, image, N):
    # هر سطر ماتریس T یک تصویر پایه بردارشده است.
    T = B.reshape(N*N,N*N)
    # بیشینه اختلاف ماتریس گرام با ماتریس همانی
    err = np.max(np.abs(T@T.conj().T-np.eye(N*N)))
    # ضرایب با ضرب داخلی مزدوج (لازم برای پایه مختلط فوریه)
    coeff = T.conj()@image.ravel()
    # بازسازی با جمع وزن‌دار پایه‌ها
    reconstructed = coeff@T
    # بیشینه قدر مطلق اختلاف بازسازی با تصویر اصلی
    rec = np.max(np.abs(reconstructed-image.ravel()))
    # کنترل ابعاد، متعامد بودن و دقت بازسازی
    assert B.shape == (N,N,N,N)
    assert err<1e-10 and rec<1e-10
    return err, rec

# تعریف تابع رسم تمام N² پایه در یک شبکه N در N
def plot_basis(B,name,N,part,folder=out):
    # انتخاب بخش حقیقی یا موهومی برای نمایش
    data = B.real if part=='real' else B.imag
    # مقیاس خاکستری متقارن و مشترک برای همه پایه‌های این مجموعه
    lim = np.max(np.abs(data)) or 1
    # ایجاد شبکه با جداکننده یک پیکسلی؛ NaN صرفاً جداکننده نمایش است.
    mosaic = np.full((N*(N+1)-1,N*(N+1)-1),np.nan)
    # قرار دادن تصویر پایه (u,v) در خانه متناظر شبکه
    for u in range(N):
        for v in range(N):
            i,j = u*(N+1),v*(N+1)
            mosaic[i:i+N,j:j+N] = data[u,v]
    # نمایش خاکستری با دامنه ثابت؛ بدون درون‌یابی برای حفظ پیکسل‌ها
    fig,ax = plt.subplots(figsize=(8,8))
    ax.imshow(mosaic,cmap='gray',vmin=-lim,vmax=lim,interpolation='nearest')
    # برچسب‌های محور، شماره سطر و ستون پایه‌ها هستند نه مختصات پیکسل.
    ax.set(title=f'{name} | N={N} | {part}',xlabel='v',ylabel='u')
    # محاسبه مرکز هر خانه برای نمایش اندیس پایه
    ticks = np.arange(N)*(N+1)+(N-1)/2
    ax.set_xticks(ticks,range(N))
    ax.set_yticks(ticks,range(N))
    fig.tight_layout()
    # ذخیره شکل در فایل خروجی و نمایش همان فایل زیر سلول
    path = folder/f'{name}_{N}_{part}.png'
    fig.savefig(path,dpi=180)
    plt.close(fig)
    show_saved_png(path, 780)

# مقداردهی بذر تصادفی مانند نسخه قبلی و ساخت تصاویر آزمون
rng = np.random.default_rng(5)
test_images = {N:rng.normal(size=(N,N)) for N in (4,8,16)}
# ساخت یک‌باره تمام مجموعه‌های پایه اصلی
all_bases = {N:bases(N) for N in (4,8,16)}
# فهرست نتایج آزمون برای جدول نهایی
checks = []

# آزمون و ذخیره یک مجموعه، سپس نمایش شکل مربوط به آن
def run_basis(N,name):
    B = all_bases[N][name]
    err,rec = check_basis(B,test_images[N],N)
    print(f'N={N:2d} {name:16s} orthogonality={err:.3e} reconstruction={rec:.3e}')
    # ثبت نتیجه برای جدول خلاصه
    checks.append((N,name,err,rec))
    # ذخیره آرایه کامل پایه‌ها برای استفاده در پردازش بعدی
    np.save(out/f'{name}_{N}.npy',B)
    # نمایش بخش حقیقی برای همه خانواده‌ها
    plot_basis(B,name,N,'real')
    # نمایش جداگانه بخش موهومی برای مجموعه مختلط فوریه
    if name=='Fourier':
        plot_basis(B,name,N,'imag')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های فوریه در اندازه 4
run_basis(4,'Fourier')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های کسینوسی در اندازه 4
run_basis(4,'Cosine')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های سینوسی در اندازه 4
run_basis(4,'Sine')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های والش–هادامارد در اندازه 4
run_basis(4,'Walsh-Hadamard')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های هار در اندازه 4
run_basis(4,'Haar')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های هارتلی در اندازه 4
run_basis(4,'Hartley')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های فوریه در اندازه 8
run_basis(8,'Fourier')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های کسینوسی در اندازه 8
run_basis(8,'Cosine')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های سینوسی در اندازه 8
run_basis(8,'Sine')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های والش–هادامارد در اندازه 8
run_basis(8,'Walsh-Hadamard')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های هار در اندازه 8
run_basis(8,'Haar')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های هارتلی در اندازه 8
run_basis(8,'Hartley')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های فوریه در اندازه 16
run_basis(16,'Fourier')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های کسینوسی در اندازه 16
run_basis(16,'Cosine')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های سینوسی در اندازه 16
run_basis(16,'Sine')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های والش–هادامارد در اندازه 16
run_basis(16,'Walsh-Hadamard')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های هار در اندازه 16
run_basis(16,'Haar')

# %%
# تولید، آزمون، ذخیره و نمایش همه پایه‌های هارتلی در اندازه 16
run_basis(16,'Hartley')

# %%
# مرتب‌سازی نتایج و چاپ جدول برای بررسی هر ۱۸ مجموعه
print(f'{"N":>3} {"Transform":16} {"Count":>6} {"Gram error":>14} {"Recon. error":>14}')
for N,name,err,rec in checks:
    print(f'{N:3d} {name:16s} {N*N:6d} {err:14.3e} {rec:14.3e}')
# کنترل تعداد مجموعه‌ها و تعداد پایه‌های اصلی
assert len(checks)==18
count = sum(N*N for N,_,_,_ in checks)
assert count == 2016
print('Total primary basis functions:',count)
print(f'Maximum Gram error: {max(r[2] for r in checks):.3e}')
print(f'Maximum reconstruction error: {max(r[3] for r in checks):.3e}')
# ذخیره جدول کامل نتایج با دقت عددی اصلی
import csv
with (out/'basis_validation.csv').open('w',newline='',encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['N','transform','basis_count','gram_max_abs_error','reconstruction_max_abs_error'])
    writer.writerows((N,name,N*N,err,rec) for N,name,err,rec in checks)

# %%
# پوشه مستقل برای جلوگیری از جایگزین شدن خروجی‌های اصلی هارتلی
direct_out = out/'optional_direct_hartley'
direct_out.mkdir(exist_ok=True)
# تولید و آزمون هر سه مجموعه هارتلی مستقیم
for N in (4,8,16):
    # محاسبه پایه براساس تعریف مستقیم
    B = direct_hartley(N)
    # ارزیابی متعامد بودن و بازسازی
    err,rec = check_basis(B,test_images[N],N)
    print(f'N={N:2d} Hartley direct   orthogonality={err:.3e} reconstruction={rec:.3e}')
    # حفظ نام و آرایه خروجی قبلی در پوشه تکمیلی
    np.save(direct_out/f'Hartley_{N}.npy',B)
    plot_basis(B,'Hartley',N,'real',folder=direct_out)
