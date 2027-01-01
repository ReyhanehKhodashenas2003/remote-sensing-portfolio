# کتابخانه مدیریت مسیر فایل‌ها
from pathlib import Path
# محاسبات عددی و عملیات ماتریسی
import numpy as np
# خواندن CSV و مدیریت تاریخ‌ها و داده‌های ناموجود
import pandas as pd
# ترسیم نمودار و تنظیم محور زمان
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
# خواندن تصویر TIFF و تگ‌های مکانی آن بدون نیاز به GDAL
from PIL import Image

# ساخت مسیرهای ورودی و خروجی نسبت به پوشه پروژه
data_dir = Path('data')
out = Path('outputs/Item4')
out.mkdir(parents=True, exist_ok=True)

# ذخیره هر شکل و نمایش همان تصویر داخل نوت‌بوک (در فایل py فقط ذخیره می‌شود)
def save_show(fig, name, width=900):
    path = out / name
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        shell = None
    if shell is not None:
        from IPython.display import display, Image as DisplayImage
        display(DisplayImage(filename=str(path), width=width))

# تنظیم یکسان ظاهر نمودارها
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 110})

# %%
# خواندن فایل اصلی بدون تغییر دادن داده‌ها
raw = pd.read_csv(data_dir/'Sentinel2_NDVI_TimeSeries.csv', parse_dates=['date'])
# تبدیل ستون NDVI به عدد؛ خانه‌های خالی به NaN تبدیل می‌شوند.
raw['NDVI'] = pd.to_numeric(raw['NDVI'], errors='coerce')
# مرتب‌سازی زمانی ردیف‌ها و کنترل تاریخ‌ها
raw = raw.sort_values('date').reset_index(drop=True)
assert raw['date'].notna().all()
# بررسی محدوده فیزیکی شاخص؛ مقادیر نامعتبر مخفیانه حذف نمی‌شوند.
assert raw['NDVI'].dropna().between(-1,1).all()

# تشکیل گروه‌های هم‌تاریخ و ثبت تعداد ردیف و تعداد اندازه‌گیری معتبر
grouped = raw.groupby('date')['NDVI']
daily_acq = grouped.agg(observation='median', scene_count='size', valid_scene_count='count')
# تکمیل محور زمانی روزانه کل بازه استخراج: ۱ ژانویه تا ۳۱ دسامبر ۲۰۲۵
calendar = pd.date_range('2025-01-01','2025-12-31',freq='D',name='date')
daily = daily_acq.reindex(calendar)
# تفکیک روزهای بدون صحنه در فایل از روزهای ثبت‌شده ولی بدون NDVI معتبر
had_scene = daily['scene_count'].notna().to_numpy()
daily[['scene_count','valid_scene_count']] = daily[['scene_count','valid_scene_count']].fillna(0).astype(int)
obs = daily['observation'].to_numpy(dtype=float)
valid = np.isfinite(obs)
missing_acq = had_scene & ~valid
no_record = ~had_scene
# تعریف وضعیت هر تاریخ برای ذخیره در خروجی
daily['status'] = np.select([valid,missing_acq],
                            ['observed','acquisition_no_valid_NDVI'],default='no_record_in_CSV')
# تبدیل تاریخ‌ها به روزهای سپری‌شده برای محاسبه گام زمانی
days = (calendar-calendar[0]).days.to_numpy(dtype=float)
print('Rows in original CSV:', len(raw))
print('Valid scene rows:', raw.NDVI.notna().sum())
print('Missing scene rows:', raw.NDVI.isna().sum())
print('Distinct acquisition dates:', len(daily_acq))
print('Additional same-date rows:', len(raw)-len(daily_acq))
print('Valid daily observations:', valid.sum())
print('Acquisition dates without valid NDVI:', missing_acq.sum())
print('Calendar dates without records:', no_record.sum())
print('Calendar dates needing prediction:', (~valid).sum())
print('Valid daily NDVI range:', f'{np.nanmin(obs):.6f} to {np.nanmax(obs):.6f}')
# پیش‌نمایش کوتاه جدول آماده‌شده (نه نمایش همه ۳۶۵ ردیف)
print(daily.head(10).to_string())

# %%
# خواندن تصویر تک‌باند و تگ‌های GeoTIFF
with Image.open(data_dir/'Sentinel2_Median_NDVI.tif') as tif:
    raster = np.asarray(tif, dtype=float).copy()
    tags = dict(tif.tag_v2)
# کنترل ساختار تصویر NDVI
assert raster.ndim==2
# خواندن نقطه مرجع مکانی و اندازه پیکسل بر حسب درجه
tie = tags[33922]
pixel = tags[33550]
left = tie[3] - tie[0]*pixel[0]
top = tie[4] + tie[1]*pixel[1]
height, width = raster.shape
right = left + width*pixel[0]
bottom = top - height*pixel[1]
# تشخیص شماره EPSG ثبت‌شده در کلید GeographicTypeGeoKey
keys = tags[34735]
crs_entries = [keys[i:i+4] for i in range(4,len(keys),4)]
epsg = next((e[3] for e in crs_entries if e[0]==2048 and e[1]==0),None)
assert epsg == 4326, 'The map display expects EPSG:4326.'
# مقادیر نامعتبر احتمالی را ماسک می‌کنیم، بدون کشیدن دامنه مصنوعی
masked = np.ma.masked_where(~np.isfinite(raster)|(raster < -1)|(raster > 1), raster)
print(f'Raster: {width} columns × {height} rows; EPSG:{epsg}')
print(f'Bounds: longitude {left:.6f}–{right:.6f}; latitude {bottom:.6f}–{top:.6f}')
print(f'Valid raster pixels: {masked.count()} / {raster.size}')
print(f'Pixel NDVI: min={masked.min():.6f}, max={masked.max():.6f}, mean={masked.mean():.6f}')
# ترسیم مقدار حقیقی NDVI با دامنه ثابت صفر تا یک
fig,ax=plt.subplots(figsize=(7,5.3),layout='constrained')
im=ax.imshow(masked,extent=[left,right,bottom,top],origin='upper',
             cmap='YlGn',vmin=0,vmax=1,interpolation='nearest')
# نسبت تقریبی طول فیزیکی درجه عرض به طول جغرافیایی در عرض منطقه
ax.set_aspect(1/np.cos(np.deg2rad((top+bottom)/2)))
ax.ticklabel_format(style='plain',useOffset=False)
ax.set(xlabel='Longitude (°E)',ylabel='Latitude (°N)',
       title='Sentinel-2 median NDVI (2025) | Study area')
fig.colorbar(im,ax=ax,label='NDVI',shrink=.82)
save_show(fig,'ndvi_map.png',780)

# %%
# شدت نویز فرایند (شتاب سفید پیوسته، برحسب NDVI²/day³)
q = 1e-6
# انحراف معیار فرضی خطای مشاهده در واحد NDVI
sigma_z = 0.03
R = np.array([[sigma_z**2]])
# ماتریس مشاهده: تنها سطح شاخص از داده ماهواره‌ای اندازه‌گیری شده است.
H = np.array([[1.,0.]])
# ماتریس همانی و کوواریانس اولیه تخمین
I = np.eye(2)
P_initial = np.diag([R[0,0], 0.01**2])
# ساخت ماتریس‌های مدل با توجه به فاصله زمانی واقعی
def transition(dt):
    A = np.array([[1.,dt],[0.,1.]])
    Q = q*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]])
    return A,Q

A,Q=transition(1.)
print('A (1 day):\n',A)
print('H:\n',H)
print('Q (1 day):\n',Q)
print('R:\n',R)
print('Initial covariance:\n',P_initial)

# %%
# فیلتر کالمن علی برای آرایه مشاهدات (NaN به معنای عدم مشاهده)
def kalman_filter(z, t):
    n=len(z)
    # ایجاد آرایه‌های خروجی با مقدار ناموجود اولیه
    estimate=np.full(n,np.nan)
    std=np.full(n,np.nan)
    gain=np.full(n,np.nan)
    innovation=np.full(n,np.nan)
    predicted=np.full(n,np.nan)
    rate=np.full(n,np.nan)
    # شروع بدون حالت اولیه، تا نخستین مشاهده معتبر
    x=None
    P=None
    for k,zk in enumerate(z):
        # مقداردهی حالت با اولین مشاهده معتبر و نرخ تغییر صفر
        if x is None:
            if not np.isfinite(zk):
                continue
            x=np.array([zk,0.])
            P=P_initial.copy()
        else:
            # فاصله روز جاری از روز قبلی
            dt=float(t[k]-t[k-1])
            assert dt>0
            A,Q=transition(dt)
            # مرحله پیش‌بینی حالت و کوواریانس
            x=A@x
            P=A@P@A.T+Q
            predicted[k]=x[0]
            # مرحله اصلاح، فقط وقتی مشاهده معتبر باشد
            if np.isfinite(zk):
                e=zk-(H@x)[0]
                S=H@P@H.T+R
                K=np.linalg.solve(S,H@P).T
                # اصلاح حالت با استفاده از نوآوری و بهره کالمن
                x=x+K[:,0]*e
                J=I-K@H
                # فرم پایدار جوزف برای اصلاح کوواریانس
                P=J@P@J.T+K@R@K.T
                gain[k]=K[0,0]
                innovation[k]=e
        # کنترل مثبت نیمه‌معین بودن کوواریانس و تقارن عددی آن
        assert np.allclose(P,P.T,atol=1e-12)
        assert np.min(np.linalg.eigvalsh(P))>=-1e-12
        # ذخیره تخمین سطح، نرخ تغییر و عدم قطعیت مدل
        estimate[k]=x[0]
        rate[k]=x[1]
        std[k]=np.sqrt(P[0,0])
    # بازگرداندن تمامی خروجی‌های داخلی فیلتر
    return dict(estimate=estimate,std=std,gain=gain,innovation=innovation,
                prediction=predicted,rate=rate)

# اجرای فیلتر روی کل داده واقعی
result=kalman_filter(obs,days)
est=result['estimate']
std=result['std']
# بررسی تخمین همه روزها و عدم اصلاح کالمن در روزهای فاقد مشاهده
assert np.isfinite(est).all()
assert np.isnan(result['gain'][~valid]).all()
print('Finite daily estimates:',np.isfinite(est).sum())
print('Prediction-only dates:',(~valid).sum())
print(f'Estimated NDVI range: {est.min():.6f} to {est.max():.6f}')

# %%
# ترسیم تمام مشاهدات واقعی و تخمین فیلتر در طول سال
fig,ax=plt.subplots(figsize=(11,4.7),layout='constrained')
ax.scatter(raw.date,raw.NDVI,s=10,color='#8b959f',alpha=.38,label='Original scene means')
ax.scatter(calendar[valid],obs[valid],s=15,color='#2878b5',alpha=.8,label='Daily observed median')
ax.plot(calendar,est,color='#e67e22',lw=1.8,label='Kalman estimate')
ax.fill_between(calendar,est-1.96*std,est+1.96*std,
                color='#f3a55d',alpha=.20,label='Model 95% interval')
ax.scatter(calendar[missing_acq],est[missing_acq],marker='x',s=30,color='#8b3769',
           label='Acquisition dates with no valid NDVI',zorder=4)
ax.set(title='Real Sentinel-2 NDVI time series and Kalman estimate',
       xlabel='Date (2025)',ylabel='NDVI')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax.grid(alpha=.22)
ax.legend(loc='best',fontsize=8,ncol=2)
save_show(fig,'ndvi_kalman.png')
# مقدار کاهش نوسان: میانگین قدرمطلق اختلاف در تاریخ‌های معتبر متوالی
raw_change=np.mean(np.abs(np.diff(obs[valid])))
est_change=np.mean(np.abs(np.diff(est[valid])))
print(f'Mean absolute change, observed: {raw_change:.6f}')
print(f'Mean absolute change, filtered: {est_change:.6f}')
print('Reduced variation is a smoothness measure, not ground-truth accuracy.')

# %%
# انتخاب منظم و بازتولیدپذیر تاریخ‌های آزمون از مشاهدات معتبر
valid_idx=np.flatnonzero(valid)
hold_idx=valid_idx[5::5]
hold=np.zeros(len(obs),dtype=bool)
hold[hold_idx]=True
# نسخه آزمون که مشاهدات پنهان در آن حذف شده‌اند
obs_test=obs.copy()
obs_test[hold]=np.nan
# اجرای مستقل کالمن؛ پارامترها هیچ تغییری نسبت به اجرای اصلی ندارند.
val_result=kalman_filter(obs_test,days)
val_est=val_result['estimate']
# مبنا: آخرین اندازه‌گیری در دسترس؛ بدون استفاده از مشاهدات آینده
persistence=pd.Series(obs_test,index=calendar).ffill().to_numpy()
# اطمینان از اینکه داده‌های آزمون واقعاً از ورودی حذف شده‌اند.
assert np.isnan(obs_test[hold]).all()
assert np.isfinite(val_est[hold]).all()
# تابع محاسبه دو معیار خطا
def metrics(pred,ref):
    err=pred-ref
    return float(np.sqrt(np.mean(err**2))),float(np.mean(np.abs(err)))

k_rmse,k_mae=metrics(val_est[hold],obs[hold])
p_rmse,p_mae=metrics(persistence[hold],obs[hold])
# ثبت جدول ارزیابی
validation=pd.DataFrame({
    'method':['Kalman','Persistence'],
    'RMSE':[k_rmse,p_rmse],
    'MAE':[k_mae,p_mae],
    'test_count':[hold.sum(),hold.sum()]
})
print('Number of held-out observed dates:',hold.sum())
print(validation.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
# مقایسه صریح و بی‌طرفانه با روش مبنا
print('Lower holdout RMSE:',validation.loc[validation.RMSE.idxmin(),'method'])
validation.to_csv(out/'validation_metrics.csv',index=False)

# %%
# نمایش مقادیر واقعی پنهان‌شده در برابر دو پیش‌بینی
fig,ax=plt.subplots(figsize=(10.5,4.3),layout='constrained')
ax.plot(calendar[hold],obs[hold],'o-',color='#2878b5',lw=1.2,
        label='Held-out real observations')
ax.plot(calendar[hold],val_est[hold],'s--',color='#e67e22',lw=1.1,
        label=f'Kalman (RMSE={k_rmse:.4f})')
ax.plot(calendar[hold],persistence[hold],'^:',color='#3b8c62',lw=1.2,
        label=f'Persistence (RMSE={p_rmse:.4f})')
ax.set(title='Causal validation on held-out real NDVI observations',
       xlabel='Date (2025)',ylabel='NDVI')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax.grid(alpha=.22)
ax.legend(fontsize=9)
save_show(fig,'validation.png')

# %%
# نمودار تشخیصی در سه پنل با محور زمانی مشترک
fig,axes=plt.subplots(3,1,figsize=(10.5,6.1),sharex=True,layout='constrained')
for ax,key,label,color in zip(
    axes,['innovation','gain','std'],
    ['NDVI innovation','NDVI gain','NDVI uncertainty (std)'],
    ['#2878b5','#3b8c62','#8b3769']):
    ar=result[key]
    # نوآوری و بهره به‌صورت نقطه در تاریخ‌های اصلاح؛ عدم قطعیت روزانه پیوسته
    if key=='std':
        ax.plot(calendar,ar,color=color,lw=1.3)
    else:
        ax.scatter(calendar[np.isfinite(ar)],ar[np.isfinite(ar)],color=color,s=12)
    ax.set_ylabel(label,fontsize=9)
    for date in calendar[missing_acq]:
        ax.axvline(date,color='gray',alpha=.16,lw=.7)
    ax.grid(alpha=.18)
axes[0].axhline(0,color='gray',lw=.8,ls='--')
axes[-1].set_xlabel('Date (2025)')
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
fig.suptitle('Kalman diagnostics | gray lines: acquisitions without valid NDVI')
save_show(fig,'diagnostics.png')

# %%
# اضافه کردن تمام خروجی‌های فیلتر اصلی به جدول روزانه
for key,values in result.items():
    daily[key]=values
# ثبت ستون‌های ارزیابی جدا از داده اصلی؛ مقادیر پنهان و پیش‌بینی‌ها
daily['held_out_for_validation']=hold
daily['validation_prediction']=val_est
daily['persistence_prediction']=persistence
# ذخیره جدول کامل ۳۶۵ روز، شامل مشاهدات خالی و تخمین‌های کالمن
daily.to_csv(out/'series.csv',index=True)
# فایل جداگانه فقط برای تاریخ‌های آزمون
daily.loc[hold,['observation','validation_prediction','persistence_prediction']].to_csv(
    out/'held_out_predictions.csv',index=True)
# ذخیره خلاصه اعداد قابل استفاده در گزارش
summary={
 'original_rows':len(raw),'valid_scene_rows':int(raw.NDVI.notna().sum()),
 'missing_scene_rows':int(raw.NDVI.isna().sum()),'acquisition_dates':len(daily_acq),
 'valid_daily_observations':int(valid.sum()),'missing_acquisition_dates':int(missing_acq.sum()),
 'no_record_dates':int(no_record.sum()),'prediction_only_dates':int((~valid).sum()),
 'calendar_days':len(daily),'held_out_count':int(hold.sum()),
 'observed_min':float(np.nanmin(obs)),'observed_max':float(np.nanmax(obs)),
 'mean_abs_change_observed':float(raw_change),'mean_abs_change_filtered':float(est_change),
 'kalman_rmse':k_rmse,'kalman_mae':k_mae,'persistence_rmse':p_rmse,'persistence_mae':p_mae,
 'raster_rows':height,'raster_cols':width,'raster_min':float(masked.min()),
 'raster_max':float(masked.max()),'raster_mean':float(masked.mean()),
 'lon_min':float(left),'lon_max':float(right),'lat_min':float(bottom),'lat_max':float(top),
 'q':q,'sigma_measurement':sigma_z}
pd.Series(summary,name='value').rename_axis('metric').to_csv(out/'summary.csv')
print('Saved daily series, held-out predictions, validation table and summary.')
