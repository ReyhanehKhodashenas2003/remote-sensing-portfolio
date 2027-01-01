from types import SimpleNamespace
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def input_path(*names):
    # First search beside the notebook, using the current working directory.
    for folder in (Path.cwd(),):
        for name in names:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Place one of these files beside the notebook: {names}")

args = SimpleNamespace(
    points=input_path("GCPsData.xlsx", "GCPsData.txt"),
    rpc=input_path("RPC.RPB"),
    output=Path("Assignment2_results"),
    utm_zone=None,           # None: infer candidate from RPC; otherwise 1..60
    hemisphere=None,         # None, "N" or "S"
    image_origin=(0, 0),     # Known crop origin as (column, row); zero = no shift
    check_ids=None,         # None or 25 distinct actual point IDs
    affine_ids=None,        # None or 6 distinct actual control IDs
    ridge_candidates=(0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
)
for path in (args.points, args.rpc):
    if not path.is_file():
        raise FileNotFoundError(f"Input missing: {path}. Set its path in this cell.")
args.output.mkdir(parents=True, exist_ok=True)
# ابزار نمایش خروجی‌ها؛ محاسبات مدل را تغییر نمی‌دهد.
from html import escape
from IPython.display import display, HTML

def show_table(title, headers, rows, note=None, highlight=()):
    """نمایش جدول خوانا با عنوان، واحدها و ردیف منتخب."""
    h = lambda value: escape(str(value))
    head = "".join(
        f'<th style="padding:9px 12px;color:#fff;background:#244660;text-align:right;white-space:normal">{h(v)}</th>'
        for v in headers
    )
    body = []
    for i, row in enumerate(rows):
        bg = "#dff3ea" if i in highlight else ("#f0f5f8" if i % 2 else "#ffffff")
        weight = "600" if i in highlight else "400"
        cells = "".join(
            f'<td style="padding:8px 12px;border-bottom:1px solid #dce5eb;'
            f'font-weight:{weight};text-align:right;overflow-wrap:anywhere"><bdi>{h(v)}</bdi></td>'
            for v in row
        )
        body.append(f'<tr style="background:{bg};color:#172b3a">{cells}</tr>')
    footer = (f'<p style="font-size:13px;color:#405969;line-height:1.75;margin:10px 0 0">{h(note)}</p>'
              if note else "")
    display(HTML(
        f'<div dir="rtl" style="background:#fff;color:#172b3a;border:1px solid #d7e3eb;'
        f'border-radius:8px;padding:12px;margin:12px 0;font-family:Tahoma,Arial,sans-serif;'
        f'font-size:13px;overflow-x:auto">'
        f'<div style="font-size:16px;font-weight:700;color:#244660;margin-bottom:10px">{h(title)}</div>'
        f'<table style="border-collapse:collapse;width:100%;font-size:13px">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>{footer}</div>'
    ))

def fmt(value, digits=3):
    return f"{float(value):,.{digits}f}"

def rmse_metrics(predicted, indices):
    """RMSE ستون، سطر و دوبعدی برای گروه دلخواه (پیکسل)."""
    mse = np.mean((predicted[indices] - image[indices])**2, axis=0)
    return np.sqrt([mse[0], mse[1], mse.sum()])

def show_accuracy(title, predicted, subsets):
    rows = [(label, len(indices), *[fmt(v) for v in rmse_metrics(predicted, indices)])
            for label, indices in subsets]
    show_table(title, ["گروه نقاط", "تعداد", "RMSE ستون (px)", "RMSE سطر (px)", "RMSE دوبعدی (px)"], rows,
               highlight=(len(rows)-1,))

plt.rcParams.update({
    "figure.facecolor":"white", "axes.facecolor":"white", "axes.edgecolor":"#9aaab6",
    "axes.labelcolor":"#263d4d", "axes.titlecolor":"#244660",
    "font.size":11, "axes.titlesize":13, "axes.titleweight":"bold",
    "axes.spines.top":False, "axes.spines.right":False,
    "xtick.color":"#405969", "ytick.color":"#405969",
    "legend.frameon":False, "savefig.facecolor":"white",
})
show_table("۱. تنظیمات و ورودی‌ها", ["مورد","وضعیت / مقدار"], [
    ("فایل نقاط", args.points.name),
    ("فایل ضرایب RPC", args.rpc.name),
    ("پوشه خروجی", str(args.output)),
    ("زون UTM", "تشخیص نامزد از RPB" if args.utm_zone is None else args.utm_zone),
    ("مبدأ اعمال‌شده (ستون، سطر)", str(args.image_origin)),
], note="هر دو فایل ورودی پیدا شدند و پوشه خروجی آماده است.")

# %%
def read_rpc(path):
    source = path.read_text()
    if not re.search(r'SpecId\s*=\s*"RPC00B"', source):
        raise ValueError("Expected RPC00B coefficient order")
    rpc = {}
    for axis in ("line", "samp", "lat", "long", "height"):
        for suffix in ("Offset", "Scale"):
            key = axis + suffix
            rpc[key] = float(re.search(rf"\b{key}\s*=\s*([^;]+)", source)[1])
    for axis in ("line", "samp"):
        for suffix in ("NumCoef", "DenCoef"):
            key = axis + suffix
            rpc[key] = np.array([float(v) for v in re.search(
                rf"\b{key}\s*=\s*\(([^)]+)\)", source
            )[1].replace(",", " ").split()])
            if rpc[key].size != 20:
                raise ValueError(f"{key} must contain 20 coefficients")
    if not all(np.isfinite(v).all() for v in rpc.values() if isinstance(v, np.ndarray)):
        raise ValueError("Invalid RPC coefficients")
    for axis in ("line", "samp", "lat", "long", "height"):
        if not np.isfinite(rpc[axis + "Offset"]) or not np.isfinite(rpc[axis + "Scale"]) or rpc[axis + "Scale"] <= 0:
            raise ValueError(f"Invalid RPC offset/scale: {axis}")
    return rpc


def inverse_utm(easting, northing, zone, hemisphere="N"):
    """Convert WGS84 UTM to longitude and latitude (degrees)."""
    if hemisphere == "S":
        northing = northing - 10000000
    a = 6378137.0
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    k = 0.9996
    mu = northing / (k * a * (1 - e2/4 - 3*e2**2/64 - 5*e2**3/256))
    e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))
    phi = (mu + (3*e1/2 - 27*e1**3/32)*np.sin(2*mu)
           + (21*e1**2/16 - 55*e1**4/32)*np.sin(4*mu)
           + 151*e1**3/96*np.sin(6*mu) + 1097*e1**4/512*np.sin(8*mu))
    t = np.tan(phi)**2
    c = ep2*np.cos(phi)**2
    n = a / np.sqrt(1 - e2*np.sin(phi)**2)
    r = a * (1 - e2) / (1 - e2*np.sin(phi)**2)**1.5
    d = (easting - 500000) / (n*k)
    lat = phi - n*np.tan(phi)/r * (
        d**2/2 - (5+3*t+10*c-4*c**2-9*ep2)*d**4/24
        + (61+90*t+298*c+45*t**2-252*ep2-3*c**2)*d**6/720)
    lon = (d - (1+2*t+c)*d**3/6
           + (5-2*c+28*t-3*c**2+8*ep2+24*t**2)*d**5/120) / np.cos(phi)
    return np.degrees(lon) + 6*zone - 183, np.degrees(lat)



def read_points(path):
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = workbook["GCPsData"] if "GCPsData" in workbook.sheetnames else workbook.active
            rows = [tuple(row) for row in sheet.values if any(v is not None for v in row)]
            expected = ("Point ID", "Image column (px)", "Image row (px)",
                        "Ground X", "Ground Y", "Height")
            if rows and tuple(str(v).strip() for v in rows[0]) == expected:
                rows = rows[1:]
            elif rows and any(isinstance(v, str) for v in rows[0]):
                raise ValueError(f"Unexpected Excel headers: {rows[0]}")
            return np.array(rows, dtype=float)
        finally:
            workbook.close()
    return np.loadtxt(path, ndmin=2)

raw = read_points(args.points)
if raw.shape[0] != 84 or raw.shape[1] not in (5, 6) or not np.isfinite(raw).all():
    raise ValueError("Expected 84 rows and 5 or 6 finite columns.")
if raw.shape[1] == 6:
    if np.any(raw[:, 0] != np.round(raw[:, 0])) or len(np.unique(raw[:, 0])) != 84:
        raise ValueError("Point IDs must be unique integers.")
    point_ids = raw[:, 0].astype(int)
    data = raw[:, 1:]
else:
    point_ids = np.arange(1, len(raw)+1)
    data = raw
image = data[:, :2]
rpc = read_rpc(args.rpc)
if np.any((data[:,2] < 100000) | (data[:,2] > 900000)) or np.any((data[:,3] < 0) | (data[:,3] > 10000000)):
    raise ValueError("X/Y do not appear to be UTM metres; confirm the input CRS.")
if args.utm_zone is not None and (not isinstance(args.utm_zone, int) or not 1 <= args.utm_zone <= 60):
    raise ValueError("UTM zone must be an integer between 1 and 60.")
if args.hemisphere not in (None, "N", "S"):
    raise ValueError("Hemisphere must be N or S.")
# Compare candidate UTM projections to the geographical normalization in the RPB.
def crs_candidate(zone, hemi):
    lon, lat = inverse_utm(data[:,2], data[:,3], zone, hemi)
    # Wrap longitude difference at the antimeridian.
    dl = (lon - rpc["longOffset"] + 180) % 360 - 180
    dlat = lat - rpc["latOffset"]
    normalized_xy = np.column_stack((dl/rpc["longScale"], dlat/rpc["latScale"]))
    score = np.median(np.linalg.norm(normalized_xy, axis=1))
    return float(score), zone, hemi, lon, lat

zones = range(1,61) if args.utm_zone is None else [args.utm_zone]
hemis = ("N","S") if args.hemisphere is None else (args.hemisphere,)
candidates = sorted((crs_candidate(z,h) for z in zones for h in hemis),
                    key=lambda item: item[0])
score, zone, hemi, longitude, latitude = candidates[0]
if args.utm_zone is None or args.hemisphere is None:
    if score > 2 or (len(candidates)>1 and candidates[1][0]-score < 0.25):
        raise ValueError("Ambiguous/inconsistent CRS. Confirm UTM zone and hemisphere manually.")
# Express longitude near the RPC offset before calculating normalized terms.
longitude = rpc["longOffset"] + (longitude-rpc["longOffset"]+180)%360-180
ground = np.column_stack((longitude, latitude, data[:,4]))
offsets = np.array([rpc[k+"Offset"] for k in ("long","lat","height")])
scales = np.array([rpc[k+"Scale"] for k in ("long","lat","height")])
normalized_ground = (ground-offsets)/scales

show_table("۲. مشخصات داده‌های واقعی", ["مشخصه","مقدار"], [
    ("تعداد نقاط",len(data)), ("تعداد ستون‌های ورودی",raw.shape[1]),
    ("بازه شناسه‌ها", f"{point_ids.min()} – {point_ids.max()}"),
    ("زون و نیمکره منتخب",f"{zone}{hemi}"),
    ("وضعیت سازگاری نرمال‌سازی","خارج از محدوده اسمی" if np.any(np.abs(normalized_ground)>1.05) else "در محدوده اسمی"),
], note="زونِ سازگار یک نتیجه تشخیصی است؛ دیتوم و سیستم ارتفاعی باید با متادیتا تأیید شوند.")
show_table("مقایسه گزینه‌های UTM", ["زون","نیمکره","فاصله نرمال‌شده (کمتر بهتر)"],
           [(z,h,fmt(d,6)) for d,z,h,*_ in candidates[:3]], highlight=(0,))
show_table("محدوده مختصات زمینی", ["پارامتر","کمینه","بیشینه","کمینه نرمال‌شده","بیشینه نرمال‌شده"],
    [(label,fmt(ground[:,j].min(),digits),fmt(ground[:,j].max(),digits),
      fmt(normalized_ground[:,j].min(),6),fmt(normalized_ground[:,j].max(),6))
     for j,(label,digits) in enumerate([("طول جغرافیایی (deg)",6),("عرض جغرافیایی (deg)",6),("ارتفاع (m)",3)])])

# %%
def spread(points, count):
    """Select points by maximizing distance from the nearest selected point."""
    points = (points - points.min(0)) / np.where(np.ptp(points, axis=0)>0, np.ptp(points, axis=0), 1)
    first = np.argmax(np.linalg.norm(points - points.mean(0), axis=1))
    selected = []
    nearest = np.full(len(points), np.inf)
    current = first
    for _ in range(count):
        selected.append(current)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[current], axis=1))
        nearest[selected] = -1
        current = np.argmax(nearest)
    return np.array(selected)



def indices_from_ids(ids, count):
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f"Expected {count} distinct point IDs.")
    lookup = {int(pid): i for i,pid in enumerate(point_ids)}
    try:
        return np.array([lookup[pid] for pid in ids], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Unknown point ID: {exc}") from exc

check = np.sort(spread(image,25) if args.check_ids is None
                else indices_from_ids(args.check_ids,25))
control = np.setdiff1d(np.arange(len(data)),check)
selected = np.sort(control[spread(image[control],6)] if args.affine_ids is None
                   else indices_from_ids(args.affine_ids,6))
if not np.isin(selected,control).all():
    raise ValueError("Affine points must belong to control, not check.")

show_table("۳. تفکیک و شمارش نقاط", ["گروه","تعداد","شناسه‌ها"], [
    ("کنترل مدل زمین‌وابسته",len(control), "، ".join(map(str,point_ids[control]))),
    ("چک مستقل مشترک",len(check), "، ".join(map(str,point_ids[check]))),
    ("کنترل آفاین (زیرمجموعه کنترل)",len(selected), "، ".join(map(str,point_ids[selected]))),
], note=f"اشتراک کنترل و چک: {len(np.intersect1d(control,check))} نقطه؛ نقاط چک در هیچ برازش استفاده نشده‌اند.",highlight=(1,2))

# %%
def rpc_terms(values):
    x, y, z = values.T
    return np.column_stack((
        np.ones(len(x)), x, y, z, x*y, x*z, y*z, x*x, y*y, z*z,
        x*y*z, x**3, x*y*y, x*z*z, x*x*y, y**3, y*z*z,
        x*x*z, y*y*z, z**3,
    ))


def fit_dependent(ground, image, control, ridge):
    ground_center = ground[control].mean(0)
    ground_scale = np.ptp(ground[control], axis=0) / 2
    image_center = image[control].mean(0)
    image_scale = np.ptp(image[control], axis=0) / 2
    if np.any(ground_scale <= 0) or np.any(image_scale <= 0):
        raise ValueError("Degenerate control point normalization")
    terms = rpc_terms((ground - ground_center) / ground_scale)
    training = terms[control]
    normalized = (image[control] - image_center) / image_scale
    predictions, coefficients, diagnostics = [], [], []
    for target in normalized.T:
        design = np.column_stack((training, -target[:, None]*training[:, 1:]))
        _, _, rank, singular = np.linalg.lstsq(design, target, rcond=None)
        # Ridge penalty on nonconstant coefficients, using normalized coordinates.
        penalty = np.sqrt(ridge) * np.eye(39)[1:]
        augmented_design = np.vstack((design, penalty))
        augmented_target = np.concatenate((target, np.zeros(38)))
        solution = np.linalg.lstsq(augmented_design, augmented_target, rcond=None)[0]
        denominator = 1 + terms[:, 1:] @ solution[20:]
        if (ridge == 0 and rank < 39) or np.any(np.abs(denominator) < 1e-10):
            raise ValueError("Dependent RFM is rank deficient or has a near-zero denominator")
        predictions.append((terms @ solution[:20]) / denominator)
        coefficients.append(solution)
        diagnostics.append((rank, singular[0]/singular[-1] if singular[-1]>0 else np.inf, np.min(np.abs(denominator))))
    return (np.column_stack(predictions)*image_scale + image_center, coefficients,
            diagnostics, (ground_center, ground_scale, image_center, image_scale))



cv_scores = []
for ridge in args.ridge_candidates:
    errs = []
    for held_out in control:
        training = control[control != held_out]
        # Include only training points and the held-out control in this fold.
        fold = np.append(training, held_out)
        try:
            pred, _, _, _ = fit_dependent(ground[fold], image[fold],
                                         np.arange(len(training)), ridge)
            errs.append(np.sum((pred[-1]-image[held_out])**2))
        except (ValueError, np.linalg.LinAlgError):
            errs.append(np.inf)
    cv_scores.append(float(np.sqrt(np.mean(errs))))
if not np.isfinite(cv_scores).any():
    raise ValueError("No Ridge candidate passed validation.")
lambda_best = args.ridge_candidates[int(np.argmin(cv_scores))]
dependent, coefficients, diagnostics, normalization = fit_dependent(
    ground, image, control, lambda_best)

show_table("۴. انتخاب ضریب Ridge با اعتبارسنجی", ["λ","RMSE اعتبارسنجی (px)","نتیجه"],
    [(f"{value:g}",fmt(err,6),"منتخب" if value==lambda_best else "—")
     for value,err in zip(args.ridge_candidates,cv_scores)],
    highlight=(int(np.argmin(cv_scores)),),
    note="اعتبارسنجی فقط روی نقاط کنترل انجام شده است؛ مقدار منتخب کمترین خطای اعتبارسنجی را دارد.")
show_table("پایداری مدل زمین‌وابسته", ["محور","رتبه (از ۳۹)","عدد شرط","کمترین قدرمطلق مخرج"],
    [(label,int(r),fmt(cond,2),fmt(denom,6)) for label,(r,cond,denom) in zip(("ستون","سطر"),diagnostics)],
    note="عدد شرط مربوط به دستگاه اولیه است؛ ۳۹+۳۹ ضریب برآورد شده‌اند.")
show_accuracy("دقت مدل زمین‌وابسته",dependent,[("کنترل",control),("چک مستقل",check)])
# ضرایب مدل برای مشاهده مستقیم نتیجه برآورد ۷۸ مجهول
term_names=["1","L","P","H","LP","LH","PH","L²","P²","H²","LPH","L³","LP²","LH²","L²P","P³","PH²","L²H","P²H","H³"]
col_num,row_num=coefficients[0][:20],coefficients[1][:20]
col_den=np.r_[1,coefficients[0][20:]]
row_den=np.r_[1,coefficients[1][20:]]
show_table("ضرایب مدل زمین‌وابسته (۷۸ مجهول)",["جمله","صورت ستون","مخرج ستون","صورت سطر","مخرج سطر"],
    [(term,*(f"{v:.6e}" for v in (a,b,c,d))) for term,a,b,c,d in zip(term_names,col_num,col_den,row_num,row_den)],
    note="ضریب ثابت هر مخرج برابر ۱ است و جزو ۷۸ مجهول نیست.")

np.savetxt(args.output/"ridge_validation.csv",
           np.column_stack((args.ridge_candidates,cv_scores)),
           delimiter=",",header="lambda,control_loocv_rmse_2d_px",comments="")
fig, ax = plt.subplots(figsize=(8.5,4.6))
labels = [f"{v:g}" for v in args.ridge_candidates]
ax.plot(labels, [v if np.isfinite(v) else np.nan for v in cv_scores], "o-", color="#315d7a", linewidth=2)
best_idx=int(np.argmin(cv_scores))
ax.scatter([labels[best_idx]],[cv_scores[best_idx]],s=110,color="#16836e",edgecolor="white",zorder=4)
ax.annotate(f"Selected: {lambda_best:g}\n{cv_scores[best_idx]:.3f} px",
            (labels[best_idx],cv_scores[best_idx]),xytext=(0,22),textcoords="offset points",ha="center",color="#136b58")
ax.margins(y=.16)
ax.set(xlabel="Ridge lambda",ylabel="LOOCV RMSE (px)",title="Control-only Ridge validation")
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(args.output/"ridge_validation.png",dpi=180)
plt.show()
plt.close(fig)

# %%
def predict_vendor(ground, rpc):
    axes = ("long", "lat", "height")
    offsets = np.array([rpc[axis + "Offset"] for axis in axes])
    scales = np.array([rpc[axis + "Scale"] for axis in axes])
    terms = rpc_terms((ground - offsets) / scales)
    pixels = []
    for axis in ("samp", "line"):
        denominator = terms @ rpc[axis + "DenCoef"]
        if not np.isfinite(denominator).all() or np.any(np.abs(denominator)<1e-10):
            raise ValueError(f"Invalid RPC denominator: {axis}")
        normalized = (terms @ rpc[axis + "NumCoef"]) / denominator
        pixels.append(normalized*rpc[axis + "Scale"] + rpc[axis + "Offset"])
    return np.column_stack(pixels)



origin = np.asarray(args.image_origin,dtype=float)
if origin.shape != (2,) or not np.isfinite(origin).all():
    raise ValueError("image_origin must contain two finite values (column,row).")
vendor = predict_vendor(ground,rpc) - origin
if not np.isfinite(vendor).all():
    raise ValueError("RPC predictions contain nonfinite values.")
control_errors = (vendor-image)[control]
offset_estimate = np.median(control_errors,axis=0)
rmse_raw_control = np.sqrt(np.mean(np.sum(control_errors**2,axis=1)))
rmse_centered_control = np.sqrt(np.mean(np.sum((control_errors-offset_estimate)**2,axis=1)))

show_table("۵. بررسی انتقال احتمالی مبدأ تصویر", ["شاخص","ستون (px)","سطر (px)"], [
    ("مبدأ اعمال‌شده",fmt(origin[0]),fmt(origin[1])),
    ("میانه باقیمانده کنترل",fmt(offset_estimate[0]),fmt(offset_estimate[1])),
], note="انتقال برآوردی فقط برای تشخیص علت خطا است و در RPC اولیه اعمال نشده است.")
show_table("تحلیل خطای نقاط کنترل", ["شاخص","RMSE دوبعدی (px)"], [
    ("RPC اولیه",fmt(rmse_raw_control)),
    ("پس از حذف انتقال صرفاً تشخیصی",fmt(rmse_centered_control)),
], note=("الگو با اختلاف مبدأ سازگار است؛ علت قطعی نیازمند متادیتای برش است."
          if np.linalg.norm(offset_estimate)>10 and rmse_centered_control<0.1*rmse_raw_control
          else "برای تأیید مبدأ باید متادیتا بررسی شود."))
show_accuracy("دقت RPC زمین‌مستقل قبل از اصلاح",vendor,[("کنترل",control),("چک مستقل",check)])

# %%
def refine_affine(vendor, observed, selected):
    center = vendor[selected].mean(0)
    design = np.column_stack((np.ones(len(vendor)), vendor - center))
    coefficients, _, rank, _ = np.linalg.lstsq(
        design[selected], (observed - vendor)[selected], rcond=None
    )
    if rank != 3:
        raise ValueError("Affine control points have insufficient spatial spread")
    return vendor + design @ coefficients, center, coefficients


refined, affine_center, affine = refine_affine(vendor, image, selected)

show_table("۶. مرکز مختصات آفاین", ["ستون (px)","سطر (px)"], [(fmt(affine_center[0]),fmt(affine_center[1]))])
show_table("۶ ضریب اصلاح غیرمستقیم آفاین", ["جمله مدل","اصلاح ستون (dx)","اصلاح سطر (dy)"],
           [(label,f"{v[0]:.6e}",f"{v[1]:.6e}") for label,v in zip(("ثابت","ستون − مرکز","سطر − مرکز"),affine)],
           note="برازش فقط با ۶ نقطه کنترل انجام شده است.")
show_accuracy("دقت RPC زمین‌مستقل بعد از اصلاح",refined,[
    ("۶ نقطه برازش آفاین",selected),("۵۳ کنترل دیگر",np.setdiff1d(control,selected)),
    ("۲۵ نقطه چک مستقل مشترک",check)])

# %%
models = {"dependent": dependent, "rpc_before": vendor, "rpc_after": refined}
groups = {"control": control, "check": check, "affine_fit": selected,
          "control_not_in_affine_fit": np.setdiff1d(control, selected)}
args.output.mkdir(parents=True, exist_ok=True)
residual_columns = [point_ids, image, np.isin(np.arange(len(data)), check),
                    np.isin(np.arange(len(data)), selected)]
header = ["id,column,row,is_check,is_affine_fit"]
summary = ["model,group,n,rmse_column_px,rmse_row_px,rmse_2d_px"]
groups["affine_independent_all"] = np.setdiff1d(np.arange(len(data)), selected)
for name, predicted in models.items():
    error = predicted - image
    residual_columns.extend((predicted, error, np.linalg.norm(error, axis=1)))
    header.append(f"{name}_column,{name}_row,{name}_dx,{name}_dy,{name}_error")
    for group, indices in groups.items():
        if name == "dependent" and group == "affine_independent_all":
            continue
        mse = np.mean(error[indices]**2, axis=0)
        summary.append(f"{name},{group},{len(indices)},{np.sqrt(mse[0]):.6f},"
                       f"{np.sqrt(mse[1]):.6f},{np.sqrt(mse.sum()):.6f}")
np.savetxt(args.output / "point_errors.csv", np.column_stack(residual_columns),
           delimiter=",", header=",".join(header), comments="", fmt="%.9g")
(args.output / "rmse.csv").write_text("\n".join(summary) + "\n")
gc, gs, ic, ims = normalization
np.savez(args.output / "model_parameters.npz", column_coefficients=coefficients[0],
         row_coefficients=coefficients[1], ground_center=gc, ground_scale=gs,
         image_center=ic, image_scale=ims, affine_center=affine_center,
         affine_coefficients=affine, affine_control_ids=point_ids[selected],
         check_ids=point_ids[check], image_origin=args.image_origin,
         utm_zone=zone, hemisphere=hemi, ridge_lambda=lambda_best, control_ids=point_ids[control],
         diagnostic_offset=offset_estimate)
# Report-ready comparison: fixed independent check group.
def rmse_2d(predicted, indices):
    return float(np.sqrt(np.mean(np.sum((predicted[indices]-image[indices])**2,axis=1))))
check_rmse = {name:rmse_2d(predicted,check) for name,predicted in models.items()}
if check_rmse["rpc_before"] > 0:
    improvement = 100*(1-check_rmse["rpc_after"]/check_rmse["rpc_before"])
else:
    improvement = None
diagnostic_text = (
    f"UTM candidate: zone {zone}{hemi}; normalized distance={score:.6g}\n"
    f"Applied image origin: {origin.tolist()}\n"
    f"Diagnostic median control residual: {offset_estimate.tolist()} px\n"
    f"Raw control RMSE: {rmse_raw_control:.6f} px\n"
    f"Translation-only diagnostic RMSE: {rmse_centered_control:.6f} px\n"
    f"Selected Ridge lambda: {lambda_best:g}\n"
    + "\n".join(f"{name} check RMSE: {value:.6f} px" for name,value in check_rmse.items())
    + "\n"
)
(args.output/"diagnostics.txt").write_text(diagnostic_text,encoding="utf-8")
model_labels={"dependent":"زمین‌وابسته","rpc_before":"زمین‌مستقل اولیه","rpc_after":"زمین‌مستقل اصلاح‌شده"}
main_rows=[]
for name, indices in [("dependent",control),("rpc_before",control),("rpc_after",selected)]:
    for label, group in [("کنترل" if name!="rpc_after" else "برازش آفاین",indices),("چک مستقل",check)]:
        main_rows.append((model_labels[name],label,len(group),*[fmt(v) for v in rmse_metrics(models[name],group)]))
show_table("۷. جدول اصلی مقایسه سه مدل",["مدل","گروه","تعداد","RMSE ستون (px)","RMSE سطر (px)","RMSE دوبعدی (px)"],
           main_rows,highlight=(5,),note="۲۵ نقطه چک برای هر سه مدل دقیقاً یکسان‌اند؛ تعداد کنترل‌ها متفاوت است.")
show_table("مقایسه تکمیلی RPC روی ۷۸ نقطه خارج از برازش آفاین",["مدل","تعداد","RMSE ستون (px)","RMSE سطر (px)","RMSE دوبعدی (px)"],
           [(model_labels[k],78,*[fmt(v) for v in rmse_metrics(models[k],groups["affine_independent_all"])]) for k in ("rpc_before","rpc_after")],
           highlight=(1,))
show_table("نتیجه نهایی روی نقاط چک مشترک",["شاخص","مقدار"], [
    ("کاهش خطا پس از اصلاح آفاین",f"{improvement:.3f}%" if improvement is not None else "تعریف‌نشده"),
    ("RMSE نهایی آفاین (px)",fmt(check_rmse["rpc_after"],6)),
    ("RMSE زمین‌وابسته (px)",fmt(check_rmse["dependent"],6)),
],note="تمام جداول کامل دقت، خطاهای نقطه‌ای و ضرایب در پوشه خروجی ذخیره شده‌اند.")
# پیش‌نمایش خوانا از خطاهای نقطه‌ای (فایل CSV شامل هر ۸۴ نقطه است).
show_table("نمونه جدول خطای نقطه‌ای (۵ نقطه اول)",["شناسه","گروه","خطای زمین‌وابسته (px)","خطای RPC اولیه (px)","خطای RPC اصلاح‌شده (px)"],
    [(point_ids[i],"چک" if i in check else ("کنترل آفاین" if i in selected else "کنترل"),
      *[fmt(np.linalg.norm(models[k][i]-image[i])) for k in models]) for i in range(min(5,len(data)))],
    note="هر مقدار، اندازه دوبعدی خطا است. برای خطای سطر و ستون تک‌تک ۸۴ نقطه، فایل point_errors.csv را ببینید.")

# %%
figure, ax = plt.subplots(figsize=(8, 7))
for indices,label,marker,color,size in (
    (np.setdiff1d(control,selected),"Other control (53)","o","#64748b",27),
    (check,"Independent check (25)","x","#16836e",55),
    (selected,"Affine control (6)","D","#d39232",70)):
    ax.scatter(*image[indices].T,label=label,marker=marker,color=color,s=size,alpha=.9)
for index in selected:
    ax.annotate(str(point_ids[index]), image[index], xytext=(6, 6), textcoords="offset points",color="#83571b",fontsize=10)
ax.set(xlabel="Column (px)", ylabel="Row (px)", aspect="equal")
ax.invert_yaxis()
ax.set_title("Spatial distribution of ground control and check points",pad=16)
ax.grid(alpha=.18)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.11),ncol=2)
figure.tight_layout()
figure.savefig(args.output / "point_distribution.png", dpi=180, bbox_inches="tight")
plt.show()
plt.close(figure)
show_table("۸. محدوده و تعداد نقاط تصویر",["محور / گروه","کمینه / تعداد","بیشینه"],[
    ("ستون (px)",fmt(image[:,0].min(),2),fmt(image[:,0].max(),2)),
    ("سطر (px)",fmt(image[:,1].min(),2),fmt(image[:,1].max(),2)),
    ("کنترل غیرآفاین",len(control)-len(selected),"—"),("چک مستقل",len(check),"—"),("کنترل آفاین",len(selected),"—")
])

# %%
labels = ["Terrain-dependent","RPC before","RPC after"]
keys = list(models)
fit_values = [rmse_2d(dependent,control),rmse_2d(vendor,selected),rmse_2d(refined,selected)]
check_values = [check_rmse[k] for k in keys]
fig, axes = plt.subplots(1,2,figsize=(12,5))
for ax, idxs, logarithmic in [(axes[0],[0,1,2],True),(axes[1],[0,2],False)]:
    x=np.arange(len(idxs))
    for j,(values,label,color) in enumerate([(fit_values,"Control reference (59 / 6 / 6)","#64748b"),
                                             (check_values,"Check (25)","#16836e")]):
        actual = np.asarray([values[i] for i in idxs])
        shown = np.maximum(actual,1e-12) if logarithmic else actual
        bars=ax.bar(x+(j-.5)*.36,shown,.34,label=label,color=color)
        for bar,value in zip(bars,actual):
            ax.annotate(f"{value:,.0f}" if value>=1000 else f"{value:.3f}",(bar.get_x()+bar.get_width()/2,bar.get_height()),
                        xytext=(0,4),textcoords="offset points",ha="center",fontsize=9)
    ax.set_xticks(x,[labels[i] for i in idxs],rotation=12)
    if logarithmic:
        ax.set_yscale("log")
    ax.set_ylabel("2D RMSE (px)")
    ax.set_title("All three methods · log scale" if logarithmic else "Detailed comparison · linear scale",pad=14)
    ax.margins(y=.15)
    ax.grid(axis="y",alpha=.25)
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="lower center", ncol=2, fontsize=9)
fig.suptitle("Geometric correction accuracy",color="#244660",fontweight="bold",fontsize=16)
fig.tight_layout(rect=(0,.10,1,.93))
fig.savefig(args.output/"rmse_comparison.png",dpi=180,bbox_inches="tight")
plt.show()
plt.close(fig)
show_table("۹. مقایسه خوانای خطای نقاط چک",["روش","RMSE دوبعدی (px)"],[(model_labels[k],fmt(check_rmse[k],6)) for k in models],highlight=(2,),note="مقیاس لگاریتمی در نمودار چپ برای مشاهده هم‌زمان خطای بسیار بزرگ و خطاهای کوچک است.")

# %%
fig, axes = plt.subplots(2,3,figsize=(15,9),sharex=True,sharey=True)
image_span=max(float(np.ptp(image,axis=0).max()),1)
vector_rows=[]
for j,(name,predicted) in enumerate(models.items()):
    err=predicted-image
    reference=control if name=="dependent" else selected
    shown_indices=np.concatenate((reference,check))
    max_error=max(float(np.linalg.norm(err[shown_indices],axis=1).max()),1e-12)
    display_factor=.08*image_span/max_error
    vector_rows.append((model_labels[name],len(reference),len(check),fmt(max_error,6),f"{display_factor:.4g}"))
    for i,(indices,label,color) in enumerate([(reference,"Control","#64748b"),(check,"Check","#16836e")]):
        ax=axes[i,j]
        ax.scatter(*image[indices].T,s=13,color=color)
        ax.quiver(*image[indices].T,*(err[indices]*display_factor).T,
                  angles="xy",scale_units="xy",scale=1,color=color,width=.004)
        ax.set_title(f"{['Terrain-dependent','RPC before','RPC after'][j]} · {label} (n={len(indices)})\nArrow display factor: {display_factor:.3g}",fontsize=11,pad=10)
        ax.grid(alpha=.13)
        ax.set_aspect("equal")
        ax.set_xlabel("Column (px)")
        ax.set_ylabel("Row (px)")
pad=image_span*.18
axes[0,0].set_xlim(image[:,0].min()-pad,image[:,0].max()+pad)
axes[0,0].set_ylim(image[:,1].max()+pad,image[:,1].min()-pad)
fig.suptitle("Residual vectors by model and point group",fontsize=17,fontweight="bold",color="#244660")
fig.tight_layout(rect=(0,0,1,.95))
fig.savefig(args.output/"residual_vectors.png",dpi=180,bbox_inches="tight")
plt.show()
plt.close(fig)
show_table("۱۰. راهنمای مقیاس بردارهای خطا",["مدل","تعداد کنترل نمایشی","تعداد چک","بیشینه خطای واقعی (px)","ضریب نمایش پیکان"],vector_rows,note="برای خوانایی نقشه‌ها مقیاس پیکان هر مدل مستقل است؛ برای مقایسه کمی از RMSE و خطاهای واقعی استفاده کنید.")
