#!/usr/bin/env python3
"""Hypothesis-conditioned input candidates, not identification of QPI provenance.

Reads the existing already-oriented crop. Writes PNG images, JSON, and CSV only.
No TIFF output, smoothing of the source, grid removal, or model inference.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'qpi-hypothesis-mpl'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir())/'qpi-hypothesis-cache'))
import numpy as np
from scipy import fft
from PIL import Image, ImageDraw
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def limits(a):
    return [float(v) for v in np.percentile(a, [1, 99])]


def image8(a, bounds):
    lo, hi = bounds
    return Image.fromarray(np.uint8(np.rint(np.clip(
        (np.asarray(a, dtype=np.float32)-lo)/max(hi-lo, 1e-12), 0, 1)*255)))


def panel(images, labels, path, side):
    canvas = Image.new('RGB', (side*len(images), side+48), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(zip(images, labels)):
        im = im.copy()
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        canvas.paste(im, (i*side, 48))
        draw.text((i*side+6, 8), label, fill='black')
    canvas.save(path)


def scaled_phase(a, span):
    lo, hi = limits(a)
    if hi <= lo:
        raise ValueError('No nonzero p1-p99 phase scaling interval')
    return ((a.astype(np.float32)-np.median(a))*np.float32(span/(hi-lo)))


def render(phase, amplitude):
    """Same ideal DC-reference model as the earlier experiment, chunked."""
    total = 0j
    for y in range(0, len(phase), 128):
        total += np.exp(1j*phase[y:y+128].astype(np.float64)).sum()
    direct = total/phase.size
    result = []
    for shift in [np.pi/2, -np.pi/2]:
        out = np.empty(phase.shape, np.float32)
        reference = (amplitude*np.exp(1j*shift)-1)*direct
        for y in range(0, len(phase), 128):
            out[y:y+128] = np.abs(np.exp(1j*phase[y:y+128].astype(np.float64))+reference)**2
        result.append(out)
    return result, dict(direct_field_real_imag=[float(direct.real),float(direct.imag)])


def integrate_direction(g, direction, regularization):
    """Periodic regularized least squares: D phi approximately equals g.

    Frequencies unobserved by the one directional derivative are set to zero.
    Regularization is in cycles/pixel; output is not calibrated phase.
    """
    h, w = g.shape
    freq = fft.fftfreq(w if direction == 'x' else h).astype(np.float32)
    k = np.float32(2*np.pi)*freq
    transfer = (-1j*k)/(k*k+np.float32((2*np.pi*regularization)**2))
    transfer = transfer[None,:] if direction == 'x' else transfer[:,None]
    spectrum = fft.fft2(g.astype(np.float32)-np.float32(np.mean(g)), workers=1)
    spectrum *= transfer
    return fft.ifft2(spectrum, workers=1).real.astype(np.float32)


def sideband(a, min_radius, bandwidth, manual, out):
    """Exploratory off-axis demodulation; never certifies carrier identity."""
    h, w = a.shape
    f = fft.fft2(a.astype(np.float32)-np.float32(np.mean(a)), workers=1)
    power = np.abs(f)
    small = Image.fromarray(np.log1p(fft.fftshift(power)))
    small.thumbnail((1100,1100), Image.Resampling.LANCZOS)
    small_a = np.asarray(small)
    image8(small_a, limits(small_a)).save(out/'fourier_log_magnitude.png')
    fx = fft.fftfreq(w).astype(np.float32)
    fy = fft.fftfreq(h).astype(np.float32)
    if manual is None:
        # One Fourier half-plane avoids selecting both conjugate sidebands.
        best_value, best_y, best_x = -1., 0, 0
        for y in range(0,h,128):
            r2 = fy[y:y+128,None]**2+fx[None,:]**2
            eligible = (r2 >= min_radius**2) & (r2 < .45**2) & (fx[None,:] > 0)
            score = np.where(eligible,power[y:y+128],-1)
            iy, ix = np.unravel_index(np.argmax(score),score.shape)
            if float(score[iy,ix]) > best_value:
                best_value,best_y,best_x = float(score[iy,ix]),y+iy,ix
        cx,cy = float(fx[best_x]),float(fy[best_y])
        selection = 'Strongest Fourier bin in positive-x half-plane outside DC exclusion'
    else:
        cx,cy = manual
        best_x,best_y = int(round(cx*w))%w,int(round(cy*h))%h
        selection = 'Explicit exploratory carrier in cycles/pixel'
    radius = float(np.hypot(cx,cy))
    if radius <= bandwidth or radius+bandwidth >= .5:
        raise ValueError('Carrier/passband overlaps DC or Nyquist; choose a smaller bandwidth')
    # Tapered circular sideband; fixed radius is an explicit assumption.
    peak_ratio = float(power[best_y,best_x]/max(float(np.median(power)),1e-12))
    del power
    for y in range(0,h,128):
        dx = (fx[None,:]-cx+.5)%1-.5
        dy = (fy[y:y+128,None]-cy+.5)%1-.5
        rr = np.hypot(dx,dy)/bandwidth
        taper = np.where(rr<1,.5*(1+np.cos(np.pi*np.minimum(rr,1))),0)
        f[y:y+128] *= taper
    f = np.roll(f,(-best_y,-best_x),axis=(0,1))
    field = fft.ifft2(f, workers=1)
    phase = np.angle(field).astype(np.float32)
    # No arbitrary phase unwrapping: exp(i*phase) is used by rendering.
    phase -= np.float32(np.angle(np.mean(np.exp(1j*phase))))
    return phase,dict(carrier_cycles_per_pixel=[cx,cy],bandwidth_cycles_per_pixel=bandwidth,
                      selection=selection,peak_to_global_median_magnitude=peak_ratio,
                      carrier_verified=False,
                      caveat='Tissue texture or processing artifacts can be selected as a false carrier. '
                      'This is an off-axis candidate, not raw-data identification or an inline/phase-shifting reconstruction.')


def diagnostics(qpi, outputs, names, out, detail_size, report):
    arrays = [qpi]+outputs
    bounds = [limits(a) for a in arrays]
    common = [min(b[0] for b in bounds[1:]),max(b[1] for b in bounds[1:])]
    imgs = [image8(a,b) for a,b in zip(arrays,bounds)]
    # Lossless RGB PNGs are the actual inputs; all three channels are identical.
    inputs = out/'spaghetti_inputs'
    inputs.mkdir()
    for name,im in zip(names,imgs[1:]):
        im.convert('RGB').save(inputs/f'{name}.png')
    labels = ['QPI: p1-p99']+[f'{n}: own p1-p99' for n in names]
    panel(imgs,labels,out/'overview_stretched.png',800)
    common_imgs = [imgs[0]]+[image8(a,common) for a in outputs]
    panel(common_imgs,['QPI: p1-p99']+[f'{n}: shared scale' for n in names],
          out/'overview_common_scale.png',800)
    h,w = qpi.shape
    n = min(detail_size,h,w)
    marked = imgs[0].convert('RGB')
    draw = ImageDraw.Draw(marked)
    regions=[]
    fig,axes=plt.subplots(5,2,figsize=(13,15))
    for i,(fx,fy) in enumerate([(.5,.5),(.25,.25),(.75,.25),(.25,.75),(.75,.75)]):
        x=max(0,min(w-n,round(fx*w-n/2)))
        y=max(0,min(h-n,round(fy*h-n/2)))
        box=(x,y,x+n,y+n)
        draw.rectangle(box,outline='red',width=max(2,w//1500))
        draw.text((x+8,y+8),f'R{i+1}',fill='red',stroke_width=1)
        regions.append(dict(name=f'R{i+1}',box_xyxy=list(box),profile_y=y+n//2))
        crops=[a[y:y+n,x:x+n] for a in arrays]
        panel([image8(a,b) for a,b in zip(crops,bounds)],labels,out/f'R{i+1}_stretched.png',n)
        panel([image8(crops[0],bounds[0])]+[image8(a,common) for a in crops[1:]],
              ['QPI']+[f'{name}: shared scale' for name in names],out/f'R{i+1}_common_scale.png',n)
        profiles=[np.asarray(a[n//2],dtype=float) for a in crops]
        xs=np.arange(x,x+n)
        np.savetxt(out/f'R{i+1}_profiles.csv',np.column_stack([xs]+profiles),delimiter=',',
                   header=','.join(['crop_x','QPI_stored_units']+names),comments='')
        axes[i,0].plot(xs,profiles[0],linewidth=.7)
        axes[i,0].set_ylabel(f'R{i+1}: stored QPI')
        for name,profile in zip(names,profiles[1:]):
            axes[i,1].plot(xs,profile,label=name,linewidth=.7)
        axes[i,1].legend()
        axes[i,1].set_ylabel('Candidate intensity (before display stretch)')
    for ax in axes.flat: ax.set_xlabel('x in original crop (pixels)')
    fig.suptitle(report['hypothesis']+'; horizontal spatial samples, not annotated boundaries')
    fig.tight_layout()
    fig.savefig(out/'profiles.png',dpi=130)
    plt.close(fig)
    marked.thumbnail((1600,1600))
    marked.save(out/'region_locations.png')
    report.update(regions=regions,display_windows=dict(zip(['QPI']+names,bounds)),
                  common_candidate_display_window=common,
                  spaghetti_inputs='RGB uint8 PNG, each candidate uses its whole-crop p1-p99; no per-tile normalization',
                  shape=list(qpi.shape),source_dtype=str(qpi.dtype))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--crop-file',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--hypothesis',choices=['phase','opd','wrapped','gradient-x','gradient-y','hologram','intensity','processed'],required=True)
    p.add_argument('--phase-span',type=float,default=.25,help='Assumed p1-p99 phase span, radians')
    p.add_argument('--opd-span-nm',type=float,default=100.,help='Assumed p1-p99 OPD span, nm')
    p.add_argument('--wavelength-nm',type=float,default=550.)
    p.add_argument('--wrap-code-period',type=float,default=65536.,help='Stored-value interval assumed to encode 2*pi')
    p.add_argument('--wrap-code-zero',type=float,default=0.)
    p.add_argument('--reference-amplitude',type=float,default=.3)
    p.add_argument('--regularization',type=float,default=.002,help='Directional integration regularization, cycles/pixel')
    p.add_argument('--carrier',type=float,nargs=2,metavar=('FX','FY'))
    p.add_argument('--carrier-min-radius',type=float,default=.03)
    p.add_argument('--sideband-radius',type=float,default=.015)
    p.add_argument('--asinh-scale',type=float,default=.1,help='Processed-image compression scale in p1-p99 units')
    p.add_argument('--detail-size',type=int,default=768)
    args=p.parse_args()
    for name in ['phase_span','opd_span_nm','wavelength_nm','wrap_code_period','regularization',
                 'carrier_min_radius','sideband_radius','asinh_scale']:
        if not np.isfinite(getattr(args,name)) or getattr(args,name)<=0: p.error(f'{name} must be finite and positive')
    if not np.isfinite(args.reference_amplitude) or not 0<=args.reference_amplitude<=1:
        p.error('reference amplitude must be between 0 and 1')
    if not np.isfinite(args.wrap_code_zero) or args.detail_size<16: p.error('Invalid wrap zero or detail size')
    if args.carrier is not None and (not np.isfinite(args.carrier).all() or max(abs(v) for v in args.carrier)>=.5):
        p.error('Carrier frequencies must be finite and within (-0.5,0.5)')
    if args.output_dir.exists(): p.error('Choose a new output directory')
    qpi=tifffile.imread(args.crop_file)
    if qpi.ndim!=2 or min(qpi.shape)<16 or not np.isfinite(qpi).all(): p.error('Expected finite 2D grayscale crop')
    lo,hi=limits(qpi)
    if hi<=lo: p.error('No usable intensity range')
    out=args.output_dir
    out.mkdir(parents=True)
    report=dict(hypothesis=args.hypothesis,source=str(args.crop_file.resolve()),
                parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                input_percentiles_1_99=[lo,hi],
                hypothesis_identified=False,
                limitations=['Parameters are assumed, not acquisition calibration.',
                             'Appearance cannot identify source provenance or prove better virtual H&E.',
                             'No source smoothing, grid removal, tissue segmentation, or registration.',
                             'PC renderer is pure-phase with image-wide DC shift; no finite aperture or absorption.',
                             'ROI labels denote fixed spatial samples, not anatomical classification.'])
    h=args.hypothesis
    phase=None
    if h=='phase':
        phase=scaled_phase(qpi,args.phase_span)
        report['interpretation']='Unknown linear phase encoding; chosen p1-p99 span in radians'
    elif h=='opd':
        span=2*np.pi*args.opd_span_nm/args.wavelength_nm
        phase=scaled_phase(qpi,span)
        report.update(effective_phase_span_radians=span,
                      interpretation='Unknown OPD encoding; assumed percentile OPD span and wavelength. '
                      'Exactly equivalent to the phase hypothesis with the same effective phase span.')
    elif h=='wrapped':
        phase=(qpi.astype(np.float32)-args.wrap_code_zero)*np.float32(2*np.pi/args.wrap_code_period)
        phase-=np.float32(np.angle(np.mean(np.exp(1j*phase))))
        report['interpretation']='Assumed linear modulo-2pi encoding; complex field needs no unwrapping. '
        report['interpretation']+='Default code period 65536 is an encoding hypothesis, not inferred from uint16 storage.'
    elif h.startswith('gradient-'):
        recovered=integrate_direction(qpi,h[-1],args.regularization)
        phase=scaled_phase(recovered,args.phase_span)
        image8(recovered,limits(recovered)).save(out/'integrated_relative_phase_display.png')
        report['interpretation']='Directional-gradient proxy: subtract global mean, regularized periodic integration, '
        report['interpretation']+='then assume phase span. Frequencies with zero derivative in this direction are unrecoverable and set to zero. '
        report['interpretation']+='If the source is DPC intensity rather than an actual derivative, this is not a calibrated DPC inversion.'
    elif h=='hologram':
        phase,extra=sideband(qpi,args.carrier_min_radius,args.sideband_radius,args.carrier,out)
        report.update(extra)
        report['interpretation']='Exploratory off-axis sideband candidate only; automatic selection is not carrier verification. '
        report['interpretation']+='One unknown intensity image does not provide a general inline or phase-shifting reconstruction.'
        image8(phase,[-np.pi,np.pi]).save(out/'candidate_wrapped_phase_display.png')
    elif h=='intensity':
        a=(qpi.astype(np.float32)-lo)/(hi-lo)
        outputs=[a,1-a]
        names=['linear','inverted']
        report['interpretation']='Already-contrast hypothesis: linear display and inversion, not another optical phase conversion'
    else:
        a=(qpi.astype(np.float32)-np.median(qpi))/(hi-lo)
        a=np.arcsinh(a/args.asinh_scale).astype(np.float32)
        outputs=[a,-a]
        names=['asinh','asinh_inverted']
        report['interpretation']='Unknown processing: reversible signed asinh tone mapping before display clipping; '
        report['interpretation']+='no claim to restore removed frequencies, clipped values, or original physical phase.'
    if phase is not None:
        outputs,extra=render(phase,args.reference_amplitude)
        names=['plus90','minus90']
        report.update(extra,phase_percentiles_1_99=limits(phase))
    if any(not np.isfinite(a).all() for a in outputs): raise ValueError('Nonfinite candidate output')
    diagnostics(qpi,outputs,names,out,args.detail_size,report)
    (out/'parameters.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'README.txt').write_text(report['interpretation']+'\n\n'
        'Start with overview_common_scale.png and overview_stretched.png. '
        'R1-R5 show identical windows in the original crop. '
        'spaghetti_inputs/ contains the full-resolution RGB PNG inputs. '
        'This run tests a conditional representation, not the truth of its hypothesis.\n')
    print(f'{h}: saved PNG comparisons and inputs to {out}',flush=True)


if __name__=='__main__': main()
