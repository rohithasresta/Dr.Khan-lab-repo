import glob, os, warnings, numpy as np, scipy.ndimage as ndi
warnings.filterwarnings('ignore')
from skimage import io, filters, morphology, measure, segmentation, feature
R='/mnt/user-data/uploads/53BP1/Tissue/IHC 3-4-25/'
def od(im): return -np.log((im.astype(float)+1)/256)
def segment(im):
    dens=ndi.gaussian_filter(od(im).sum(2),1.0)
    thr=filters.threshold_otsu(dens[dens>0.15])
    m0=dens>thr
    m0=morphology.remove_small_objects(morphology.binary_opening(m0,morphology.disk(1)),20)
    d0=ndi.distance_transform_edt(m0)
    # first-pass nucleus size sets the local window (handles 10x vs 40x fields)
    rad=max(3.0,np.percentile(d0[m0],90)) if m0.any() else 4.0
    win=int(2*rad*4)|1
    loc=filters.threshold_local(dens,win,method='gaussian',offset=-0.05)
    mask=(dens>thr)&(dens>loc)
    mask=morphology.remove_small_objects(morphology.binary_opening(mask,morphology.disk(1)),20)
    mask=morphology.remove_small_holes(mask,30)
    dist=ndi.gaussian_filter(ndi.distance_transform_edt(mask),1.0)
    r=np.percentile(dist[mask],75) if mask.any() else 3
    pk=feature.peak_local_max(dist,min_distance=max(3,int(0.6*r)),labels=measure.label(mask),exclude_border=False)
    mk=np.zeros(mask.shape,int); mk[tuple(pk.T)]=np.arange(1,len(pk)+1)
    lab=segmentation.watershed(-dist,mk,mask=mask)
    return lab
def features(im,lab):
    rows=[]
    imf=im.astype(float)
    for p in measure.regionprops(lab):
        if p.area<20: continue
        cc=p.coords; rgb=imf[cc[:,0],cc[:,1]].mean(0)
        score=(rgb[0]-rgb[2])/(rgb.sum()+1e-6)       # >0 reddish (53BP1+), <0 bluish (counterstain only)
        dens=od(rgb[None,None,:]).sum()
        rows.append((p.label,p.area,score,dens))
    return np.array(rows)
if __name__=='__main__':
    for name in ['Control/002-1','FLASH/007-2']:
        im=io.imread(R+name+'.jpg'); lab=segment(im); f=features(im,lab)
        print(name,len(f),'area med',np.median(f[:,1]),'score pct',np.percentile(f[:,2],[10,50,90]).round(3))
        ov=segmentation.mark_boundaries(im,lab,color=(0,0.6,0),mode='inner')
        cr=(ov[300:700,1100:1700]*255).astype(np.uint8) if 'Control' in name else (ov[100:700,300:1200]*255).astype(np.uint8)
        io.imsave(name.replace('/','_')+'_v2.png',np.kron(cr,np.ones((2,2,1),dtype=np.uint8)) if 'Control' in name else cr)
