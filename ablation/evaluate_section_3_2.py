#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate Section 3.2 discontinuity preservation from LabelMe polygons.

Labels (case-insensitive):
  gap:<id>, discontinuity:<id>, broken_gap:<id> (fracture-only traces are excluded)
  intact:<id>, continuous:<id>, intact_surface:<id>

Each annotated JSON corresponds to one registered input image. The evaluator
projects each point cloud/mesh into that camera and reports:
  - false_bridging_ratio (support inside the annotated gap; lower is better)
  - bridged_instance_rate (an occupied component crosses the local gap; lower)
  - discontinuity_retention_rate (1 - bridged instance rate; higher)
  - intact_surface_support (support inside intact polygons; higher)

ROIs are averaged within each scene before statistical aggregation. Therefore,
the scene—not each pixel—is the independent experimental unit.
"""

from __future__ import annotations
import argparse, csv, json, math, os, re, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import cv2
from PIL import Image, ImageDraw
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / 'pipeline' / 'scripts'))
from ply_io import read_ply_mesh
try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

GAP = {'gap','discontinuity','broken_gap','break_gap'}
INTACT = {'intact','continuous','intact_surface'}

@dataclass
class Camera:
    model: str; width: int; height: int; params: np.ndarray
@dataclass
class Pose:
    name: str; camera: Camera; R: np.ndarray; t: np.ndarray
@dataclass
class Model:
    vertices: np.ndarray; faces: Optional[np.ndarray]; representation: str


def args_parser():
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--scenes', nargs='*', default=[])
    p.add_argument('--scene-file', type=Path)
    p.add_argument('--original-root', type=Path, default=Path('work/mesh'))
    p.add_argument('--ablation-root', type=Path, default=Path('work/ablation'))
    p.add_argument('--sfm-root', type=Path, default=Path('work/sfm'))
    p.add_argument('--images-relative', default='mvs/images')
    p.add_argument('--model-relative', default='mvs/sparse_txt')
    p.add_argument('--annotation-root', type=Path, default=None)
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--max-side', type=int, default=1400)
    p.add_argument('--point-radius', type=int, default=1)
    p.add_argument('--bridge-side-min-pixels', type=int, default=8)
    p.add_argument('--no-overlays', action='store_true')
    return p.parse_args()


def scenes_from_args(a):
    s=[str(v).strip() for v in a.scenes if str(v).strip()]
    if a.scene_file:
        for line in a.scene_file.read_text(encoding='utf-8').splitlines():
            line=line.strip()
            if line and not line.startswith('#'): s.append(line.split()[0])
    s=list(dict.fromkeys(s))
    if not s: raise ValueError('No scenes supplied.')
    return s


def qvec(q):
    w,x,y,z=map(float,q)
    return np.array([[1-2*y*y-2*z*z,2*x*y-2*z*w,2*x*z+2*y*w],
                     [2*x*y+2*z*w,1-2*x*x-2*z*z,2*y*z-2*x*w],
                     [2*x*z-2*y*w,2*y*z+2*x*w,1-2*x*x-2*y*y]],float)


def read_colmap(model_dir: Path):
    cams={}
    for line in (model_dir/'cameras.txt').read_text(encoding='utf-8').splitlines():
        line=line.strip()
        if not line or line.startswith('#'): continue
        p=line.split(); cams[int(p[0])]=Camera(p[1],int(p[2]),int(p[3]),np.array(list(map(float,p[4:])),float))
    poses={}
    with (model_dir/'images.txt').open('r',encoding='utf-8') as f:
        while True:
            line=f.readline()
            if not line: break
            line=line.strip()
            if not line or line.startswith('#'): continue
            p=line.split(); f.readline()
            pose=Pose(p[9],cams[int(p[8])],qvec(p[1:5]),np.array(list(map(float,p[5:8])),float))
            poses[p[9]]=pose; poses[Path(p[9]).name]=pose
    return poses


def read_model(path: Path, representation: str):
    vertices, _colors, faces = read_ply_mesh(path)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        faces = None
    return Model(vertices, faces, representation)


def project(vertices, pose):
    cam=vertices@pose.R.T+pose.t; z=cam[:,2]
    ok=np.isfinite(cam).all(1)&(z>1e-8); uv=np.full((len(vertices),2),np.nan)
    if not ok.any(): return uv,ok
    x=cam[ok,0]/z[ok]; y=cam[ok,1]/z[ok]; r2=x*x+y*y; p=pose.camera.params; m=pose.camera.model
    if m=='SIMPLE_PINHOLE': f,cx,cy=p; fx=fy=f; xd=x; yd=y
    elif m=='PINHOLE': fx,fy,cx,cy=p; xd=x; yd=y
    elif m=='SIMPLE_RADIAL': f,cx,cy,k1=p; fx=fy=f; rad=1+k1*r2; xd=x*rad; yd=y*rad
    elif m=='RADIAL': f,cx,cy,k1,k2=p; fx=fy=f; rad=1+k1*r2+k2*r2*r2; xd=x*rad; yd=y*rad
    elif m in ('OPENCV','FULL_OPENCV'):
        fx,fy,cx,cy,k1,k2,p1,p2=p[:8]; rad=1+k1*r2+k2*r2*r2
        if m=='FULL_OPENCV':
            k3,k4,k5,k6=p[8:12]; rad=(1+k1*r2+k2*r2*r2+k3*r2*r2*r2)/(1+k4*r2+k5*r2*r2+k6*r2*r2*r2)
        xd=x*rad+2*p1*x*y+p2*(r2+2*x*x); yd=y*rad+p1*(r2+2*y*y)+2*p2*x*y
    else: raise ValueError(f'Unsupported camera model {m}')
    uv[ok,0]=fx*xd+cx; uv[ok,1]=fy*yd+cy; return uv,ok


def raster(model, pose, source_size, render_size, point_radius):
    sw,sh=source_size; rw,rh=render_size; uv,ok=project(model.vertices,pose)
    uv[:,0]*=sw/pose.camera.width; uv[:,1]*=sh/pose.camera.height
    uv[:,0]*=rw/sw; uv[:,1]*=rh/sh
    mask=np.zeros((rh,rw),np.uint8)
    if model.representation=='points':
        good=ok&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<rw)&(uv[:,1]>=0)&(uv[:,1]<rh)
        pix=np.rint(uv[good]).astype(np.int32)
        pix = pix[(pix[:, 0] < rw) & (pix[:, 1] < rh)]
        if len(pix): mask[pix[:,1],pix[:,0]]=1
        if point_radius>0:
            k=2*point_radius+1; mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    else:
        if model.faces is None: raise ValueError('Mesh has no faces')
        f=model.faces[ok[model.faces].all(1)]; tris=uv[f]; tris=tris[np.isfinite(tris).all((1,2))]
        if len(tris):
            x=tris[:,:,0]; y=tris[:,:,1]; area=(x.max(1)-x.min(1))*(y.max(1)-y.min(1))
            keep=(x.max(1)>=0)&(x.min(1)<rw)&(y.max(1)>=0)&(y.min(1)<rh)&(area>0)&(area<0.20*rw*rh)
            tris=np.rint(tris[keep]).astype(np.int32)
            for start in range(0,len(tris),50000):
                cv2.fillPoly(mask,[t.reshape(-1,1,2) for t in tris[start:start+50000]],1)
    return mask.astype(bool)


def kind(label):
    p=label.strip().lower().split(':',1)[0]
    if p in GAP:return 'gap'
    if p in INTACT:return 'intact'
    return None


def region_mask(shape, source_size, render_size):
    sw,sh=source_size; rw,rh=render_size; pts=np.array(shape.get('points',[]),float)
    out=np.zeros((rh,rw),np.uint8)
    if len(pts)<2:return out.astype(bool)
    pts[:,0]*=rw/sw; pts[:,1]*=rh/sh; pts=np.rint(pts).astype(np.int32)
    if shape.get('shape_type')=='rectangle': cv2.rectangle(out,tuple(pts[0]),tuple(pts[1]),1,-1)
    else: cv2.fillPoly(out,[pts.reshape(-1,1,2)],1)
    return out.astype(bool)


def corridor_sides(gap):
    ys,xs=np.nonzero(gap); empty=np.zeros_like(gap,bool)
    if len(xs)<8:return empty,empty,empty
    c=np.column_stack([xs,ys]).astype(float); ctr=c.mean(0); d=c-ctr
    vals,vec=np.linalg.eigh(d.T@d/max(len(d)-1,1)); major=vec[:,np.argmax(vals)]; minor=np.array([-major[1],major[0]])
    yy,xx=np.mgrid[0:gap.shape[0],0:gap.shape[1]]; field=np.stack([xx-ctr[0],yy-ctr[1]],-1)
    a=field@major; b=field@minor; ga=d@major; gb=d@minor
    amin,amax=np.percentile(ga,[1,99]); bmin,bmax=np.percentile(gb,[1,99]); thickness=max(bmax-bmin,2); band=max(4.,.8*thickness)
    corridor=(a>=amin-2)&(a<=amax+2)&(b>=bmin-band)&(b<=bmax+band)
    s1=(a>=amin)&(a<=amax)&(b>bmax)&(b<=bmax+band)&~gap
    s2=(a>=amin)&(a<=amax)&(b<bmin)&(b>=bmin-band)&~gap
    return corridor,s1,s2


def bridge(occ,gap,min_side):
    cor,s1,s2=corridor_sides(gap); a=occ&s1; b=occ&s2
    if a.sum()<min_side or b.sum()<min_side:return None
    n,lab=cv2.connectedComponents((occ&cor).astype(np.uint8),8)
    la=set(np.unique(lab[a]))-{0}; lb=set(np.unique(lab[b]))-{0}; return bool(la&lb)


def write_csv(path,rows):
    if not rows:path.write_text('',encoding='utf-8');return
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys:keys.append(k)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def exact_sign(x,y):
    d=y-x;d=d[np.isfinite(d)&(d!=0)];n=len(d)
    if not n:return 0,0,float('nan')
    pos=int((d>0).sum());k=min(pos,n-pos);p=min(1.,2*sum(math.comb(n,i) for i in range(k+1))/2**n);return pos,n,p


def holm(ps):
    out=[float('nan')]*len(ps); valid=sorted([(i,p) for i,p in enumerate(ps) if np.isfinite(p)],key=lambda z:z[1]);run=0
    for rank,(i,p) in enumerate(valid):run=max(run,min(1.,(len(valid)-rank)*p));out[i]=run
    return out


def find_image(data,ann,images):
    candidates=[]
    if data.get('imagePath'):
        candidates += [ann.parent/data['imagePath'], images/data['imagePath'], images/Path(data['imagePath']).name]
    candidates += [images/(ann.stem+s) for s in ('.jpg','.JPG','.png','.PNG')]
    for p in candidates:
        if p.is_file():return p
    raise FileNotFoundError(f'No source image for {ann}')


def overlay(image_path,occ,shapes,source_size,render_size,out):
    im=Image.open(image_path).convert('RGB').resize(render_size);arr=np.asarray(im).copy();arr[occ]=(0.65*arr[occ]+0.35*np.array([0,255,255])).astype(np.uint8)
    im=Image.fromarray(arr);draw=ImageDraw.Draw(im);sx=render_size[0]/source_size[0];sy=render_size[1]/source_size[1]
    for s in shapes:
        k=kind(str(s.get('label','')));pts=[(x*sx,y*sy) for x,y in s.get('points',[])]
        if k and len(pts)>=2:draw.line(pts+[pts[0]],fill=(255,0,0) if k=='gap' else (0,255,0),width=3)
    out.parent.mkdir(parents=True,exist_ok=True);im.save(out)


def summarize_scenes(scene_rows, out):
    metrics=['false_bridging_ratio','bridged_instance_rate','discontinuity_retention_rate','intact_surface_support'];summary=[]
    for name in sorted({r['model'] for r in scene_rows}):
        rr=[r for r in scene_rows if r['model']==name]
        for met in metrics:
            x=np.array([r[met] for r in rr],float);x=x[np.isfinite(x)]
            if len(x):summary.append({'model':name,'metric':met,'n_scenes':len(x),'mean':x.mean(),'sd':x.std(ddof=1) if len(x)>1 else 0.,'median':np.median(x),'q1':np.percentile(x,25),'q3':np.percentile(x,75)})
    write_csv(out/'summary_by_model.csv',summary)
    pairs=[('RGB_no_crack_aware','Proposed_RGB'),('TSDF_single_view_permissive','Proposed_TSDF')];tests=[]
    for base,prop in pairs:
        bm={r['scene']:r for r in scene_rows if r['model']==base};pm={r['scene']:r for r in scene_rows if r['model']==prop}
        shared=sorted(set(bm)&set(pm))
        for met in metrics:
            x=np.array([bm[s][met] for s in shared],float);y=np.array([pm[s][met] for s in shared],float);v=np.isfinite(x)&np.isfinite(y);x=x[v];y=y[v];pos,n,p=exact_sign(x,y);wp=float('nan')
            if wilcoxon and len(x)>=5 and np.any(y!=x):
                try:wp=float(wilcoxon(y,x).pvalue)
                except Exception:pass
            tests.append({'baseline':base,'proposed':prop,'metric':met,'n_scenes':len(x),'baseline_mean':x.mean() if len(x) else float('nan'),'proposed_mean':y.mean() if len(y) else float('nan'),'difference_proposed_minus_baseline':(y-x).mean() if len(x) else float('nan'),'proposed_higher_nonzero_pairs':pos,'n_nonzero_pairs':n,'exact_sign_p':p,'wilcoxon_p':wp})
    hs=holm([r['exact_sign_p'] for r in tests]);hw=holm([r['wilcoxon_p'] for r in tests])
    for r,p,q in zip(tests,hs,hw):r['exact_sign_p_holm']=p;r['wilcoxon_p_holm']=q
    write_csv(out/'paired_comparisons.csv',tests)
    (out/'README_RESULTS.txt').write_text('Use scene_metrics.csv as the independent-unit table. summary_by_model.csv supplies the ablation descriptive statistics. paired_comparisons.csv supplies paired tests. Compare within RGB and within TSDF branches; do not compare raw point and mesh support as if representation were identical.\n',encoding='utf-8')


def main():
    a=args_parser(); scenes=scenes_from_args(a)
    ann_root=a.annotation_root or (a.ablation_root/'annotations')
    out=a.output_dir or (a.ablation_root/'evaluation')
    out.mkdir(parents=True,exist_ok=True)
    roi=[]; scene_rows=[]
    specs=[
      ('RGB_no_crack_aware','points',lambda s:a.ablation_root/'rgb_no_crack_aware'/s/'global_crack_surface_rgb'/'global_crack_surface_rgb_vertices.ply'),
      ('Proposed_RGB','points',lambda s:a.original_root/s/'global_crack_surface_rgb'/'global_crack_surface_rgb_vertices.ply'),
      ('TSDF_single_view_permissive','mesh',lambda s:a.ablation_root/'tsdf_single_view_permissive'/s/'tsdf_optimized_rgb'/'tsdf_optimized_rgb_mesh.ply'),
      ('Proposed_TSDF','mesh',lambda s:a.original_root/s/'tsdf_optimized_rgb'/'tsdf_optimized_rgb_mesh.ply')]
    for si,s in enumerate(scenes,1):
        print(f'[scene {si}/{len(scenes)}] {s}')
        images=a.sfm_root/s/a.images_relative; modeldir=a.sfm_root/s/a.model_relative; annotations=ann_root/s
        if not annotations.is_dir():print(f'  [skip] no annotations: {annotations}');continue
        poses=read_colmap(modeldir); models={}
        for name,rep,fn in specs:
            p=fn(s)
            if p.is_file():models[name]=read_model(p,rep)
            else:print(f'  [warn] missing {name}: {p}')
        values={n:{'gap':[],'bridge':[],'intact':[]} for n in models}
        for ann in sorted(annotations.glob('*.json')):
            data=json.loads(ann.read_text(encoding='utf-8')); image=find_image(data,ann,images); src=Image.open(image).size
            scale=min(1.,a.max_side/max(src)); render=(max(1,round(src[0]*scale)),max(1,round(src[1]*scale)))
            pose=poses.get(image.name) or poses.get(str(data.get('imagePath','')))
            if pose is None:print(f'  [warn] unregistered image {image.name}');continue
            shapes=[sh for sh in data.get('shapes',[]) if kind(str(sh.get('label','')))]
            for name,m in models.items():
                occ=raster(m,pose,src,render,a.point_radius)
                for idx,sh in enumerate(shapes):
                    k=kind(str(sh.get('label','')));reg=region_mask(sh,src,render)
                    if not reg.any():continue
                    support=float(occ[reg].mean());row={'scene':s,'image':image.name,'model':name,'representation':m.representation,'shape_index':idx,'label':sh.get('label',''),'kind':k,'support_ratio':support}
                    if k=='gap':
                        br=bridge(occ,reg,a.bridge_side_min_pixels);row['false_bridging_ratio']=support;row['bridged_instance']='' if br is None else int(br);row['discontinuity_retained']='' if br is None else int(not br);values[name]['gap'].append(support)
                        if br is not None:values[name]['bridge'].append(float(br))
                    else:row['intact_surface_support']=support;values[name]['intact'].append(support)
                    roi.append(row)
                if not a.no_overlays:overlay(image,occ,shapes,src,render,out/'overlays'/s/name/f'{image.stem}.png')
        for name,v in values.items():
            mean=lambda x:float(np.mean(x)) if x else float('nan')
            b=mean(v['bridge']);scene_rows.append({'scene':s,'model':name,'false_bridging_ratio':mean(v['gap']),'bridged_instance_rate':b,'discontinuity_retention_rate':1-b if np.isfinite(b) else float('nan'),'intact_surface_support':mean(v['intact']),'n_gap_rois':len(v['gap']),'n_bridge_tested':len(v['bridge']),'n_intact_rois':len(v['intact'])})
    write_csv(out/'roi_metrics.csv',roi);write_csv(out/'scene_metrics.csv',scene_rows)
    summarize_scenes(scene_rows, out)
    print(f'[done] {out}')

if __name__=='__main__':main()
