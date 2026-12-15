"""Create a descriptive preview, separate from the paper's figures."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
import pyogrio, shapely
from pyproj import Transformer


def plot(root,states):
    df = pd.read_csv(root/'sites.csv')
    metrics = pd.read_csv(root/'results/metrics.csv')
    tf = Transformer.from_crs(4269,5070,always_xy=True)
    x,y = tf.transform(df.lon,df.lat)
    _,_,w,(iso,postal) = pyogrio.raw.read(states.read_bytes(),columns=['iso_a2','postal'])
    geoms = shapely.from_wkb(w[(iso=='US') & ~np.isin(postal,['HI','AK'])])
    lines = []
    for g in shapely.get_parts(geoms):
        coords = shapely.get_coordinates(g.exterior)
        lines.append(np.column_stack(tf.transform(*coords.T)))
    fig = plt.figure(figsize=(13,8),facecolor='#f8faf9')
    ink='#15364a'
    fig.text(.045,.92,'9.704 vị trí khí hậu tại 48 bang liền kề của Hoa Kỳ',
             fontsize=23,weight='bold',color=ink)
    fig.text(.045,.868,'PRISM  /  2022–2023      •      256 khối địa lý 2° × 2°      •      Bộ tham chiếu độc lập v1.0',
             fontsize=13,color='#426578')
    ax=fig.add_axes([.025,.17,.69,.66])
    ax.add_collection(LineCollection(lines,colors='#b1c3cb',linewidths=.48,zorder=0))
    for split,label,col in [('train','Huấn luyện','#137866'),('val','Xác thực','#c4800a'),('test','Kiểm tra','#5846ad')]:
        ix=df.split==split
        ax.scatter(x[ix],y[ix],s=3.2,c=col,linewidths=0,label=f'{label}  {ix.sum():,}'.replace(',','.'))
    ax.set_aspect('equal')
    ax.set_axis_off()
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.02),ncol=3,frameon=False,markerscale=4,fontsize=11)
    fig.text(.733,.765,'R² trên 1.941 vị trí kiểm tra',fontsize=13,weight='bold',color=ink)
    for var,label,top in [('ppt','Tổng lượng mưa 2023',.678),('tmean','Nhiệt độ trung bình 2023',.44)]:
        fig.text(.733,top,label,fontsize=12,color=ink)
        for j,(method,title) in enumerate([('JEPA','JEPA + Ridge'),('persistence','Dùng lại năm 2022')]):
            val=metrics.query("region=='ALL' and variable==@var and method==@method").r2.item()
            col=['#137866','#617887'][j]
            fig.text(.733,top-.065-j*.06,title,fontsize=11,color=col)
            fig.text(.948,top-.065-j*.06,f'{val:.3f}'.replace('.',','),fontsize=12,ha='right',weight='bold',color=col)
    fig.text(.045,.045,'PRISM Group, Oregon State University  •  https://prism.oregonstate.edu  •  Truy cập 15/12/2026     |     Ranh giới Natural Earth 1:10m',fontsize=9,color='#486376')
    fig.savefig(root/'overview.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('states',type=Path)
    a=p.parse_args()
    plot(a.root,a.states)
