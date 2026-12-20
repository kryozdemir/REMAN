from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
groups=[('turn','Turning'),('speed_change','Speed change'),('crossing','Crossing'),('multiple','Multiple interactions'),('dense','Dense interactions')]
flight=[('constant','Constant motion'),('turn','Turning'),('speed_change','Speed change'),('crossing','Crossing'),('dense_mixed','Dense mixed motion')]
def draw(fname,source,labels,goal,tmax,ticks):
    data=pd.read_csv(R/'data'/source)
    fig, axs=plt.subplots(3,2,figsize=(7.0,7.35),layout='constrained')
    teal='#007F73'; blue='#4C78A8'

    xmin=min(-.5,data.x_m.min()-.5);xmax=max(goal+.5,data.x_m.max()+.5)
    ymin=min(-.5,data.y_m.min()-.5);ymax=max(.5,data.y_m.max()+.5)
    for i,(g,title) in enumerate(labels):
        ax=axs.flat[i];d=data[data.category==g]
        ax.plot([0,goal],[0,0],ls='--',lw=1.15,color=blue,zorder=1)
        ax.scatter([0],[0],marker='s',s=28,facecolors='white',edgecolors=blue,zorder=5)
        ax.scatter([goal],[0],marker='*',s=75,color=blue,zorder=5)
        for j,(_,p) in enumerate(d.groupby('pedestrian')):
            p=p.sort_values('time_s');x=p.x_m.to_numpy();y=p.y_m.to_numpy()
            ax.plot(x,y,color=teal,lw=1.2,alpha=.85,zorder=2)
            ax.scatter(x[0],y[0],s=22,marker='o',facecolors='white',edgecolors=teal,zorder=4)
            inds=np.flatnonzero(np.isclose(p.time_s.to_numpy()%2,0))[1:]
            ax.scatter(x[inds],y[inds],s=8,c=teal,zorder=3)
            ax.annotate('',xy=(x[-1],y[-1]),xytext=(x[-3],y[-3]),arrowprops=dict(arrowstyle='->',color=teal,lw=1.2,shrinkA=0,shrinkB=0))
        ax.set_title(f'({chr(97+i)}) {title} ({d.pedestrian.nunique()} pedestrians)' if d.pedestrian.nunique()>1 else f'({chr(97+i)}) {title} (1 pedestrian)')
        ax.set_xlim(xmin,xmax);ax.set_ylim(ymin,ymax);ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
        ax.grid(alpha=.2,lw=.5);ax.set_xticks(ticks)
    ax=axs.flat[-1];ax.axis('off')
    hs=[Line2D([],[],marker='s',mfc='white',mec=blue,ls='none',label='UAV start (nominal)'),Line2D([],[],marker='*',color=blue,ls='none',markersize=9,label='UAV goal'),Line2D([],[],color=blue,ls='--',label='Direct start–goal segment'),Line2D([],[],marker='o',mfc='white',mec=teal,color=teal,label='Pedestrian at t = 0'),Line2D([],[],marker='o',color=teal,markersize=3,label='Pedestrian positions every 2 s')]
    ax.legend(handles=hs,loc='center',frameon=False,title=f'Prescribed motion, 0–{tmax} s')
    for ext in ['pdf','svg','png','tiff']:
        kw={'dpi':600} if ext in ['png','tiff'] else {}
        if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(R/'figures'/f'{fname}.{ext}',bbox_inches='tight',pad_inches=.06,**kw)
    plt.close(fig)
draw('F16_synthetic_scenarios','kinematic_tracks.csv',groups,40,10,[0,10,20,30,40])
draw('F17_gazebo_scenarios','flight_tracks.csv',flight,6,8,[0,2,4,6])
