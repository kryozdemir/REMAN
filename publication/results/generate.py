from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from PIL import Image
import html, json, sys
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'; F=ROOT/'figures'; T=ROOT/'tables'
F.mkdir(exist_ok=True); T.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','figure.dpi':120})
methods=['cv_goal','ca_goal','ecmh_goal','risk_goal']; names=dict(zip(methods,['CV','CA','ECMH','REMAN'])); colors=dict(zip(methods,['#4C78A8','#E49B42','#888888','#007F73'])); marks=dict(zip(methods,['o','s','^','D'])); styles=dict(zip(methods,['-','-','-','-'])); stages=['E10.5','E11.1','E11.2','E14c']; stage_labels={'E10.5':'Mixed scenarios','E11.1':'Recorded motion','E11.2':'Synthetic challenge','E14c':'Gazebo/PX4','E08.1':'Prediction','E11_1_social':'Recorded motion replay','E11_2_social':'Synthetic challenge replay','E11_1':'Recorded motion','E11_2':'Synthetic challenge'}; stage_names=[stage_labels[k]+'\n(n='+str(n)+')' for k,n in zip(stages,[293,58,250,25])]
UPDATED={'F01_success','F02_computation','F03_categories','F04_paired_success','F06_clearance_ecdf','F07_clearance_effect'}
def read(n): return pd.read_csv(D/(n+'.csv'))
def save(fig,n):
 if '--updated-only' in sys.argv and n not in UPDATED:
  plt.close(fig); return
 for ext in ['pdf','svg','png','tiff']:
  kw={'dpi':600} if ext in ['png','tiff'] else {}
  if ext=='tiff': kw['pil_kwargs']={'compression':'tiff_lzw'}
  fig.savefig(F/(n+'.'+ext),bbox_inches='tight',pad_inches=.055,**kw)
 plt.close(fig)
def grid(ax,axis='y'): ax.grid(axis=axis,color='.88',lw=.5); ax.set_axisbelow(True)
def legend(ax,**kw): ax.legend(**kw)
def bar(ax,df,groups,groupcol,value, ylabel,ci=None):
 for i,m in enumerate(methods):
  sub=df[df.method==m].set_index(groupcol)
  for j,g in enumerate(groups):
   if g not in sub.index: continue
   r=sub.loc[g]; x=j+(i-1.5)*.18; v=r[value]
   err=None if ci is None else [[max(0,v-r[ci[0]])],[max(0,r[ci[1]]-v)]]
   ax.bar(x,v,.165,color=colors[m],edgecolor='black',linewidth=.35,yerr=err,capsize=2,error_kw={'lw':.65},label=names[m] if j==next(k for k,g2 in enumerate(groups) if g2 in sub.index) else None)
 ax.set_xticks(range(len(groups))); ax.set_ylabel(ylabel); grid(ax)
s=read('success_summary'); c=read('continuous_summary').drop_duplicates(['stage','metric','method','subset']); p=read('paired_tests'); cat=read('category_summary'); mech=read('mechanism_summary'); tr=read('S5_02_trace'); dec=read('S5_02_decisions'); social=read('E12_social_episodes'); pred=read('E08_1_windows'); gz=read('E14c_trials'); steps=read('synthetic_steps')
fig,ax=plt.subplots(figsize=(7.1,3.15),layout='constrained'); ss=s.copy(); ss[['rate','ci_low','ci_high']]*=100; bar(ax,ss,stages,'stage','rate','Success rate (%)',('ci_low','ci_high')); ax.set_xticklabels(stage_names); ax.set_ylim(0,112); legend(ax,ncol=4,loc='upper center'); save(fig,'F01_success')
fig,ax=plt.subplots(figsize=(6.6,3.1),layout='constrained'); d=c[c.metric=='mean_compute_ms']; bar(ax,d,stages,'stage','mean','Mean decision time (ms)'); ax.set_xticklabels(stage_names); legend(ax,ncol=4,loc='upper left'); save(fig,'F02_computation')
fig,axs=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained');
for ax,stage,groups,labels in [(axs[0],'E11.2',['0','1','2','3','4'],['Turn','Speed','Crossing','Multiple','Dense']),(axs[1],'E14c',['constant','turn','speed_change','crossing','dense_mixed'],['Constant','Turn','Speed','Crossing','Mixed'])]:
 d=cat[cat.stage==stage].copy(); d['rate']*=100; bar(ax,d,groups,'group','rate','Success rate (%)'); ax.set_xticklabels(labels,rotation=25,ha='right'); ax.set_ylim(0,116); ax.text(.01,.98,'(a) Synthetic challenge' if stage=='E11.2' else '(b) Gazebo/PX4',transform=ax.transAxes,va='top');
axs[0].legend(ncol=4,loc='upper center',bbox_to_anchor=(1.05,1.16)); save(fig,'F03_categories')
fig,ax=plt.subplots(figsize=(6.6,3.2),layout='constrained'); d=p[p.metric=='success'].copy(); d['label']=d.stage.map(stage_labels)+' vs '+d.reference.map(names); d=d.sort_values(['stage','reference']); y=np.arange(len(d)); ax.errorbar(d.delta*100,y,xerr=np.vstack([(d.delta-d.ci_low)*100,(d.ci_high-d.delta)*100]),fmt='D',ms=4,color=colors['risk_goal'],capsize=2,lw=.9); ax.axvline(0,color='.3',lw=.8); ax.set_yticks(y,d.label); ax.invert_yaxis(); ax.set_xlabel('Paired success difference (percentage points)'); grid(ax,'x'); save(fig,'F04_paired_success')
valid=pred[pred.moving_valid_cv==True]; person=valid.groupby('person')[['cv_ADE','cv_FDE','ecmh_ADE','ecmh_FDE']].mean()*100
fig,axs=plt.subplots(1,2,figsize=(6.6,2.9),layout='constrained');
for ax,metric in zip(axs,['ADE','FDE']):
 for m in ['cv','ecmh']:
  v=np.sort(person[m+'_'+metric]); ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=m.upper(),color=colors[m+'_goal'],ls=styles[m+'_goal'])
 ax.set_xlabel(metric+' (cm)'); ax.set_ylabel('Empirical cumulative probability'); grid(ax); legend(ax,loc='lower right')
save(fig,'F05_prediction_ecdf')

def shared(d):
 a=d.pivot(index='scenario',columns='method',values='outcome'); ids=a.index[(a=='ReachGoal').all(axis=1)]; return d[d.scenario.isin(ids)].copy()
shared_social=pd.concat([shared(d) for _,d in social.groupby('stage')]);
fig,axs=plt.subplots(1,2,figsize=(7.1,2.9),layout='constrained');
for ax,stage in zip(axs,['E11_1','E11_2']):
 d=shared_social[shared_social.stage==stage]
 for m in methods:
  v=np.sort(d.loc[d.method==m,'min_swept_clearance']*100)
  if len(v): ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=names[m],color=colors[m],ls=styles[m])
 ax.set_xlabel('Minimum swept clearance (cm)'); ax.set_ylabel('Empirical cumulative probability'); grid(ax); ax.set_title('(a) Recorded motion' if stage=='E11_1' else '(b) Synthetic challenge',fontsize=9); legend(ax,loc='lower right')
save(fig,'F06_clearance_ecdf')
fig,ax=plt.subplots(figsize=(6.1,2.8),layout='constrained'); d=p[p.metric=='min_swept_clearance'].copy(); y=np.arange(len(d)); ax.errorbar(d.delta*100,y,xerr=np.vstack([(d.delta-d.ci_low)*100,(d.ci_high-d.delta)*100]),fmt='D',color=colors['risk_goal'],ms=4,lw=.9,capsize=2); ax.set_yticks(y,[('Recorded motion' if x=='E11_1_social' else 'Synthetic challenge')+' vs '+names[m] for x,m in zip(d.stage,d.reference)]); ax.invert_yaxis(); ax.axvline(0,color='.3',lw=.8); ax.set_xlabel('Paired mean clearance difference (cm)'); grid(ax,'x'); save(fig,'F07_clearance_effect')
fig,axs=plt.subplots(1,2,figsize=(6.8,2.75),layout='constrained');
for ax,col,yl in [(axs[0],'mean_hypotheses','Hypotheses per decision'),(axs[1],'fallback_pct','Fallback decisions (%)')]:
 d=mech.set_index('method').loc[methods].copy(); d['fallback_pct']=100*d.fallback/d.steps
 for j,m in enumerate(methods): ax.bar(j,d.loc[m,col],.62,color=colors[m],edgecolor='black',lw=.4)
 ax.set_xticks(range(4),[names[m] for m in methods]); ax.set_ylabel(yl); grid(ax)
save(fig,'F08_mechanism')
fig,ax=plt.subplots(figsize=(6.2,3),layout='constrained');
for m in methods:
 v=np.sort(steps.loc[steps.method==m,'compute_ms']); ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=colors[m],ls=styles[m],label=names[m]);
ax.set_xscale('log'); ax.axvline(500,color='.3',lw=.8,ls='--'); ax.set_xlabel('Decision time (ms)'); ax.set_ylabel('Empirical cumulative probability'); grid(ax); legend(ax,loc='lower right'); save(fig,'F09_latency_ecdf')
fig,axs=plt.subplots(2,1,figsize=(6.5,4.3),sharex=True,layout='constrained');
for m in ['cv_goal','ca_goal','risk_goal']:
 d=tr[tr.method==m].sort_values('time');
 for ax,col,scale in [(axs[0],'z',1),(axs[1],'clearance',100)]:
  ax.plot(d.time,d[col]*scale,label=names[m],color=colors[m],ls=styles[m],lw=1.35); ax.scatter(d.time.iloc[-1],d[col].iloc[-1]*scale,marker=marks[m],color=colors[m],s=17,zorder=3)
axs[0].set_ylabel('Altitude (m)'); axs[1].set_ylabel('Sampled clearance (cm)'); axs[1].set_xlabel('Simulation time (s)'); axs[1].axhline(0,color='.25',lw=.7); axs[0].axvline(2,color='.65',lw=.7,ls=':'); axs[1].axvline(2,color='.65',lw=.7,ls=':'); legend(axs[0],ncol=3); [grid(a) for a in axs]; save(fig,'F10_case_time_series')

fig,axs=plt.subplots(1,3,figsize=(7.2,3.0),sharex=True,sharey=True,layout='constrained');
for ax,m in zip(axs,['cv_goal','ca_goal','risk_goal']):
 d=tr[(tr.method==m)&(tr.time<=4.05)].sort_values('time');
 for i in range(1,6):
  x=d[f'physical_human_{i:02}_x']; y=d[f'physical_human_{i:02}_y']; ax.plot(x,y,color='.60',lw=.9,ls='--'); ax.scatter(x.iloc[0],y.iloc[0],s=9,facecolors='none',edgecolors='.45'); ax.scatter(x.iloc[-1],y.iloc[-1],s=12,color='.45'); ax.text(x.iloc[0],y.iloc[0],str(i),fontsize=7,ha='right',va='bottom')
 ax.plot(d.x,d.y,color=colors[m],lw=1.7); ax.scatter(d.x.iloc[0],d.y.iloc[0],s=25,marker='o',facecolors='none',edgecolors=colors[m]); ax.scatter(d.x.iloc[-1],d.y.iloc[-1],s=22,marker='x' if m!='risk_goal' else 'D',color=colors[m]); ax.set_xlabel('x (m)'); ax.text(.04,.96,names[m],transform=ax.transAxes,va='top'); ax.set_aspect('equal',adjustable='box'); grid(ax)
axs[0].set_ylabel('y (m)'); save(fig,'F11_case_xy')

fig,axs=plt.subplots(1,3,figsize=(7.15,2.25),layout='constrained');
for i,(ax,n,rect) in enumerate(zip(axs,['G01_Isometric_v2','G02_Top_View_v2','G03_Close_Perspective_v2'],[(220,190,1170,950),(240,130,1260,800),(300,170,1150,875)])):
 im=Image.open(D/(n+'.png')); ax.imshow(im.crop(rect)); ax.axis('off'); ax.text(.015,.98,'('+chr(97+i)+')',transform=ax.transAxes,va='top',ha='left',fontsize=9,bbox={'fc':'white','ec':'none','pad':2})
save(fig,'F12_gazebo_views')
fig,ax=plt.subplots(figsize=(6.4,4.0),layout='constrained'); ax.imshow(Image.open(D/'G03_Close_Perspective_v2.png')); ax.set_xlim(170,1290); ax.set_ylim(930,140); ax.axis('off')
for label,xy,txt in [('Corridor wall',(375,363),(250,200)),('Dynamic pedestrians',(675,305),(770,183)),('X500 UAV',(635,612),(305,655)),('Goal position',(831,437),(1055,455)),('Start position',(643,767),(950,835))]:
 ax.annotate(label,xy=xy,xytext=txt,ha='center',va='center',fontsize=8.5,bbox={'fc':'white','ec':'.25','lw':.5,'pad':2.5},arrowprops={'arrowstyle':'->','color':'.15','lw':.8,'shrinkB':3})
save(fig,'F13_gazebo_annotated')

fig,ax=plt.subplots(figsize=(6.7,4.8),layout='constrained'); ax.set(xlim=(0,10),ylim=(0,10)); ax.axis('off')
def box(x,y,w,h,text):
 ax.add_patch(Rectangle((x,y),w,h,fc='white',ec='.2',lw=.8)); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8.4); return (x,y,w,h)
def down(a,b): arrow((a[0]+a[2]/2,a[1]),(b[0]+b[2]/2,b[1]+b[3]))
def arrow(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=.8,color='.2',shrinkA=0,shrinkB=0))
a=box(2.1,8.95,5.8,.7,'Observation and pedestrian histories'); b=box(1.0,7.75,4.1,.7,'CV forecasts and goal reference'); q=box(6.0,7.75,3.5,.7,'Frozen PPO query'); arrow((3.05,8.95),(3.05,8.45)); arrow((7.75,8.95),(7.75,8.45)); r=box(1,6.55,4.1,.7,'Risk-directed focus selection'); down(b,r); e=box(1,5.35,4.1,.7,'Empirical retrieval and adaptive hypotheses'); down(r,e); j=box(1,4.15,4.1,.7,'Joint branches (CV for other people)'); down(e,j); k=box(1,2.95,4.1,.7,'3D candidates: clearance and progress'); down(j,k); t=box(1,1.75,4.1,.7,'Feasible candidate?'); down(k,t); f=box(6,1.75,3.5,.7,'PPO-CF fallback / nominal'); arrow((5.1,2.10),(6,2.10)); ax.text(5.55,2.23,'No',ha='center',fontsize=8); arrow((7.75,7.75),(7.75,2.45)); z=box(1,.5,4.1,.7,'Execute first action; commit PPO state'); down(t,z); ax.text(3.3,1.43,'Yes',fontsize=8); ax.plot([7.75,7.75,5.45],[1.75,.85,.85],color='.2',lw=.8); arrow((5.45,.85),(5.1,.85)); save(fig,'F14_REMAN_architecture')

fig,ax=plt.subplots(figsize=(5.2,3.1),layout='constrained'); ax.set_aspect('equal'); ax.axis('off'); ax.set(xlim=(-.8,3.0),ylim=(-.25,2.25)); ax.add_patch(Rectangle((-.35,.35),.7,1.1,fc='.88',ec='none')); [ax.add_patch(Circle((0,y),.35,fc='.88',ec='none')) for y in [.35,1.45]]; ax.plot([-.35,-.35],[.35,1.45],color='.2'); ax.plot([.35,.35],[.35,1.45],color='.2'); th=np.linspace(0,np.pi,100); ax.plot(.35*np.cos(th),1.45+.35*np.sin(th),color='.2'); ax.plot(.35*np.cos(th),.35-.35*np.sin(th),color='.2'); ax.plot([0,0],[.35,1.45],ls='--',color='.4'); ax.add_patch(Circle((1.7,1.45),.4,fc='#e0eeee',ec='.2')); ax.plot([0,1.7],[1.45,1.45],ls=':',color='.3'); ax.annotate('',(.35,1.45),(1.3,1.45),arrowprops={'arrowstyle':'<->','lw':.8}); ax.text(.825,1.55,'$c$',ha='center'); ax.text(0,-.13,'Human capsule',ha='center'); ax.text(1.7,.93,'UAV sphere',ha='center'); ax.annotate('',(-.58,0),(-.58,1.8),arrowprops={'arrowstyle':'<->','lw':.7}); ax.text(-.66,.9,'1.80 m',rotation=90,ha='center',va='center'); ax.text(.12,.55,'$r_h=0.35$ m',fontsize=8); ax.text(1.7,1.98,'$r_u=0.40$ m',ha='center'); save(fig,'F15_clearance_geometry')

tables={}
def put(n,d):
 d=d.copy()
 for col in ('stage','Stage'):
  if col in d: d[col]=d[col].map(lambda x:stage_labels.get(x,x))
 tables[n]=d.copy(); d.to_csv(T/(n+'.csv'),index=False); (T/(n+'.tex')).write_text(d.to_latex(index=False,escape=True,na_rep='--',float_format=lambda v:f'{v:.4g}'),encoding='utf-8')
def rename(d):
 d=d.copy()
 for col in ['method','reference']:
  if col in d: d[col]=d[col].map(lambda v:names.get(v,v))
 return d
n=read('navigation_counts'); n['Success (%)']=n.success_pct; n['Collision']=n.outcomes.map(lambda x:json.loads(x).get('Collision',0)); n['Timeout']=n.outcomes.map(lambda x:json.loads(x).get('Timeout',0)); n['Clearance violation']=n.outcomes.map(lambda x:json.loads(x).get('CLEARANCE_VIOLATION',0)); n.loc[n.stage=='E14c','Collision']=np.nan; n.loc[n.stage!='E14c','Clearance violation']=np.nan; put('T01_navigation_outcomes',rename(n[['stage','method','n','success','Success (%)','Collision','Timeout','Clearance violation']]))
put('T02_success_intervals',rename(s)); put('T03_paired_success_tests',rename(p[p.metric=='success'].drop(columns=['effect']))); put('T04_navigation_metrics',rename(c)); cc=cat.copy(); cc.loc[cc.stage=='E11.2','group']=cc.loc[cc.stage=='E11.2','group'].map({'0':'Turn','1':'Speed change','2':'Crossing','3':'Multiple','4':'Dense'}); put('T05_category_results',rename(cc)); q=p[p.metric!='success'].drop(columns=['rd_only','ref_only']).copy(); q.insert(2,'proposed',np.where(q.stage=='E08.1','ECMH','REMAN')); put('T06_paired_continuous_tests',rename(q)); put('T07_prediction_person_summary',pd.DataFrame([{'Method':m.upper(),'People':len(person),'ADE mean (cm)':person[m+'_ADE'].mean(),'ADE SD (cm)':person[m+'_ADE'].std(),'FDE mean (cm)':person[m+'_FDE'].mean(),'FDE SD (cm)':person[m+'_FDE'].std()} for m in ['cv','ecmh']]))
rows=[]
for (stage,m),d in shared_social.groupby(['stage','method']):
 rows.append({'Stage':stage,'Method':names[m],'n':len(d),'Min swept clearance mean (cm)':100*d.min_swept_clearance.mean(),'Min swept clearance SD (cm)':100*d.min_swept_clearance.std(),'Min horizontal distance mean (m)':d.min_horizontal_distance.mean(),'Vertical distance mean (m)':d.vertical_distance.mean(),'Danger step share (%)':100*d.danger_steps.sum()/d.people_present_steps.sum(),'Overhead endpoint share (%)':100*d.overhead_endpoint_steps.sum()/d.people_present_steps.sum()})
put('T08_social_metrics',pd.DataFrame(rows)); put('T09_mechanism',rename(mech));
rows=[]
for m,d in tr.groupby('method'):
 a=dec[dec.method==m]; q=gz[(gz.scenario=='S5_02')&(gz.method==m)].iloc[0]; rows.append({'Method':names[m],'Outcome':q.outcome,'Minimum sampled clearance (cm)':100*d.clearance.min(),'Max altitude (m)':d.z.max(),'Navigation time (s)':q.navigation_sim_seconds,'Decisions':len(a),'Multi-hypothesis decisions':(a.hypotheses>1).sum(),'Fallback decisions':a.fallback.sum()})
put('T10_Gazebo_case',pd.DataFrame(rows)); put('T11_Gazebo_protocol',pd.DataFrame({'Parameter':['Simulator','Flight controller','Planned horizontal speed (m/s)','Decision interval (s)','Prediction horizon (s)','Physics step (s)','Humans','Human height (m)','UAV radius (m)','Human radius (m)','Planning margin (m)','Goal tolerance (m)','Navigation timeout (s)','Trials per method'],'Value':['Gazebo Harmonic','PX4 SITL',1,.5,1.5,.004,5,1.8,.4,.35,.05,.35,30,25]}));
(T/'all_tables.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:14px Georgia;margin:30px}table{border-collapse:collapse;margin:12px 0 30px}th,td{padding:5px 9px;text-align:left;border-bottom:1px solid #ddd}thead{border-top:2px solid #222;border-bottom:1px solid #222}h2{font-size:16px}</style>'+''.join('<h2>'+html.escape(k)+'</h2>'+v.to_html(index=False,na_rep='—',float_format=lambda x:f'{x:.4g}') for k,v in tables.items()),encoding='utf-8')
print('Created',len(list(F.glob('*.png'))),'figures and',len(tables),'tables')
