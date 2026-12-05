from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
# Can be placed in publication/ or executed from the workspace.
WORK = Path.cwd()
if not (WORK/'research_validation').exists():
    WORK = ROOT.parent.parent
R = WORK/'research_validation'
G = R/'grand_central'
P = R/'publication'
for d in ['figures','tables','diagrams']: (P/d).mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':120})
folders = {'Original video':R/'results','Railway original':G/'results','Railway fold 1':G/'temporal_evaluation/fold_1/results','Railway fold 2':G/'temporal_evaluation/fold_2/results'}
models=['Persistence','LSTM','ConvLSTM','Multivariate_LSTM','Multivariate_ConvLSTM','PeakAware_ConvLSTM']
short=['Persistence','LSTM','ConvLSTM','Multi-LSTM','Multi-ConvLSTM','Peak-aware']
methods=['Persistence_Fixed','Forecast_Fixed','Persistence_Risk','Forecast_Only','Occupancy_Hybrid','Crowd_Dynamics_Hybrid']
labels=['Persistence fixed','Forecast fixed','Persistence calibrated','Forecast calibrated','Occupancy hybrid','Dynamics hybrid']
errors=[]
def save(fig,name,folder='figures'):
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(P/folder/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print('CREATED',name)
def task(name,fn):
    try: fn()
    except Exception as e:
        errors.append((name,str(e))); print('FAILED',name,repr(e)); plt.close('all')
def combine(filename):
    return pd.concat([pd.read_csv(p/filename).assign(experiment=n) for n,p in folders.items()],ignore_index=True)
forecast=combine('aggregated_model_comparison.csv')
risk=combine('hybrid_risk_comparison.csv')
# Preserve undefined positive-event metrics as missing.
if {'TP','FN'}.issubset(risk.columns):
    risk.loc[risk.TP+risk.FN==0,['recall','F1','F2','balanced_accuracy']]=np.nan
    risk.loc[risk.TP+risk.FP==0,'precision']=np.nan
forecast.to_csv(P/'tables/forecasting_comparison.csv',index=False)
risk.to_csv(P/'tables/risk_comparison.csv',index=False)
combine('selected_risk_parameters.csv').to_csv(P/'tables/risk_parameters.csv',index=False)
combine('all_experiment_runs.csv').to_csv(P/'tables/all_forecasting_runs.csv',index=False)
rail={n:p for n,p in folders.items() if n!='Original video'}
splits=pd.concat([pd.read_csv(p/'railway_dataset_summary.csv').assign(experiment=n) for n,p in rail.items()],ignore_index=True)
splits.to_csv(P/'tables/railway_partitions.csv',index=False)

def architecture():
    fig,ax=plt.subplots(figsize=(10,4)); ax.set_xlim(0,10); ax.set_ylim(0,4); ax.axis('off')
    nodes=[(0.2,2.6,'Video input'),(2.15,2.6,'YOLO detection'),(4.1,2.6,'ByteTrack'),(4.1,.5,'Annotated railway\ntrajectories'),(6.05,2.6,'Zone features'),(8,2.6,'Forecasting'),(8,.5,'Occupancy-risk\nassessment')]
    for x,y,t in nodes:
        ax.add_patch(FancyBboxPatch((x,y),1.65,.8,boxstyle='round,pad=.06',fc='#e8eff6',ec='#36536d')); ax.text(x+.825,y+.4,t,ha='center',va='center',fontsize=9)
    for a,b in [((1.85,3),(2.15,3)),((3.8,3),(4.1,3)),((5.75,3),(6.05,3)),((7.7,3),(8,3)),((8.825,2.6),(8.825,1.3)),((5.75,.9),(6.875,2.6))]: ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#36536d'})
    ax.annotate('',xy=(8,.9),xytext=(6.875,2.6),arrowprops={'arrowstyle':'->','color':'#36536d','connectionstyle':'angle,angleA=-90,angleB=180'})
    save(fig,'01_architecture','diagrams')
def heatmap():
    d=pd.read_csv(G/'results/grand_central_trajectories.csv'); fig,ax=plt.subplots(figsize=(8,4.8)); h=ax.hist2d(d.cx,d.cy,bins=(96,54),range=[[0,1920],[0,1080]],cmap='viridis'); ax.invert_yaxis(); ax.axvline(960,color='white',ls='--'); ax.axhline(540,color='white',ls='--'); ax.set_aspect('equal'); ax.set(xlabel='Image x (pixels)',ylabel='Image y (pixels)'); fig.colorbar(h[3],ax=ax,label='Annotated observations per bin');
    for x,y,z in [(480,270,'A'),(1440,270,'B'),(480,810,'C'),(1440,810,'D')]: ax.text(x,y,z,color='white',weight='bold',bbox={'facecolor':'black','alpha':.5,'edgecolor':'none'})
    save(fig,'02_trajectory_heatmap')
def detector():
    rows=[]
    for m,f in [('YOLOv5s','yolo_v5_full_output'),('YOLOv8s','yolo_v8_full_output'),('YOLO11s','yolo_v11_full_output')]: rows.append(pd.read_csv(WORK/f/'experiment_summary.csv').assign(detector=m))
    d=pd.concat(rows,ignore_index=True); d.to_csv(P/'tables/detection_comparison.csv',index=False)
    c=next((c for c in d if 'fps' in c.lower() and 'inference' in c.lower()),None)
    if c is None: raise ValueError(f'Inference FPS column not identified: {list(d.columns)}')
    fig,ax=plt.subplots(figsize=(6,3.5)); bars=ax.bar(d.detector,d[c]); ax.bar_label(bars,fmt='%.2f'); ax.set_ylabel('Inference throughput (frames/s)'); save(fig,'03_detection_speed')
def tracking():
    d=pd.read_csv(WORK/'full_tracking_comparison/tracking_comparison.csv'); d.to_csv(P/'tables/tracking_comparison.csv',index=False)
    name=next((c for c in ['model','detector','Model','Detector'] if c in d),None)
    cols=[c for c in d if any(s in c.lower() for s in ['continuity','retention']) and pd.api.types.is_numeric_dtype(d[c])]
    if not name or not cols: raise ValueError(f'Check tracking columns: {list(d.columns)}')
    fig,ax=plt.subplots(figsize=(7,4)); d.set_index(name)[cols].plot.bar(ax=ax,rot=0); ax.set_ylabel('Reported tracking metric'); save(fig,'04_tracking')
def occupancy():
    d=pd.read_csv(G/'results/railway_zone_features.csv'); a=d.pivot(index='frame',columns='zone',values='occupancy'); fig,ax=plt.subplots(figsize=(10,4)); a.plot(ax=ax,lw=.8); ax.set(xlabel='Original frame index',ylabel='Annotated occupancy (people)'); save(fig,'05_railway_occupancy')
def partitions():
    fig,ax=plt.subplots(figsize=(9,3.5)); colors={'train':'#4c78a8','val':'#f2a541','test':'#59a14f'}
    for i,n in enumerate(rail):
        for _,r in splits[splits.experiment==n].iterrows(): ax.barh(i,r.partition_end_frame-r.partition_start_frame+20,left=r.partition_start_frame,color=colors[r.split],label=r.split if i==0 else None)
    ax.set_yticks(range(3),list(rail)); ax.invert_yaxis(); ax.set_xlabel('Original frame index'); ax.legend(ncol=3); save(fig,'06_temporal_partitions')
def forecast_plot(names,filename):
    fig,axes=plt.subplots(1,len(names),figsize=(5*len(names),4),squeeze=False)
    for ax,n in zip(axes[0],names):
        d=forecast[(forecast.experiment==n)&(forecast.split=='test')].set_index('model').reindex(models); ax.barh(short,d.RMSE_mean,xerr=d.RMSE_std.fillna(0),capsize=3); ax.invert_yaxis(); ax.set(xlabel='RMSE (people per zone)',title=n)
    save(fig,filename)
def prediction():
    p=rail['Railway fold 1']; ds=[pd.read_csv(p/f'ConvLSTM_seed{s}_test_predictions.csv') for s in [42,123,2026]]; fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
    for ax,z in zip(axes.flat,['Zone_A','Zone_B','Zone_C','Zone_D']):
        for d in ds: np.testing.assert_array_equal(d.target_frame,ds[0].target_frame)
        ax.plot(ds[0].target_frame,ds[0][f'actual_{z}'],label='Actual',lw=1); ax.plot(ds[0].target_frame,np.mean([d[f'predicted_{z}'] for d in ds],axis=0),label='ConvLSTM ensemble',lw=1); ax.set_title(z); ax.set_ylabel('People')
    axes[0,0].legend(); axes[1,0].set_xlabel('Target frame'); axes[1,1].set_xlabel('Target frame'); save(fig,'09_actual_vs_predicted')
def variability():
    fig,ax=plt.subplots(figsize=(8,4)); d=forecast[(forecast.split=='test')&(forecast.model!='Persistence')]; d.pivot(index='model',columns='experiment',values='RMSE_std').plot.bar(ax=ax,rot=20); ax.set_ylabel('RMSE standard deviation across seeds'); save(fig,'10_seed_variability')
def riskplot():
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,n in zip(axes,['Railway fold 1','Railway fold 2']):
        d=risk[(risk.experiment==n)&(risk.split=='test')].set_index('method').reindex(methods); d.index=labels; d[['precision','recall','F2','false_positive_rate']].plot.barh(ax=ax); ax.set(xlim=(0,1),title=n,xlabel='Metric value'); ax.invert_yaxis()
    save(fig,'11_risk_metrics')
def confusion():
    fig,axes=plt.subplots(2,2,figsize=(7,6));
    for ax,(n,m) in zip(axes.flat,[(n,m) for n in ['Railway fold 1','Railway fold 2'] for m in ['Persistence_Fixed','Occupancy_Hybrid']]):
        r=risk[(risk.experiment==n)&(risk.split=='test')&(risk.method==m)].iloc[0]; a=np.array([[r.TP,r.FN],[r.FP,r.TN]],dtype=int); ax.imshow(a,cmap='Blues',vmin=0,vmax=1800); ax.set_xticks([0,1],['Positive','Negative']); ax.set_yticks([0,1],['Positive','Negative']); ax.set(xlabel='Predicted',ylabel='Actual',title=n+'\n'+m.replace('_',' '));
        for i in range(2):
            for j in range(2): ax.text(j,i,str(a[i,j]),ha='center',va='center',color='white' if a[i,j]>900 else 'black')
    save(fig,'12_confusion_matrices')
def weights():
    d=combine('selected_risk_parameters.csv'); d=d[d.method.isin(['Occupancy_Hybrid','Crowd_Dynamics_Hybrid'])].copy(); d.index=d.experiment+' / '+d.method.str.replace('_',' '); fig,ax=plt.subplots(figsize=(9,5)); d[['w_current','w_forecast','w_accumulation','w_stationary']].plot.barh(stacked=True,ax=ax); ax.set_xlabel('Validation-selected weight'); save(fig,'13_hybrid_weights')
def efficiency():
    d=forecast[(forecast.experiment=='Railway original')&(forecast.split=='test')].copy(); cols=[c for c in d if 'latency' in c.lower() and 'mean' in c.lower()];
    if not cols: raise ValueError(f'Latency column not identified: {list(d.columns)}')
    fig,ax=plt.subplots(figsize=(7,4)); ax.barh(d.model.str.replace('_',' '),d[cols[0]]); ax.set_xlabel(cols[0].replace('_',' ')); save(fig,'14_forecasting_efficiency')
for name,fn in [('architecture',architecture),('heatmap',heatmap),('detection',detector),('tracking',tracking),('occupancy',occupancy),('partitions',partitions),('original forecast',lambda:forecast_plot(['Original video'],'07_original_forecasting')),('railway forecast',lambda:forecast_plot(list(rail),'08_railway_forecasting')),('predictions',prediction),('variability',variability),('risk',riskplot),('confusion',confusion),('weights',weights),('efficiency',efficiency)]: task(name,fn)
print('\nOUTPUT:',P)
print('PNG files:',len(list(P.rglob('*.png'))),'PDF files:',len(list(P.rglob('*.pdf'))),'CSV tables:',len(list((P/'tables').glob('*.csv'))))
if errors:
    print('FIGURES REQUIRING FIXES:',errors)
else: print('ALL PUBLICATION FIGURES GENERATED')
