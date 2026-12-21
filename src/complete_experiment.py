from pathlib import Path
import os, json, math, random, time, textwrap, csv, shutil, warnings, subprocess, sys
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import joblib
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

ROOT=Path(__file__).resolve().parents[1]
for d in ['data','notebooks','src','experiments','outputs/metrics','outputs/figures','models','dashboard','report','presentation','docs','portfolio','colab']:
    (ROOT/d).mkdir(parents=True,exist_ok=True)

SEED=42
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
try: torch.set_num_threads(1)
except: pass

def write(rel, txt):
    p=ROOT/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(textwrap.dedent(txt).strip()+"\n",encoding='utf-8'); return p

def metrics(y, p):
    return {'MAE':float(mean_absolute_error(y,p)), 'RMSE':float(np.sqrt(mean_squared_error(y,p))), 'R2':float(r2_score(y,p)), 'Bias':float(np.mean(p-y))}

# Load public-domain statsmodels macrodata
raw=sm.datasets.macrodata.load_pandas().data.copy()
raw['year']=raw['year'].astype(int); raw['quarter']=raw['quarter'].astype(int)
raw['period']=[f"{y}Q{q}" for y,q in zip(raw.year,raw.quarter)]
raw['period_end']=pd.PeriodIndex(raw['period'],freq='Q').to_timestamp(how='end').normalize()
raw.to_csv(ROOT/'data/macrodata.csv',index=False)

feature_cols=['realgdp','realcons','realinv','realgovt','realdpi','cpi','m1','tbilrate','unemp','pop','infl','realint']
TARGET='realgdp'

# Windowed supervised dataset from lagged macro variables

def make_sequences(df, window=4):
    xs=[]; ys=[]; periods=[]
    vals=df[feature_cols].values.astype(np.float32)
    y=df[TARGET].values.astype(np.float32)
    for t in range(window,len(df)):
        xs.append(vals[t-window:t])
        ys.append(y[t])
        periods.append(df['period'].iloc[t])
    return np.asarray(xs,dtype=np.float32), np.asarray(ys,dtype=np.float32), np.array(periods)

def split_arrays(X,y,periods):
    n=len(y); ntr=int(n*.70); nval=int(n*.15)
    idx=(slice(0,ntr),slice(ntr,ntr+nval),slice(ntr+nval,n))
    return [(X[a],y[a],periods[a]) for a in idx], (ntr,nval,n-ntr-nval)

def scale_splits(splits):
    Xtr,ytr,_=splits[0]
    sx=StandardScaler().fit(Xtr.reshape(-1,Xtr.shape[-1]))
    sy=StandardScaler().fit(ytr.reshape(-1,1))
    out=[]
    for X,y,p in splits:
        Xs=sx.transform(X.reshape(-1,X.shape[-1])).reshape(X.shape).astype(np.float32)
        ys=sy.transform(y.reshape(-1,1)).ravel().astype(np.float32)
        out.append((Xs,ys,p))
    return out,sx,sy

def metric_scaled(scaler, y, pred):
    return metrics(scaler.inverse_transform(y.reshape(-1,1)).ravel(), scaler.inverse_transform(pred.reshape(-1,1)).ravel())

def inverse_y(sy, y): return sy.inverse_transform(np.asarray(y).reshape(-1,1)).ravel()

def inverse_x_flat(X, sx):
    return sx.inverse_transform(X.reshape(-1,X.shape[-1])).reshape(X.shape)

class MLP(nn.Module):
    def __init__(self, window, nfeat, hidden=16, activation='relu', dropout=0.0):
        super().__init__()
        act=nn.ReLU if activation.lower()=='relu' else nn.Tanh
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(window*nfeat,hidden),act(),nn.Dropout(dropout),nn.Linear(hidden,max(4,hidden//2)),act(),nn.Linear(max(4,hidden//2),1))
    def forward(self,x): return self.net(x)
class SeqNet(nn.Module):
    def __init__(self,nfeat,kind='LSTM',hidden=16,dropout=0.0):
        super().__init__(); self.kind=kind
        cls=nn.LSTM if kind=='LSTM' else nn.GRU
        self.rnn=cls(nfeat,hidden,batch_first=True)
        self.drop=nn.Dropout(dropout); self.out=nn.Linear(hidden,1)
    def forward(self,x):
        out,h=self.rnn(x)
        # LSTM returns (h,c); GRU returns h
        hlast=h[0][-1] if self.kind=='LSTM' else h[-1]
        return self.out(self.drop(hlast))

def fit_torch(model, Xtr,ytr,Xv,yv, lr=.003, opt='Adam', batch=16, epochs=180, patience=25, seed=SEED):
    torch.manual_seed(seed)
    ds=TensorDataset(torch.tensor(Xtr,dtype=torch.float32),torch.tensor(ytr.reshape(-1,1),dtype=torch.float32))
    gen=torch.Generator(); gen.manual_seed(seed)
    loader=DataLoader(ds,batch_size=min(batch,len(ds)),shuffle=True,generator=gen)
    optimizer_cls={'Adam':torch.optim.Adam,'RMSprop':torch.optim.RMSprop,'SGD':torch.optim.SGD}[opt]
    optimizer=optimizer_cls(model.parameters(),lr=lr)
    lossfn=nn.MSELoss()
    xt=torch.tensor(Xv,dtype=torch.float32); yt=torch.tensor(yv.reshape(-1,1),dtype=torch.float32)
    best=float('inf'); best_state=None; best_epoch=0; noimp=0; history=[]
    t0=time.time()
    for epoch in range(1,epochs+1):
        model.train(); losses=[]
        for xb,yb in loader:
            optimizer.zero_grad(); pred=model(xb); loss=lossfn(pred,yb); loss.backward(); optimizer.step(); losses.append(loss.item())
        model.eval()
        with torch.no_grad(): vl=lossfn(model(xt),yt).item()
        tr=float(np.mean(losses)); history.append({'epoch':epoch,'train_loss_scaled':tr,'val_loss_scaled':vl})
        if vl < best-1e-7:
            best=vl; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}; best_epoch=epoch; noimp=0
        else:
            noimp+=1
            if noimp>=patience: break
    if best_state is not None: model.load_state_dict(best_state)
    elapsed=time.time()-t0
    model.eval()
    with torch.no_grad(): pv=model(xt).numpy().ravel()
    return model, pv, best_epoch, elapsed, pd.DataFrame(history)

def build_arrays(window=4):
    X,y,p=make_sequences(raw,window)
    sp,counts=split_arrays(X,y,p)
    sc,sx,sy=scale_splits(sp)
    return sc,sx,sy,counts

# Main split window 4
window=4
splits,sx,sy,counts=build_arrays(window)
(Xtr,ytr,ptr),(Xv,yv,pv),(Xte,yte,pte)=splits

# Experiment log
experiments=[]
def exp_add(code, question, comparison, result, interpretation):
    experiments.append({'Kode':code,'Pertanyaan analitis':question,'Perubahan yang diuji':comparison,'Hasil aktual':result,'Interpretasi/keputusan':interpretation})

# E1 manual neuron vs torch layer
x=np.array([0.5,-1.2],dtype=np.float32); w=np.array([0.8,0.4],dtype=np.float32); b=0.1
z=float(x@w+b); a=max(0.0,z)
lin=nn.Linear(2,1)
with torch.no_grad(): lin.weight.copy_(torch.tensor(w.reshape(1,-1))); lin.bias.fill_(b)
z_t=float(lin(torch.tensor(x)).item()); a_t=max(0.0,z_t)
manual={'input':x.tolist(),'weights':w.tolist(),'bias':b,'weighted_sum':z,'relu':a,'torch_weighted_sum':z_t,'torch_relu':a_t,'absolute_difference':abs(a-a_t)}
exp_add('E1','Apakah perhitungan weighted sum dan ReLU manual sesuai dengan operasi framework?','Hitungan NumPy dibandingkan nn.Linear PyTorch dengan bobot dan bias identik',f"Output manual={a:.6f}; output framework={a_t:.6f}; selisih absolut={abs(a-a_t):.8f}",'Selisih numerik mendekati nol menunjukkan implementasi manual dan layer linear memakai operasi weighted sum yang sama pada input ini.')

# E2-E7 MLP hyperparameter candidates
mlp_candidates=[]
def run_mlp_candidate(name, hidden=16, activation='relu', dropout=0.0, lr=.003, opt='Adam', batch=16):
    model=MLP(window,len(feature_cols),hidden,activation,dropout)
    model,pred,ep,elapsed,hist=fit_torch(model,Xtr,ytr,Xv,yv,lr,opt,batch,epochs=180,patience=25,seed=SEED)
    m=metric_scaled(sy,yv,pred)
    rec={'name':name,'model':model,'metrics':m,'epochs':ep,'elapsed':elapsed,'history':hist,'hidden':hidden,'activation':activation,'dropout':dropout,'lr':lr,'optimizer':opt,'batch':batch}
    mlp_candidates.append(rec)
    return rec

# Fixed base for controlled comparisons
base=run_mlp_candidate('MLP_base',hidden=16,activation='relu',dropout=0,lr=.003,opt='Adam',batch=16)
# E2 width
w8=run_mlp_candidate('MLP_hidden8',hidden=8)
w32=run_mlp_candidate('MLP_hidden32',hidden=32)
exp_add('E2','Bagaimana ukuran hidden layer memengaruhi generalisasi MLP?','Hidden layer 8 vs 16 vs 32 neuron',f"Validation MAE: 8={w8['metrics']['MAE']:.2f}; 16={base['metrics']['MAE']:.2f}; 32={w32['metrics']['MAE']:.2f} (satuan output)",'Pilih lebar berdasarkan error validation, bukan kompleksitas terbesar. Perbedaan mengindikasikan sensitivitas kapasitas model pada data kecil.')
# E3 activation
act_tanh=run_mlp_candidate('MLP_tanh',hidden=16,activation='tanh')
exp_add('E3','Apakah fungsi aktivasi memengaruhi performa MLP?','ReLU vs tanh pada arsitektur dan parameter lain yang sama',f"Validation MAE: ReLU={base['metrics']['MAE']:.2f}; tanh={act_tanh['metrics']['MAE']:.2f}",'Aktivasi dipilih berdasarkan validasi; ReLU dan tanh dapat menghasilkan optimisasi yang berbeda.')
# E4 optimizer
opt_rms=run_mlp_candidate('MLP_RMSprop',hidden=16,opt='RMSprop')
exp_add('E4','Bagaimana optimizer memengaruhi konvergensi MLP?','Adam vs RMSprop dengan learning rate dan batch sama',f"Validation MAE: Adam={base['metrics']['MAE']:.2f}; RMSprop={opt_rms['metrics']['MAE']:.2f}; best epochs {base['epochs']} vs {opt_rms['epochs']}",'Pilih optimizer dengan error validation dan kestabilan training yang lebih sesuai; tidak ada optimizer yang selalu unggul.')
# E5 learning rate
lr001=run_mlp_candidate('MLP_lr0001',hidden=16,lr=.001)
lr01=run_mlp_candidate('MLP_lr001',hidden=16,lr=.01)
exp_add('E5','Bagaimana learning rate memengaruhi training?','Adam learning rate 0.001 vs 0.003 vs 0.01',f"Validation MAE: 0.001={lr001['metrics']['MAE']:.2f}; 0.003={base['metrics']['MAE']:.2f}; 0.01={lr01['metrics']['MAE']:.2f}",'Learning rate mengubah kecepatan dan stabilitas optimisasi. Gunakan nilai dengan error validation terbaik dan kurva yang stabil.')
# E6 batch size
batch32=run_mlp_candidate('MLP_batch32',hidden=16,batch=32)
batch64=run_mlp_candidate('MLP_batch64',hidden=16,batch=64)
exp_add('E6','Bagaimana batch size memengaruhi hasil dan durasi training?','Batch size 16 vs 32 vs 64',f"Validation MAE: 16={base['metrics']['MAE']:.2f}; 32={batch32['metrics']['MAE']:.2f}; 64={batch64['metrics']['MAE']:.2f}",'Batch size memengaruhi variasi gradien dan durasi. Pertimbangkan error validation dan efisiensi waktu bersama-sama.')
# E7 dropout
drop20=run_mlp_candidate('MLP_dropout02',hidden=16,dropout=.2)
exp_add('E7','Apakah dropout membantu mengendalikan overfitting?','Dropout 0.0 vs 0.2',f"Validation MAE: dropout 0={base['metrics']['MAE']:.2f}; dropout .2={drop20['metrics']['MAE']:.2f}",'Dropout tidak selalu meningkatkan hasil pada dataset kecil; keputusan mengikuti error validation dan gap train-validation.')

# E8 LSTM vs GRU
rnn_candidates=[]
def run_rnn_candidate(name, kind='LSTM', window_override=4, hidden=16, dropout=0.0, lr=.003, batch=16):
    ss,sxx,syy,cc=build_arrays(window_override)
    (a,b,_),(c,d,_),(e,f,_)=ss
    model=SeqNet(len(feature_cols),kind,hidden,dropout)
    model,pred,ep,elapsed,hist=fit_torch(model,a,b,c,d,lr,'Adam',batch,epochs=200,patience=28,seed=SEED)
    m=metric_scaled(syy,d,pred)
    rec={'name':name,'kind':kind,'window':window_override,'model':model,'metrics':m,'epochs':ep,'elapsed':elapsed,'history':hist,'hidden':hidden,'dropout':dropout,'lr':lr,'batch':batch,'scaler_x':sxx,'scaler_y':syy,'splits':ss,'counts':cc}
    rnn_candidates.append(rec); return rec
lstm4=run_rnn_candidate('LSTM_window4','LSTM',4)
gru4=run_rnn_candidate('GRU_window4','GRU',4)
exp_add('E8','Apakah LSTM dan GRU memiliki performa generalisasi berbeda?','LSTM vs GRU dengan window 4 kuartal dan hidden size 16',f"Validation MAE: LSTM={lstm4['metrics']['MAE']:.2f}; GRU={gru4['metrics']['MAE']:.2f}",'Arsitektur recurrent dibandingkan pada window dan fitur yang sama; pemilihan mempertimbangkan error, waktu, dan kompleksitas.')

# E9 window length sensitivity with GRU
w2=run_rnn_candidate('GRU_window2','GRU',2)
w8seq=run_rnn_candidate('GRU_window8','GRU',8)
exp_add('E9','Bagaimana panjang window historis memengaruhi peramalan?','GRU dengan 2 vs 4 vs 8 kuartal histori',f"Validation MAE: window2={w2['metrics']['MAE']:.2f}; window4={gru4['metrics']['MAE']:.2f}; window8={w8seq['metrics']['MAE']:.2f}",'Window lebih panjang memberi konteks tambahan tetapi meningkatkan dimensi/kompleksitas; gunakan validasi untuk memilih window.')

# E10 RF depth sensitivity
rf_candidates=[]
Xtrflat=Xtr.reshape(len(Xtr),-1); Xvflat=Xv.reshape(len(Xv),-1)
for depth in [4,None]:
    rf=RandomForestRegressor(n_estimators=300,max_depth=depth,min_samples_leaf=1,max_features=1.0,random_state=SEED,n_jobs=1)
    t0=time.time(); rf.fit(Xtrflat,ytr); elapsed=time.time()-t0
    pred=rf.predict(Xvflat); m=metric_scaled(sy,yv,pred)
    rf_candidates.append({'name':f'RF_depth_{depth}','model':rf,'metrics':m,'elapsed':elapsed,'depth':depth})
rf_best=min(rf_candidates,key=lambda r:r['metrics']['MAE'])
exp_add('E10','Bagaimana pembatasan kedalaman pohon memengaruhi generalisasi baseline?','Random Forest max_depth=4 vs tidak dibatasi; min_samples_leaf disesuaikan',f"Validation MAE: depth4={rf_candidates[0]['metrics']['MAE']:.2f}; depth=None={rf_candidates[1]['metrics']['MAE']:.2f}",'Kedalaman mengatur fleksibilitas pohon. Baseline dipilih berdasarkan validation MAE.')

# Choose MLP on validation across candidate trials
mlp_best=min(mlp_candidates,key=lambda r:r['metrics']['MAE'])
# main RNN variants fixed window4 for test comparison. Keep LSTM and GRU (same window).

# Final refit on train+validation using raw (unscaled) sequences; test held out once
Xraw,yraw,periodsraw=make_sequences(raw,window)
raw_splits,raw_counts=split_arrays(Xraw,yraw,periodsraw)
(Xtr_raw,ytr_raw,ptr_raw),(Xv_raw,yv_raw,pv_raw),(Xte_raw,yte_raw,pte_raw)=raw_splits
Xtv_raw=np.concatenate([Xtr_raw,Xv_raw]); ytv_raw=np.concatenate([ytr_raw,yv_raw])
sx_final=StandardScaler().fit(Xtv_raw.reshape(-1,Xtv_raw.shape[-1])); sy_final=StandardScaler().fit(ytv_raw.reshape(-1,1))
Xtv_s=sx_final.transform(Xtv_raw.reshape(-1,Xtv_raw.shape[-1])).reshape(Xtv_raw.shape).astype(np.float32)
Xte_s=sx_final.transform(Xte_raw.reshape(-1,Xte_raw.shape[-1])).reshape(Xte_raw.shape).astype(np.float32)
ytv_s=sy_final.transform(ytv_raw.reshape(-1,1)).ravel().astype(np.float32)
yte_s=sy_final.transform(yte_raw.reshape(-1,1)).ravel().astype(np.float32)

# RF refit
rf_final=RandomForestRegressor(n_estimators=300,max_depth=rf_best['depth'],min_samples_leaf=1,max_features=1.0,random_state=SEED,n_jobs=1)
t0=time.time(); rf_final.fit(Xtv_s.reshape(len(Xtv_s),-1),ytv_s); rf_time=time.time()-t0
rf_pred_s=rf_final.predict(Xte_s.reshape(len(Xte_s),-1))

# MLP refit selected settings; use epoch count from validation best
mlp_final=MLP(window,len(feature_cols),mlp_best['hidden'],mlp_best['activation'],mlp_best['dropout'])
def fit_fixed(model,X,y,lr,opt,batch,epochs,seed=SEED):
    torch.manual_seed(seed)
    ds=TensorDataset(torch.tensor(X,dtype=torch.float32),torch.tensor(y.reshape(-1,1),dtype=torch.float32))
    gen=torch.Generator(); gen.manual_seed(seed)
    loader=DataLoader(ds,batch_size=min(batch,len(ds)),shuffle=True,generator=gen)
    optim={'Adam':torch.optim.Adam,'RMSprop':torch.optim.RMSprop,'SGD':torch.optim.SGD}[opt](model.parameters(),lr=lr)
    lossfn=nn.MSELoss(); t=time.time()
    for ep in range(max(1,epochs)):
        model.train()
        for xb,yb in loader:
            optim.zero_grad(); loss=lossfn(model(xb),yb); loss.backward(); optim.step()
    model.eval(); return model,time.time()-t
mlp_final,mlp_time=fit_fixed(mlp_final,Xtv_s,ytv_s,mlp_best['lr'],mlp_best['optimizer'],mlp_best['batch'],mlp_best['epochs'])
with torch.no_grad(): mlp_pred_s=mlp_final(torch.tensor(Xte_s,dtype=torch.float32)).numpy().ravel()

# LSTM/GRU refit same window 4, epochs from validation best
lstm_final=SeqNet(len(feature_cols),'LSTM',16,0.0)
lstm_final,lstm_time=fit_fixed(lstm_final,Xtv_s,ytv_s,.003,'Adam',16,lstm4['epochs'])
with torch.no_grad(): lstm_pred_s=lstm_final(torch.tensor(Xte_s,dtype=torch.float32)).numpy().ravel()
gru_final=SeqNet(len(feature_cols),'GRU',16,0.0)
gru_final,gru_time=fit_fixed(gru_final,Xtv_s,ytv_s,.003,'Adam',16,gru4['epochs'])
with torch.no_grad(): gru_pred_s=gru_final(torch.tensor(Xte_s,dtype=torch.float32)).numpy().ravel()

# Evaluate in original target units
actual=inverse_y(sy_final,yte_s)
model_predictions={
    'Random Forest':inverse_y(sy_final,rf_pred_s),
    'MLP/ANN':inverse_y(sy_final,mlp_pred_s),
    'LSTM':inverse_y(sy_final,lstm_pred_s),
    'GRU':inverse_y(sy_final,gru_pred_s),
}
model_times={'Random Forest':rf_time,'MLP/ANN':mlp_time,'LSTM':lstm_time,'GRU':gru_time}
# Directional accuracy evaluates whether predicted GDP change has the same sign as actual QoQ change.
period_to_idx={p:i for i,p in enumerate(raw['period'])}
previous_actual=np.array([raw['realgdp'].iloc[period_to_idx[p]-1] for p in pte_raw],dtype=float)
actual_direction=np.sign(actual-previous_actual)
results=[]
for name,pred in model_predictions.items():
    m=metrics(actual,pred)
    directional=float(np.mean(np.sign(pred-previous_actual)==actual_direction))
    relative_mae=float(m['MAE']/np.mean(actual)*100)
    results.append({'Model':name,'MAE':m['MAE'],'RMSE':m['RMSE'],'R2':m['R2'],'Bias':m['Bias'],'Relative_MAE_pct':relative_mae,'Directional_Accuracy':directional,'Waktu_training_detik':model_times[name]})
results_df=pd.DataFrame(results)
results_df.to_csv(ROOT/'outputs/metrics/model_comparison.csv',index=False)

# Prediction detail
pred_df=pd.DataFrame({'Period':pte_raw,'Previous_realGDP':previous_actual,'Actual_realGDP':actual})
for n,p in model_predictions.items(): pred_df[n]=p
pred_df.to_csv(ROOT/'outputs/metrics/test_predictions.csv',index=False)

# Experiment log
exp_df=pd.DataFrame(experiments)
exp_df.to_csv(ROOT/'experiments/experiment_log.csv',index=False)

# Validation candidate scores and training histories
candidate_rows=[]
for c in mlp_candidates:
    candidate_rows.append({'Experiment':'MLP','Config':c['name'],'MAE_val':c['metrics']['MAE'],'RMSE_val':c['metrics']['RMSE'],'R2_val':c['metrics']['R2'],'Best_epoch':c['epochs'],'Training_time_sec':c['elapsed']})
for c in rnn_candidates:
    candidate_rows.append({'Experiment':c['kind'],'Config':c['name'],'MAE_val':c['metrics']['MAE'],'RMSE_val':c['metrics']['RMSE'],'R2_val':c['metrics']['R2'],'Best_epoch':c['epochs'],'Training_time_sec':c['elapsed']})
for c in rf_candidates:
    candidate_rows.append({'Experiment':'RandomForest','Config':c['name'],'MAE_val':c['metrics']['MAE'],'RMSE_val':c['metrics']['RMSE'],'R2_val':c['metrics']['R2'],'Best_epoch':'-','Training_time_sec':c['elapsed']})
pd.DataFrame(candidate_rows).to_csv(ROOT/'experiments/validation_candidates.csv',index=False)

# Save reproducible artifacts and metadata
joblib.dump(rf_final,ROOT/'models/random_forest.joblib')
for name,model in [('mlp',mlp_final),('lstm',lstm_final),('gru',gru_final)]:
    torch.save({'state_dict':model.state_dict(),'window':window,'feature_cols':feature_cols,'target':TARGET,'seed':SEED,'model':name},ROOT/f'models/{name}.pt')
joblib.dump({'x_scaler':sx_final,'y_scaler':sy_final,'feature_cols':feature_cols,'window':window,'target':TARGET},ROOT/'models/scalers.joblib')
metadata={
    'dataset':'statsmodels.datasets.macrodata','n_obs':int(len(raw)),'n_features':int(raw.shape[1]),'period_start':raw.period.iloc[0],'period_end':raw.period.iloc[-1],
    'window_quarters':window,'input_features':feature_cols,'target':TARGET,'split_counts':{'train':raw_counts[0],'validation':raw_counts[1],'test':raw_counts[2]},
    'split_method':'chronological 70%/15%/15%','seed':SEED,'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'sklearn':__import__('sklearn').__version__,'torch':torch.__version__,
    'mlp_selected':{k:mlp_best[k] for k in ['name','hidden','activation','dropout','lr','optimizer','batch','epochs']},
    'rf_selected':{'max_depth':rf_best['depth'],'n_estimators':300},
    'rnn_selected':{'LSTM_hidden':16,'GRU_hidden':16,'epochs_LSTM':lstm4['epochs'],'epochs_GRU':gru4['epochs'],'optimizer':'Adam','learning_rate':.003},
    'results':results,
    'note':'The dataset ends in 2009Q3; results are a retrospective benchmark, not a current macroeconomic forecast.'
}
(ROOT/'outputs/metrics/run_metadata.json').write_text(json.dumps(metadata,indent=2,default=str),encoding='utf-8')

# Export EDA / data quality summary
quality={
 'rows':int(len(raw)), 'columns':14, 'missing_values_total':int(raw.drop(columns=['gdp_growth_qoq_pct'],errors='ignore').isna().sum().sum()), 'export_columns_after_enrichment':int(len(raw.columns)), 'duplicate_rows':int(raw.duplicated().sum()),
 'start_period':raw.period.iloc[0], 'end_period':raw.period.iloc[-1], 'target_min':float(raw.realgdp.min()), 'target_max':float(raw.realgdp.max()),
 'target_mean':float(raw.realgdp.mean()), 'target_std':float(raw.realgdp.std()),
 'train_targets':f"{ptr_raw[0]}–{ptr_raw[-1]}", 'validation_targets':f"{pv_raw[0]}–{pv_raw[-1]}", 'test_targets':f"{pte_raw[0]}–{pte_raw[-1]}"
}
(ROOT/'outputs/metrics/data_quality_summary.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')

# Figure 1 time series
plt.figure(figsize=(10,4.8)); plt.plot(raw.period_end,raw.realgdp,linewidth=1.7); plt.title('US Real GDP per Quarter (1959Q1–2009Q3)'); plt.xlabel('Quarter'); plt.ylabel('Real GDP (billions of chained 2005 US$, SAAR)'); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/01_real_gdp_series.png',dpi=180); plt.close()
# Figure 2 actual vs predictions
plt.figure(figsize=(11,5.5)); x=np.arange(len(actual)); plt.plot(x,actual,label='Actual',linewidth=2); 
for n,p in model_predictions.items(): plt.plot(x,p,label=n,linewidth=1.2,alpha=.9)
plt.xticks(x,pte,rotation=60,ha='right',fontsize=7); plt.title('Test Set: Actual vs One-Quarter-Ahead Predictions'); plt.xlabel('Target quarter'); plt.ylabel('Real GDP'); plt.legend(ncol=3); plt.grid(alpha=.2); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/02_actual_vs_predicted.png',dpi=180); plt.close()
# Figure 3 metric comparison
plt.figure(figsize=(8.5,4.8)); plt.bar(results_df['Model'],results_df['MAE']); plt.title('Test MAE by Model (lower is better)'); plt.ylabel('MAE (billion chained 2005 US$)'); plt.xticks(rotation=15); plt.grid(axis='y',alpha=.25); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/03_mae_comparison.png',dpi=180); plt.close()
# Figure 4 RMSE
plt.figure(figsize=(8.5,4.8)); plt.bar(results_df['Model'],results_df['RMSE']); plt.title('Test RMSE by Model (lower is better)'); plt.ylabel('RMSE (billion chained 2005 US$)'); plt.xticks(rotation=15); plt.grid(axis='y',alpha=.25); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/04_rmse_comparison.png',dpi=180); plt.close()
# Figure 5 residuals best model
best_name=results_df.sort_values('MAE').iloc[0]['Model']; best_pred=model_predictions[best_name]; residual=actual-best_pred
plt.figure(figsize=(8.5,4.8)); plt.axhline(0,color='black',linewidth=1); plt.scatter(best_pred,residual,alpha=.8); plt.title(f'Residual Analysis - {best_name}'); plt.xlabel('Predicted Real GDP'); plt.ylabel('Actual - Predicted'); plt.grid(alpha=.2); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/05_residuals.png',dpi=180); plt.close()
# Figure 6 RF feature importance (flattened lag variables)
imp=rf_final.feature_importances_; labs=[f"lag{window-i}_{f}" for i in range(window) for f in feature_cols]
ix=np.argsort(imp)[-15:]
plt.figure(figsize=(9,5.5)); plt.barh([labs[i] for i in ix],imp[ix]); plt.title('Random Forest: Top 15 Lagged Feature Importances'); plt.xlabel('Impurity-based importance'); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/06_rf_importance.png',dpi=180); plt.close()
# Figure 7 experiment validation MLP
mdf=pd.DataFrame([{'Config':c['name'],'MAE_val':c['metrics']['MAE']} for c in mlp_candidates]).sort_values('MAE_val')
plt.figure(figsize=(9,4.8)); plt.barh(mdf.Config,mdf.MAE_val); plt.title('MLP Configuration Comparison on Validation Set'); plt.xlabel('MAE validation'); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/07_mlp_validation.png',dpi=180); plt.close()
# Figure 8 quarterly GDP growth
raw['gdp_growth_qoq_pct']=raw['realgdp'].pct_change()*100
plt.figure(figsize=(10,4.5)); plt.plot(raw.period_end,raw.gdp_growth_qoq_pct,linewidth=1.1); plt.axhline(0,color='black',linewidth=.8); plt.title('Quarter-over-Quarter Real GDP Growth'); plt.xlabel('Quarter'); plt.ylabel('Growth (%)'); plt.grid(alpha=.2); plt.tight_layout(); plt.savefig(ROOT/'outputs/figures/08_gdp_growth.png',dpi=180); plt.close()
# Figure 9 feature correlation matrix
corr=raw[feature_cols].corr()
fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(corr.values,aspect='auto',vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(feature_cols))); ax.set_yticks(range(len(feature_cols))); ax.set_xticklabels(feature_cols,rotation=60,ha='right',fontsize=7); ax.set_yticklabels(feature_cols,fontsize=7); ax.set_title('Correlation Matrix of Macroeconomic Variables'); fig.colorbar(im,ax=ax,fraction=.046,pad=.04); fig.tight_layout(); fig.savefig(ROOT/'outputs/figures/09_correlation_matrix.png',dpi=180); plt.close(fig)
# Residuals for selected model
resid_df=pd.DataFrame({'Period':pte_raw,'Actual':actual,'Predicted':best_pred,'Residual_actual_minus_predicted':actual-best_pred})
resid_df.to_csv(ROOT/'outputs/metrics/best_model_residuals.csv',index=False)

# Export EDA / data quality summary
quality={
 'rows':int(len(raw)), 'columns':14, 'missing_values_total':int(raw.drop(columns=['gdp_growth_qoq_pct'],errors='ignore').isna().sum().sum()), 'export_columns_after_enrichment':int(len(raw.columns)), 'duplicate_rows':int(raw.duplicated().sum()),
 'start_period':raw.period.iloc[0], 'end_period':raw.period.iloc[-1], 'target_min':float(raw.realgdp.min()), 'target_max':float(raw.realgdp.max()),
 'target_mean':float(raw.realgdp.mean()), 'target_std':float(raw.realgdp.std()),
 'train_targets':f"{ptr[0]}–{ptr[-1]}", 'validation_targets':f"{pv[0]}–{pv[-1]}", 'test_targets':f"{pte[0]}–{pte[-1]}"
}
(ROOT/'outputs/metrics/data_quality_summary.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')

# Test metric report
print('DATA',quality)
print('COUNTS',raw_counts)
print('MLP SELECTED', {k:mlp_best[k] for k in ['name','hidden','activation','dropout','lr','optimizer','batch','epochs']})
print('RF SELECTED',rf_best['name'])
print(results_df.to_string(index=False))
print('BEST',best_name)
print('EXP',exp_df[['Kode','Hasil aktual']].to_string(index=False))
