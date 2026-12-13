# Construct the authors' zero-artificial-masking input in batches to fit Colab RAM.
import torch, numpy as np, pandas as pd, duckdb, os
from pathlib import Path
import app
assert torch.cuda.is_available()
app.set_seed(1024)
config = dict(app.CONFIG,model='iTransformer',missing_rate=0.,n_steps=480,n_features=6,patch_len=16,OT=1)
db=duckdb.connect(config={'threads':2,'memory_limit':'2GB'})
db.execute("CREATE VIEW training AS SELECT * FROM read_parquet('/content/frn-data/train.parquet')")
keys='store_id,product_id,dt'
assert db.sql('SELECT count(*) FROM (SELECT store_id,product_id FROM training GROUP BY 1,2 HAVING count(*)=90)').fetchone()[0]==50000
x=np.empty((150000,30,16,6),dtype=np.float32)
offset=0
for start in range(0,898,32):
    table=db.sql(f'SELECT hours_sale,hours_stock_status,discount,holiday_flag,precpt,avg_temperature FROM training WHERE store_id BETWEEN {start} AND {start+31} ORDER BY {keys}').df()
    n=len(table)//30
    if not n: continue
    batch=x[offset:offset+n]
    hourly=np.stack(table.hours_sale)[:,6:22]
    mask=np.stack(table.hours_stock_status)[:,6:22]
    batch[...,0]=np.where(mask==1,np.nan,hourly).reshape(n,30,16)
    cov=table[['discount','holiday_flag','precpt','avg_temperature']].to_numpy().reshape(n,30,4)
    batch[...,1:5]=(cov/(cov.max(axis=1,keepdims=True)+0.1))[:,:,None,:]
    batch[...,5]=np.arange(16)/15
    offset+=n
assert offset==150000
del table,batch,hourly,mask,cov
x=x.reshape(-1,480,6)
print('Training iTransformer on',x.shape,flush=True)
model=app.load_model(config)
model.fit({'X':x})
out=Path('demand')
out.mkdir(exist_ok=True)
torch.save(model.model.state_dict(),out/'itransformer.pt')
values=[]
for start in range(0,len(x),2048):
    filled=model.predict({'X':x[start:start+2048]})['imputation'][...,0]
    values.append(np.maximum(filled,0).reshape(-1,16).sum(axis=1))
del x
daily=np.concatenate(values)
assert len(daily)==4500000 and np.isfinite(daily).all()
df=db.sql('SELECT * EXCLUDE (hours_sale,hours_stock_status), list_sum(hours_sale[1:6])+list_sum(hours_sale[23:24]) AS other_hours FROM training ORDER BY '+keys).df()
df['sale_amount_pred']=daily+df.pop('other_hours')
df.to_parquet(out/'demand.parquet',index=False)
print('Recovered',len(df),'daily targets',df.sale_amount.mean(),df.sale_amount_pred.mean())
