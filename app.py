import os, sqlite3, csv, io
from flask import Flask, render_template, request, redirect, Response, jsonify
import numpy as np
from sklearn.linear_model import LogisticRegression
app=Flask(__name__)
DB=os.getenv('DB_PATH','patients.db')
rng=np.random.default_rng(42)
X=np.column_stack([rng.integers(18,91,3000),rng.integers(1,22,3000),rng.integers(0,6,3000)])
p=1/(1+np.exp(-(-4+X[:,0]*.025+X[:,1]*.08+X[:,2]*.45)))
model=LogisticRegression(max_iter=1000).fit(X,rng.binomial(1,p))
def db():
 c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; return c
with db() as c:
 c.execute('CREATE TABLE IF NOT EXISTS patients(id INTEGER PRIMARY KEY, name TEXT, age INTEGER, stay INTEGER, prior INTEGER, appointment TEXT)')
 c.execute('CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY)')
 if not c.execute("SELECT 1 FROM metadata WHERE key='seed'").fetchone():
  c.executemany('INSERT INTO patients(name,age,stay,prior,appointment) VALUES(?,?,?,?,?)',[(f'Demo Patient {i+1:02}',int(a),int(s),int(v),'') for i,(a,s,v) in enumerate(X[:24])]); c.execute("INSERT INTO metadata VALUES('seed')")
@app.get('/')
def home():
 with db() as c: rows=[dict(r) for r in c.execute('SELECT * FROM patients ORDER BY id DESC')]
 for r in rows: r['score']=round(float(model.predict_proba([[r['age'],r['stay'],r['prior']]])[0,1])*100)
 return render_template('index.html',rows=rows,avg=round(sum(r['stay'] for r in rows)/max(1,len(rows)),1),priority=sum(r['score']>=50 for r in rows),appointments=sum(bool(r['appointment']) for r in rows))
@app.post('/save')
def save():
 try:
  name=request.form['name'].strip(); age=int(request.form['age']); stay=int(request.form['stay']); prior=int(request.form['prior']); appointment=request.form.get('appointment',''); ident=request.form.get('id','')
  if not name or len(name)>80 or not 18<=age<=120 or not 1<=stay<=365 or not 0<=prior<=100: raise ValueError()
 except (ValueError,KeyError): return 'Invalid demo record',400
 with db() as c:
  if ident: c.execute('UPDATE patients SET name=?,age=?,stay=?,prior=?,appointment=? WHERE id=?',(name,age,stay,prior,appointment,ident))
  else: c.execute('INSERT INTO patients(name,age,stay,prior,appointment) VALUES(?,?,?,?,?)',(name,age,stay,prior,appointment))
 return redirect('/')
@app.post('/delete/<int:ident>')
def delete(ident):
 with db() as c: c.execute('DELETE FROM patients WHERE id=?',(ident,))
 return redirect('/')
@app.get('/export')
def export():
 out=io.StringIO(); w=csv.writer(out); w.writerow(['id','name','age','stay','prior','appointment'])
 with db() as c:
  for r in c.execute('SELECT * FROM patients'): w.writerow([("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v) for v in r])
 return Response(out.getvalue(),mimetype='text/csv',headers={'Content-Disposition':'attachment; filename=demo-patients.csv'})
@app.get('/health')
def health(): return jsonify(status='ok')
if __name__=='__main__': app.run(port=int(os.getenv('PORT',5000)))
