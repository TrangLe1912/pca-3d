'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const pca=require('../pca-math.js');
const context={window:{}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../student-data.js'),'utf8'),context);
const rows=Array.from(context.window.STUDENT_ROWS,r=>Array.from(r.slice(1,5)));
assert.equal(rows.length,6607);assert(rows.every(r=>r.length===4));
// Independent NumPy np.linalg.eigvalsh(X_centered.T @ X_centered / N), descending.
const fixtures=[
 {scaled:false,values:[207.50275213,133.17629344,35.85105760,2.15313753]},
 {scaled:true,values:[1.03727720,1.01894857,0.98935843,0.95441581]},
];
for(const expected of fixtures){
 const m=pca.fit(rows,expected.scaled);
 m.values.forEach((v,j)=>assert(Math.abs(v-expected.values[j])<1e-8,'NumPy eigenvalue agreement'));
 for(let i=0;i<4;i++)for(let j=0;j<4;j++){
  const dot=m.vectors[i].reduce((s,x,k)=>s+x*m.vectors[j][k],0);
  assert(Math.abs(dot-(i===j?1:0))<1e-10,'orthonormal basis');
 }
 for(let k=1;k<=4;k++){
  let err=0;
  rows.forEach((r,i)=>{const hat=pca.reconstruct(m,i,k);r.forEach((x,j)=>err+=((x-hat[j])/m.scales[j])**2/rows.length);});
  assert(Math.abs(err-m.values.slice(k).reduce((a,b)=>a+b,0))<1e-8,'reconstruction loss equals discarded spectrum');
 }
 for(const i of [0,1,512,6606]){
  const hat=pca.reconstruct(m,i,4);hat.forEach((x,j)=>assert(Math.abs(x-rows[i][j])<1e-9,'full-dimensional recovery'));
 }
 console.log('PASS:',expected.scaled?'Z-score':'Centered','spectrum, orthogonality, reconstruction k=1..4');
}
const constant=pca.fit([[2,2,2,2],[2,2,2,2]],true);
assert(constant.values.every(x=>x===0));
assert.throws(()=>pca.fit([[1,2],[1,NaN]]));
console.log('PASS: constant inputs and non-finite input rejection');
