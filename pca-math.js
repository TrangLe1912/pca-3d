/* PCA for finite numeric tables. Covariance and Z-score use population (1/N)
   normalization so reconstruction SSE/N equals the sum of discarded eigenvalues. */
(function (root) {
  'use strict';
  function eigensymmetric(matrix) {
    const n = matrix.length, a = matrix.map(r => r.slice());
    const v = Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => +(i === j)));
    const scale = Math.max(1, ...a.flat().map(Math.abs));
    for (let iter = 0; iter < 100 * n * n; iter++) {
      let p = 0, q = 1, largest = 0;
      for (let i=0;i<n;i++) for (let j=i+1;j<n;j++) {
        if (Math.abs(a[i][j]) > largest) { largest = Math.abs(a[i][j]); p=i; q=j; }
      }
      if (largest < 1e-13 * scale) break;
      const theta = 0.5 * Math.atan2(2*a[p][q], a[q][q]-a[p][p]);
      const c=Math.cos(theta), s=Math.sin(theta), app=a[p][p], aqq=a[q][q], apq=a[p][q];
      for(let k=0;k<n;k++) if(k!==p && k!==q) {
        const x=a[k][p], y=a[k][q];
        a[k][p]=a[p][k]=c*x-s*y; a[k][q]=a[q][k]=s*x+c*y;
      }
      a[p][p]=c*c*app-2*s*c*apq+s*s*aqq;
      a[q][q]=s*s*app+2*s*c*apq+c*c*aqq; a[p][q]=a[q][p]=0;
      for(let k=0;k<n;k++) {
        const x=v[k][p], y=v[k][q]; v[k][p]=c*x-s*y; v[k][q]=s*x+c*y;
      }
    }
    return Array.from({length:n}, (_,j) => {
      const vector=v.map(r=>r[j]);
      const pivot=vector.reduce((best,x,i)=>Math.abs(x)>Math.abs(vector[best])?i:best,0);
      const sign=vector[pivot]<0?-1:1;
      return {value:Math.max(0,a[j][j]),vector:vector.map(x=>x*sign)};
    }).sort((a,b)=>b.value-a.value);
  }
  function fit(rows, standardize=true) {
    if(rows.length<2 || !rows[0].length || rows.some(r=>r.length!==rows[0].length || r.some(x=>!Number.isFinite(x)))) throw Error('Dữ liệu PCA không hợp lệ.');
    const n=rows.length,d=rows[0].length;
    const means=Array(d).fill(0),std=Array(d).fill(0);
    rows.forEach(r=>r.forEach((x,j)=>means[j]+=x/n));
    rows.forEach(r=>r.forEach((x,j)=>std[j]+=(x-means[j])**2/n));
    for(let j=0;j<d;j++) std[j]=Math.sqrt(std[j]);
    const scales=std.map(x=>standardize && x>1e-12?x:1);
    const centered=rows.map(r=>r.map((x,j)=>(x-means[j])/scales[j]));
    const cov=Array.from({length:d},()=>Array(d).fill(0));
    centered.forEach(r=>{for(let i=0;i<d;i++)for(let j=0;j<d;j++)cov[i][j]+=r[i]*r[j]/n;});
    const pairs=eigensymmetric(cov),values=pairs.map(p=>p.value),vectors=pairs.map(p=>p.vector);
    const total=values.reduce((a,b)=>a+b,0);
    const ratios=values.map(x=>total?x/total:0);
    const scores=centered.map(r=>vectors.map(v=>r.reduce((s,x,j)=>s+x*v[j],0)));
    return {n,d,means,std,scales,cov,values,vectors,ratios,scores,centered,standardize};
  }
  function reconstruct(model,index,k) {
    return model.means.map((m,j)=>m+model.scales[j]*model.scores[index].slice(0,k).reduce((s,z,l)=>s+z*model.vectors[l][j],0));
  }
  const api={fit,reconstruct,eigensymmetric};
  if(typeof module!=='undefined' && module.exports) module.exports=api;
  else root.PCAMath=api;
})(typeof window!=='undefined'?window:globalThis);
