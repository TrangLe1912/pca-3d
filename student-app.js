(function () {
  'use strict';
  const $=id=>document.getElementById(id);
  if(!window.STUDENT_ROWS || !window.PCAMath){$('load-error').hidden=false;$('load-error').textContent='Chưa tải được dữ liệu hoặc bộ tính PCA. Hãy tải lại trang.';return;}
  const features=['Hours_Studied','Attendance','Previous_Scores','Sleep_Hours'];
  const rows=window.STUDENT_ROWS.filter(r=>r.length===6 && r.every(Number.isFinite));
  const X=rows.map(r=>r.slice(1,5));
  const pct=x=>(100*x).toFixed(1)+'%';
  const f=(x,d=3)=>Math.abs(x)<0.5*10**(-d)?(0).toFixed(d):x.toFixed(d);
  const pcColors=['#087b67','#b65e08','#be3455','#7c3aed'];
  let model,step=0,selected=0,indices=[],yaw=-0.58,pitch=0.35,zoom=1,drag=null,hit3=[],hit2=[],dragMoved=false;
  const rawModel=PCAMath.fit(X,false),scaledModel=PCAMath.fit(X,true);
  const scoreMin=Math.min(...rows.map(r=>r[5])),scoreMax=Math.max(...rows.map(r=>r[5]));
  const exam=rows.map(r=>r[5]);
  // Thang màu cắt theo phân vị 1–99% để một vài giá trị cực trị (vd. Exam_Score = 101) không dồn màu
  const sortedExam=exam.slice().sort((a,b)=>a-b),q=p=>sortedExam[Math.round(p*(sortedExam.length-1))];
  const colorLo=q(0.01),colorHi=q(0.99),over100=exam.filter(x=>x>100).length;
  const N=X.length,D=4,mpLo=(1-Math.sqrt(D/N))**2,mpHi=(1+Math.sqrt(D/N))**2;
  const fmtSigned=x=>(x<0?'− ':'+ ')+f(Math.abs(x));
  function pearson(a,b){const n=a.length;let ma=0,mb=0;for(let i=0;i<n;i++){ma+=a[i];mb+=b[i];}ma/=n;mb/=n;let sab=0,saa=0,sbb=0;for(let i=0;i<n;i++){const da=a[i]-ma,db=b[i]-mb;sab+=da*db;saa+=da*da;sbb+=db*db;}return saa>0&&sbb>0?sab/Math.sqrt(saa*sbb):0;}
  function pcExamCorr(m){return [0,1,2,3].map(j=>pearson(m.scores.map(s=>s[j]),exam));}
  const examCorr={raw:pcExamCorr(rawModel),z:pcExamCorr(scaledModel)};
  const corr=scaledModel.cov; // hiệp phương sai của Z-score (1/N) = ma trận tương quan Pearson
  let maxAbsCorr=0;for(let i=0;i<D;i++)for(let j=i+1;j<D;j++)maxAbsCorr=Math.max(maxAbsCorr,Math.abs(corr[i][j]));
  // Bootstrap độ ổn định hướng PC (seed cố định để kết quả lặp lại được)
  const BOOT=200;
  function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
  function bootstrap(m){
    const rand=mulberry32(20261208),ang=[[],[],[],[]];
    for(let b=0;b<BOOT;b++){
      const mu=Array(D).fill(0),ss=Array(D).fill(0),cov=Array.from({length:D},()=>Array(D).fill(0)),idx=new Int32Array(N);
      for(let i=0;i<N;i++){idx[i]=Math.floor(rand()*N);const r=X[idx[i]];for(let j=0;j<D;j++)mu[j]+=r[j]/N;}
      if(m.standardize){for(let i=0;i<N;i++){const r=X[idx[i]];for(let j=0;j<D;j++)ss[j]+=(r[j]-mu[j])**2/N;}}
      const sc=ss.map(v=>m.standardize&&v>1e-12?Math.sqrt(v):1);
      for(let i=0;i<N;i++){const r=X[idx[i]],c=r.map((x,j)=>(x-mu[j])/sc[j]);for(let a=0;a<D;a++)for(let c2=a;c2<D;c2++)cov[a][c2]+=c[a]*c[c2]/N;}
      for(let a=0;a<D;a++)for(let c2=0;c2<a;c2++)cov[a][c2]=cov[c2][a];
      const pairs=PCAMath.eigensymmetric(cov);
      for(let j=0;j<D;j++){const dot=Math.abs(pairs[j].vector.reduce((t,x,k)=>t+x*m.vectors[j][k],0));ang[j].push(Math.acos(Math.min(1,dot))*180/Math.PI);}
    }
    return ang.map(a=>{a.sort((x,y)=>x-y);return {median:a[Math.floor(a.length/2)],p90:a[Math.floor(0.9*(a.length-1))]};});
  }
  const stability=new Map();
  function getStability(m){if(!stability.has(m))stability.set(m,bootstrap(m));return stability.get(m);}
  function verdict(p90){return p90<10?['ok','Ổn định']:p90<30?['mid','Tương đối']:['bad','Không ổn định'];}
  function featureLikePCs(m){return m.vectors.map((v,j)=>{let i=0;v.forEach((x,k)=>{if(Math.abs(x)>Math.abs(v[i]))i=k;});return Math.abs(v[i])>0.95?`PC${j+1} ≈ ${features[i]}`:null;}).filter(Boolean);}
  function structureNote(m){
    if(m.standardize){
      const inside=m.values.every(v=>v>=mpLo&&v<=mpHi);
      const lam=m.values.map(v=>f(v,3)).join('; ');
      return inside
        ?`Đang bật Z-score: bốn λ (${lam}) đều nằm trong dải nhiễu Marchenko–Pastur [${f(mpLo,3)}; ${f(mpHi,3)}]. Đây là dải mà 4 cột hoàn toàn độc lập với N = ${N.toLocaleString('vi-VN')} cũng tạo ra. Không có hướng nào nổi trội: PCA không tìm thấy cấu trúc để nén, và hướng của các PC gần như tuỳ ý.`
        :`Đang bật Z-score: λ = ${lam}. Có λ nằm ngoài dải nhiễu [${f(mpLo,3)}; ${f(mpHi,3)}], nên dữ liệu có cấu trúc tương quan đáng kể.`;
    }
    const like=featureLikePCs(m),vars=features.map((n,j)=>`${n} ${f(m.std[j]**2,1)}`).join(', ');
    return `Đang tắt Z-score: ${like.length?like.join(', ')+'. ':''}PCA chủ yếu xếp lại các feature theo phương sai trong đơn vị đo (σ²: ${vars}). Tỷ lệ phương sai cao ở 2–3 PC đến từ thang đo, chưa phải từ cấu trúc ẩn. Đổi đơn vị (vd. phút thay vì giờ) sẽ đổi kết quả.`;
  }
  const meta=[
    {title:'Mỗi mẫu có bốn tọa độ',desc:'Bốn feature số của bộ dữ liệu: giờ học, chuyên cần, điểm trước và giờ ngủ. Bảng dưới là dữ liệu gốc; hai biểu đồ bên dưới chỉ là bản chiếu để quan sát, không phải không gian đầu vào 4D.',formula:'X = [Hours_Studied, Attendance, Previous_Scores, Sleep_Hours] ∈ ℝ^(N×4)',question:'Nếu chỉ vẽ ba feature gốc, mình đã bỏ qua thông tin gì?',answer:'Đã bỏ hoàn toàn feature thứ tư. PCA 4 chiều sử dụng cả bốn feature để tạo bốn PC; chọn ba PC là một phép giảm chiều khác với chọn ba cột gốc.'},
    {title:'Dịch tâm và cân bằng thang đo',desc:'Dịch tâm luôn được thực hiện. Bật/tắt Z-score để quan sát hệ số PC, thứ tự phương sai và hình chiếu thay đổi. Đơn vị lớn có thể làm một feature chi phối khi không chuẩn hóa.',formula:'Dịch tâm: xᶜⱼ = xⱼ − μⱼ ; Z-score: zⱼ = (xⱼ − μⱼ) / σⱼ',question:'Vì sao Attendance và Sleep_Hours không nên được so sánh chỉ bằng độ lớn số đo?',answer:'Các biến có thang đo khác nhau. Chuẩn hóa đưa mỗi biến không hằng về phương sai 1; việc chọn chuẩn hóa vẫn cần căn cứ ý nghĩa và mục tiêu của bài toán.'},
    {title:'Tìm đủ bốn trục PC',desc:'PCA tính ma trận hiệp phương sai 4×4 rồi tìm bốn hướng trực giao. PC1 giữ phương sai lớn nhất; mỗi PC tiếp theo giữ nhiều phương sai nhất trong không gian vuông góc với các PC trước.',formula:'C = Xᶜᵀ Xᶜ / N ; C vⱼ = λⱼ vⱼ ; scoreⱼ = Xᶜ vⱼ',question:'PC1 có phải là một feature gốc được đổi tên không?',answer:'Về định nghĩa, PC1 là tổ hợp tuyến tính của cả bốn feature đã xử lý; mỗi cột trong bảng hệ số là một eigenvector. Nhưng chỉ nên đọc dấu và độ lớn của hệ số khi các λ tách biệt rõ. Ở bộ dữ liệu này: bật Z-score thì bốn λ gần bằng nhau nên hướng PC gần như tuỳ ý; tắt Z-score thì mỗi PC gần trùng một feature gốc (PC1 ≈ Previous_Scores). Xem mục “Có nên diễn giải các PC không?”.'},
    {title:'4D → 3D: đã bỏ một chiều',desc:'Hình bên trái dùng score PC1, PC2, PC3. Đây là bản chiếu từ bốn feature gốc, đã bỏ PC4. Xoay hình để quan sát; việc xoay camera không thay đổi PCA hay phần trăm phương sai.',formula:'T₃ = Xᶜ [v₁ v₂ v₃] ∈ ℝ^(N×3) ; mất mát trung bình = λ₄',question:'Hình 3D có giữ lại 100% thông tin của bốn feature không?',answer:'Chỉ khi phương sai của PC4 bằng 0. Đọc chỉ số “Mất khi 4D → 3D” để thấy mất mát thật của bộ dữ liệu này.'},
    {title:'4D → 2D: hai tọa độ để quan sát',desc:'Hình bên phải chỉ giữ PC1 và PC2 từ cùng mô hình PCA 4 chiều. So sánh phần phương sai giữ lại với hình 3D. Màu điểm là thông tin đối chiếu sau PCA.',formula:'T₂ = Xᶜ [v₁ v₂] ∈ ℝ^(N×2) ; mất mát trung bình = λ₃ + λ₄',question:'Giữ 95% phương sai có bảo đảm dự đoán Needs_Support tốt không?',answer:'Không. PCA tối ưu phương sai của X, không sử dụng Exam_Score hoặc Needs_Support. Xem cột “r với Exam_Score” trong bảng phổ: PC giữ nhiều phương sai nhất không nhất thiết liên quan nhiều nhất tới điểm thi, và hình 2D có thể đã bỏ đúng thành phần hữu ích. Muốn kết luận khả năng dự đoán phải đánh giá mô hình trên tập kiểm tra.'},
    {title:'Từ k PC tái tạo lại bốn feature',desc:'Chọn một điểm hoặc một số dòng gốc, thay đổi số PC dùng để tái tạo rồi so sánh giá trị gốc và x̂ trong bảng. Giữ đủ bốn PC cho phép khôi phục đến sai số làm tròn.',formula:'x̂ = μ + scale ⊙ Σⱼ₌₁ᵏ scoreⱼ vⱼ ; MSE = (1/N) Σᵢ ‖xᶜᵢ − x̂ᶜᵢ‖²',question:'Vì sao tái tạo bằng hai PC thường khác dữ liệu ban đầu?',answer:'Hai tọa độ PC3 và PC4 đã bị bỏ. Xấp xỉ đặt các score đó bằng 0; sau biến đổi ngược chỉ còn phần dữ liệu nằm trong không gian của hai PC đầu.'}
  ];
  function cum(k){return model.ratios.slice(0,k).reduce((a,b)=>a+b,0);}
  function mse(k){return model.values.slice(k).reduce((a,b)=>a+b,0);}
  function kNeeded(){const t=+$('threshold').value/100;let acc=0;for(let k=0;k<4;k++){acc+=model.ratios[k];if(acc+1e-12>=t)return k+1;}return 4;}
  function color(i){const mode=$('color-mode').value;if(mode==='neutral')return '#277c9c';if(mode==='support')return rows[i][5]<65?'#bd3a5c':'#167e79';const t=Math.max(0,Math.min(1,(rows[i][5]-colorLo)/(colorHi-colorLo||1)));return `hsl(${222-202*t},65%,${43+8*Math.sin(t*Math.PI)}%)`;}
  function buildIndices(){const val=$('point-count').value,n=val==='all'?rows.length:Math.min(+val,rows.length);indices=Array.from({length:n},(_,i)=>Math.round(i*(rows.length-1)/Math.max(1,n-1)));}
  function drawIndices(){return indices.includes(selected)?indices:indices.concat(selected);}
  function tableOf(header,body){return '<table><thead><tr>'+header.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
  function stage(){
    const m=meta[step];$('step-label').textContent=`Bước ${step+1} / 6`;$('step-title').textContent=m.title;$('step-desc').textContent=m.desc;$('step-formula').textContent=m.formula;$('step-question').textContent=m.question;$('step-answer').textContent=m.answer;$('answer').open=false;
    document.querySelectorAll('[data-step]').forEach(b=>{const active=+b.dataset.step===step;b.classList.toggle('active',active);if(active)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current');});
    $('prev').disabled=step===0;$('next').disabled=step===5;
    if(step===0){$('stage-extra').className='table-wrap';$('stage-extra').innerHTML=tableOf(['Dòng',...features,'Exam_Score*'],rows.slice(0,5).map(r=>r.map(x=>String(x))))+'<p class="small">* Exam_Score chỉ là thông tin đối chiếu, không đưa vào X. Đây là năm dòng đầu của dữ liệu nguồn.</p>';}
    else if(step===1){$('stage-extra').className='note';$('stage-extra').textContent=(model.standardize?'Đang bật Z-score: phương sai của mỗi feature đưa vào PCA bằng 1, tổng phương sai bằng 4.':'Đang tắt Z-score: vẫn dịch tâm nhưng giữ thang đo gốc. Xem bảng trước/sau chuẩn hóa ở cuối trang.')+` Lưu ý: tương quan lớn nhất giữa hai feature chỉ là |r| = ${f(maxAbsCorr)}, nên bốn feature gần như độc lập (xem ma trận tương quan ở mục “Có nên diễn giải các PC không?”).`;}
    else if(step===2){$('stage-extra').className='note warning';$('stage-extra').textContent='Giữ đủ 4 PC chỉ đổi hệ tọa độ: giữ 100% phương sai. '+structureNote(model);}
    else{$('stage-extra').className='note';const k=step===3?3:step===4?2:+$('recon-k').value;const ec=model.standardize?examCorr.z:examCorr.raw;let extra='';if(step===4){extra=' Tương quan với Exam_Score: '+ec.map((r,j)=>`PC${j+1} ${f(r,2)}`).join(' · ')+'. Hình này giữ PC1–PC2'+(Math.max(Math.abs(ec[2]),Math.abs(ec[3]))>Math.max(Math.abs(ec[0]),Math.abs(ec[1]))?', nhưng PC liên quan nhiều nhất tới điểm thi đã bị bỏ.':'.')+(model.standardize?' Vì các λ gần bằng nhau, việc hướng đó rơi vào PC nào cũng mang tính ngẫu nhiên.':'');}$('stage-extra').textContent=`Giữ ${k} PC → ${pct(cum(k))} phương sai; mất ${pct(1-cum(k))}. MSE trong không gian ${model.standardize?'đã chuẩn hóa':'đã dịch tâm'} = ${f(mse(k),4)}.`+extra;}
  }
  function analysis(){
    $('row-count').textContent=rows.length.toLocaleString('vi-VN');$('keep3').textContent=pct(cum(3));$('keep2').textContent=pct(cum(2));$('loss3').textContent=pct(model.ratios[3]);
    $('scale-note').textContent=model.standardize?'Đang bật: PCA trên dữ liệu đã trừ μ và chia σ.':'Đang tắt: PCA trên dữ liệu đã trừ μ, giữ đơn vị gốc.';
    $('threshold-label').textContent=$('threshold').value+'%';const k=kNeeded();$('k-suggestion').textContent=`Cần k = ${k} PC để đạt ≥ ${$('threshold').value}%. Thực tế giữ ${pct(cum(k))}.`;
    let acc=0;$('variance-table').innerHTML=model.values.map((v,j)=>{acc+=model.ratios[j];const ec=(model.standardize?examCorr.z:examCorr.raw)[j];return `<tr class="${j<k?'highlight':''}"><td style="color:${pcColors[j]};font-weight:800">PC${j+1}</td><td>${f(v,4)}</td><td>${pct(model.ratios[j])}</td><td>${pct(acc)}</td><td>${f(ec,2)}</td></tr>`;}).join('');
    const rk=+$('recon-k').value;$('mse-note').textContent=`Tái tạo bằng ${rk} PC: MSE = ${f(mse(rk),4)}. Đây là trung bình tổng bình phương sai số trên mỗi mẫu trong không gian ${model.standardize?'Z-score':'đã dịch tâm'}, không chia tiếp cho 4 và không phải sai số dự đoán điểm thi.`;
    $('coeff-table').innerHTML=features.map((name,j)=>'<tr><td>'+name+'</td>'+model.vectors.map(v=>'<td>'+f(v[j])+'</td>').join('')+'</tr>').join('');
    $('coeff-note').textContent=model.standardize?'Hệ số áp dụng trên z-score của từng feature.':'Hệ số áp dụng trên từng feature đã trừ trung bình, giữ đơn vị gốc.';
    $('pc1-equation').textContent='PC1 = '+features.map((name,j)=>{const c=model.vectors[0][j],term=`${f(Math.abs(c))} × ${model.standardize?'z('+name+')':'('+name+' − μ)'}`;return j===0?(c<0?'− ':'')+term:fmtSigned(c).slice(0,2)+term;}).join(' ');
    stabilityUI();
    $('scale-table').innerHTML=features.map((name,j)=>`<tr><td>${name}</td><td>${f(model.means[j])}</td><td>${f(model.std[j])}</td><td>${f(model.std[j]**2)}</td><td>${f(model.cov[j][j])}</td></tr>`).join('');
    $('cov-table').innerHTML=tableOf(['',...features],model.cov.map((r,j)=>[features[j],...r.map(x=>f(x))]));
    $('plot2-caption').textContent=`Giữ ${pct(cum(2))} phương sai; mất ${pct(1-cum(2))}. Cả PC3 và PC4 đều bị loại khỏi hình này.`;
    inspector();legend();
  }
  function stabilityUI(){
    const st=getStability(model);
    $('boot-b').textContent=BOOT;
    $('corr-table').innerHTML=tableOf(['',...features],corr.map((r,i)=>[features[i],...r.map((x,j)=>i===j?'1':f(x))]));
    $('corr-note').textContent=`Tương quan lớn nhất giữa hai feature khác nhau: |r| = ${f(maxAbsCorr)}. Ma trận gần như ma trận đơn vị. Ma trận này không đổi khi bật/tắt Z-score.`;
    $('stab-table').innerHTML=tableOf(['PC','λ','Góc lệch trung vị','Góc lệch P90','Đánh giá'],st.map((x,j)=>{const [cls,txt]=verdict(x.p90);return [`PC${j+1}`,f(model.values[j],4),f(x.median,1)+'°',f(x.p90,1)+'°',`<span class="${cls}">${txt}</span>`];}));
    $('structure-note').textContent=structureNote(model);
    const unstable=st.map((x,j)=>x.p90>=30?`PC${j+1}`:null).filter(Boolean);
    $('coeff-warning').hidden=!unstable.length;
    $('coeff-warning').textContent=unstable.length?`Cảnh báo: hướng của ${unstable.join(', ')} không ổn định khi lấy mẫu lại (góc lệch P90 ≥ 30°). Các λ gần bằng nhau nên hệ số ở những cột này chủ yếu là nhiễu; không nên diễn giải dấu hay độ lớn.`:'';
    const z=examCorr.z,top=z.reduce((b,r,j)=>Math.abs(r)>Math.abs(z[b])?j:b,0);
    $('lessons').innerHTML=[
      `<strong>Dữ liệu gần như không tương quan thì PCA không nén được.</strong> Tương quan giữa các feature chỉ tới |r| = ${f(maxAbsCorr)}. Khi bật Z-score, bốn λ ≈ 1 (${scaledModel.values.map(v=>f(v,3)).join('; ')}), 2 PC chỉ giữ ${pct(scaledModel.ratios[0]+scaledModel.ratios[1])} và phải giữ cả 4 PC mới đạt 95%.`,
      `<strong>Phương sai cao nhờ thang đo không phải là cấu trúc.</strong> Khi tắt Z-score, 2 PC giữ ${pct(rawModel.ratios[0]+rawModel.ratios[1])}, nhưng chỉ vì ${featureLikePCs(rawModel).slice(0,2).join(' và ')}: đó là hai feature có phương sai lớn nhất trong đơn vị gốc.`,
      `<strong>Hệ số chỉ đáng đọc khi λ tách biệt.</strong> Khi bật Z-score, hướng PC1 lệch trung vị ${f(getStability(scaledModel)[0].median,1)}° giữa các lần lấy mẫu lại. Diễn giải “PC1 nghĩa là…” ở đây là diễn giải nhiễu.`,
      `<strong>PC giữ nhiều phương sai không chắc là PC hữu ích.</strong> Khi bật Z-score, PC${top+1} có r = ${f(z[top],2)} với Exam_Score, trong khi PC1 chỉ có r = ${f(z[0],2)}${top>=2?'; hình 2D (PC1×PC2) đã bỏ thành phần này':''}. PCA không dùng nhãn, nên giảm chiều trước khi học có giám sát có thể làm mất tín hiệu.`,
      `<strong>So sánh với mô phỏng hình học.</strong> Ở preset “Ellipsoid nghiêng”, các λ chênh lệch rõ nên PCA nén tốt và trục PC ổn định. Trước khi dùng PCA, hãy xem ma trận tương quan và phổ λ.`,
      `<strong>Ghi chú về nguồn dữ liệu.</strong> Các feature gần như độc lập; Attendance và Previous_Scores phân bố gần như đều trên toàn khoảng giá trị (thấy rõ dạng hình chữ nhật trên hình 2D khi tắt Z-score). Đây là dấu hiệu thường gặp của dữ liệu mô phỏng (synthetic); bộ dữ liệu Kaggle này nên được xem là dữ liệu để luyện tập, không phải bằng chứng về sinh viên thật.`
    ].map(x=>'<li>'+x+'</li>').join('');
  }
  function inspector(){
    const r=rows[selected],k=+$('recon-k').value,hat=PCAMath.reconstruct(model,selected,k);
    $('selected-id').textContent=`Mẫu · dòng gốc ${r[0]} · tái tạo từ ${k} PC`;$('row-picker').value=r[0];
    $('selected-table').innerHTML=tableOf(['Feature','Gốc','Tái tạo x̂','Sai lệch x̂ − x'],features.map((name,j)=>[name,r[j+1],f(hat[j]),f(hat[j]-r[j+1])]))+tableOf(['Score PC1','Score PC2','Score PC3','Score PC4'],[model.scores[selected].map(x=>f(x))]);
    $('sample-meta').textContent=`Exam_Score = ${r[5]} · Needs_Support = ${+(r[5]<65)} (ngưỡng < 65) · Hai giá trị này chỉ dùng đối chiếu, không có trong đầu vào PCA.`;
    const err=model.centered[selected].reduce((s,x,j)=>s+((r[j+1]-hat[j])/model.scales[j])**2,0);
    $('sample-error').textContent=`Tổng bình phương sai số của mẫu này (${model.standardize?'đơn vị Z-score':'không gian dịch tâm'}): ${f(err,4)}. Giá trị tái tạo có thể là số lẻ hoặc ngoài khoảng dữ liệu gốc; chưa làm tròn hay chặn giá trị.`;
  }
  function legend(){const mode=$('color-mode').value;$('color-legend').innerHTML=mode==='score'?`<strong>Exam_Score</strong><span>≤ ${colorLo}</span><span class="gradient"></span><span>≥ ${colorHi}</span><span>Thang màu theo phân vị 1–99% (dữ liệu từ ${scoreMin} đến ${scoreMax}${over100?`; ${over100} dòng có điểm > 100, một lỗi sẵn có của bộ dữ liệu`:''}). Chỉ dùng tô màu.</span>`:mode==='support'?'<span><i class="dot" style="background:#bd3a5c"></i>Needs_Support = 1 (điểm < 65)</span><span><i class="dot" style="background:#167e79"></i>Needs_Support = 0</span>':'<span><i class="dot" style="background:#277c9c"></i>Một màu · các PC không đổi khi đổi nhãn tô màu</span>';}
  function canvasSetup(id){const el=$(id),r=el.getBoundingClientRect(),dpr=Math.min(2,window.devicePixelRatio||1);el.width=Math.round(r.width*dpr);el.height=Math.round(r.height*dpr);const ctx=el.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,r.width,r.height);return {el,ctx,w:r.width,h:r.height};}
  function draw2d(){
    const {ctx,w,h}=canvasSetup('view2d'),margin=42;
    let maxX=0.1,maxY=0.1;model.scores.forEach(s=>{maxX=Math.max(maxX,Math.abs(s[0]));maxY=Math.max(maxY,Math.abs(s[1]));});maxX*=1.08;maxY*=1.08;
    // Cùng tỉ lệ cho hai trục: một đơn vị score PC1 dài bằng một đơn vị score PC2
    const sc=Math.min((w-2*margin)/(2*maxX),(h-2*margin)/(2*maxY)),cx=w/2,cy=h/2;
    const tx=x=>cx+x*sc,ty=y=>cy-y*sc,left=tx(-maxX),right=tx(maxX),top=ty(maxY),bottom=ty(-maxY);
    ctx.fillStyle='#fbfdff';ctx.fillRect(0,0,w,h);ctx.lineWidth=1;ctx.font='10px sans-serif';
    const rawStep=Math.max(maxX,maxY)/2.5,mag=10**Math.floor(Math.log10(rawStep)),tick=[1,2,5,10].map(m=>m*mag).find(v=>v>=rawStep);
    ctx.textAlign='center';
    for(let v=-Math.floor(maxX/tick)*tick;v<=maxX+1e-9;v+=tick){ctx.strokeStyle='#e2eaf0';ctx.beginPath();ctx.moveTo(tx(v),top);ctx.lineTo(tx(v),bottom);ctx.stroke();ctx.fillStyle='#587084';ctx.fillText(f(v,tick<1?1:0),tx(v),bottom+14);}
    ctx.textAlign='right';
    for(let v=-Math.floor(maxY/tick)*tick;v<=maxY+1e-9;v+=tick){ctx.strokeStyle='#e2eaf0';ctx.beginPath();ctx.moveTo(left,ty(v));ctx.lineTo(right,ty(v));ctx.stroke();ctx.fillStyle='#587084';ctx.fillText(f(v,tick<1?1:0),left-6,ty(v)+3);}
    ctx.textAlign='center';ctx.strokeStyle='#9db3c2';ctx.beginPath();ctx.moveTo(tx(0),top);ctx.lineTo(tx(0),bottom);ctx.moveTo(left,ty(0));ctx.lineTo(right,ty(0));ctx.stroke();
    hit2=[];drawIndices().filter(i=>i!==selected).concat(selected).forEach(i=>{const p=model.scores[i],x=tx(p[0]),y=ty(p[1]);hit2.push({x,y,i});ctx.globalAlpha=i===selected?1:.63;ctx.fillStyle=color(i);ctx.beginPath();ctx.arc(x,y,i===selected?5:2.8,0,2*Math.PI);ctx.fill();if(i===selected){ctx.strokeStyle='#101e2d';ctx.lineWidth=2;ctx.stroke();}});ctx.globalAlpha=1;
    ctx.fillStyle='#285e56';ctx.font='bold 11px sans-serif';ctx.fillText('PC1 · '+pct(model.ratios[0])+' · cùng tỉ lệ hai trục',w/2,h-7);ctx.save();ctx.translate(12,h/2);ctx.rotate(-Math.PI/2);ctx.fillText('PC2 · '+pct(model.ratios[1]),0,0);ctx.restore();
  }
  function draw3d(){
    const {ctx,w,h}=canvasSetup('view3d');ctx.fillStyle='#f8fbfd';ctx.fillRect(0,0,w,h);
    const extent=Math.max(.1,...model.scores.map(s=>Math.hypot(...s.slice(0,3))));const factor=Math.min(w,h)*.36/extent*zoom;
    const transform=p=>{const x=p[0]*Math.cos(yaw)+p[2]*Math.sin(yaw),z=-p[0]*Math.sin(yaw)+p[2]*Math.cos(yaw);const y=p[1]*Math.cos(pitch)-z*Math.sin(pitch),depth=p[1]*Math.sin(pitch)+z*Math.cos(pitch);return {x:w/2+x*factor,y:h/2-y*factor,z:depth};};
    const origin=transform([0,0,0]);ctx.font='bold 11px sans-serif';
    for(let j=0;j<3;j++){const p=[0,0,0],neg=[0,0,0];p[j]=extent*.85;neg[j]=-extent*.85;const a=transform(p),b=transform(neg);ctx.strokeStyle=pcColors[j]+'70';ctx.lineWidth=1.2;ctx.beginPath();ctx.moveTo(b.x,b.y);ctx.lineTo(a.x,a.y);ctx.stroke();ctx.fillStyle=pcColors[j];ctx.fillText('PC'+(j+1),Math.max(8,Math.min(w-30,a.x+5)),Math.max(15,Math.min(h-8,a.y-5)));}
    ctx.fillStyle='#29475d';ctx.beginPath();ctx.arc(origin.x,origin.y,3,0,Math.PI*2);ctx.fill();
    const pts=drawIndices().map(i=>({...transform(model.scores[i]),i})).sort((a,b)=>a.z-b.z);hit3=pts;
    pts.forEach(p=>{ctx.globalAlpha=p.i===selected?1:.68;ctx.fillStyle=color(p.i);ctx.beginPath();ctx.arc(p.x,p.y,p.i===selected?5.8:Math.max(2,3+.5*p.z/extent),0,Math.PI*2);ctx.fill();if(p.i===selected){ctx.strokeStyle='#102638';ctx.lineWidth=2;ctx.stroke();}});ctx.globalAlpha=1;
    ctx.font='11px sans-serif';ctx.fillStyle='#526d80';ctx.fillText('PC4 không được vẽ',12,h-12);
  }
  function draw(){draw3d();draw2d();$('drawn-count').textContent=`Đang vẽ ${drawIndices().length.toLocaleString('vi-VN')} / ${rows.length.toLocaleString('vi-VN')} mẫu (gồm mẫu được chọn). PCA tính trên toàn bộ ${rows.length.toLocaleString('vi-VN')} mẫu.`;}
  function recompute(){model=$('standardize').checked?scaledModel:rawModel;analysis();stage();draw();}
  function changeStep(n){step=Math.max(0,Math.min(5,n));stage();draw();}
  function nearest(e,id,hits){const rect=$(id).getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;let best=null,dist=81;hits.forEach(p=>{const d=(p.x-x)**2+(p.y-y)**2;if(d<dist){dist=d;best=p;}});return best;}
  function showTooltip(e,id,hits){const p=nearest(e,id,hits),tip=$('tooltip');if(!p){tip.hidden=true;return;}const r=rows[p.i];tip.textContent=`Dòng ${r[0]} · Học ${r[1]} · Chuyên cần ${r[2]}% · Điểm trước ${r[3]} · Ngủ ${r[4]} · Exam_Score ${r[5]}`;tip.hidden=false;tip.style.left=Math.min(window.innerWidth-280,e.clientX+12)+'px';tip.style.top=Math.min(window.innerHeight-95,e.clientY+12)+'px';}
  document.querySelectorAll('[data-step]').forEach(b=>b.addEventListener('click',()=>changeStep(+b.dataset.step)));
  $('prev').onclick=()=>changeStep(step-1);$('next').onclick=()=>changeStep(step+1);$('standardize').onchange=recompute;
  $('point-count').onchange=()=>{buildIndices();draw();};$('color-mode').onchange=()=>{legend();draw();};$('threshold').oninput=()=>analysis();$('recon-k').onchange=()=>{analysis();stage();};
  $('row-picker').oninput=()=>{const id=+$('row-picker').value,idx=rows.findIndex(r=>r[0]===id);if(idx>=0){selected=idx;inspector();draw();}};
  $('row-picker').onblur=()=>{$('row-picker').value=rows[selected][0];};
  $('reset-view').onclick=()=>{yaw=-.58;pitch=.35;zoom=1;draw3d();};
  for(const id of ['view3d','view2d']){const canvas=$(id);canvas.addEventListener('pointermove',e=>{if(id==='view3d' && drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>2)dragMoved=true;yaw+=dx*.008;pitch=Math.max(-1.4,Math.min(1.4,pitch+dy*.008));drag={x:e.clientX,y:e.clientY};$('tooltip').hidden=true;draw3d();}else showTooltip(e,id,id==='view3d'?hit3:hit2);});canvas.addEventListener('pointerleave',()=>{$('tooltip').hidden=true;});canvas.addEventListener('click',e=>{if(dragMoved){dragMoved=false;return;}const p=nearest(e,id,id==='view3d'?hit3:hit2);if(p){selected=p.i;inspector();draw();}});}
  $('view3d').addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};dragMoved=false;$('view3d').setPointerCapture(e.pointerId);});$('view3d').addEventListener('pointerup',()=>drag=null);$('view3d').addEventListener('pointercancel',()=>drag=null);
  $('view3d').addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.4,Math.min(2.8,zoom*Math.exp(-e.deltaY*.001)));draw3d();},{passive:false});
  $('view3d').addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key))return;e.preventDefault();if(e.key==='ArrowLeft')yaw-=.1;if(e.key==='ArrowRight')yaw+=.1;if(e.key==='ArrowUp')pitch=Math.min(1.4,pitch+.1);if(e.key==='ArrowDown')pitch=Math.max(-1.4,pitch-.1);if(e.key==='+'||e.key==='=')zoom=Math.min(2.8,zoom*1.1);if(e.key==='-')zoom=Math.max(.4,zoom/1.1);draw3d();});
  $('export-csv').onclick=()=>{const csv=[['Source_Row',...features,'Exam_Score_metadata','Needs_Support_metadata','PC1','PC2','PC3','PC4'],...rows.map((r,i)=>[...r.slice(0,5),r[5],+(r[5]<65),...model.scores[i]])].map(r=>r.join(',')).join('\n');const blob=new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`StudentPerformance_PCA4_${model.standardize?'zscore':'centered'}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
  let resizeFrame;window.addEventListener('resize',()=>{cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(draw);});
  buildIndices();$('row-picker').max=Math.max(...rows.map(r=>r[0]));recompute();
})();
