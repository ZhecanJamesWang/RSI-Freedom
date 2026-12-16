/* Set this to the canonical https://arxiv.org/abs/... URL after posting. */
const ARXIV = "";
const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
const language = () => document.documentElement.lang.startsWith("zh");
const tt = (en,zh) => language()?zh:en;
const icon = name => `<svg class="ico" aria-hidden="true"><use href="#${name}"/></svg>`;
let currentStep=0, currentRun=0;
const labels = all('[data-zh]').map(el=>[el,el.innerHTML,el.dataset.zh]);
const ink='#172946',sub='#57657e',blue='#2853ce',purple='#6041bc',teal='#007e77',pink='#a43885';
const label = (x,y,t,fill=ink,size=17,weight=500,anchor='middle')=>`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}">${t}</text>`;
const line = (d,stroke='#a4b6cf',width=1,attrs='')=>`<path d="${d}" stroke="${stroke}" stroke-width="${width}" fill="none" ${attrs}/>`;
const dot = (x,y,r,c,attrs='')=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" ${attrs}/>`;
const seq = (n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('');
const diagram=(content,alt,w=580,h=272)=>`<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${alt}">${content}</svg>`;

// Fig. 2. Matrix cells are a schematic, and the scores are measured values.
function proposal(){
 const matrix=(x,y,w,h,n,m,tint,base=false)=>seq(m*n,i=>{
   const active=base?[4,9,14,22,25,30,35,40,45,51,56,62].includes(i):true;
   return `<rect x="${x+(i%n)*(w/n)}" y="${y+Math.floor(i/n)*(h/m)}" rx="1.6" width="${w/n-2.6}" height="${h/m-2.6}" fill="${active?tint:'#d5deef'}" opacity="${active?.43+.48*((i*17%13)/13):1}"/>`
 });
 const box=(x,y,t,col,fill)=>`<rect x="${x}" y="${y}" width="76" height="37" rx="6" stroke="${col}" fill="${fill}"/>`+label(x+38,y+24,t,col,18,600);
 return diagram(label(94,36,tt('Parent G₂','上一代 G₂'),ink,19,600)+matrix(24,62,144,144,8,8,purple,true)+label(96,236,'W',purple,22)+
 label(193,141,'+',ink,30)+matrix(222,62,36,144,2,8,blue)+matrix(270,62,144,36,8,2,blue)+label(239,236,'B',blue,22)+label(342,128,'A',blue,22)+
 label(340,172,tt('rank ≤ 64','秩 ≤ 64'),sub,17)+
 line('M388 140H460V42H477M460 91H477M460 140H477M460 189H477M460 140V238H477',blue,1.5)+
 seq(5,i=>box(477,23+49*i,'C'+(i+1),blue,'#f7fbff')),tt('Five updates to separate copies of the parent.','五次修改分别作用于上一代的五份副本。'));
}
function repair(){
 let art=label(175,23,tt('Failing starts recovered','挽救的失败起点'),sub,16)+label(445,23,tt('Successful starts kept','保留的成功起点'),sub,16);
 [60,59,97,100].forEach((v,i)=>{
   const x=89+i%2*266,y=76+Math.floor(i/2)*115,c=i<2?purple:teal;
   if(!(i%2))art+=label(31,y+6,i===0?'G₂':'G₃',c,23,600);
   art+=seq(100,j=>dot(x+(j%20)*9.25,y+((j/20|0)-2)*10.2,3.38,j<v?c:'#ced8e7'));
   art+=label(x+88,y+55,v+' / 100',c,19,600);
 });
 return diagram(art,tt('G2 recovered 60 failed starts and kept 59 successes. G3 recovered 97 and kept 100.','G2 救回 60 个起点、保住 59 个，G3 救回 97 个、保住 100 个。'));
}
function select(){
 const scores=[.3482,.3360,.3234,.3192,.1253],pos=n=>68+390*(n-.10)/.26;
 let art=line(`M${pos(.3434)} 32V260`,purple,1.5,'stroke-dasharray="4 4"')+label(pos(.3434),22,tt('Parent','上一代')+' 0.3434',purple,16);
 scores.forEach((score,i)=>{
   let y=i*45+56,c=i===0?teal:sub;
   art+=label(28,y+6,'C'+(i+1),c,18,600)+line('M68 '+y+'H456','#d3dceb')+line('M68 '+y+'H'+pos(score),i===0?teal:'#aabcd8',i===0?4:2.5)+dot(pos(score),y,6,c,'stroke="#f0f4fb" stroke-width="2"')+label(513,y+6,score.toFixed(4),c,19,i?500:700);
 });
 return diagram(art,tt('C1 scored 0.3482 and beat the parent at 0.3434.','C1 得分 0.3482，超过上一代的 0.3434。'));
}
function story(step,focus=false){
 currentStep=step;
 const pages=[
  [proposal,tt('Five copies, five edits','五份副本，五种改法'),tt('The second-generation model, G₂, reviewed its own failed repairs. It wrote Python to change selected weights in five copies of itself. Each copy became a candidate editor. The winning edit added the product B × A to the MLP output matrix W in block 63.','第二代模型 G₂ 翻看自己修复失败的记录，写 Python 代码修改五份自身副本的 MLP 权重，得到五个候选编辑者。最终胜出的方案把两个小矩阵的乘积加到了第 63 块 MLP 的输出矩阵上。'),tt('See one repair','看一次修复')],
  [repair,tt('One pendulum, 200 starts','同一个摆锤，200 个起点'),tt('Each editor received a fresh copy of the same faulty controller. The winning candidate changed just 12 parameters. It got the pendulum upright from 97 of 100 previously failing starts and kept all 100 previous successes. Each dot represents one start.','每个编辑者都拿到相同的原始控制器。胜出的候选只改了 12 个参数，让摆锤从原本失败的 100 个起点中成功了 97 次，并保住了原本成功的全部 100 次。图中每个点代表一个起点。'),tt('Compare all candidates','比较所有候选')],
  [select,tt('The winner writes the next edit','让胜者来写下一轮修改'),tt('The decision came down to mean repair score across 120 controllers. Only C1 beat G₂. It became G₃ and kept the accumulated changes to its own weights. In the next round, G₃ proposes the edits and the controllers start fresh.','最终按 120 个控制器的平均修复得分选拔。只有 C1 超过了 G₂，它保留历代的权重修改，成为 G₃。下一轮由 G₃ 提出新改法，控制器仍从原始权重开始。'),tt('Back to the first step','回到第一步')]
 ];
 const [graphic,title,text,cta]=pages[step];
 all('[data-step]').forEach((b,i)=>b.setAttribute('aria-pressed',i===step));
 $('#story').innerHTML=`<div class="storycontent"><div class="draw">${graphic()}</div><div><h3>${title}</h3><p>${text}</p><button class="inline next">${cta}${icon('right')}</button></div></div>`;
 $('.next').onclick=()=>{story((step+1)%3,true);if(innerWidth<801) $('.steps').scrollIntoView({block:'start'});};
 if(focus)$('.next').focus({preventScroll:true});
}
// Each series begins at the same unmodified 27B checkpoint. Scores from Fig. 3 and Tables 1, A1, A3.
const runs=[
 {scores:[.0628,.0788,.0836,.0984],fresh:[.0633,.0591,.0615,.0686],ticks:[.05,.06,.07,.08,.09,.10],source:'1',
  name:['One 27B model in all three roles','同一 27B 模型分饰三角'],task:'MATH-Hard + BBH',note:[
  'Three promotions raised the selection score by 56.8%. With fresh sampling seeds on the same problems, the third generation scored 0.0686 against 0.0633 for the original editor, an 8.3% gain over 16 paired sessions.',
  '三次晋级后，用来筛选的修复得分提升了 56.8%。相同题目换一批随机种子再测，第三代在 16 组配对评测中平均得分为 0.0686，原版为 0.0633，相对提升 8.3%。']},
 {scores:[.2877,.3258,.3434,.3482,.3699],ticks:[.26,.29,.32,.35,.38],source:'A1',
  name:['Repairing small controllers','修复小型控制器'],task:'MountainCar · Pendulum · CartPole',note:[
  'Mean repair score rose 28.6% across 120 controllers. On Acrobot, a new environment, the fourth generation won six of nine paired trials across three controllers. It submitted six valid patches to the original editor’s one.',
  '在 120 个控制器上，平均修复得分提高了 28.6%。换到新环境 Acrobot，第四代在三个控制器的九组对照中赢了六组。第四代交出了六份有效修改，原版只交出了一份。']},
 {scores:[.1652,.1763,.1775,.1833,.1978],fresh:[.1743,null,null,null,.1781],ticks:[.16,.17,.18,.19,.20],source:'A3',
  name:['Editing a 2B math solver','修改 2B 数学模型'],task:'GSM8K + MATH',note:[
  'The fourth generation gained 19.7% on the selection panel. With new sampling seeds, the lead narrowed to 0.0038 on the same problems. The new editor won 14 of the 24 paired sessions.',
  '第四代在用于筛选的题目上，修复得分提高了 19.7%。保持题目不变，换随机种子重做编辑后，它的平均优势收窄到 0.0038，在 24 组配对评测中赢了 14 组。']},
 {scores:[.0554,.1093,.1196,.1486,.1536],ticks:[.04,.07,.10,.13,.16],source:'A3, A4',
  name:['Editing a 2B code generator','修改 2B 代码生成模型'],task:'MBPP · Python',note:[
  'The fourth generation submitted five valid edits in six sessions, up from two. On 257 test problems, the saved edits raised pass rate from 57.00% to 57.91% versus the original editor. One seed pair accounted for 13 of the 14 extra passes.',
  '六次尝试中，有效修改从两份增加到五份。把保存的修改用在 257 道测试题上，原版编辑者对应的通过率为 57.00%，第四代为 57.91%。净增的 14 次通过中，有 13 次来自同一对随机种子。']}
];
function chart(run){
 const {ticks,scores,fresh}=run,small=innerWidth<600,w=small?400:640,h=small?288:328, left=small?63:83,right=w-(small?31:48),top=36,btm=h-51;
 const x=i=>left+i*(right-left)/(scores.length-1), y=s=>btm-(s-ticks[0])/(ticks.at(-1)-ticks[0])*(btm-top);
 const text=small?13:16;
 let plot=ticks.map(t=>line(`M${left} ${y(t)}H${right}`,'#d9e0eb')+label(left-10,y(t)+5,t.toFixed(2),sub,text-1,400,'end')).join('');
 plot+=line('M'+scores.map((s,i)=>x(i)+' '+y(s)).join('L'),blue,3.4,'stroke-linejoin="round"');
 scores.forEach((s,i)=>{
  const point=x(i), v=y(s);
  plot+=dot(point,v,6,blue,'stroke="white" stroke-width="2"')+label(point,btm+32,'G'+i,sub,text,500)+label(point,v-15,s.toFixed(4),blue,text,600);
  if(fresh&&fresh[i]!=null){
    const yy=y(fresh[i]),offset=yy-v;
    const xx=point+(Math.abs(offset)<16?14:0);
    const textY=offset<-12?yy-14:Math.max(yy+24,v+24);
    plot+=`<rect x="${xx-5}" y="${yy-5}" width="10" height="10" fill="white" stroke="${pink}" stroke-width="2.7"/>`+label(xx,textY,fresh[i].toFixed(4),pink,text-1,500);
  }
 });
 return diagram(plot,tt('Mean repair score by generation. Exact values in the table below.','逐代平均修复得分，具体数值见下表。'),w,h);
}
function experiment(n){
 currentRun=n;
 const r=runs[n],sel=tt('Selection','筛选得分'),test=tt('Fresh seeds','新随机种子');
 all('[data-run]').forEach((b,i)=>b.setAttribute('aria-pressed',n===i));
 const title=tt(...r.name);
 $('#panel').innerHTML=`<div class="experiment"><div>
  <h3>${title}</h3><small>${r.task}</small>
  <div class="metric">${r.scores[0].toFixed(4)} <span>→</span> ${r.scores.at(-1).toFixed(4)}</div>
  <span class="trace">${tt('Mean repair score · Selection','平均修复得分 · 筛选时')}</span>
  <p>${tt(...r.note)}</p></div>
  <figure class="plot"><div class="legend"><span><i></i>${sel}</span>${r.fresh?'<span><i class="retest"></i>'+test+'</span>':''}</div>
  <div class="svgplot">${chart(r)}</div><figcaption>${tt('Figure 3 · Table ','图 3 · 表 ')+r.source} · ${tt('G0 is the original editor. Each step marks a promotion.','G0 是原始编辑者，横轴每前进一步代表晋级一次。')}</figcaption></figure>
  </div>`;
 const rows=r.scores.map((v,i)=>`<tr><th>G${i}</th><td>${v.toFixed(4)}</td>${r.fresh?'<td>'+(r.fresh[i]?.toFixed(4)??'—')+'</td>':''}</tr>`).join('');
 $('#datatable').innerHTML=`<table><thead><tr><th>${tt('Generation','代次')}</th><th>${sel}</th>${r.fresh?'<th>'+test+'</th>':''}</tr></thead><tbody>${rows}</tbody></table>
 <p>${tt('The repair score rewards fixes and penalizes lost successes, larger edits and extra trials. A missing submission scores zero. In language tasks, the fraction of failures fixed must also exceed the fraction of successes lost. Compare scores within each run.','修复得分奖励修好的错误。改坏原本正确的样本、修改幅度更大、试验次数更多，都会扣分。没有提交有效修改记零分。语言任务还要求修好的比例高于改坏的比例。分数适合在同一组实验内逐代比较。')}
 ${n===2?tt('Only the first and last editors were retested.','只有原版和第四代用新种子复测。'):''}</p>`;
}
let narrow=innerWidth<600;
window.addEventListener('resize',()=>{if(narrow!==(innerWidth<600)){narrow=!narrow;$('.svgplot').innerHTML=chart(runs[currentRun]);}});
const dlg=$('#reader');
function openDialog(figure=false){
 dlg.classList.toggle('fullfig',figure);
 $('#dialogtitle').textContent=figure?tt('Figure 2 · From G₂ to G₃','图 2 · 从第二代到第三代'):tt('Abstract','论文摘要');
 $('#dialogbody').innerHTML=figure?`<img src="method.png" alt="${tt('The parent proposes five edits. C1 repairs a pendulum controller and wins on the 120-controller panel.','上一代提出五个修改。C1 修复摆锤控制器，并在 120 个控制器的评测中获胜。')}">`:`<h2>${$('.paper h2').innerHTML}</h2>`+tt(...abstract).map(x=>'<p>'+x+'</p>').join('');
 dlg.showModal();
 dlg.scrollTop=0;
}
const abstract=[[
 "What happens when the same model plays three nested roles: solve the task, improve the solver, and improve the improver? We call this design R³, a framework for recursive self-improvement that makes the ability to improve models an explicit target of evolution. The model writes candidate updates to its own weights. Each candidate then edits a task model, and the improvement it delivers determines whether it writes the next update.",
 "We study R³ with Qwen3.8-27B editing control-policy MLPs, a 2B language model for mathematics and code generation, and a copy of its own 27B weights that lets one model play all three roles. Mean repair scores on the selection panels rise by 28.6% for control policies, 19.7% for the 2B math model over four generations, and 56.8% over three generations for equal-scale 27B self-repair on MATH-Hard and BBH—where independent fresh-seed confirmation yields an 8.3% gain across both benchmarks while leaving the evolved editor's own thinking-mode task accuracy intact.",
 "The control-evolved editor transfers to an unseen control environment and, more surprisingly, to mathematics: its edit raises a 9B model's accuracy by 2.24 percentage points on 490 held-out DAPO-Math problems, compared with 0.82 points for a math specialist that solves more problems itself.",
 "In a one-step test, we give the math-evolved editor and its ancestor identical copies of the original 27B weights to edit. The evolved editor produces a successor with a higher mean repair score on the math development panel (0.1824 vs. 0.1763). These results suggest a potential route toward <em>RSI freedom</em>: any task that reliably measures improvement could supply the selection signal for evolving the model that makes the next improvement."
],[
 '如果让同一个模型分饰三角，既解题，又改进解题者，还要改进那个负责修改模型的自己，会发生什么？我们提出 R³，把改进模型的能力本身设为演化目标。模型提出几种修改自身权重的方案。每个候选版本再去修改一个任务模型，谁带来的提升更大，谁就更有机会接手下一轮。', 
 '我们让 Qwen3.8-27B 修改小型控制器、做数学和代码生成的 2B 语言模型，以及一份与它自己相同的 27B 权重。在用于筛选的评测中，控制和 2B 数学实验经过四代分别提升了 28.6% 和 19.7%。同一 27B 模型承担全部角色时，三代后在 MATH-Hard 与 BBH 上的平均修复得分提高了 56.8%。换随机种子复测，增幅为 8.3%，而它自己开启思考模式答题的准确率在两个题集上都变化不超过 0.5 个百分点。', 
 '控制任务上演化的编辑者还能修复新环境中的控制器。在 490 道 DAPO-Math 留出题上，它让 9B 模型的准确率提高 2.24 个百分点。相比之下，直接答题更准的数学专用模型只带来了 0.82 个百分点的提升。', 
 '我们还让第四代数学编辑者和原始模型分别修改同一份初始 27B 权重。它们各自造出的新编辑者，在 2B 数学开发集上的平均修复得分分别为 0.1824 和 0.1763。只要任务有可靠的评价标准，就有机会用它来研究模型怎样改进下一代。'
]];
function menu(open){$('#nav').classList.toggle('open',open);$('#menu').setAttribute('aria-expanded',String(open))}
$('#menu').onclick=()=>menu(!$('#nav').classList.contains('open'));
document.addEventListener('click',ev=>{if(!ev.target.closest('#menu'))menu(false)});
document.addEventListener('keydown',ev=>{if(ev.key==='Escape')menu(false)});
$('#close').onclick=()=>dlg.close();
dlg.addEventListener('click',ev=>{if(ev.target===dlg)dlg.close()});
all('[data-abstract]').forEach(b=>b.onclick=()=>openDialog());
$('#enlarge').onclick=()=>openDialog(true);
all('[data-step]').forEach(b=>b.onclick=()=>story(+b.dataset.step));
all('[data-run]').forEach(b=>b.onclick=()=>experiment(+b.dataset.run));
function render(zh){
 document.documentElement.lang=zh?'zh-CN':'en';
 for(const [el,en,cn] of labels)el.innerHTML=zh?cn:en;
 $('#language span').textContent=zh?'EN':'中文';
 $('#language').setAttribute('aria-label',zh?'Switch to English':'切换到中文');
 $('#close').setAttribute('aria-label',tt('Close','关闭'));
 $('#menu').setAttribute('aria-label',tt('Menu','菜单'));
 if(ARXIV){
   const a=$('[data-arxiv]');a.href=ARXIV;a.removeAttribute('aria-disabled');a.innerHTML='arXiv '+icon('out');
 }
 story(currentStep);experiment(currentRun);
}
all('.summary a[href="#results"]').forEach(a=>a.addEventListener('click',()=>experiment(0)));
$('#language').onclick=()=>{
 const zh=!language(),active=all('main section[id]').filter(e=>e.getBoundingClientRect().top<140).pop();
 const dist=active?.getBoundingClientRect().top;
 render(zh);
 if(active)window.scrollBy({top:active.getBoundingClientRect().top-dist,behavior:'instant'});
 try{localStorage.setItem('r3-lang',zh?'zh':'en')}catch{}
};
let zh=false;
try{zh=localStorage.getItem('r3-lang')==='zh'}catch{}
render(zh);
function highlight(){
 const current=all('main section[id]').filter(el=>el.getBoundingClientRect().top<=window.innerHeight*.34).pop();
 for(const a of all('nav a')){
 if('#'+current?.id===a.hash) a.setAttribute('aria-current','location');else a.removeAttribute('aria-current');
 }
}
addEventListener('scroll',highlight,{passive:true});highlight();

// The film loads only on request. Inline captions keep English subtitles available offline.
const captions = {"en": "WEBVTT\n\n00:00:00.833 --> 00:00:03.300\nR³. One model, three roles.\n\n00:00:04.833 --> 00:00:09.533\nSome approaches to recursive self-improvement\nfocus on solving more problems.\n\n00:00:09.567 --> 00:00:12.600\nOthers improve how the system\nsearches for updates.\n\n00:00:12.733 --> 00:00:15.000\nTake a model that gets better at math.\n\n00:00:15.033 --> 00:00:17.767\nDoes it also get better\nat changing its own weights?\n\n00:00:18.000 --> 00:00:20.800\nThat gap is the Task–Meta Alignment Problem.\n\n00:00:21.667 --> 00:00:24.467\nR³ makes the ability to improve a model\n\n00:00:24.500 --> 00:00:27.400\nsomething we can measure\nand optimize directly.\n\n00:00:27.533 --> 00:00:30.567\nGive two editors identical copies of a solver.\n\n00:00:30.600 --> 00:00:32.567\nEach editor changes the weights.\n\n00:00:32.800 --> 00:00:36.867\nOn the same tests, we count how many\nfailures each edit fixes,\n\n00:00:36.900 --> 00:00:39.433\nand how many earlier successes it preserves.\n\n00:00:40.300 --> 00:00:42.800\nWe align the two levels\nthrough weight editing.\n\n00:00:42.833 --> 00:00:46.933\nThe parent edits a copy of its own weights\nto create a child editor.\n\n00:00:47.067 --> 00:00:49.167\nThe child edits the solver’s weights.\n\n00:00:49.200 --> 00:00:53.433\nThe solver’s repair score gives the parent\nand the child a common goal.\n\n00:00:53.667 --> 00:00:57.167\nIf the best child beats the parent,\nit becomes the next parent.\n\n00:00:57.200 --> 00:01:00.367\nNow it uses that skill\nto write its own next update.\n\n00:01:00.400 --> 00:01:02.367\nThat closes the recursive loop.\n\n00:01:03.233 --> 00:01:05.733\nHere’s one round from our control experiment.\n\n00:01:05.767 --> 00:01:09.300\nThe parent reviews records\nof its own failed repairs.\n\n00:01:09.433 --> 00:01:13.500\nIt writes code to change selected weights\nin five copies of itself.\n\n00:01:13.533 --> 00:01:16.100\nEach copy gets a turn as the editor.\n\n00:01:16.967 --> 00:01:20.700\nTake one controller that struggles\nto swing a pendulum upright.\n\n00:01:20.833 --> 00:01:22.900\nBy changing just 12 parameters,\n\n00:01:22.933 --> 00:01:26.833\none editor rescued 97 of 100 failed starts.\n\n00:01:27.067 --> 00:01:29.733\nIt kept all 100 previous successes.\n\n00:01:29.767 --> 00:01:33.200\nTracking both numbers shows\nwhether the fix comes at a cost.\n\n00:01:34.067 --> 00:01:36.800\nOne controller tells only part of the story.\n\n00:01:36.833 --> 00:01:40.633\nSo we compared the editors\nacross 120 controllers.\n\n00:01:40.767 --> 00:01:42.567\nOnly one beat its parent.\n\n00:01:42.600 --> 00:01:44.467\nThat editor earned the next turn,\n\n00:01:44.500 --> 00:01:47.333\nand used the same skill\nto change its own weights.\n\n00:01:48.200 --> 00:01:51.100\nWe ran four searches\nfrom the same starting model.\n\n00:01:51.133 --> 00:01:54.967\nEach new editor had to beat its parent\non the same set of tasks.\n\n00:01:55.100 --> 00:01:57.433\nRising scores follow from that rule.\n\n00:01:57.467 --> 00:02:01.267\nThe real test is what carries over\nwhen we change the conditions.\n\n00:02:02.133 --> 00:02:05.067\nHere, copies of one model\nplayed all three roles.\n\n00:02:05.100 --> 00:02:09.933\nWe repeated the editing sessions on the same\nproblems with fresh random seeds.\n\n00:02:10.067 --> 00:02:14.167\nThe third generation still scored\n8.3% higher on repair.\n\n00:02:14.400 --> 00:02:17.567\nIts own accuracy in thinking mode\nbarely moved.\n\n00:02:17.600 --> 00:02:21.100\nA standard math test would have missed\nthe improvement in editing.\n\n00:02:21.967 --> 00:02:26.500\nFor Python, we kept the edits and evaluated\nthem on the benchmark’s test set.\n\n00:02:26.633 --> 00:02:29.867\nThe pass rate rose by almost\none percentage point.\n\n00:02:29.900 --> 00:02:34.467\nOne pair of runs accounted for\n13 of the 14 extra passes.\n\n00:02:34.700 --> 00:02:36.867\nSome benefit reached new problems,\n\n00:02:36.900 --> 00:02:39.667\nbut it depended heavily\non which edit we tested.\n\n00:02:40.533 --> 00:02:45.067\nBack in math, the specialist scored highest\nwhen solving problems directly.\n\n00:02:45.200 --> 00:02:50.167\nIts best edit added 16 correct responses\nto a 9B solver.\n\n00:02:50.200 --> 00:02:53.833\nThe control editor’s best edit added 44.\n\n00:02:54.067 --> 00:02:57.567\nChoosing the best solver would have\nmissed the best editor.\n\n00:02:57.600 --> 00:03:00.267\nHere, the skill carried over\nfrom control to math.\n\n00:03:01.133 --> 00:03:05.800\nCould the fourth generation from our math\nexperiment also produce a better editor?\n\n00:03:05.933 --> 00:03:08.467\nWe gave each model the same starting weights.\n\n00:03:08.500 --> 00:03:12.667\nWe then asked the editors they produced\nto repair the same math solver.\n\n00:03:12.900 --> 00:03:15.000\nAcross 12 development sessions,\n\n00:03:15.033 --> 00:03:18.367\nthe fourth generation produced\nthe better editor on average.\n\n00:03:18.400 --> 00:03:22.367\nThe gain on grade school math outweighed\na loss on the harder problems.\n\n00:03:22.400 --> 00:03:26.133\nIn other words, getting better at fixing\na solver helped this model\n\n00:03:26.167 --> 00:03:28.633\nwrite a better update for the next editor.\n\n00:03:29.500 --> 00:03:32.000\nThis is what we mean by RSI freedom.\n\n00:03:32.133 --> 00:03:35.300\nFor a pendulum, a simulator judges the repair.\n\n00:03:35.333 --> 00:03:38.100\nFor Python, unit tests do the same job.\n\n00:03:38.333 --> 00:03:42.200\nThe task changes. The way we improve\nthe editor stays the same.\n\n00:03:43.067 --> 00:03:46.167\nAny task with an editable solver\nand a reliable test\n\n00:03:46.200 --> 00:03:49.933\ncould become a starting point\nfor recursive self-improvement.\n\n00:03:50.067 --> 00:03:53.967\nThe model practices the very skill\nit needs to improve itself.\n"};
const film = $('#cinema'), player = $('#player');
let cc='en',fullscreen=false;
const seconds=ts=>ts.split(':').reduce((t,n)=>60*t+Number(n),0);
const tracks={};
const cues=Object.fromEntries(Object.entries(captions).map(([lang,raw])=>[lang,raw.trim().split('\n\n').slice(1).map(c=>{
 const [timing,...lines]=c.split('\n'), [start,end]=timing.split(' --> ').map(seconds);
 return {start,end,text:lines.join(' ')};
})]));
function syncLine(){
 const cue=cues[cc]?.find(c=>player.currentTime>=c.start && player.currentTime<c.end);
 const txt=cue?.text||'';
 if($('#film-text').textContent!==txt)$('#film-text').textContent=txt;
}
function changeCC(lang){
 cc=lang;
 $('#film-text').hidden=lang==='off';
 for(const [l,track] of Object.entries(tracks))track.mode=fullscreen&&l===lang?'showing':'disabled';
 all('[data-cc]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.cc===lang)));
 syncLine();
}
all('[data-cc]').forEach(b=>b.onclick=()=>changeCC(b.dataset.cc));
function watchFilm(e) {
  if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  if (!player.hasAttribute('src')) {
    player.src=e.currentTarget.href;

  }
  $('#film-close').setAttribute('aria-label',tt('Close film','关闭视频'));
  film.showModal();
  changeCC('en');
  if (player.ended)player.currentTime=0;
  player.play().catch(()=>{ /* Native playback controls remain available. */ });
}
for (const evt of ['timeupdate','seeked','play','pause'])player.addEventListener(evt,syncLine);
player.addEventListener('loadedmetadata',()=>{
  let en=Array.from(player.textTracks).find(t=>t.kind==='subtitles'||t.kind==='captions');
  if(!en && window.VTTCue) {
    en=player.addTextTrack('subtitles','English','en');
    for(const c of cues.en)en.addCue(new VTTCue(c.start,c.end,c.text));
  }
  if(en)tracks.en=en;
  changeCC(cc);
});
const full=state=>{fullscreen=state;changeCC(cc)};
document.addEventListener('fullscreenchange',()=>full(document.fullscreenElement===player));
player.addEventListener('webkitbeginfullscreen',()=>full(true));
player.addEventListener('webkitendfullscreen',()=>full(false));
player.textTracks.addEventListener('change',()=>{
 const active=Array.from(player.textTracks).find(t=>t.mode==='showing');
 if(!fullscreen&&active)changeCC('en');
});
$('[data-film]').onclick=watchFilm;
$('#film-close').onclick=()=>film.close();
film.onclose=()=>player.pause();
film.addEventListener('click',e=>{if(e.target===film)film.close()});

// The page and the film share this diagram. All coordinates are in design units.
function drawR3Flow(ctx,{clock=0,phase=[1,1,1,1],zh=false,small=false,web=false,motion=true}={}){
 const c=ctx,purple='#6642ce',blue='#2651d4',green='#008577',dark='#14213d',gray='#465b7c',cols=[purple,blue,green]
 const f=(u,v)=>zh?v:u, clamp=x=>Math.min(1,Math.max(x,0)), ease=x=>clamp(x)**2*(3-2*clamp(x));
 const font=(type,size)=>web?((type===1?'600 ':type===2?'400 ':'500 ')+size+'px '+(type===2?'News, Georgia':'DM, Arial')+', sans-serif'):size+'px '+['Med','Strong','Book'][type]
 function text(copy,x,y,size,col=dark,type=0,align='center'){
 c.fillStyle=col;c.font=font(type,size);c.textAlign=align;c.textBaseline='alphabetic';c.fillText(copy,x,y)}
 const fade=(a,fn)=>{if(a<=0)return;c.save();c.globalAlpha*=clamp(a);fn();c.restore()}
 function stroke(path,col,width,dash){c.beginPath();path();c.strokeStyle=col;c.lineWidth=width;if(dash)c.setLineDash(dash);c.stroke();c.setLineDash([])}
 function marker(x,y,r,col){c.fillStyle=col;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill()}
 function head(x,y,a,col,w=2.8){c.save();c.translate(x,y);c.rotate(a);stroke(()=>{c.moveTo(-11,-7);c.lineTo(0,0);c.lineTo(-11,7)},col,w);c.restore()}
 function sheet(x,y,k,s){
 c.save();c.translate(x,y);c.scale(s,s)
 const pc=cols[k],ph=.48+k*.77+(motion?.35*Math.sin(clock*1.13):0);
 const pt=(u,v)=>[u*74+v*44,-u*18+v*30-22*Math.sin(3.2*u+1.16*v+ph)*Math.cos(1.12*v-.16)-6*Math.sin(3*v+u)]
 const curve=(n,fn)=>{c.beginPath();for(let i=0;i<=n;i++)c[i?'lineTo':'moveTo'](...fn(i/n))}
 curve(4*36,q=>{let j=Math.min(3,Math.floor(q*4)),t=(q*4-j)*2-1;return pt(...[[t,-1],[1,t],[-t,1],[-1,-t]][j])})
 c.fillStyle=['#f0eaff','#e4eeff','#daf8f1'][k];c.fill();c.strokeStyle=pc;c.lineWidth=1.3;c.stroke()
 const grad=c.createLinearGradient(-105,0,125,0)
 grad.addColorStop(0,pc);grad.addColorStop(.52,['#a687ff','#82a9ff','#4fd9ba'][k]);grad.addColorStop(1,pc)
 for(let j=0;j<2;j++){
 c.beginPath()
 for(let n=0;n<=30;n++){let v=n/15-1;for(let m=0;m<=28;m++){let u=m/14-1;c[m?'lineTo':'moveTo'](...(j?pt(u,v):pt(v,u)))}}
 c.strokeStyle=grad;c.lineWidth=.94;c.stroke()}
 for(const pt2 of [[-.73,-.26],[.52,.32],[.78,-.73]]){let [u,v]=pt(...pt2);marker(u,v,4.6,'white');marker(u,v,3.2,pc)}
 c.restore()}
 function patch(x,y,co,scale=1){
 c.save();c.translate(x,y);c.scale(scale,scale)
 for(let k=0;k<12;k++){c.beginPath();c.roundRect(k%4*8-15,(k/4|0)*8-11,6,6,1.15);c.fillStyle=[1,3,5,8,10].includes(k)?co:'#b4c6ee';c.fill()}
 c.restore()}
 const role=[f('Parent','母模型'),f('Child','子模型'),f('Solver','任务模型')],act=[f('Improves the editor','让子模型更会改权重'),f('Improves the solver','让任务模型表现更好'),f('Performs the task','执行下游任务')];
 const edits=f('Edit MLP weights','修改 MLP 权重'), feedback=f('Score the repair','根据任务表现评分'),replace=f('Best child takes over','胜出的子模型接任');
 c.save();c.lineJoin='round';c.lineCap='round';
 if(!small){
 const X=[183,640,1097],cy=148;
 for(let i=0;i<3;i++){
 let a=i===0?1:phase[i-1];
 fade(.14+.86*a,()=>{sheet(X[i],cy,i,.90);text(role[i],X[i],59,zh?32:40,cols[i],zh?1:2);text(act[i],X[i],250,22,gray)})}
 for(let i=0;i<2;i++){
 let left=X[i]+128,right=X[i+1]-128,m=(left+right)/2,a=phase[i];
 fade(a,()=>{
 text(edits,m,cy-39,21,blue,1)
 stroke(()=>{c.moveTo(left,cy);c.lineTo(right,cy)},blue,2.4);head(right,cy,0,blue)
 let q=motion?(Math.sin(clock*1.25-1)*.46+.5):.5,x=left+30+(right-left-60)*q;
 if(!web&&a<1)x=left+30+(right-left-60)*a*q
 c.fillStyle=web?'#fcfdff':'#fbfcff';c.fillRect(x-21,cy-15,42,30);patch(x,cy,blue)})}
 for(let i=0;i<2;i++){
 let a=phase[3-i],right=i?X[2]:X[1]-13,left=i?X[1]+13:X[0],bottom=331,top=275,col=i?green:purple
 fade(a,()=>{
 stroke(()=>{c.moveTo(right,top);c.arcTo(right,bottom,right-25,bottom,21);c.arcTo(left,bottom,left,top,21);c.lineTo(left,top)},col,2.4,i?[6,7]:null)
 head(left,top,-Math.PI/2,col,2.4)
 if(motion){let t=(clock*.21+(i?.15:.63))%1;marker(right-25-(right-left-50)*t,bottom,4.9,col)}
 text(i?feedback:replace,(right+left)/2,310,21,col,1)})}
 }else{
 const x=86,ys=[66,253,440],left=18,right=318;
 for(let i=0;i<3;i++){
 const y=ys[i];fade(i===0?1:.14+.86*phase[i-1],()=>{sheet(x,y,i,.49);text(role[i],163,y-3,zh?23:29,cols[i],zh?1:2,'left');text(act[i],163,y+22,15.5,gray,0,'left')})
 if(i<2)fade(phase[i],()=>{stroke(()=>{c.moveTo(x,y+39);c.lineTo(x,y+146)},blue,2);head(x,y+146,Math.PI/2,blue,2)
 c.fillStyle='#fcfdff';c.fillRect(x-14,y+77,28,31);patch(x,y+92,blue,.75);text(edits,x+24,y+98,16,blue,1,'left')})}
 const col=purple
 fade(phase[2],()=>{stroke(()=>{c.moveTo(312,ys[2]);c.arcTo(343,ys[2],343,ys[1],16);c.arcTo(343,ys[1],312,ys[1],16);c.lineTo(312,ys[1])},green,1.9,[5,6]);head(312,ys[1],Math.PI,green,2)})
 fade(phase[3],()=>{stroke(()=>{c.moveTo(29,ys[1]);c.arcTo(6,ys[1],6,ys[0],14);c.arcTo(6,ys[0],29,ys[0],14);c.lineTo(29,ys[0])},col,1.9);head(29,ys[0],0,col,2)})
 for(let i=0;i<2;i++){
 fade(phase[3-i],()=>{c.save();c.translate(i?336:13,i?347:159);c.rotate(-Math.PI/2)
 c.font=font(1,13);let label=i?f('Score the repair','根据任务表现评分'):f('Winner takes over','胜出者接任')
 let w=c.measureText(label).width;c.fillStyle='#fcfdff';c.fillRect(-w/2-4,-10,w+8,21)
 text(label,0,4,13,i?green:col,1);c.restore()})}
 }
 c.restore()
}

function mountR3Flow(){
 const canvas=$('#loop'), c=canvas.getContext('2d'), reduce=matchMedia('(prefers-reduced-motion: reduce)');
 let mobile=false,scale=1,anim=0,began=0,seen=false;
 const phases=[.3,2.42,4.83,6.86];
 function paint(time=10,run=false){
  const phase=phases.map(s=>{let t=Math.max(0,Math.min(1,(time-s)/.94));return t*t*(3-2*t)});
  c.setTransform(scale,0,0,scale,0,0);c.clearRect(0,0,canvas.width/scale,canvas.height/scale);
  drawR3Flow(c,{clock:time,phase,zh:language(),small:mobile,web:true,motion:run});
  canvas.setAttribute('aria-label',tt('The parent edits a copy of itself. Each child edits a solver. The best child takes over if it beats its parent.','母模型修改自己的副本，得到候选子模型。子模型修改任务模型。如果最好的子模型超过母模型，它就成为下一轮的母模型。'));
 }
 function fit(){
  mobile=matchMedia('(max-width:830px)').matches;
  const w=mobile?350:1280,h=mobile?500:365;
  scale=Math.max(2,Math.min(3,Math.ceil(devicePixelRatio*canvas.clientWidth/w)));
  canvas.width=w*scale;canvas.height=h*scale;
  paint();
 }
 function play(){
  cancelAnimationFrame(anim);began=performance.now();
  function update(now){
   const t=(now-began)*.001;
   if(t<10.2){paint(t,true);anim=requestAnimationFrame(update)}else paint();
  }
  anim=requestAnimationFrame(update);
 }
 const io=new IntersectionObserver(([e])=>{
  if(e.isIntersecting && e.intersectionRatio>=.46 && !seen){seen=true;if(!reduce.matches)play()}
  if(!e.isIntersecting&&seen){cancelAnimationFrame(anim);paint()}
 },{threshold:[0,.48]});
 $('#replay').onclick=()=>{canvas.scrollIntoView({block:'center',behavior:reduce.matches?'instant':'smooth'});play()};
 fit();io.observe(canvas);new ResizeObserver(fit).observe(canvas);
 document.fonts.ready.then(fit);
 new MutationObserver(()=>paint()).observe(document.documentElement,{attributeFilter:['lang']});
}
mountR3Flow();
