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
 seq(5,i=>box(477,23+49*i,'C'+(i+1),i?blue:pink,i?'#f7fbff':'#fcebf5')),tt('Five updates to separate copies of the parent.','五次修改分别作用于上一代的五份副本。'));
}
function repair(){
 const scores=[.2392,.9373],n=120;
 let art=label(151,23,tt('Recovered','救回失败起点'),sub,21,600)+label(330,23,tt('Preserved','保住成功起点'),sub,21,600)+label(500,23,tt('Repair score','单项修复分'),sub,21,600);
 art+=line('M10 120H570M10 213H570','#d3dceb',1.3);
 [[60,59],[97,100]].forEach((counts,i)=>{
   const y=57+i*93,c=i?pink:purple;
   art+=label(31,y+17,i?'C1':'G₂',c,26,700);
   counts.forEach((v,k)=>{
     const x=151+179*k;
     art+=seq(100,j=>dot(x+(j%20-9.5)*7.9,y+(Math.floor(j/20)-2)*8.6,3.15,j<v?c:'#d3ddeb'));
     art+=label(x,y+49,v+' / 100',c,22,600);
   });
   art+=label(500,y+19,scores[i].toFixed(4),c,32,700);
 });
 // Each controller has weight 1/120 in the full-round mean.
 art+=label(49,255,'(',ink,27)+label(109,255,scores[1].toFixed(4),pink,27,700)+label(177,255,'−',ink,27)+label(247,255,scores[0].toFixed(4),purple,27,700)+label(350,255,') / 120 ≈',ink,27)+label(486,256,'+'+((scores[1]-scores[0])/n).toFixed(4),pink,32,700);
 return diagram(art,tt('G₂ recovered 60 failures and kept 59 successes, scoring 0.2392. C1 recovered 97 and kept 100, scoring 0.9373. This repair contributed +0.0058 to the mean score gap.','G₂ 救回 60 次失败、保住 59 次成功，得 0.2392 分。C1 救回 97 次失败、保住 100 次成功，得 0.9373 分。这一例为 C1 的平均分差贡献了 +0.0058。'));
}
function select(){
 // Recompute the means with the same edits. Both columns use the same y scale.
 const parent=[.34425693,.34338110],candidate=[.34321911,.34816993];
 const xs=[160,420],y=v=>95+160*(candidate[1]-v)/(candidate[1]-candidate[0]);
 let art=label(160,24,tt('Other 119','其余 119 项'),ink,23,600)+label(420,24,tt('All 120','全部 120 项'),ink,23,600);
 art+=label(290,62,'C1 − G₂',sub,19,600);
 xs.forEach((x,i)=>{
   const gap=candidate[i]-parent[i];
   art+=label(x,68,(gap>0?'+':'−')+Math.abs(gap).toFixed(4),gap>0?pink:purple,35,700);
   art+=line('M'+x+' 91V259','#d3dceb',1.5,'stroke-dasharray="4 5"');
 });
 [parent,candidate].forEach((values,i)=>{
   const c=i?pink:purple,name=i?'C1':'G₂',d='M160 '+y(values[0])+'L420 '+y(values[1]);
   if(i)art+=line(d,'white',10);
   art+=line(d,c,4.5);
   xs.forEach((x,j)=>{
     const cy=y(values[j]);
     art+=dot(x,cy,7.5,i?c:'white','stroke="'+c+'" stroke-width="3"');
     art+=label(x+(j?20:-20),cy+8,name,c,24,700,j?'start':'end');
     if(j)art+=label(571,cy+8,values[j].toFixed(4),c,23,600,'end');
   });
 });
 return diagram(art,tt('Mean repair scores. C1 trailed G₂ by 0.0010 on the other 119 controllers. With all 120, C1 scored 0.3482 versus 0.3434 for G₂, a lead of 0.0048.','按平均修复分比较，C1 在其余 119 项上落后 G₂ 0.0010 分。算上摆锤这一例，C1 得 0.3482 分，G₂ 得 0.3434 分，C1 领先 0.0048 分。'));
}
function story(step,focus=false){
 currentStep=step;
 const pages=[
  [proposal,tt('Five copies, five edits','五份副本，五种改法'),tt('G₂ reviewed four failed repairs and edited five copies of itself. For candidate C1, it changed just one matrix in block 63, adding the product B × A to the MLP output weights W. Those records did not include this pendulum.','G₂ 回看了四次修复失败的记录，给自己的五份副本各写了一种改法。生成 C1 时，它只改了第 63 块的一个矩阵，把 B × A 加到 MLP 输出权重 W 上。接下来这个摆锤案例没有出现在那四份记录中。'),tt('Follow C1','看 C1 怎么修')],
  [repair,tt('One pendulum, 200 starts','同一个摆锤，200 个起点'),tt('Each dot is a starting state. C1 changed 12 controller parameters and recovered 37 more failures than G₂. G₂ lost 41 previous successes, which cut its score sharply. C1 kept all 100. Dividing the score gap by 120 gives this repair’s contribution to the final margin.','每个点代表一个起点。C1 改了控制器的 12 个参数，比 G₂ 多救回 37 次失败。原本能成功的 100 个起点中，G₂ 丢了 41 个，因此被大幅扣分，C1 全部保住。120 个控制器权重相同，这一例的分差除以 120，就是它对平均分差的贡献。'),tt('See how the ranking changes','看这一例如何改变排名')],
  [select,tt('One repair flips the ranking','这一次修复改变了排名'),tt('We kept every edit fixed and compared mean repair scores. On the other 119 controllers, G₂ beat all five candidates. C1 trailed by 0.0010. With the pendulum included, C1 won by 0.0048 and became G₃. It carried its weights into the next round to write new edits.','保持所有修改不变，重新计算平均修复分。只看其余 119 项，G₂ 排在五个候选之前，C1 落后 0.0010 分。算上这次摆锤修复，C1 反超 0.0048 分，成为 G₃。G₃ 带着修改后的权重，继续为下一轮提出新改法。'),tt('Back to the first step','回到第一步')]
 ];
 const [graphic,title,text,cta]=pages[step];
 all('[data-step]').forEach((b,i)=>b.setAttribute('aria-pressed',i===step));
 $('#story').innerHTML=`<div class="storycontent"><div class="draw">${graphic()}</div><div><h3>${title}</h3><p>${text}</p><button class="inline next">${cta}${icon('right')}</button></div></div>`;
 $('.next').onclick=()=>{story((step+1)%3,true);if(innerWidth<801) $('.steps').scrollIntoView({block:'start'});};
 if(focus)$('.next').focus({preventScroll:true});
}

// Each series begins at the same unmodified 27B checkpoint. Scores from Fig. 3 and Tables 1, A1, A3.
const runs=[
 {scores:[.0628,.0788,.0836,.0984],fresh:[.0633,.0591,.0615,.0686],ticks:[.05,.06,.07,.08,.09,.10],source:'1',letter:'d',
  name:['One 27B model in all three roles','同一 27B 模型分饰三角'],task:'MATH-Hard + BBH',note:["Selection scores rose 56.8%. On the same problems with new seeds, the first two generations trailed the original. The third led by 8.3% across 16 paired sessions. Its own accuracy with thinking enabled changed by at most 0.5 percentage points.", "选拔得分提高了 56.8%。同一批题换随机种子后，前两代得分低于原版，第三代在 16 组配对复测中平均领先 8.3%。开启思考模式让模型自己做题，准确率变化不超过 0.5 个百分点。"]},
 {scores:[.2877,.3258,.3434,.3482,.3699],ticks:[.26,.29,.32,.35,.38],source:'A1',letter:'a',
  name:['Repairing small controllers','修复小型控制器'],task:'MountainCar · Pendulum · CartPole',note:["Mean repair score rose 28.6% across 120 controllers. In Acrobot, an unseen environment, the fourth generation won six of nine paired trials on three controllers. It submitted six valid patches to the original editor’s one.", "120 个控制器上的平均修复得分提高了 28.6%。换到未参与选拔的 Acrobot 环境，第四代在三个控制器的九组对照中赢了六组。第四代提交了六份有效修改，原版只提交了一份。"]},
 {scores:[.1652,.1763,.1775,.1833,.1978],fresh:[.1743,null,null,null,.1781],ticks:[.16,.17,.18,.19,.20],source:'A3',letter:'c',
  name:['Editing a 2B math solver','修改 2B 数学模型'],task:'GSM8K + MATH',note:["The fourth generation led by 19.7% on the selection panel. Repeating the edits with new seeds on the same problems narrowed the gap to 0.0038. The fourth generation won 14 of 24 paired sessions.", "第四代在选拔时的修复得分提高了 19.7%。同一批题换种子重新编辑后，平均分的差距缩小到 0.0038。第四代在 24 组配对复测中赢了 14 组。"]},
 {scores:[.0554,.1093,.1196,.1486,.1536],ticks:[.04,.07,.10,.13,.16],source:'A3, A4',letter:'b',
  name:['Editing a 2B code generator','修改 2B 代码生成模型'],task:'MBPP · Python',note:["Valid edits rose from two to five in six attempts. On 257 test problems, saved edits raised the pass rate from 57.00% to 57.91% relative to the original editor. Of six seed pairs, three improved, one tied and two declined. One pair accounted for 13 of the 14 extra passes.", "六次尝试中，有效修改从两份增加到五份。用保存的修改测试 257 道新题，原版编辑者对应的通过率为 57.00%，第四代为 57.91%。六组对照中三胜一平两负，净增的 14 次通过中有 13 次来自同一组。"]}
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
  <p>${tt(...r.note)}</p>
  <a class="inline runlink" href="https://github.com/ZhecanJamesWang/RSI-Freedom/tree/main/${['27b_r3','mlp_control','2b_math','2b_coding'][n]}" target="_blank" rel="noopener">${tt('Explore the experiment','查看实验代码与记录')}${icon('out')}</a></div>
  <figure class="plot"><div class="legend"><span><i></i>${sel}</span>${r.fresh?'<span><i class="retest"></i>'+test+'</span>':''}</div>
  <div class="svgplot">${chart(r)}</div><figcaption>${tt('Figure 3','图 3')+r.letter+tt(' · Table ',' · 表 ')+r.source} · ${tt('G0 is the original editor. Each step marks a promotion.','G0 是原始编辑者，横轴每前进一步代表晋级一次。')}</figcaption></figure>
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
 $('#dialogbody').innerHTML=figure?`<img src="method.png?v=20261222" alt="${tt('The parent proposes five edits. C1 repairs a pendulum controller and wins on the 120-controller panel.','上一代提出五个修改。C1 修复摆锤控制器，并在 120 个控制器的评测中获胜。')}">`:`<h2>${$('.paper h2').innerHTML}</h2>`+tt(...abstract).map(x=>'<p>'+x+'</p>').join('');
 dlg.showModal();
 dlg.scrollTop=0;
}
const abstract=[
 [
  "The Darwin Gödel Machine lets agents rewrite their own code. HyperAgents lets them rewrite how they improve themselves. Weight-space programming lets language models rewrite neural network weights. ",
  "Can a model rewrite its own weights to become better at rewriting weights? We introduce R³, a framework for recursive self-improvement (RSI) in which one model plays three nested roles — it solves a task, improves the solver, and improves the improver. R³ turns weight-space programming on itself, making the ability to improve models an explicit target of evolution. The editor that best repairs the solver rewrites its own weights to produce the next generation. ",
  "We instantiate all three roles with Qwen3.8-27B. Over three generations, mean repair scores on MATH-Hard and BBH rise by 56.8% on the selection panel and by 8.3% with fresh sampling seeds, while the editor's own thinking-mode accuracy changes by at most 0.5 percentage points. ",
  "An editor evolved solely on small control networks transfers to an unseen control environment and, more surprisingly, to mathematics. Its edit raises a 9B solver's accuracy on 490 held-out math problems by 2.24 percentage points, compared with 0.82 for a math specialist that scores higher when solving them directly. ",
  "Given identical 27B weights to edit, a math-evolved model also produces a better editor than its ancestor does in a one-step test on the math development panel. ",
  "These results point toward RSI freedom — the possibility of turning any reliably scored task into an environment for recursive self-improvement. The task defines what counts as progress. The model evolves the ability to keep making it."
 ],
 [
  "Darwin Gödel Machine 让智能体改写自身的代码。HyperAgents 让智能体改写自己改进的方法。权重空间编程让语言模型改写神经网络的权重。",
  "模型能否通过改写自己的权重，变得更擅长改写权重？我们提出了递归自我改进框架 R³。一个模型分饰三角，完成任务，改进做任务的模型，再改进负责改模型的自己。R³ 把权重空间编程用到编辑者自身，让改进模型的能力本身成为演化目标。在修复任务模型时表现最好的编辑者将改写自己的权重，产生下一代。",
  "我们用 Qwen3.8-27B 承担全部三种角色。三代之后，MATH-Hard 和 BBH 上的平均修复得分在选拔时提高 56.8%，换随机种子复测时提高 8.3%。与此同时，编辑者本身在思考模式下的答题准确率变化不超过 0.5 个百分点。",
  "一个只在小型控制网络上演化的编辑者，能把编辑能力迁移到新控制环境，还能迁移到数学任务。在 490 道留出的数学题上，它使一个 9B 解题模型的准确率提高了 2.24 个百分点。自己做题更准的数学专家带来的提升为 0.82 个百分点。",
  "在数学开发集上的单步对照中，我们让数学任务演化出的模型和它的祖先各自修改一份相同的 27B 权重。前者改出的编辑者表现更好。",
  "这些结果指向一种可能的 RSI 自由。任何能够可靠评分的任务，都有机会成为递归自我改进的环境。任务给出进步的尺度，模型逐步学会如何让下一次进步发生。"
 ]
];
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
const captions = {"en": "WEBVTT\n\n00:00:00.833 --> 00:00:03.233\nR³. One model, three roles.\n\n00:00:04.767 --> 00:00:09.600\nA math specialist beat a model that had\nspent four generations fixing controllers.\n\n00:00:09.633 --> 00:00:13.333\nBoth solved the same 490 math problems.\n\n00:00:13.467 --> 00:00:15.700\nThen each edited a copy of the same solver.\n\n00:00:15.733 --> 00:00:17.133\nThe ranking flipped.\n\n00:00:17.367 --> 00:00:20.167\nThe specialist added 16 correct answers.\n\n00:00:20.200 --> 00:00:25.700\nThe control editor added 44,\na gain of 2.24 percentage points.\n\n00:00:26.567 --> 00:00:28.800\nA model can inherit four good updates.\n\n00:00:28.833 --> 00:00:30.667\nCan it write a better fifth one?\n\n00:00:30.800 --> 00:00:34.700\nIn recursive self-improvement, the winner\ngets to make the next change.\n\n00:00:34.933 --> 00:00:38.133\nWe call that match between what we reward\nand what comes next\n\n00:00:38.167 --> 00:00:39.833\nmeta–task alignment.\n\n00:00:40.700 --> 00:00:43.467\nR³ makes the ability to improve a model\n\n00:00:43.500 --> 00:00:46.433\nsomething we can measure\nand optimize directly.\n\n00:00:46.567 --> 00:00:49.933\nEach editor changes the weights\nof a fresh solver copy.\n\n00:00:50.167 --> 00:00:54.467\nWe score failures fixed, successes preserved,\nand the cost of the repair.\n\n00:00:55.333 --> 00:00:59.100\nThe improver edits its own weights\nto produce candidate editors.\n\n00:00:59.233 --> 00:01:02.500\nThe editor uses the same skill\nto improve the solver.\n\n00:01:02.533 --> 00:01:05.367\nThis brings the two goals\ninto closer alignment.\n\n00:01:05.600 --> 00:01:09.167\nOnly an editor that beats its parent\non average can take over.\n\n00:01:09.200 --> 00:01:13.067\nThe winner writes the next self-edit,\nclosing the recursive loop.\n\n00:01:13.933 --> 00:01:16.067\nTake one round of controller repair.\n\n00:01:16.100 --> 00:01:18.967\nThe parent examines its own failed attempts.\n\n00:01:19.100 --> 00:01:22.967\nIt writes five weight updates,\neach for a separate copy of itself.\n\n00:01:23.833 --> 00:01:26.900\nOne controller struggled to swing\na pendulum upright.\n\n00:01:27.033 --> 00:01:29.700\nThe first candidate changed 12 parameters.\n\n00:01:29.733 --> 00:01:33.967\nIt rescued 97 failed starts,\nagainst 60 for its parent.\n\n00:01:34.200 --> 00:01:37.267\nIt also kept all 100 previous successes.\n\n00:01:38.133 --> 00:01:40.000\nThat one repair tipped the balance.\n\n00:01:40.033 --> 00:01:42.233\nWithout it, the parent ranked first.\n\n00:01:42.367 --> 00:01:46.733\nWith all 120 controllers counted,\nthe candidate took the lead.\n\n00:01:46.967 --> 00:01:49.333\nIts own weights carry into generation 3.\n\n00:01:49.367 --> 00:01:51.433\nEach controller starts fresh.\n\n00:01:52.300 --> 00:01:54.800\nWe started four separate searches\nfrom the same model,\n\n00:01:54.833 --> 00:01:57.600\nspanning control, math, and Python.\n\n00:01:57.733 --> 00:02:00.533\nOnly improvements count toward\nthe next generation.\n\n00:02:00.567 --> 00:02:02.400\nWhat survives a retest?\n\n00:02:03.267 --> 00:02:07.567\nHere, all three roles started from\nthe same 27 billion weights.\n\n00:02:07.600 --> 00:02:12.433\nThe third generation gained 56.8%\non the selection runs.\n\n00:02:12.567 --> 00:02:16.267\nWith fresh random seeds, the first\ntwo generations fell behind.\n\n00:02:16.300 --> 00:02:18.967\nThe third gained 8.3%.\n\n00:02:19.200 --> 00:02:21.700\nThe editor’s own accuracy barely moved.\n\n00:02:21.733 --> 00:02:24.233\nDirect testing would have missed its progress.\n\n00:02:25.100 --> 00:02:28.600\nFor Python, we tested the saved edits\non new problems.\n\n00:02:28.733 --> 00:02:32.167\nThe pass rate rose by just under\na percentage point.\n\n00:02:32.400 --> 00:02:37.000\nA single pair of runs accounted for\n13 of the 14 extra passes.\n\n00:02:37.867 --> 00:02:41.033\nCould generation 4 write\na better first generation?\n\n00:02:41.167 --> 00:02:45.667\nWe gave the original model and its math\ndescendant identical starting weights.\n\n00:02:45.700 --> 00:02:47.333\nEach got one edit.\n\n00:02:47.567 --> 00:02:51.533\nThe descendant produced a better editor\non the original 12 sessions.\n\n00:02:51.567 --> 00:02:54.600\nWhether that advantage compounds\nis still open.\n\n00:02:55.467 --> 00:02:58.300\nThis is the idea behind RSI freedom.\n\n00:02:58.433 --> 00:03:00.467\nA simulator judges a pendulum.\n\n00:03:00.500 --> 00:03:02.600\nUnit tests judge a program.\n\n00:03:02.833 --> 00:03:04.667\nBoth can guide the same loop.\n\n00:03:05.533 --> 00:03:09.733\nAn editable solver and a reliable test\ngive us a place to start.\n\n00:03:09.867 --> 00:03:11.600\nThe task measures progress.\n\n00:03:11.633 --> 00:03:14.200\nThe model learns to write\nthe next improvement.\n"};
const film = $('#cinema'), player = $('#player');
let cc='en',fullscreen=false,pendingSeek=null;
const seconds=ts=>ts.split(':').reduce((t,n)=>60*t+Number(n),0);
const tracks={};
const cues=Object.fromEntries(Object.entries(captions).map(([lang,raw])=>[lang,raw.trim().split('\n\n').slice(1).map(c=>{
 const [timing,...lines]=c.split('\n'), [start,end]=timing.split(' --> ').map(seconds);
 return {start,end,text:lines.join(' ')};
})]));
function syncLine(){
 const time=pendingSeek??player.currentTime;
 const chapters=all('#cinema button[data-seek]');
 const active=chapters.filter(b=>Number(b.dataset.seek)<=time+.001).pop()||chapters[0];
 for(const b of chapters){
   if(b===active)b.setAttribute('aria-current','true');
   else b.removeAttribute('aria-current');
 }
 const cue=cues[cc]?.find(c=>time>=c.start && time<c.end);
 const txt=cue?.text||'';
 if($('#film-text').textContent!==txt)$('#film-text').textContent=txt;
}
function changeCC(lang){
 cc=lang;
 $('#film-text').hidden=lang==='off';
 $('#film-text').style.display=lang==='off'?'none':'';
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
film.addEventListener('click',e=>{
 const chapter=e.target.closest('button[data-seek]');
 if (!chapter)return;
 e.preventDefault();
 const t=Number(chapter.dataset.seek);
 if (!Number.isFinite(t)||t<0)return;
 if (player.readyState===0)pendingSeek=t;
 else player.currentTime=t;
 syncLine();
 player.play().catch(()=>{ /* A tap on native play can resume playback. */ });
});
for (const evt of ['timeupdate','seeking','seeked','play','pause','ended'])player.addEventListener(evt,syncLine);
player.addEventListener('loadedmetadata',()=>{
  if (pendingSeek!==null) {
    player.currentTime=pendingSeek;
    pendingSeek=null;
  }
  let en=Array.from(player.textTracks).find(t=>t.kind==='subtitles'||t.kind==='captions');
  if(!en && window.VTTCue) {
    en=player.addTextTrack('subtitles','English','en');
    for(const c of cues.en)en.addCue(new VTTCue(c.start,c.end,c.text));
  }
  if(en)tracks.en=en;
  changeCC(cc);
});
const full=state=>{fullscreen=state;changeCC(cc)};
for (const evt of ['fullscreenchange','webkitfullscreenchange']){
 document.addEventListener(evt,()=>full((document.fullscreenElement||document.webkitFullscreenElement)===player));
}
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
 const role=[f('Improver','改进者'),f('Editor','编辑者'),f('Solver','解题者')],act=[f('Improves the editor','让编辑者更会改权重'),f('Improves the solver','让任务模型表现更好'),f('Performs the task','执行下游任务')];
 const edits=f('Edit weights','编辑权重'), feedback=f('Score the repair','根据任务表现评分'),replace=f('Winner takes over','胜出的编辑者接任');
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
