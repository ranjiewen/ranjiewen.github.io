import {layer} from './model'

// A node spans one or more columns. Edges always run between neighboring levels
// except for the two skip paths terminating at the attention or combine node.
type Node = [id:string,col:number,span:number,op:string,shape:string,parents:string]
export function diagram(target:HTMLElement,id:number,t:number,tab:number,decode:boolean){
  const {kv,index,ratio}=layer(id)
  const h='['+t+',5120]', r='['+t+',4,5120]'
  const rows:Node[][]=[]
  if(tab===0){
    rows.push(
      [['x',0,4,'Embedding · IDs ['+t+'] → 查表',h,'']],
      [['r',0,4,'展开四路残差',r,'x']],
      [['a',0,3,'mHC Pre → Attention',h,'r'],['skip',3,1,'旁路','R','r']],
      [['p',0,4,'mHC Post · 混合两路输入',r,'a skip']],
      [['m',0,3,'mHC Pre → MoE',h,'p'],['skip2',3,1,'旁路','R₁','p']],
      [['end',0,4,'mHC Post · 重复此层结构 40 次',r,'m skip2']],
      [['head',0,4,'HC Head → Norm → LM Head','['+(decode?t:1)+',129280]','end']]
    )
  } else if(tab===1){
    const local=index===id
    rows.push([['x',0,4,'归一化输入 Xₐ',h,'']])
    const first:Node[]=[['p',0,2,'联合投影 · W [1792,5120]','['+t+',1792]','x']]
    if(ratio)first.push(['z',2,2,kv===id?'C'+ratio+' → Norm':'读取 L'+kv+' 缓存',kv===id?'Z [M,512]':'N 个位置',kv===id?'x':''])
    rows.push(first)
    const second:Node[]=[
      ['s',0,1,'窗口 KV','['+t+',512]','p'],
      ['q',1,1,'Qₐ','['+t+',1280]','p']
    ]
    if(local)second.push(['k',2,1,'Index K','[N,128]','z'])
    if(ratio)second.push(['v',3,1,'主 KV','[N,512]','z'])
    rows.push(second)
    const third:Node[]=[['main',1,1,'主 Q','['+t+',64,512]','q']]
    if(local)third.push(['iq',2,1,'Index Q','['+t+',32,128]','q'])
    rows.push(third)
    if(ratio)rows.push([['idx',2,1,local?'α · TopK':'取 L'+index+' TopK','['+t+',512]',local?'iq k':'']])
    rows.push(
      [['o',0,4,ratio?'窗口 + 按索引读取主 KV → Attention':'窗口 Attention','['+t+',64,512]',ratio?'s main idx v':'s main']],
      [['wv',0,4,'逆 RoPE → 分组 WV · W [8,1024,4096]','['+t+',8,4096] → ['+t+',8,1024]','o']],
      [['out',0,4,'展平 → 输出投影 · W [5120,8192]',h,'wv']]
    )
  } else {
    rows.push(
      [['x',0,4,'同一份 Xₘ',h,'']],
      [['s',0,2,'共享专家 · GateUp','['+t+',4608]','x'],['g',2,2,'Router · W [384,5120]','['+t+',384]','x']],
      [['a',0,2,'SwiGLU','['+t+',2304]','s'],['dispatch',2,2,'Top6 → Dispatch',6*t+' 指派 → [R,5120]','g']],
      [['b',0,2,'Down · W [5120,2304]',h,'a'],['expert',2,2,'每个专家 · GateUp → SwiGLU','[Rₑ,4608] → [Rₑ,2304]','dispatch']],
      [['d',2,2,'Down → Combine',h,'expert']],
      [['out',0,4,'按原行相加 → Yₘ',h,'b d']]
    )
  }
  const ns='http://www.w3.org/2000/svg'
  function svg(tag:string,attrs:Record<string,string|number>,content=''){
    const e=document.createElementNS(ns,tag)
    for(const [k,v] of Object.entries(attrs)) e.setAttribute(k,String(v))
    e.textContent=content
    return e
  }
  const chart=svg('svg',{viewBox:'0 0 640 '+(rows.length*88-26),role:'img','aria-label':['整网残差路径','查询与 KV 依赖图','共享与路由专家分支'][tab]})
  const positions=new Map<string,[number,number]>()
  rows.forEach((row,i)=>row.forEach(([key,col,span,op,shape,parents])=>{
    const x=160*col+5,y=88*i+1,w=160*span-10,c=x+w/2
    positions.set(key,[c,y+60])
    for(const parent of parents.split(' ').filter(Boolean)){
      const [a,b]=positions.get(parent)!
      let dest=Math.min(x+w-12,Math.max(x+12,a))
      if(parent==='k')dest=x+w-8
      const via=parent==='k'?x+w+4:dest
      const path=parent==='k'?'M'+a+' '+b+'v12H'+via+'V'+(y-13)+'H'+dest:
        'M'+a+' '+b+'v12H'+dest
      chart.append(svg('path',{d:path+'V'+(y-4),fill:'none',stroke:'currentColor','stroke-width':1.6}),
        svg('path',{d:'M'+(dest-4)+' '+(y-7)+'h8l-4 7z',fill:'currentColor'}))
    }
    const tint=col>=2?'#109e8c':'#557fea'
    chart.append(svg('rect',{x,y,width:w,height:60,rx:9,fill:tint,'fill-opacity':.09,stroke:tint,'stroke-opacity':.6}),
      svg('text',{x:c,y:y+24,'font-size':15,'font-weight':650},op),
      svg('text',{x:c,y:y+46,'font-size':14,'font-family':'monospace'},shape))
  }))
  target.replaceChildren(chart)
}
