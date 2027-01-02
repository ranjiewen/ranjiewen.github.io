// DeepSeek-V4.1-Flash-1017 text backbone. Shapes are logical, before packing.
const owners = [2,8,14,20]
const selectors = [...owners,24,28,32,36]
export function layer(id:number) {
  const kv = owners.filter(n=>n<=id).at(-1)
  const index = selectors.filter(n=>n<=id).at(-1)
  return {kv,index,ratio:id<2?0:id<20?2:1,engram:id===1||id===14}
}
export type Step = [string,string,string,string]
export type Stage = { title:string, rows:Step[], branch?:boolean }
export function trace(id:number,t:number,decode:boolean):Stage[][] {
  const {kv,index,ratio,engram}=layer(id)
  const local=id===index, write=id===kv
  const h='['+t+',5120]', r='['+t+',4,5120]', b=decode?t:1
  const main:Stage[]=[
    {title:'入口 · 文本',rows:[
      ['查表','IDs ['+t+']','E [129280,5120]','X '+h],
      ['展开 4 路','X '+h,'沿流维复制','R '+r]
    ]},
    {title:'L'+id+' · 一层内执行两次残差混合',rows:[
      ...(engram?[['Engram 查表','2–4 gram · 24 个 ID / 行','每个 ID 读 256 维','['+t+',6144]'] as Step,['门控注入','['+t+',6144]','W [25600,6144] · 与 R 混合','R '+r] as Step]:[]),
      ['mHC Pre','R → ['+t+',20480]','W [24,20480] · 归一化','系数 ['+t+',24]'],
      ['合流','R '+r,'pre ['+t+',4] · 加权求和 + Norm','Xₐ '+h],
      ['Attention','Xₐ '+h,'见 Attention 图','Yₐ '+h],
      ['mHC Post','R '+r+' + Yₐ','mix ['+t+',4,4] · post ['+t+',4]','R₁ '+r],
      ['mHC Pre','R₁ '+r,'独立的 FFN 参数 · 合流 + Norm','Xₘ '+h],
      ['MoE','Xₘ '+h,'见 MoE 图','Yₘ '+h],
      ['mHC Post','R₁ '+r+' + Yₘ','残差混合 + 广播回写','R₂ '+r]
    ]},
    {title:'出口 · 第 40 层后，仅取需要采样的行',rows:[
      ['HC Head','['+b+',4,5120]','门控合流 + RMSNorm','['+b+',5120]'],
      ['LM Head','['+b+',5120]','W [129280,5120]','logits ['+b+',129280]'],
      ['采样','logits','每条请求选 1 个 ID','IDs ['+b+']']
    ]}
  ]
  const attn:Stage[]=[
    {title:'01 · 同一个 Xₐ 分出 Q、窗口 KV 和压缩路径',rows:[
      ['联合投影','Xₐ '+h,'W [1792,5120] · 拆 1280 + 512','Qₐ ['+t+',1280] / S ['+t+',512]'],
      ['窗口写入','S ['+t+',512]','Norm · RoPE · FP8 + scale','SWA ['+t+',1,528 B]'],
      ['Q 升维','Norm(Qₐ) ['+t+',1280]','W ['+(local?36864:32768)+',1280]','['+t+','+(local?36864:32768)+']'],
      ['主 Q','前 32768 列','64 头 · Norm · 末 64 维 RoPE','Q ['+t+',64,512]'],
      ...(local?[['索引 Q','余下 4096 列','32 头 · 位置编码与量化','Qᵢ ['+t+',32,128]'] as Step]:[])
    ]}
  ]
  if(write) attn.push({title:'02 · 主 KV 与 Index K 共用旋转前的 Z',rows:[
    ['KV 投影','Xₐ '+h,ratio===2?'Gate、A 各 [512,5120]':'A [512,5120]',ratio===2?'['+t+',2,512]':'['+t+',512]'],
    ['生成 Z',ratio===2?'投影 + 未完组的状态':'逐行投影',ratio===2?'每 2 行门控压缩 + Norm':'Norm · M = T','Z [M,512]'],
    ['主 KV','Z [M,512]','RoPE · FP4 + E4M3 scale','KV [M,1,288 B]'],
    ['Index K','Z [M,512]','W [128,512] · Norm · RoPE · FP4','Kᵢ [M,1,68 B]']
  ]})
  else if(ratio) attn.push({title:'02 · 跨层取值，不重复写入',rows:[
    ['读取视图','L'+kv+' 缓存','按请求块表定位',local?'KV [N,512] / Kᵢ [N,128]':'KV [N,512]']
  ]})
  if(local) attn.push({title:'03 · Indexer 选择位置',rows:[
    ['头权重','Xₐ '+h,'W [32,5120]','α ['+t+',32]'],
    ['打分','Qᵢ ['+t+',32,128]','Kᵢ [C,128] · ReLU 点积后按 α 归约','分数 ['+t+',C]'],
    ...(id===20?[['候选块','分数 ['+t+',C]','每 8 项取 max · 选至多 2048 块','块 ID ['+t+',≤2048]'] as Step]:[]),
    ['TopK','分数 + 有效长度','选 512 个位置 · 不足时屏蔽','I ['+t+',512] int32']
  ]})
  else if(ratio) attn.push({title:'03 · 复用选择结果',rows:[['读 TopK','L'+index+' 的位置表','无需重算 Qᵢ 和打分','I ['+t+',512] int32']]})
  attn.push({title:'04 · 按位置读 KV，再回到残差宽度',rows:[
    ['可见集合',ratio?'窗口索引 + I':'窗口索引','每行有效位置数 J ≤ '+(ratio?640:128),'逻辑 KV [J,512] / 行'],
    ['Attention','Q ['+t+',64,512]','共享 KV 头 · 因果掩码与 sink','O ['+t+',64,512]'],
    ['重排','O ['+t+',64,512]','逆 RoPE · 每 8 头一组 · 量化','['+t+',8,4096]'],
    ['分组 WV','['+t+',8,4096]','W [8,1024,4096]','['+t+',8,1024]'],
    ['输出投影','展平 ['+t+',8192]','W [5120,8192]','Yₐ '+h]
  ]})
  const moe:Stage[]=[
    {title:'A · 共享专家，所有行都走一次',branch:true,rows:[
      ['GateUp','Xₘ '+h,'W [4608,5120]','['+t+',4608]'],
      ['SwiGLU','Gate 和 Up 各 ['+t+',2304]','限幅 · SiLU(Gate) × Up','['+t+',2304]'],
      ['Down','['+t+',2304]','W [5120,2304]','S '+h]
    ]},
    {title:'B · 同一份 Xₘ 进入路由分支',branch:true,rows:[
      ['Router','Xₘ '+h,'W [384,5120] · sqrtsoftplus','分数 ['+t+',384]'],
      ['选专家','分数 + 校正偏置 [384]','Top6 · 归一化与缩放','ID、权重各 ['+t+',6]'],
      ['Dispatch',6*t+' 个逻辑指派','映射副本 · 按目标 rank 发送','接收 [R,5120]'],
      ['GateUp','专家 e [Rₑ,5120]','Wₑ [4608,5120]','[Rₑ,4608]'],
      ['SwiGLU','拆成两个 [Rₑ,2304]','限幅 · SiLU(Gate) × Up','[Rₑ,2304]'],
      ['Down','[Rₑ,2304]','Wₑ [5120,2304]','[Rₑ,5120]'],
      ['Combine','各专家结果 + 路由权重','回传 · 按原 token 加权求和','D '+h]
    ]},
    {title:'A + B · 汇合',rows:[['相加','S '+h,'+ D '+h,'Yₘ '+h]]}
  ]
  return [main,attn,moe]
}

const GiB=2**30
const align=(x:number,a:number)=>Math.ceil(x/a)*a
const fp8=(n:number)=>n+n/1024
const h=5120
const expert=3*h*2304
export function budget(ep:number,extra:number,length:number,width:number,other:number,peak:number){
  const slots=Math.ceil((384+extra)/ep)
  const routed=40*slots*expert*(.5+1/32)
  const shared=40*fp8(expert)
  const proj=40*fp8(h*1792+1280*32768+8*4096*1024+h*8192)+8*fp8(1280*4096)
  const dense=2*(2*129280*h+40*384*h)
  const engramRows=align(384006168,256)+align(384016682,256)
  const engram=engramRows*(256/ep+8)+2*fp8(6144*25600)
  const packed=2*(7*h*512+4*512*128+8*h*32)
  const parts=[
    ['路由专家','40 × '+slots+' × (3 × 5120 × 2304) × (½ + 1/32)',routed],
    ['共享专家','40 × F(3 × 5120 × 2304)',shared],
    ['Q、窗口与 WV/O','40 × F(5120 × 1792 + 1280 × 32768 + 8 × 4096 × 1024 + 8192 × 5120) + 8 × F(1280 × 4096)',proj],
    ['压缩与索引投影','2 × (7 × 5120 × 512 + 4 × 512 × 128 + 8 × 5120 × 32)',packed],
    ['双词表与 Router','2 × (2 × 129280 × 5120 + 40 × 384 × 5120)',dense],
    ['Engram 表与投影',engramRows+' × (256 / '+ep+' + 8) + 2 × F(6144 × 25600)',engram]
  ] as const
  const weights=parts.reduce((sum,part)=>sum+part[2],0)/GiB
  // One 128-token block. Views sharing an owner take no additional bytes.
  const segment=(n:number)=>align(n*68,32)+align(n*width,32)
  const alignment=width===288?1152:4224
  const block=align(3*segment(64)+segment(128),alignment)
  const request=Math.ceil(length/128)*block
  // Non-speculative example with a one-token rollback allowance.
  const state=align(40*align(129*528,32)+3*2*2*512*4,1056)
  const stateSlots=(n:number)=>Math.floor(n*1.2)+1
  const cache=(n:number)=>request*n+state*stateSlots(n)
  const used=(n:number)=>weights+other+peak+cache(n)/GiB
  function fit(cap:number){
    if(used(0)>cap)return -1
    let lo=0,hi=Math.ceil(cap*GiB/request)+1
    while(hi-lo>1){
      const mid=Math.floor((lo+hi)/2)
      if(used(mid)<=cap)lo=mid
      else hi=mid
    }
    return lo
  }
  return {parts,segment,alignment,cache,stateSlots,slots,routed:routed/GiB,base:weights-routed/GiB,weights,block,request,state,used,fit}
}

// Logical materializations, not a liveness sum. R is independent of T under EP.
export function activations(t:number,received:number){
  return [
    ['四路残差 · BF16',t+' × 4 × 5120 × 2',t*4*5120*2],
    ['主 Q · BF16',t+' × 64 × 512 × 2',t*64*512*2],
    ['索引 Q · 量化前 BF16',t+' × 32 × 128 × 2',t*32*128*2],
    ['TopK 表 · int32',t+' × 512 × 4',t*512*4],
    ['分组 WV 输出 · FP8 含 scale',t+' × 8192 × (1 + 1/32)',t*8192*33/32],
    ['共享 GateUp · BF16',t+' × 4608 × 2',t*4608*2],
    ['路由 GateUp · BF16',received+' × 4608 × 2',received*4608*2],
  ] as const
}
