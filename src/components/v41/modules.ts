import {layer} from './model.ts'

// Each level reads the preceding level. Parallel lanes converge at the next
// full-width node. Persistent inputs are named again at their point of use.
type Box=[operation:string,shape:string]
type Module={name:string,levels:Box[][]}
export function modules(id:number,t:number,decode:boolean,tab:number):Module[]{
  const {kv,index,ratio,engram}=layer(id)
  const h='['+t+',5120]',r='['+t+',4,5120]', b=decode?t:1
  const list:Module[]=[]
  function flow(name:string,...levels:Box[][]){list.push({name,levels})}
  if(tab===0){
    flow('Embedding 与残差展开',
      [['输入 token ID','['+t+']'],['BF16 词表','[129280,5120]']],
      [['按 ID 取行','X '+h]],
      [['增加流维度并展开 4 路','R '+r]])
    if(engram)flow('Engram 查表与门控',
      [['2 / 3 / 4-gram 哈希，各 8 头','ID ['+t+',24]']],
      [['按哈希取 FP8 表，拼接 24 × 256','['+t+',6144]']],
      [['投影 W [25600,6144]','['+t+',25600]']],
      [['4 路门控输入',r],['共享值',h]],
      [['结合原残差 R 计算门控并注入','R′ '+r]])
    flow('mHC Pre → 子层 → Post',
      [['R 展平 · 4 × 5120','['+t+',20480]']],
      [['投影 W [24,20480] 与归一化','['+t+',24]']],
      [['Pre · 4 个系数','['+t+',4]'],['Post · 4 个系数','['+t+',4]'],['Mix · Sinkhorn','['+t+',4,4]']],
      [['Pre 对 R 收缩 → Norm → Attention 或 FFN','Y '+h]],
      [['Post 广播 × Y',r],['Mix × R',r]],
      [['逐元素相加，返回下一子层','R′ '+r]])
    flow('HC Head 与采样',
      [['取每条请求的目标行','['+b+',4,5120]']],
      [['门控收缩 4 路 → RMSNorm','['+b+',5120]']],
      [['LM Head · W [129280,5120]','logits ['+b+',129280]']],
      [['每条请求采样一次','ID ['+b+']']])
  }else if(tab===1){
    const local=index===id
    flow('Q 投影与滑窗写入',
      [['Xₐ '+h+' × Wᵀ · W [1792,5120]','['+t+',1792]']],
      [['Qₐ · RMSNorm','['+t+',1280]'],['S · Norm + RoPE','['+t+',512]']],
      [['Q B · W ['+(local?36864:32768)+',1280]','['+t+','+(local?36864:32768)+']'],['FP8 数据 + scale','['+t+',1,528 B]']],
      [['主 Q · 末 64 维旋转','['+t+',64,512]'],...(local?[['索引 Q · RoPE → FP4','['+t+',32,128]'] as Box]:[]),['写入窗口槽','W × 528 B / 层']])
    if(kv===id)flow('C'+ratio+' 与两份缓存写回',
      [['Xₐ '+h,ratio===2?'Gate、A 各 [512,5120]':'A [512,5120]']],
      ...(ratio===2?[[['门控投影','['+t+',512]'],['值投影','['+t+',512]']] as Box[]]:[]),
      [[ratio===2?'结合上步状态，每两行门控压缩 → Norm':'逐行 Norm · M = T','旋转前 Z [M,512]']],
      [['主 KV · RoPE','[M,512]'],['Wk [128,512] → Norm → RoPE','[M,128]']],
      [['FP4 + E4M3 scale','[M,1,288 B]'],['FP4 + UE8M0 scale','[M,1,68 B]']])
    if(ratio && kv!==id)flow('跨层读缓存',
      [['请求块表 + L'+kv+' 层内偏移','块 ID → 物理地址']],
      [['主 KV 视图','[N,512]'],...(local?[['Index K 视图','[N,128]'] as Box]:[])],
      [['复用已有存储','本层新增长程缓存 0 B']])
    if(local)flow('Indexer 打分与 TopK',
      [['索引 Q','['+t+',32,128]'],[id>20?'L20 候选块内的 K':'可见 Index K','[C,128]']],
      [['逐头点积 + ReLU · 逻辑张量','['+t+',32,C]']],
      [['乘 α '+ '['+t+',32] · 归约 32 头','分数 ['+t+',C]']],
      [['有效长度约束 → TopK','I ['+t+',512] int32'],...(id===20?[['每 8 项取 max → 选块','['+t+',≤2048]'] as Box]:[])])
    else if(ratio)flow('复用 TopK',
      [['读取 L'+index+' 的位置表','I ['+t+',512] int32']],
      [['按请求映射为本层可读位置','跳过索引 Q、打分和 TopK']])
    flow('主 Attention 的单行计算',
      [['一行主 Q','[64,512]'],[ratio?'窗口 + I 指向的 KV':'窗口 KV','[J,512] · J ≤ '+(ratio?640:128)]],
      [['Q × Kᵀ · 缩放与因果掩码','[64,J]']],
      [['含 sink 的 softmax · 取有效位置概率','P [64,J]']],
      [['P × V · 同一份 512 维 KV','[64,512]']],
      [['合并 T 行','O ['+t+',64,512]']])
    flow('逆 RoPE、分组 WV 与输出投影',
      [['O 逆旋转 · 8 个头拼成一组','['+t+',8,4096]']],
      [['FP8 激活 + scale','['+t+',8,4096]'],['分组 WV','[8,1024,4096]']],
      [['每组独立收缩 4096 维','['+t+',8,1024]']],
      [['展平 8 组 → W [5120,8192]','['+t+',8192] → '+h]])
  }else{
    flow('Router 与专家分派',
      [['Xₘ '+h+' × Wᵀ · W [384,5120]','sqrtsoftplus ['+t+',384]']],
      [['加偏置选 Top6','IDs ['+t+',6]'],['保留原始分数','['+t+',384]']],
      [['按 ID 取分、归一化 × 1.5 · 映射物理专家','权重与目标各 ['+t+',6]']],
      [['Dispatch · 发出 '+6*t+' 个逻辑指派','本卡接收 [R,5120]']])
    for(const shared of [true,false]){
      const n=shared?String(t):'Rₑ'
      flow(shared?'共享专家 · W8A8':'路由专家 e · W4A8',
        [['输入 ['+n+',5120] · GateUp W [4608,5120]','['+n+',4608]']],
        [['Gate · 限幅与 SiLU','['+n+',2304]'],['Up · 限幅','['+n+',2304]']],
        [['逐元素乘 → 动态量化','['+n+',2304]']],
        [['Down · W [5120,2304]','['+n+',5120]']])
    }
    flow('Combine 与共享分支汇合',
      [['各专家输出','[Rₑ,5120]'],['原行号与路由系数','每行 6 个指派']],
      [['跨 rank 回传，按原行加权归并','D '+h]],
      [['D + 共享专家输出 S '+h,'Yₘ '+h]])
  }
  return list
}
